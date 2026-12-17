# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import socket
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from scripts.launcher_test_helpers import (
    _clean_env,
    _require_bash,
    _run_bash,
    _write_script,
)


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _passthrough_stub(
    bash: str, name: str, order_record: Path, arg_record: Path
) -> str:
    return (
        f"#!{bash}\nset -euo pipefail\n"
        f'printf "{name}\\n" >> "{order_record}"\n'
        f'printf "%s\\n" "$@" > "{arg_record}"\n'
        "while [[ $# -gt 0 ]]; do\n"
        '  if [[ "$1" == "--" ]]; then shift; break; fi\n'
        "  shift\n"
        "done\n"
        'exec "$@"\n'
    )


@dataclass(frozen=True)
class _GameLauncherHarness:
    script: Path
    carrier_dir: Path
    state_dir: Path
    data_dir: Path
    staging_dir: Path
    prepare_record: Path
    wine_record: Path
    wine_env_record: Path
    inhibit_marker: Path
    order_record: Path
    unshare_record: Path
    ip_record: Path
    setpriv_record: Path
    hud_font_regular: Path
    hud_font_bold: Path
    base_env: dict[str, str]


def _build_game_launcher(
    bash: str,
    root: Path,
    *,
    pe_prepare_body: str | None = None,
    unshare_body: str | None = None,
    ip_body: str | None = None,
) -> _GameLauncherHarness:
    scripts_dir = Path(__file__).resolve().parent
    raw_script = (scripts_dir / "launch-game.sh").read_text(encoding="utf-8")

    carrier_dir = root / "carrier"
    (carrier_dir / "shims").mkdir(parents=True)
    state_dir = root / "state"
    data_dir = root / "data"
    staging_dir = state_dir / "staging"

    prepare_record = root / "recorded-prepare.txt"
    wine_record = root / "recorded-wine.txt"
    wine_env_record = root / "recorded-wine-env.txt"
    inhibit_marker = root / "inhibit-invoked"
    order_record = root / "recorded-order.txt"
    unshare_record = root / "recorded-unshare.txt"
    ip_record = root / "recorded-ip.txt"
    setpriv_record = root / "recorded-setpriv.txt"
    hud_font_regular = root / "hud-regular.ttf"
    hud_font_bold = root / "hud-bold.ttf"

    stub_gpu_detect = _write_script(
        root / "stub-gpu-detect.sh",
        f"#!{bash}\nset -euo pipefail\n"
        'printf \'{"vendor":"amd","vulkanIcds":"/dev/null","env":{"AMD_VULKAN_ICD":"RADV"}}\\n\'\n',
    )
    stub_display = _write_script(
        root / "stub-display.sh",
        f"#!{bash}\nset -euo pipefail\n"
        f'printf "display\\n" >> "{order_record}"\n'
        'if [[ "${1:-}" == "--" ]]; then shift; fi\nexec "$@"\n',
    )
    stub_pe_prepare = _write_script(
        root / "stub-pe-prepare.sh",
        pe_prepare_body
        if pe_prepare_body is not None
        else f'#!{bash}\nset -euo pipefail\nprintf "%s\\n" "$@" > "{prepare_record}"\n',
    )
    stub_wine = _write_script(
        root / "stub-wine.sh",
        f"#!{bash}\nset -euo pipefail\n"
        f'printf "wine\\n" >> "{order_record}"\n'
        "{\n"
        '  printf "PWD=%s\\n" "$PWD"\n'
        '  printf "GAME_DIR=%s\\n" "${UVR_GAME_DIR:-}"\n'
        '  printf "WINEPREFIX=%s\\n" "${WINEPREFIX:-}"\n'
        '  printf "CARRIER=%s\\n" "${UVR_WINE_CARRIER_DIR:-}"\n'
        '  printf "TRACE=%s\\n" "${UVR_TRACE_LOG:-}"\n'
        '  printf "VENDOR=%s\\n" "${UVR_GPU_VENDOR:-}"\n'
        '  printf "AMD_ICD=%s\\n" "${AMD_VULKAN_ICD:-}"\n'
        '  printf "HUD_FONT=%s\\n" "${UVR_HUD_FONT:-}"\n'
        '  printf "HUD_FONT_BOLD=%s\\n" "${UVR_HUD_FONT_BOLD:-}"\n'
        '  for arg in "$@"; do printf "ARG=%s\\n" "$arg"; done\n'
        f'}} > "{wine_record}"\n'
        "{\n"
        '  printf "DISPLAY=%s\\n" "${DISPLAY-<unset>}"\n'
        '  printf "WAYLAND_DISPLAY=%s\\n" "${WAYLAND_DISPLAY-<unset>}"\n'
        '  printf "XDG_RUNTIME_DIR=%s\\n" "${XDG_RUNTIME_DIR-<unset>}"\n'
        '  printf "UVR_WAYLAND_DISPLAY=%s\\n" "${UVR_WAYLAND_DISPLAY-<unset>}"\n'
        '  printf "UVR_XDG_RUNTIME_DIR=%s\\n" "${UVR_XDG_RUNTIME_DIR-<unset>}"\n'
        '  printf "WINEDLLOVERRIDES=%s\\n" "${WINEDLLOVERRIDES-<unset>}"\n'
        f'}} > "{wine_env_record}"\n',
    )
    stub_inhibit = _write_script(
        root / "stub-game-inhibit.sh",
        f"#!{bash}\nset -euo pipefail\n"
        f'printf "1\\n" > "{inhibit_marker}"\n'
        f'printf "inhibit\\n" >> "{order_record}"\n'
        'if [[ "${1:-}" == "--" ]]; then shift; fi\nexec "$@"\n',
    )
    stub_unshare = _write_script(
        root / "stub-unshare.sh",
        unshare_body
        if unshare_body is not None
        else _passthrough_stub(bash, "unshare", order_record, unshare_record),
    )
    stub_ip = _write_script(
        root / "stub-ip.sh",
        ip_body
        if ip_body is not None
        else (
            f"#!{bash}\nset -euo pipefail\n"
            f'printf "ip\\n" >> "{order_record}"\n'
            f'printf "%s\\n" "$@" > "{ip_record}"\n'
        ),
    )
    stub_setpriv = _write_script(
        root / "stub-setpriv.sh",
        _passthrough_stub(bash, "setpriv", order_record, setpriv_record),
    )

    game_script = _write_script(
        root / "launch-game.sh",
        f"#!{bash}\nset -euo pipefail\n"
        + raw_script.replace("@commonSh@", str(scripts_dir / "common.sh"))
        .replace("@gpuDetectBin@", str(stub_gpu_detect))
        .replace("@displayBin@", str(stub_display))
        .replace("@wineBin@", str(stub_wine))
        .replace("@pePrepareBin@", str(stub_pe_prepare))
        .replace("@wineCarrierDir@", str(carrier_dir))
        .replace("@idleInhibitBin@", str(stub_inhibit))
        .replace("@unshareBin@", str(stub_unshare))
        .replace("@ipBin@", str(stub_ip))
        .replace("@setprivBin@", str(stub_setpriv))
        .replace("@bashBin@", bash)
        .replace("@hudFontRegular@", str(hud_font_regular))
        .replace("@hudFontBold@", str(hud_font_bold)),
    )

    base_env = _clean_env(
        {
            "UVR_GAME_DIR",
            "UVR_GAME_EXE",
            "UVR_STATE_DIR",
            "UVR_DATA_DIR",
            "UVR_CAPTURE_INTERVAL",
            "UVR_INHIBIT_IDLE",
            "UVR_WINE_CARRIER_DIR",
            "UVR_TRACE_LOG",
            "UVR_HUD_FONT",
            "UVR_HUD_FONT_BOLD",
            "UVR_WAYLAND_DISPLAY",
            "UVR_XDG_RUNTIME_DIR",
            "UVR_NET_PREISOLATED",
            "PIPEWIRE_RUNTIME_DIR",
            "PULSE_SERVER",
            "WAYLAND_DISPLAY",
            "XDG_RUNTIME_DIR",
            "DISPLAY",
            "WINEPREFIX",
        },
        {"UVR_STATE_DIR": str(state_dir), "UVR_DATA_DIR": str(data_dir)},
    )
    return _GameLauncherHarness(
        script=game_script,
        carrier_dir=carrier_dir,
        state_dir=state_dir,
        data_dir=data_dir,
        staging_dir=staging_dir,
        prepare_record=prepare_record,
        wine_record=wine_record,
        wine_env_record=wine_env_record,
        inhibit_marker=inhibit_marker,
        order_record=order_record,
        unshare_record=unshare_record,
        ip_record=ip_record,
        setpriv_record=setpriv_record,
        hud_font_regular=hud_font_regular,
        hud_font_bold=hud_font_bold,
        base_env=base_env,
    )


class GameLauncherTests(unittest.TestCase):
    def test_launch_game_cli_parsing_and_validation(self) -> None:
        bash = _require_bash(self)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            harness = _build_game_launcher(bash, root)

            spaced_dir = root / "my game dir"
            spaced_dir.mkdir()
            spaced_exe = spaced_dir / "My Title.exe"
            spaced_exe.write_bytes(b"")
            (spaced_dir / "readme.txt").write_bytes(b"")

            quote_dir = root / "quote-dir"
            quote_dir.mkdir()
            quote_exe = quote_dir / 'bad"name.exe'
            quote_exe.write_bytes(b"")

            tab_dir = root / "tab-dir"
            tab_dir.mkdir()
            tab_exe = tab_dir / "bad\tname.exe"
            tab_exe.write_bytes(b"")

            in_dir_symlink_dir = root / "in-dir-symlink"
            (in_dir_symlink_dir / "sub").mkdir(parents=True)
            (in_dir_symlink_dir / "sub" / "real.exe").write_bytes(b"")
            in_dir_link = in_dir_symlink_dir / "launch.exe"
            in_dir_link.symlink_to(Path("sub") / "real.exe")

            outside_exe = root / "outside.exe"
            outside_exe.write_bytes(b"")
            escape_dir = root / "escape-symlink"
            escape_dir.mkdir()
            escape_link = escape_dir / "escape.exe"
            escape_link.symlink_to(outside_exe)

            for help_flag in ("--help", "-h"):
                help_res = _run_bash(
                    bash, harness.script, [help_flag], harness.base_env
                )
                self.assertEqual(help_res.returncode, 0, help_res.stderr)
                for token in (
                    "uvr-game",
                    "--game-dir",
                    "--game-dir=",
                    "-g",
                    ".exe",
                    "UVR_GAME_EXE",
                ):
                    self.assertIn(token, help_res.stdout)
                self.assertFalse(harness.wine_record.exists())

            spaced_res = _run_bash(
                bash,
                harness.script,
                ["--game-dir", str(spaced_dir), "--", "--fullscreen"],
                harness.base_env,
            )
            self.assertEqual(spaced_res.returncode, 0, spaced_res.stderr)
            self.assertTrue(harness.inhibit_marker.exists())
            self.assertEqual(
                _read_lines(harness.prepare_record),
                [
                    "--game-dir",
                    str(spaced_dir),
                    "--exe",
                    "My Title.exe",
                    "--shim-dir",
                    str(harness.carrier_dir / "shims"),
                    "--staging-dir",
                    str(harness.staging_dir),
                ],
            )
            self.assertEqual(
                _read_lines(harness.wine_record),
                [
                    f"PWD={harness.staging_dir}",
                    f"GAME_DIR={spaced_dir}",
                    f"WINEPREFIX={harness.state_dir / 'wine-prefix'}",
                    f"CARRIER={harness.carrier_dir}",
                    f"TRACE={harness.state_dir / 'logs' / 'runtime-trace.log'}",
                    "VENDOR=amd",
                    "AMD_ICD=RADV",
                    f"HUD_FONT={harness.hud_font_regular}",
                    f"HUD_FONT_BOLD={harness.hud_font_bold}",
                    f"ARG={harness.staging_dir / 'My Title.exe'}",
                    "ARG=--fullscreen",
                ],
            )
            self.assertEqual(
                _read_lines(harness.ip_record), ["link", "set", "lo", "up"]
            )
            storage_dir = harness.data_dir / "storage"
            self.assertTrue(storage_dir.is_dir())
            self.assertEqual(
                (harness.state_dir / "wine-prefix" / "dosdevices" / "p:").readlink(),
                storage_dir,
            )
            unshare_args = _read_lines(harness.unshare_record)
            if os.geteuid() == 0:
                self.assertEqual(unshare_args[:4], ["--net", "--", bash, "-c"])
                self.assertEqual(
                    _read_lines(harness.order_record),
                    ["inhibit", "display", "unshare", "ip", "wine"],
                )
                self.assertFalse(harness.setpriv_record.exists())
            else:
                self.assertEqual(
                    unshare_args[:7],
                    [
                        "--user",
                        "--map-current-user",
                        "--keep-caps",
                        "--net",
                        "--",
                        bash,
                        "-c",
                    ],
                )
                self.assertEqual(
                    _read_lines(harness.order_record),
                    ["inhibit", "display", "unshare", "ip", "setpriv", "wine"],
                )
                self.assertEqual(
                    _read_lines(harness.setpriv_record)[:3],
                    ["--inh-caps=-all", "--ambient-caps=-all", "--"],
                )

            harness.inhibit_marker.unlink()
            harness.wine_record.unlink()
            harness.order_record.unlink()
            no_inhibit = _run_bash(
                bash,
                harness.script,
                ["--game-dir", str(spaced_dir)],
                {**harness.base_env, "UVR_INHIBIT_IDLE": "0"},
            )
            self.assertEqual(no_inhibit.returncode, 0, no_inhibit.stderr)
            self.assertFalse(harness.inhibit_marker.exists())
            self.assertEqual(
                _read_lines(harness.order_record)[:3],
                ["display", "unshare", "ip"],
            )
            self.assertIn(
                f"ARG={harness.staging_dir / 'My Title.exe'}",
                _read_lines(harness.wine_record),
            )

            harness.wine_record.unlink()
            direct_res = _run_bash(
                bash,
                harness.script,
                [],
                {**harness.base_env, "UVR_GAME_DIR": str(spaced_exe)},
            )
            self.assertEqual(direct_res.returncode, 0, direct_res.stderr)
            direct_wine_lines = _read_lines(harness.wine_record)
            self.assertIn(f"GAME_DIR={spaced_dir}", direct_wine_lines)
            self.assertIn(
                f"ARG={harness.staging_dir / 'My Title.exe'}",
                direct_wine_lines,
            )

            harness.wine_record.unlink()
            custom_regular = root / "custom-regular.ttf"
            custom_bold = root / "custom-bold.ttf"
            font_override_res = _run_bash(
                bash,
                harness.script,
                ["--game-dir", str(spaced_dir)],
                {
                    **harness.base_env,
                    "UVR_HUD_FONT": str(custom_regular),
                    "UVR_HUD_FONT_BOLD": str(custom_bold),
                },
            )
            self.assertEqual(font_override_res.returncode, 0, font_override_res.stderr)
            font_override_lines = _read_lines(harness.wine_record)
            self.assertIn(f"HUD_FONT={custom_regular}", font_override_lines)
            self.assertIn(f"HUD_FONT_BOLD={custom_bold}", font_override_lines)

            for argv, env in (
                ([str(in_dir_symlink_dir)], harness.base_env),
                ([str(in_dir_link)], harness.base_env),
                (
                    [str(in_dir_symlink_dir)],
                    {**harness.base_env, "UVR_GAME_EXE": "launch.exe"},
                ),
            ):
                if harness.wine_record.exists():
                    harness.wine_record.unlink()
                res_in_dir = _run_bash(bash, harness.script, argv, env)
                self.assertEqual(res_in_dir.returncode, 0, res_in_dir.stderr)
                self.assertIn(
                    f"ARG={harness.staging_dir / 'launch.exe'}",
                    _read_lines(harness.wine_record),
                )

            harness.wine_record.unlink()
            for bad_argv, bad_env in (
                ([str(spaced_dir)], {**harness.base_env, "UVR_GAME_EXE": "readme.txt"}),
                (
                    [str(spaced_dir)],
                    {**harness.base_env, "UVR_GAME_EXE": 'bad"name.exe'},
                ),
                (
                    [str(spaced_dir)],
                    {**harness.base_env, "UVR_GAME_EXE": "bad\tname.exe"},
                ),
                ([str(quote_dir)], harness.base_env),
                ([str(quote_exe)], harness.base_env),
                ([str(tab_dir)], harness.base_env),
                ([str(tab_exe)], harness.base_env),
                ([str(escape_dir)], harness.base_env),
                ([str(escape_link)], harness.base_env),
                (
                    [str(escape_dir)],
                    {**harness.base_env, "UVR_GAME_EXE": "escape.exe"},
                ),
            ):
                bad_res = _run_bash(bash, harness.script, bad_argv, bad_env)
                self.assertNotEqual(bad_res.returncode, 0, str(bad_argv))
                self.assertFalse(harness.wine_record.exists(), str(bad_argv))

    def test_wine_runner_env_and_overrides(self) -> None:
        bash = _require_bash(self)
        scripts_dir = Path(__file__).resolve().parent
        raw_script = (scripts_dir / "wine.sh").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            carrier_dir = root / "carrier"
            (carrier_dir / "dlls" / "x86_64-windows").mkdir(parents=True)
            (carrier_dir / "dlls" / "x86_64-windows" / "uvr_carrier.dll").write_bytes(
                b"carrier"
            )
            (carrier_dir / "shims").mkdir(parents=True)
            (carrier_dir / "shims" / "mmdevapi.dll").write_bytes(b"mmdevapi")
            (carrier_dir / "share" / "uvr").mkdir(parents=True)
            (carrier_dir / "share" / "uvr" / "winedlloverrides.txt").write_text(
                "uvr_carrier=b;xmem=n\n", encoding="utf-8"
            )
            wine_lib_dir = root / "wine-lib-v1"
            wine_lib_dir.mkdir()
            (wine_lib_dir / "kernel32.dll").write_bytes(b"k32-v1")
            (wine_lib_dir / "ntdll.dll").write_bytes(b"nt-v1")
            (wine_lib_dir / "mmdevapi.dll").write_bytes(b"mmdev-builtin")
            stub_wine_bin = _write_script(
                root / "stub-wine-bin.sh",
                f"#!{bash}\nset -euo pipefail\n"
                'printf "DISPLAY=%s\\n" "${DISPLAY-<unset>}"\n'
                'printf "WINEPREFIX=%s\\n" "${WINEPREFIX:-}"\n'
                'printf "WINEDLLPATH=%s\\n" "${WINEDLLPATH:-}"\n'
                'printf "WINEDLLOVERRIDES=%s\\n" "${WINEDLLOVERRIDES:-}"\n'
                'printf "WINEDEBUG=%s\\n" "${WINEDEBUG:-}"\n'
                'for arg in "$@"; do printf "ARG=%s\\n" "$arg"; done\n',
            )
            wine_script = _write_script(
                root / "wine.sh",
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@commonSh@", str(scripts_dir / "common.sh"))
                .replace("@wineBin@", str(stub_wine_bin))
                .replace("@wineLibDir@", str(wine_lib_dir))
                .replace("@wineCarrierDir@", str(carrier_dir)),
            )
            state_dir = root / "state"
            runtime_dir = root / "rt"
            runtime_dir.mkdir()
            wl_sock_path = runtime_dir / "wayland-1"

            base_env = _clean_env(
                {
                    "DISPLAY",
                    "WAYLAND_DISPLAY",
                    "XDG_RUNTIME_DIR",
                    "WINEPREFIX",
                    "WINEDLLPATH",
                    "WINEDLLOVERRIDES",
                    "WINEDEBUG",
                    "UVR_WINE_CARRIER_DIR",
                    "UVR_STATE_DIR",
                },
                {
                    "UVR_STATE_DIR": str(state_dir),
                    "XDG_RUNTIME_DIR": str(runtime_dir),
                    "WAYLAND_DISPLAY": "wayland-1",
                    "DISPLAY": ":0",
                    "WINEDLLPATH": "/extra/dlls",
                    "WINEDLLOVERRIDES": "custom=n",
                },
            )

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wl_sock:
                wl_sock.bind(str(wl_sock_path))
                res = _run_bash(bash, wine_script, ["title.exe", "--arg"], base_env)
            self.assertEqual(res.returncode, 0, res.stderr)
            prefix_dir = state_dir / "wine-prefix"
            self.assertTrue(prefix_dir.is_dir())
            self.assertEqual(
                (prefix_dir / "dosdevices" / "c:").readlink(), Path("../drive_c")
            )
            self.assertEqual((prefix_dir / "dosdevices" / "z:").readlink(), Path("/"))
            self.assertEqual(
                (prefix_dir / ".update-timestamp").read_text(encoding="utf-8"),
                "disable\n",
            )
            sys32_dir = prefix_dir / "drive_c" / "windows" / "system32"
            self.assertEqual(
                (sys32_dir / "kernel32.dll").readlink(), wine_lib_dir / "kernel32.dll"
            )
            self.assertEqual(
                (sys32_dir / "ntdll.dll").readlink(), wine_lib_dir / "ntdll.dll"
            )
            self.assertEqual(
                (sys32_dir / "uvr_carrier.dll").readlink(),
                carrier_dir / "dlls" / "x86_64-windows" / "uvr_carrier.dll",
            )
            self.assertEqual(
                (sys32_dir / "mmdevapi.dll").readlink(),
                carrier_dir / "shims" / "mmdevapi.dll",
            )
            system_reg = prefix_dir / "system.reg"
            reg_text = system_reg.read_text(encoding="utf-8")
            self.assertTrue(reg_text.startswith("WINE REGISTRY Version 2\n"))
            self.assertIn(
                "[Software\\\\Classes\\\\CLSID\\\\{BCDE0395-E52F-467C-8E3D-C4579291692E}\\\\InprocServer32]",
                reg_text,
            )
            self.assertIn('@="C:\\\\windows\\\\system32\\\\mmdevapi.dll"', reg_text)
            self.assertIn('"ThreadingModel"="Both"', reg_text)

            custom_reg_prefix = root / "custom-reg-prefix"
            custom_reg_prefix.mkdir()
            custom_reg_body = (
                "WINE REGISTRY Version 2\n\n"
                "[Software\\\\Classes\\\\CLSID\\\\{bcde0395-e52f-467c-8e3d-c4579291692e}\\\\InprocServer32] 1712345678\n"
                '@="C:\\\\custom\\\\mmdevapi.dll"\n'
            )
            (custom_reg_prefix / "system.reg").write_text(
                custom_reg_body, encoding="utf-8"
            )
            res_custom_reg = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**base_env, "WINEPREFIX": str(custom_reg_prefix)},
            )
            self.assertEqual(res_custom_reg.returncode, 0, res_custom_reg.stderr)
            self.assertEqual(
                (custom_reg_prefix / "system.reg").read_text(encoding="utf-8"),
                custom_reg_body,
            )

            substring_reg_prefix = root / "substring-reg-prefix"
            substring_reg_prefix.mkdir()
            substring_reg_body = (
                "WINE REGISTRY Version 2\n\n"
                "[Software\\\\Unrelated]\n"
                '"Note"="BCDE0395-E52F-467C-8E3D-C4579291692E"\n'
            )
            (substring_reg_prefix / "system.reg").write_text(
                substring_reg_body, encoding="utf-8"
            )
            res_substring_reg = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**base_env, "WINEPREFIX": str(substring_reg_prefix)},
            )
            self.assertEqual(res_substring_reg.returncode, 0, res_substring_reg.stderr)
            seeded_substring_reg = (substring_reg_prefix / "system.reg").read_text(
                encoding="utf-8"
            )
            self.assertIn(
                "[Software\\\\Classes\\\\CLSID\\\\{BCDE0395-E52F-467C-8E3D-C4579291692E}\\\\InprocServer32]",
                seeded_substring_reg,
            )

            live_server_prefix = root / "live-server-prefix"
            live_server_prefix.mkdir()
            live_reg_body = "WINE REGISTRY Version 2\n\n[Software\\\\Live]\n"
            (live_server_prefix / "system.reg").write_text(
                live_reg_body, encoding="utf-8"
            )
            st = live_server_prefix.stat()
            wine_tmp_root = Path(f"/tmp/.wine-{os.getuid()}")
            created_wine_tmp_root = False
            try:
                wine_tmp_root.mkdir(mode=0o700)
                os.chmod(wine_tmp_root, 0o700)
                created_wine_tmp_root = True
            except FileExistsError:
                pass
            wine_server_dir = wine_tmp_root / f"server-{st.st_dev:x}-{st.st_ino:x}"
            created_wine_server_dir = False
            try:
                wine_server_dir.mkdir(mode=0o700)
                os.chmod(wine_server_dir, 0o700)
                created_wine_server_dir = True
            except FileExistsError:
                pass
            wine_server_sock = wine_server_dir / "socket"
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv_sock:
                    srv_sock.bind(str(wine_server_sock))
                    res_live_server = _run_bash(
                        bash,
                        wine_script,
                        ["title.exe"],
                        {**base_env, "WINEPREFIX": str(live_server_prefix)},
                    )
            finally:
                if wine_server_sock.exists():
                    wine_server_sock.unlink()
                if created_wine_server_dir and wine_server_dir.exists():
                    wine_server_dir.rmdir()
                if created_wine_tmp_root and wine_tmp_root.exists():
                    try:
                        wine_tmp_root.rmdir()
                    except OSError:
                        pass
            self.assertEqual(res_live_server.returncode, 0, res_live_server.stderr)
            self.assertIn("skipping system.reg seed", res_live_server.stderr)
            self.assertEqual(
                (live_server_prefix / "system.reg").read_text(encoding="utf-8"),
                live_reg_body,
            )

            existing_reg_prefix = root / "existing-reg-prefix"
            existing_reg_prefix.mkdir()
            existing_reg_body = (
                "WINE REGISTRY Version 2\n\n"
                "[Software\\\\Custom]\n"
                '"Key"="Value"\n'
            )
            (existing_reg_prefix / "system.reg").write_text(
                existing_reg_body, encoding="utf-8"
            )
            res_existing_reg = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**base_env, "WINEPREFIX": str(existing_reg_prefix)},
            )
            self.assertEqual(res_existing_reg.returncode, 0, res_existing_reg.stderr)
            merged_reg = (existing_reg_prefix / "system.reg").read_text(
                encoding="utf-8"
            )
            self.assertTrue(merged_reg.startswith(existing_reg_body))
            self.assertEqual(
                merged_reg.count("BCDE0395-E52F-467C-8E3D-C4579291692E"), 1
            )

            wine_lib_v2 = root / "wine-lib-v2"
            wine_lib_v2.mkdir()
            (wine_lib_v2 / "kernel32.dll").write_bytes(b"k32-v2")
            wine_script_v2 = _write_script(
                root / "wine-v2.sh",
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@commonSh@", str(scripts_dir / "common.sh"))
                .replace("@wineBin@", str(stub_wine_bin))
                .replace("@wineLibDir@", str(wine_lib_v2))
                .replace("@wineCarrierDir@", str(carrier_dir)),
            )
            res_v2 = _run_bash(bash, wine_script_v2, ["title.exe"], base_env)
            self.assertEqual(res_v2.returncode, 0, res_v2.stderr)
            self.assertEqual(
                (sys32_dir / "kernel32.dll").readlink(), wine_lib_v2 / "kernel32.dll"
            )

            partial_prefix = root / "partial-prefix"
            (partial_prefix / "dosdevices").mkdir(parents=True)
            (partial_prefix / "dosdevices" / "g:").symlink_to(root)
            res_heal = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**base_env, "WINEPREFIX": str(partial_prefix)},
            )
            self.assertEqual(res_heal.returncode, 0, res_heal.stderr)
            self.assertEqual(
                (partial_prefix / "dosdevices" / "c:").readlink(), Path("../drive_c")
            )
            self.assertEqual(
                (partial_prefix / "dosdevices" / "z:").readlink(), Path("/")
            )
            self.assertEqual((partial_prefix / "dosdevices" / "g:").readlink(), root)
            self.assertEqual(
                (
                    partial_prefix / "drive_c" / "windows" / "system32" / "kernel32.dll"
                ).readlink(),
                wine_lib_dir / "kernel32.dll",
            )
            self.assertEqual(
                res.stdout.splitlines(),
                [
                    "DISPLAY=<unset>",
                    f"WINEPREFIX={state_dir / 'wine-prefix'}",
                    f"WINEDLLPATH={carrier_dir / 'dlls'}:/extra/dlls",
                    "WINEDLLOVERRIDES=uvr_carrier=b;xmem=n;custom=n",
                    "WINEDEBUG=-all",
                    "ARG=title.exe",
                    "ARG=--arg",
                ],
            )

            wl_sock_path.unlink()
            res_missing_sock = _run_bash(bash, wine_script, ["title.exe"], base_env)
            self.assertEqual(res_missing_sock.returncode, 0, res_missing_sock.stderr)
            self.assertIn("DISPLAY=:0", res_missing_sock.stdout.splitlines())

            unset_wl_env = {k: v for k, v in base_env.items() if k != "WAYLAND_DISPLAY"}
            res_unset_wl = _run_bash(bash, wine_script, ["title.exe"], unset_wl_env)
            self.assertEqual(res_unset_wl.returncode, 0, res_unset_wl.stderr)
            self.assertIn("DISPLAY=:0", res_unset_wl.stdout.splitlines())

            unset_display_env = {
                k: v for k, v in unset_wl_env.items() if k != "DISPLAY"
            }
            res_unset_display = _run_bash(
                bash, wine_script, ["title.exe"], unset_display_env
            )
            self.assertEqual(res_unset_display.returncode, 0, res_unset_display.stderr)
            self.assertIn("DISPLAY=<unset>", res_unset_display.stdout.splitlines())

            empty_carrier = root / "carrier-empty-overrides"
            (empty_carrier / "dlls").mkdir(parents=True)
            (empty_carrier / "share" / "uvr").mkdir(parents=True)
            (empty_carrier / "share" / "uvr" / "winedlloverrides.txt").write_text(
                "\n", encoding="utf-8"
            )
            res_empty = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**unset_wl_env, "UVR_WINE_CARRIER_DIR": str(empty_carrier)},
            )
            self.assertEqual(res_empty.returncode, 0, res_empty.stderr)
            self.assertIn("WINEDLLOVERRIDES=custom=n", res_empty.stdout.splitlines())

            missing_dlls_carrier = root / "carrier-no-dlls"
            (missing_dlls_carrier / "share" / "uvr").mkdir(parents=True)
            (
                missing_dlls_carrier / "share" / "uvr" / "winedlloverrides.txt"
            ).write_text("uvr_carrier=b\n", encoding="utf-8")
            res_no_dlls = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {**unset_wl_env, "UVR_WINE_CARRIER_DIR": str(missing_dlls_carrier)},
            )
            self.assertNotEqual(res_no_dlls.returncode, 0)
            self.assertEqual(res_no_dlls.stdout, "")
            self.assertIn("DLL directory not found", res_no_dlls.stderr)

            missing_overrides_carrier = root / "carrier-no-overrides"
            (missing_overrides_carrier / "dlls").mkdir(parents=True)
            res_no_overrides = _run_bash(
                bash,
                wine_script,
                ["title.exe"],
                {
                    **unset_wl_env,
                    "UVR_WINE_CARRIER_DIR": str(missing_overrides_carrier),
                },
            )
            self.assertNotEqual(res_no_overrides.returncode, 0)
            self.assertEqual(res_no_overrides.stdout, "")
            self.assertIn("overrides file not found", res_no_overrides.stderr)

    def test_launch_game_aborts_when_pe_prepare_fails(self) -> None:
        bash = _require_bash(self)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game"
            game_dir.mkdir()
            (game_dir / "title.exe").write_bytes(b"")
            harness = _build_game_launcher(
                bash,
                root,
                pe_prepare_body=(
                    f"#!{bash}\nset -euo pipefail\n"
                    'printf "error: staged root preparation failed\\n" >&2\nexit 7\n'
                ),
            )
            res = _run_bash(
                bash, harness.script, ["--game-dir", str(game_dir)], harness.base_env
            )
            self.assertEqual(res.returncode, 7)
            self.assertIn("staged root preparation failed", res.stderr)
            self.assertFalse(harness.wine_record.exists())
            self.assertFalse(harness.inhibit_marker.exists())
            self.assertFalse(harness.unshare_record.exists())

    def test_launch_game_fails_closed_when_network_isolation_fails(self) -> None:
        bash = _require_bash(self)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game"
            game_dir.mkdir()
            (game_dir / "title.exe").write_bytes(b"")

            unshare_root = root / "unshare-fail"
            unshare_root.mkdir()
            unshare_harness = _build_game_launcher(
                bash,
                unshare_root,
                unshare_body=(
                    f"#!{bash}\nset -euo pipefail\n"
                    f'printf "unshare\\n" >> "{unshare_root / "recorded-order.txt"}"\n'
                    'printf "error: unshare failed\\n" >&2\nexit 13\n'
                ),
            )
            res_unshare = _run_bash(
                bash,
                unshare_harness.script,
                ["--game-dir", str(game_dir)],
                unshare_harness.base_env,
            )
            self.assertEqual(res_unshare.returncode, 13)
            self.assertIn("unshare failed", res_unshare.stderr)
            self.assertEqual(
                _read_lines(unshare_harness.order_record),
                ["inhibit", "display", "unshare"],
            )
            self.assertFalse(unshare_harness.ip_record.exists())
            self.assertFalse(unshare_harness.setpriv_record.exists())
            self.assertFalse(unshare_harness.wine_record.exists())

            ip_root = root / "ip-fail"
            ip_root.mkdir()
            ip_harness = _build_game_launcher(
                bash,
                ip_root,
                ip_body=(
                    f"#!{bash}\nset -euo pipefail\n"
                    f'printf "ip\\n" >> "{ip_root / "recorded-order.txt"}"\n'
                    'printf "error: loopback bring-up failed\\n" >&2\nexit 19\n'
                ),
            )
            res_ip = _run_bash(
                bash,
                ip_harness.script,
                ["--game-dir", str(game_dir)],
                ip_harness.base_env,
            )
            self.assertEqual(res_ip.returncode, 19)
            self.assertIn("loopback bring-up failed", res_ip.stderr)
            self.assertEqual(
                _read_lines(ip_harness.order_record),
                ["inhibit", "display", "unshare", "ip"],
            )
            self.assertFalse(ip_harness.setpriv_record.exists())
            self.assertFalse(ip_harness.wine_record.exists())

    def test_launch_game_hands_off_live_wayland_without_cage(self) -> None:
        bash = _require_bash(self)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game"
            game_dir.mkdir()
            (game_dir / "title.exe").write_bytes(b"")
            runtime_dir = root / "rt"
            runtime_dir.mkdir()
            wl_sock_path = runtime_dir / "wayland-1"

            harness = _build_game_launcher(bash, root)
            live_env = {
                **harness.base_env,
                "WAYLAND_DISPLAY": "wayland-1",
                "XDG_RUNTIME_DIR": str(runtime_dir),
                "DISPLAY": ":0",
            }
            expected_order = (
                ["inhibit", "display", "unshare", "ip", "wine"]
                if os.geteuid() == 0
                else ["inhibit", "display", "unshare", "ip", "setpriv", "wine"]
            )
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as wl_sock:
                wl_sock.bind(str(wl_sock_path))
                res = _run_bash(
                    bash, harness.script, ["--game-dir", str(game_dir)], live_env
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertFalse((harness.state_dir / "wine-wayland").exists())
                self.assertEqual(
                    _read_lines(harness.wine_env_record),
                    [
                        "DISPLAY=<unset>",
                        "WAYLAND_DISPLAY=<unset>",
                        f"XDG_RUNTIME_DIR={runtime_dir}",
                        "UVR_WAYLAND_DISPLAY=wayland-1",
                        f"UVR_XDG_RUNTIME_DIR={runtime_dir}",
                        "WINEDLLOVERRIDES=winewayland.drv,winex11.drv=d",
                    ],
                )
                self.assertEqual(_read_lines(harness.order_record), expected_order)
                self.assertEqual(
                    _read_lines(harness.ip_record), ["link", "set", "lo", "up"]
                )

                harness.wine_env_record.unlink()
                harness.order_record.unlink()
                custom_runtime_dir = root / "custom-rt"
                custom_runtime_dir.mkdir()
                res_override = _run_bash(
                    bash,
                    harness.script,
                    ["--game-dir", str(game_dir)],
                    {
                        **live_env,
                        "UVR_WAYLAND_DISPLAY": "wayland-custom",
                        "UVR_XDG_RUNTIME_DIR": str(custom_runtime_dir),
                        "WINEDLLOVERRIDES": "foo=n",
                    },
                )
            self.assertEqual(res_override.returncode, 0, res_override.stderr)
            self.assertEqual(
                _read_lines(harness.wine_env_record),
                [
                    "DISPLAY=<unset>",
                    "WAYLAND_DISPLAY=<unset>",
                    f"XDG_RUNTIME_DIR={runtime_dir}",
                    "UVR_WAYLAND_DISPLAY=wayland-custom",
                    f"UVR_XDG_RUNTIME_DIR={custom_runtime_dir}",
                    "WINEDLLOVERRIDES=winewayland.drv,winex11.drv=d;foo=n",
                ],
            )
            self.assertEqual(_read_lines(harness.order_record), expected_order)

    def test_launch_game_preisolated_network_flag_checks_loopback_only(self) -> None:
        bash = _require_bash(self)
        net_dir = Path("/sys/class/net")
        net_entries = (
            sorted(entry.name for entry in net_dir.iterdir())
            if net_dir.is_dir()
            else []
        )
        expect_skip = os.geteuid() != 0 and net_entries == ["lo"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game"
            game_dir.mkdir()
            (game_dir / "title.exe").write_bytes(b"")
            harness = _build_game_launcher(bash, root)

            res = _run_bash(
                bash,
                harness.script,
                ["--game-dir", str(game_dir)],
                {**harness.base_env, "UVR_NET_PREISOLATED": "1"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(harness.wine_record.exists())
            if expect_skip:
                self.assertFalse(harness.unshare_record.exists())
                self.assertFalse(harness.ip_record.exists())
                self.assertFalse(harness.setpriv_record.exists())
                self.assertEqual(
                    _read_lines(harness.order_record),
                    ["inhibit", "display", "wine"],
                )
            else:
                self.assertTrue(harness.unshare_record.exists())
                self.assertIn("unshare", _read_lines(harness.order_record))


if __name__ == "__main__":
    unittest.main()
