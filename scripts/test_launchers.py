# SPDX-License-Identifier: MIT
from __future__ import annotations

import os
import selectors
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from vm_lifecycle.inotify import IN_CREATE, IN_MOVED_TO, InotifyWatcher

_CLIENT_IO_LIMIT_SECONDS = 5.0


class LauncherTests(unittest.TestCase):
    def test_launch_extension_fifo_handoff_and_failure_modes(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-extension.sh"
        raw_script = template.read_text(encoding="utf-8").replace(
            "@commonSh@", str(common_sh)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project_dir = root / "project"
            vm_dir = root / "vm"
            data_dir = root / "data"
            game_dir = root / "game-files"
            xdg_data_home = root / "xdg-data"
            xdg_cache_home = root / "xdg-cache"
            expected_host_data = xdg_data_home / "unsolicited-vehicle-relocation"
            expected_host_cache = xdg_cache_home / "unsolicited-vehicle-relocation"
            project_dir.mkdir()
            vm_dir.mkdir()
            data_dir.mkdir()
            game_dir.mkdir()

            ext_env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in {
                    "UVR_DATA_DIR",
                    "UVR_STATE_DIR",
                    "UVR_GAME_DIR",
                    "UVR_GAME_EXE",
                    "UVR_INHIBIT_IDLE",
                }
            }
            ext_env["UVR_GAME_DIR"] = str(game_dir)
            ext_env["XDG_DATA_HOME"] = str(xdg_data_home)
            ext_env["XDG_CACHE_HOME"] = str(xdg_cache_home)
            expected_game_output = (
                f"rule\timmutable\t/var/lib/uvr/game\t{game_dir}\n"
                "env\tUVR_GAME_DIR\t/var/lib/uvr/game\n"
                "env\tUVR_GAME_MOUNT_IMMUTABLE\t1\n"
            )
            expected_share_output = (
                expected_game_output
                + f"share\t{expected_host_data}\t/var/lib/uvr/data\trw\t/var/lib/uvr/data\n"
                + "env\tUVR_DATA_DIR\t/var/lib/uvr/data\n"
                + f"share\t{expected_host_cache}\t/var/cache/uvr\trw\t/var/cache/uvr\n"
                + "env\tUVR_STATE_DIR\t/var/cache/uvr\n"
                + "env\tUVR_INHIBIT_IDLE\t0\n"
            )

            stub_inhibit = root / "stub-inhibit.sh"
            stub_inhibit.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'vm_arg=""\n'
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                '    --vm-dir) vm_arg="$2"; shift 2 ;;\n'
                "    *) shift ;;\n"
                "  esac\n"
                "done\n"
                'printf "INHIBIT=%s\\n" "$vm_arg"\n'
                ': > "$vm_arg/idle-inhibit.done"\n',
                encoding="utf-8",
            )
            stub_inhibit.chmod(0o755)

            stub_ok = root / "stub-ok.sh"
            stub_ok.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                "token_file=''\n"
                "port_fd=''\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                '    --create-token-file) token_file="$2"; shift 2 ;;\n'
                '    --port-fd) port_fd="$2"; shift 2 ;;\n'
                "    *) shift ;;\n"
                "  esac\n"
                "done\n"
                "printf '0123456789abcdef0123456789abcdef' > \"$token_file\"\n"
                "printf '4242\\n' >&\"$port_fd\"\n",
                encoding="utf-8",
            )
            stub_ok.chmod(0o755)

            ext_ok = root / "ext-ok.sh"
            ext_ok.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_ok)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
                encoding="utf-8",
            )
            ext_ok.chmod(0o755)

            with (
                InotifyWatcher() as vm_watcher,
                selectors.DefaultSelector() as sel,
            ):
                vm_watcher.add_watch(vm_dir, IN_CREATE | IN_MOVED_TO)
                sel.register(vm_watcher, selectors.EVENT_READ)
                res = subprocess.run(
                    [bash, str(ext_ok), str(project_dir), str(vm_dir), str(data_dir)],
                    capture_output=True,
                    text=True,
                    env=ext_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                done_marker = vm_dir / "idle-inhibit.done"
                deadline = time.monotonic() + _CLIENT_IO_LIMIT_SECONDS
                while not done_marker.exists():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not sel.select(timeout=remaining):
                        break
                    vm_watcher.read_events()
                self.assertTrue(done_marker.exists())
            self.assertTrue(expected_host_data.is_dir())
            self.assertTrue(expected_host_cache.is_dir())
            self.assertEqual(
                res.stdout,
                expected_share_output + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )
            self.assertTrue((data_dir / "gamepad-token").is_file())
            self.assertEqual(
                (vm_dir / "idle-inhibit.log").read_text(encoding="utf-8").strip(),
                f"INHIBIT={vm_dir}",
            )
            self.assertEqual(list(vm_dir.glob("gamepad-fifo.*")), [])

            vm_no_inhibit = root / "vm-no-inhibit"
            data_no_inhibit = root / "data-no-inhibit"
            vm_no_inhibit.mkdir()
            data_no_inhibit.mkdir()
            no_inhibit_env = dict(ext_env)
            no_inhibit_env["UVR_INHIBIT_IDLE"] = "0"
            res_no_inhibit = subprocess.run(
                [
                    bash,
                    str(ext_ok),
                    str(project_dir),
                    str(vm_no_inhibit),
                    str(data_no_inhibit),
                ],
                capture_output=True,
                text=True,
                env=no_inhibit_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_no_inhibit.returncode, 0, res_no_inhibit.stderr)
            self.assertEqual(
                res_no_inhibit.stdout,
                expected_share_output + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )
            self.assertFalse((vm_no_inhibit / "idle-inhibit.log").exists())

            vm_exe = root / "vm-exe"
            data_exe = root / "data-exe"
            vm_exe.mkdir()
            data_exe.mkdir()
            exe_env = dict(ext_env)
            exe_env["UVR_GAME_EXE"] = "title.exe"
            res_exe = subprocess.run(
                [bash, str(ext_ok), str(project_dir), str(vm_exe), str(data_exe)],
                capture_output=True,
                text=True,
                env=exe_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_exe.returncode, 0, res_exe.stderr)
            self.assertEqual(
                res_exe.stdout,
                expected_game_output
                + "env\tUVR_GAME_EXE\ttitle.exe\n"
                + f"share\t{expected_host_data}\t/var/lib/uvr/data\trw\t/var/lib/uvr/data\n"
                + "env\tUVR_DATA_DIR\t/var/lib/uvr/data\n"
                + f"share\t{expected_host_cache}\t/var/cache/uvr\trw\t/var/cache/uvr\n"
                + "env\tUVR_STATE_DIR\t/var/cache/uvr\n"
                + "env\tUVR_INHIBIT_IDLE\t0\n"
                + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )

            for bad_exe_idx, bad_exe_name in enumerate(
                (
                    "../title.exe",
                    "foo/bar.exe",
                    "readme.txt",
                    'bad"name.exe',
                    "bad\tname.exe",
                )
            ):
                vm_bad_exe = root / f"vm-bad-exe-{bad_exe_idx}"
                data_bad_exe = root / f"data-bad-exe-{bad_exe_idx}"
                vm_bad_exe.mkdir()
                data_bad_exe.mkdir()
                bad_exe_env = dict(ext_env)
                bad_exe_env["UVR_GAME_EXE"] = bad_exe_name
                res_bad_exe = subprocess.run(
                    [
                        bash,
                        str(ext_ok),
                        str(project_dir),
                        str(vm_bad_exe),
                        str(data_bad_exe),
                    ],
                    capture_output=True,
                    text=True,
                    env=bad_exe_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(res_bad_exe.returncode, 0, bad_exe_name)
                self.assertEqual(res_bad_exe.stdout, "", bad_exe_name)
                self.assertIn("UVR_GAME_EXE", res_bad_exe.stderr, bad_exe_name)
                self.assertEqual(list(vm_bad_exe.glob("gamepad-fifo.*")), [])

            bad_args = subprocess.run(
                [bash, str(ext_ok), "", str(vm_dir), str(data_dir)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(bad_args.returncode, 0)

            stub_fail = root / "stub-fail.sh"
            stub_fail.write_text(f"#!{bash}\nexit 1\n", encoding="utf-8")
            stub_fail.chmod(0o755)
            ext_fail = root / "ext-fail.sh"
            ext_fail.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_fail)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
                encoding="utf-8",
            )
            ext_fail.chmod(0o755)

            vm_fail = root / "vm-fail"
            data_fail = root / "data-fail"
            vm_fail.mkdir()
            data_fail.mkdir()
            res_fail = subprocess.run(
                [bash, str(ext_fail), str(project_dir), str(vm_fail), str(data_fail)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(res_fail.returncode, 0, res_fail.stderr)
            self.assertEqual(res_fail.stdout, expected_share_output)
            self.assertIn(
                "warning:", (vm_fail / "gamepad-host.log").read_text(encoding="utf-8")
            )
            self.assertEqual(list(vm_fail.glob("gamepad-fifo.*")), [])

            vm_bad_log = root / "vm-bad-log"
            vm_bad_log.mkdir()
            (vm_bad_log / "gamepad-host.log").mkdir()
            res_bad_log = subprocess.run(
                [bash, str(ext_ok), str(project_dir), str(vm_bad_log), str(data_fail)],
                capture_output=True,
                text=True,
                env=ext_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(res_bad_log.returncode, 0)
            self.assertEqual(res_bad_log.stdout, "")
            self.assertEqual(list(vm_bad_log.glob("gamepad-fifo.*")), [])

    def test_launch_vm_cli_parsing_and_validation(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-vm.sh"
        raw_script = template.read_text(encoding="utf-8").replace(
            "@commonSh@", str(common_sh)
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            game_dir = root / "game-files"
            game_dir.mkdir()
            game_exe = game_dir / "title.exe"
            game_exe.write_bytes(b"")
            (game_dir / "readme.txt").write_bytes(b"")

            spaced_dir = root / "my game dir"
            spaced_dir.mkdir()
            spaced_exe = spaced_dir / "My Title.exe"
            spaced_exe.write_bytes(b"")

            empty_dir = root / "empty-dir"
            empty_dir.mkdir()

            multi_dir = root / "multi-dir"
            multi_dir.mkdir()
            first_exe = multi_dir / "alpha.exe"
            second_exe = multi_dir / "BETA.EXE"
            first_exe.write_bytes(b"")
            second_exe.write_bytes(b"")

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

            stub_launcher = root / "stub-launcher.sh"
            stub_launcher.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'printf "GAME_DIR=%s\\n" "${UVR_GAME_DIR:-}"\n'
                'printf "GAME_EXE=%s\\n" "${UVR_GAME_EXE:-}"\n'
                'for arg in "$@"; do\n'
                '  printf "ARG=%s\\n" "$arg"\n'
                "done\n",
                encoding="utf-8",
            )
            stub_launcher.chmod(0o755)

            vm_script = root / "launch-vm.sh"
            vm_script.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@ultraVmLauncher@", str(stub_launcher)),
                encoding="utf-8",
            )
            vm_script.chmod(0o755)

            clean_env = {
                key: value
                for key, value in os.environ.items()
                if key not in {"UVR_GAME_DIR", "UVR_GAME_EXE"}
            }

            help_res = subprocess.run(
                [bash, str(vm_script), "--help"],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stderr)
            for token in ("--game-dir", "--game-dir=", "-g", ".exe", "UVR_GAME_EXE"):
                self.assertIn(token, help_res.stdout)

            bad_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(root / "missing")],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("UVR_GAME_DIR", bad_res.stderr)

            empty_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(empty_dir)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(empty_res.returncode, 0)
            self.assertIn("no top-level .exe file", empty_res.stderr)

            multi_fail_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(multi_dir)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertNotEqual(multi_fail_res.returncode, 0)
            self.assertIn("multiple top-level .exe files", multi_fail_res.stderr)
            self.assertIn("UVR_GAME_EXE", multi_fail_res.stderr)

            multi_direct_res = subprocess.run(
                [bash, str(vm_script), str(second_exe)],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(multi_direct_res.returncode, 0, multi_direct_res.stderr)
            self.assertEqual(
                multi_direct_res.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=BETA.EXE"],
            )

            override_env = dict(clean_env)
            override_env["UVR_GAME_EXE"] = "alpha.exe"
            multi_env_res = subprocess.run(
                [bash, str(vm_script), "--game-dir", str(multi_dir)],
                capture_output=True,
                text=True,
                env=override_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(multi_env_res.returncode, 0, multi_env_res.stderr)
            self.assertEqual(
                multi_env_res.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=alpha.exe"],
            )

            for bad_exe_value in (
                "../title.exe",
                "readme.txt",
                'bad"name.exe',
                "bad\tname.exe",
            ):
                bad_override_env = dict(clean_env)
                bad_override_env["UVR_GAME_EXE"] = bad_exe_value
                bad_override_res = subprocess.run(
                    [bash, str(vm_script), "--game-dir", str(game_dir)],
                    capture_output=True,
                    text=True,
                    env=bad_override_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_override_res.returncode, 0, bad_exe_value)
                self.assertEqual(bad_override_res.stdout, "", bad_exe_value)
                self.assertIn("UVR_GAME_EXE", bad_override_res.stderr, bad_exe_value)

            for bad_path in (quote_dir, quote_exe, tab_dir, tab_exe):
                bad_name_res = subprocess.run(
                    [bash, str(vm_script), str(bad_path)],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_name_res.returncode, 0, str(bad_path))
                self.assertEqual(bad_name_res.stdout, "", str(bad_path))

            direct_env = dict(clean_env)
            direct_env["UVR_GAME_DIR"] = str(spaced_exe)
            direct_env_res = subprocess.run(
                [bash, str(vm_script)],
                capture_output=True,
                text=True,
                env=direct_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(direct_env_res.returncode, 0, direct_env_res.stderr)
            self.assertEqual(
                direct_env_res.stdout.splitlines(),
                [f"GAME_DIR={spaced_dir}", "GAME_EXE=My Title.exe"],
            )

            for in_dir_argv in (
                [str(in_dir_symlink_dir)],
                [str(in_dir_link)],
            ):
                in_dir_res = subprocess.run(
                    [bash, str(vm_script), *in_dir_argv],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(in_dir_res.returncode, 0, in_dir_res.stderr)
                self.assertEqual(
                    in_dir_res.stdout.splitlines(),
                    [f"GAME_DIR={in_dir_symlink_dir}", "GAME_EXE=launch.exe"],
                )

            in_dir_env = dict(clean_env)
            in_dir_env["UVR_GAME_EXE"] = "launch.exe"
            in_dir_env_res = subprocess.run(
                [bash, str(vm_script), str(in_dir_symlink_dir)],
                capture_output=True,
                text=True,
                env=in_dir_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(in_dir_env_res.returncode, 0, in_dir_env_res.stderr)
            self.assertEqual(
                in_dir_env_res.stdout.splitlines(),
                [f"GAME_DIR={in_dir_symlink_dir}", "GAME_EXE=launch.exe"],
            )

            for escape_argv, escape_env in (
                ([str(escape_dir)], clean_env),
                ([str(escape_link)], clean_env),
                ([str(escape_dir)], {**clean_env, "UVR_GAME_EXE": "escape.exe"}),
            ):
                escape_res = subprocess.run(
                    [bash, str(vm_script), *escape_argv],
                    capture_output=True,
                    text=True,
                    env=escape_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(escape_res.returncode, 0, str(escape_argv))
                self.assertEqual(escape_res.stdout, "", str(escape_argv))

            for argv, expected_dir, expected_exe, expected_args in (
                (["--game-dir", str(game_dir)], game_dir, "title.exe", []),
                (
                    [f"--game-dir={game_dir}", "--", "--help"],
                    game_dir,
                    "title.exe",
                    ["--", "--help"],
                ),
                (
                    ["-g", str(game_dir), "--", "--foo", "bar"],
                    game_dir,
                    "title.exe",
                    ["--", "--foo", "bar"],
                ),
                ([str(game_dir)], game_dir, "title.exe", []),
                ([str(game_exe)], game_dir, "title.exe", []),
                ([str(spaced_dir)], spaced_dir, "My Title.exe", []),
                ([str(spaced_exe)], spaced_dir, "My Title.exe", []),
            ):
                ok_res = subprocess.run(
                    [bash, str(vm_script), *argv],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
                expected_lines = [
                    f"GAME_DIR={expected_dir}",
                    f"GAME_EXE={expected_exe}",
                ] + [f"ARG={arg}" for arg in expected_args]
                self.assertEqual(ok_res.stdout.splitlines(), expected_lines)

    def test_launch_game_cli_parsing_and_validation(self) -> None:
        bash = shutil.which("bash")
        self.assertIsNotNone(bash)
        assert bash is not None
        scripts_dir = Path(__file__).resolve().parent
        common_sh = scripts_dir / "common.sh"
        template = scripts_dir / "launch-game.sh"
        raw_script = template.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            larp_dir = root / "larp"
            (larp_dir / "bin").mkdir(parents=True)
            (larp_dir / "bin" / "larp.exe").write_bytes(b"")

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

            stub_gpu_detect = root / "stub-gpu-detect.sh"
            stub_gpu_detect.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                f'printf \'{{"vendor":"amd","vulkanIcds":"/dev/null","larpVariant":"linux","larpDir":"%s","env":{{}}}}\\n\' "{larp_dir}"\n',
                encoding="utf-8",
            )
            stub_gpu_detect.chmod(0o755)

            stub_display = root / "stub-display.sh"
            stub_display.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'if [[ "${1:-}" == "--" ]]; then shift; fi\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
            stub_display.chmod(0o755)

            record_file = root / "recorded-batch.cmd"
            stub_proton = root / "stub-proton.sh"
            stub_proton.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                'batch_linux="${3#Z:}"\n'
                'batch_linux="${batch_linux//\\\\//}"\n'
                f'cat "$batch_linux" > "{record_file}"\n',
                encoding="utf-8",
            )
            stub_proton.chmod(0o755)

            inhibit_marker = root / "inhibit-invoked"
            stub_inhibit = root / "stub-game-inhibit.sh"
            stub_inhibit.write_text(
                f"#!{bash}\n"
                "set -euo pipefail\n"
                f'printf "1\\n" > "{inhibit_marker}"\n'
                'if [[ "${1:-}" == "--" ]]; then shift; fi\n'
                'exec "$@"\n',
                encoding="utf-8",
            )
            stub_inhibit.chmod(0o755)

            game_script = root / "launch-game.sh"
            game_script.write_text(
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@commonSh@", str(common_sh))
                .replace("@gpuDetectBin@", str(stub_gpu_detect))
                .replace("@displayBin@", str(stub_display))
                .replace("@protonBin@", str(stub_proton))
                .replace("@idleInhibitBin@", str(stub_inhibit)),
                encoding="utf-8",
            )
            game_script.chmod(0o755)

            state_dir = root / "state"
            data_dir = root / "data"
            clean_env = {
                key: value
                for key, value in os.environ.items()
                if key
                not in {
                    "UVR_GAME_DIR",
                    "UVR_GAME_EXE",
                    "UVR_STATE_DIR",
                    "UVR_DATA_DIR",
                    "UVR_CAPTURE_INTERVAL",
                    "UVR_INHIBIT_IDLE",
                }
            }
            clean_env["UVR_STATE_DIR"] = str(state_dir)
            clean_env["UVR_DATA_DIR"] = str(data_dir)

            for help_flag in ("--help", "-h"):
                help_res = subprocess.run(
                    [bash, str(game_script), help_flag],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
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
                self.assertFalse(record_file.exists())

            spaced_res = subprocess.run(
                [bash, str(game_script), "--game-dir", str(spaced_dir), "--", "--help"],
                capture_output=True,
                text=True,
                env=clean_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(spaced_res.returncode, 0, spaced_res.stderr)
            self.assertTrue(inhibit_marker.exists())
            batch_text = record_file.read_text(encoding="utf-8")
            expected_win_exe = "Z:" + str(spaced_exe).replace("/", "\\")
            self.assertIn(f'"{expected_win_exe}" "--execute" "--help"', batch_text)

            inhibit_marker.unlink()
            record_file.unlink()
            no_inhibit_game_env = dict(clean_env)
            no_inhibit_game_env["UVR_INHIBIT_IDLE"] = "0"
            no_inhibit_game_res = subprocess.run(
                [bash, str(game_script), "--game-dir", str(spaced_dir)],
                capture_output=True,
                text=True,
                env=no_inhibit_game_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(
                no_inhibit_game_res.returncode, 0, no_inhibit_game_res.stderr
            )
            self.assertFalse(inhibit_marker.exists())
            self.assertIn(
                f'"{expected_win_exe}" "--execute"',
                record_file.read_text(encoding="utf-8"),
            )

            record_file.unlink()
            direct_env = dict(clean_env)
            direct_env["UVR_GAME_DIR"] = str(spaced_exe)
            direct_res = subprocess.run(
                [bash, str(game_script)],
                capture_output=True,
                text=True,
                env=direct_env,
                timeout=_CLIENT_IO_LIMIT_SECONDS,
                check=False,
            )
            self.assertEqual(direct_res.returncode, 0, direct_res.stderr)
            self.assertIn(
                f'"{expected_win_exe}" "--execute"',
                record_file.read_text(encoding="utf-8"),
            )

            expected_in_dir_win = "Z:" + str(in_dir_link.resolve()).replace("/", "\\")
            for in_dir_argv, in_dir_env in (
                ([str(in_dir_symlink_dir)], clean_env),
                ([str(in_dir_link)], clean_env),
                (
                    [str(in_dir_symlink_dir)],
                    {**clean_env, "UVR_GAME_EXE": "launch.exe"},
                ),
            ):
                if record_file.exists():
                    record_file.unlink()
                in_dir_res = subprocess.run(
                    [bash, str(game_script), *in_dir_argv],
                    capture_output=True,
                    text=True,
                    env=in_dir_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertEqual(in_dir_res.returncode, 0, in_dir_res.stderr)
                self.assertIn(
                    f'"{expected_in_dir_win}" "--execute"',
                    record_file.read_text(encoding="utf-8"),
                )

            record_file.unlink()
            for bad_argv, bad_env in (
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": "readme.txt"}),
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": 'bad"name.exe'}),
                ([str(spaced_dir)], {**clean_env, "UVR_GAME_EXE": "bad\tname.exe"}),
                ([str(quote_dir)], clean_env),
                ([str(quote_exe)], clean_env),
                ([str(tab_dir)], clean_env),
                ([str(tab_exe)], clean_env),
                ([str(escape_dir)], clean_env),
                ([str(escape_link)], clean_env),
                ([str(escape_dir)], {**clean_env, "UVR_GAME_EXE": "escape.exe"}),
            ):
                bad_res = subprocess.run(
                    [bash, str(game_script), *bad_argv],
                    capture_output=True,
                    text=True,
                    env=bad_env,
                    timeout=_CLIENT_IO_LIMIT_SECONDS,
                    check=False,
                )
                self.assertNotEqual(bad_res.returncode, 0, str(bad_argv))
                self.assertFalse(record_file.exists(), str(bad_argv))


if __name__ == "__main__":
    unittest.main()
