# SPDX-License-Identifier: MIT
from __future__ import annotations

import selectors
import tempfile
import time
import unittest
from pathlib import Path

from scripts.launcher_test_helpers import (
    _CLIENT_IO_LIMIT_SECONDS,
    _clean_env,
    _require_bash,
    _run_bash,
    _write_script,
)
from vm_lifecycle.inotify import IN_CREATE, IN_MOVED_TO, InotifyWatcher


class LauncherTests(unittest.TestCase):
    def test_launch_extension_fifo_handoff_and_failure_modes(self) -> None:
        bash = _require_bash(self)
        scripts_dir = Path(__file__).resolve().parent
        raw_script = (
            (scripts_dir / "launch-extension.sh")
            .read_text(encoding="utf-8")
            .replace("@commonSh@", str(scripts_dir / "common.sh"))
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
            for directory in (project_dir, vm_dir, data_dir, game_dir):
                directory.mkdir()

            ext_env = _clean_env(
                {
                    "UVR_DATA_DIR",
                    "UVR_STATE_DIR",
                    "UVR_GAME_DIR",
                    "UVR_GAME_EXE",
                    "UVR_INHIBIT_IDLE",
                },
                {
                    "UVR_GAME_DIR": str(game_dir),
                    "XDG_DATA_HOME": str(xdg_data_home),
                    "XDG_CACHE_HOME": str(xdg_cache_home),
                },
            )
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

            stub_inhibit = _write_script(
                root / "stub-inhibit.sh",
                f"#!{bash}\nset -euo pipefail\n"
                'vm_arg=""\n'
                'while [[ $# -gt 0 ]]; do\n  case "$1" in\n'
                '    --vm-dir) vm_arg="$2"; shift 2 ;;\n    *) shift ;;\n'
                "  esac\ndone\n"
                'printf "INHIBIT=%s\\n" "$vm_arg"\n'
                ': > "$vm_arg/idle-inhibit.done"\n',
            )
            stub_ok = _write_script(
                root / "stub-ok.sh",
                f"#!{bash}\nset -euo pipefail\n"
                "token_file=''\nport_fd=''\n"
                'while [[ $# -gt 0 ]]; do\n  case "$1" in\n'
                '    --create-token-file) token_file="$2"; shift 2 ;;\n'
                '    --port-fd) port_fd="$2"; shift 2 ;;\n    *) shift ;;\n'
                "  esac\ndone\n"
                "printf '0123456789abcdef0123456789abcdef' > \"$token_file\"\n"
                "printf '4242\\n' >&\"$port_fd\"\n",
            )
            ext_ok = _write_script(
                root / "ext-ok.sh",
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_ok)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
            )

            with InotifyWatcher() as vm_watcher, selectors.DefaultSelector() as sel:
                vm_watcher.add_watch(vm_dir, IN_CREATE | IN_MOVED_TO)
                sel.register(vm_watcher, selectors.EVENT_READ)
                res = _run_bash(
                    bash,
                    ext_ok,
                    [str(project_dir), str(vm_dir), str(data_dir)],
                    ext_env,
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
            res_no_inhibit = _run_bash(
                bash,
                ext_ok,
                [str(project_dir), str(vm_no_inhibit), str(data_no_inhibit)],
                {**ext_env, "UVR_INHIBIT_IDLE": "0"},
            )
            self.assertEqual(res_no_inhibit.returncode, 0, res_no_inhibit.stderr)
            self.assertEqual(
                res_no_inhibit.stdout,
                expected_share_output + "env\tUVR_GAMEPAD_VSOCK_PORT\t4242\n",
            )
            self.assertFalse((vm_no_inhibit / "idle-inhibit.log").exists())

            vm_exe, data_exe = root / "vm-exe", root / "data-exe"
            vm_exe.mkdir()
            data_exe.mkdir()
            res_exe = _run_bash(
                bash,
                ext_ok,
                [str(project_dir), str(vm_exe), str(data_exe)],
                {**ext_env, "UVR_GAME_EXE": "title.exe"},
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

            for idx, bad_exe_name in enumerate(
                (
                    "../title.exe",
                    "foo/bar.exe",
                    "readme.txt",
                    'bad"name.exe',
                    "bad\tname.exe",
                )
            ):
                vm_bad, data_bad = (
                    root / f"vm-bad-exe-{idx}",
                    root / f"data-bad-exe-{idx}",
                )
                vm_bad.mkdir()
                data_bad.mkdir()
                res_bad = _run_bash(
                    bash,
                    ext_ok,
                    [str(project_dir), str(vm_bad), str(data_bad)],
                    {**ext_env, "UVR_GAME_EXE": bad_exe_name},
                )
                self.assertNotEqual(res_bad.returncode, 0, bad_exe_name)
                self.assertEqual(res_bad.stdout, "", bad_exe_name)
                self.assertIn("UVR_GAME_EXE", res_bad.stderr, bad_exe_name)
                self.assertEqual(list(vm_bad.glob("gamepad-fifo.*")), [])

            bad_args = _run_bash(
                bash, ext_ok, ["", str(vm_dir), str(data_dir)], ext_env
            )
            self.assertNotEqual(bad_args.returncode, 0)

            stub_fail = _write_script(root / "stub-fail.sh", f"#!{bash}\nexit 1\n")
            ext_fail = _write_script(
                root / "ext-fail.sh",
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@gamepadHostBin@", str(stub_fail)).replace(
                    "@idleInhibitBin@", str(stub_inhibit)
                ),
            )
            vm_fail, data_fail = root / "vm-fail", root / "data-fail"
            vm_fail.mkdir()
            data_fail.mkdir()
            res_fail = _run_bash(
                bash,
                ext_fail,
                [str(project_dir), str(vm_fail), str(data_fail)],
                ext_env,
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
            res_bad_log = _run_bash(
                bash,
                ext_ok,
                [str(project_dir), str(vm_bad_log), str(data_fail)],
                ext_env,
            )
            self.assertNotEqual(res_bad_log.returncode, 0)
            self.assertEqual(res_bad_log.stdout, "")
            self.assertEqual(list(vm_bad_log.glob("gamepad-fifo.*")), [])

    def test_launch_vm_cli_parsing_and_validation(self) -> None:
        bash = _require_bash(self)
        scripts_dir = Path(__file__).resolve().parent
        raw_script = (
            (scripts_dir / "launch-vm.sh")
            .read_text(encoding="utf-8")
            .replace("@commonSh@", str(scripts_dir / "common.sh"))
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
            (multi_dir / "alpha.exe").write_bytes(b"")
            second_exe = multi_dir / "BETA.EXE"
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

            stub_launcher = _write_script(
                root / "stub-launcher.sh",
                f"#!{bash}\nset -euo pipefail\n"
                'printf "GAME_DIR=%s\\n" "${UVR_GAME_DIR:-}"\n'
                'printf "GAME_EXE=%s\\n" "${UVR_GAME_EXE:-}"\n'
                'for arg in "$@"; do printf "ARG=%s\\n" "$arg"; done\n',
            )
            vm_script = _write_script(
                root / "launch-vm.sh",
                f"#!{bash}\nset -euo pipefail\n"
                + raw_script.replace("@ultraVmLauncher@", str(stub_launcher)),
            )
            base_env = _clean_env({"UVR_GAME_DIR", "UVR_GAME_EXE"})

            help_res = _run_bash(bash, vm_script, ["--help"], base_env)
            self.assertEqual(help_res.returncode, 0, help_res.stderr)
            for token in ("--game-dir", "--game-dir=", "-g", ".exe", "UVR_GAME_EXE"):
                self.assertIn(token, help_res.stdout)

            bad_res = _run_bash(
                bash, vm_script, ["--game-dir", str(root / "missing")], base_env
            )
            self.assertNotEqual(bad_res.returncode, 0)
            self.assertIn("UVR_GAME_DIR", bad_res.stderr)

            empty_res = _run_bash(
                bash, vm_script, ["--game-dir", str(empty_dir)], base_env
            )
            self.assertNotEqual(empty_res.returncode, 0)
            self.assertIn("no top-level .exe file", empty_res.stderr)

            multi_fail = _run_bash(
                bash, vm_script, ["--game-dir", str(multi_dir)], base_env
            )
            self.assertNotEqual(multi_fail.returncode, 0)
            self.assertIn("multiple top-level .exe files", multi_fail.stderr)
            self.assertIn("UVR_GAME_EXE", multi_fail.stderr)

            multi_direct = _run_bash(bash, vm_script, [str(second_exe)], base_env)
            self.assertEqual(multi_direct.returncode, 0, multi_direct.stderr)
            self.assertEqual(
                multi_direct.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=BETA.EXE"],
            )

            multi_env = _run_bash(
                bash,
                vm_script,
                ["--game-dir", str(multi_dir)],
                {**base_env, "UVR_GAME_EXE": "alpha.exe"},
            )
            self.assertEqual(multi_env.returncode, 0, multi_env.stderr)
            self.assertEqual(
                multi_env.stdout.splitlines(),
                [f"GAME_DIR={multi_dir}", "GAME_EXE=alpha.exe"],
            )

            for bad_exe_value in (
                "../title.exe",
                "readme.txt",
                'bad"name.exe',
                "bad\tname.exe",
            ):
                res_bad = _run_bash(
                    bash,
                    vm_script,
                    ["--game-dir", str(game_dir)],
                    {**base_env, "UVR_GAME_EXE": bad_exe_value},
                )
                self.assertNotEqual(res_bad.returncode, 0, bad_exe_value)
                self.assertEqual(res_bad.stdout, "", bad_exe_value)
                self.assertIn("UVR_GAME_EXE", res_bad.stderr, bad_exe_value)

            for bad_path in (quote_dir, quote_exe, tab_dir, tab_exe):
                res_bad = _run_bash(bash, vm_script, [str(bad_path)], base_env)
                self.assertNotEqual(res_bad.returncode, 0, str(bad_path))
                self.assertEqual(res_bad.stdout, "", str(bad_path))

            direct_res = _run_bash(
                bash, vm_script, [], {**base_env, "UVR_GAME_DIR": str(spaced_exe)}
            )
            self.assertEqual(direct_res.returncode, 0, direct_res.stderr)
            self.assertEqual(
                direct_res.stdout.splitlines(),
                [f"GAME_DIR={spaced_dir}", "GAME_EXE=My Title.exe"],
            )

            for argv, env in (
                ([str(in_dir_symlink_dir)], base_env),
                ([str(in_dir_link)], base_env),
                ([str(in_dir_symlink_dir)], {**base_env, "UVR_GAME_EXE": "launch.exe"}),
            ):
                res_in_dir = _run_bash(bash, vm_script, argv, env)
                self.assertEqual(res_in_dir.returncode, 0, res_in_dir.stderr)
                self.assertEqual(
                    res_in_dir.stdout.splitlines(),
                    [f"GAME_DIR={in_dir_symlink_dir}", "GAME_EXE=launch.exe"],
                )

            for argv, env in (
                ([str(escape_dir)], base_env),
                ([str(escape_link)], base_env),
                ([str(escape_dir)], {**base_env, "UVR_GAME_EXE": "escape.exe"}),
            ):
                res_escape = _run_bash(bash, vm_script, argv, env)
                self.assertNotEqual(res_escape.returncode, 0, str(argv))
                self.assertEqual(res_escape.stdout, "", str(argv))

            for argv, exp_dir, exp_exe, exp_args in (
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
                ok_res = _run_bash(bash, vm_script, argv, base_env)
                self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
                self.assertEqual(
                    ok_res.stdout.splitlines(),
                    [
                        f"GAME_DIR={exp_dir}",
                        f"GAME_EXE={exp_exe}",
                        *(f"ARG={a}" for a in exp_args),
                    ],
                )


if __name__ == "__main__":
    unittest.main()
