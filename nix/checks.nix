# SPDX-License-Identifier: MIT
{
  pkgs,
  lib,
  nixpkgs,
  system,
  runtime,
  uvrVm,
  nixosModule,
}:
let
  inherit (runtime)
    rustWorkspaceSrc
    workspaceCargoLock
    cargoOfflineConfig
    uvrShaderTool
    mingwCc
    winePackage
    uvrWineCarrier
    vmLifecycleFiles
    pythonWithJeepney
    idleInhibitRuntimeFiles
    ;

  wineBridgeTest =
    pkgs.runCommand "uvr-wine-bridge-test"
      {
        nativeBuildInputs = [
          mingwCc
          winePackage
          pkgs.b3sum
          pkgs.gnugrep
          pkgs.jq
          pkgs.python3
        ];
      }
      ''
        mkdir -p "$TMPDIR/run" "$TMPDIR/home" "$TMPDIR/prefix"

        x86_64-w64-mingw32-gcc \
          -O2 -nostdlib -fno-builtin -fno-tree-loop-distribute-patterns \
          -Wall -Wextra -Werror \
          -I"${uvrWineCarrier}/include" \
          -Wl,-e,mainCRTStartup -Wl,--subsystem,console \
          "${./wine-bridge-probe.c}" \
          "${./wine-bridge-probe-hle.c}" \
          "${./wine-bridge-probe-d3d12.c}" \
          "${./wine-bridge-probe-pso.c}" \
          "${uvrWineCarrier}/lib/libuvr_carrier.a" \
          "${uvrWineCarrier}/lib/libxmem.a" \
          "${uvrWineCarrier}/lib/libxcrdapi.a" \
          "${uvrWineCarrier}/lib/libxg_xs.a" \
          "${uvrWineCarrier}/lib/libgameinput.a" \
          "${uvrWineCarrier}/lib/libapi-ms-win-core-psm-appnotify-l1-1-0.a" \
          "${uvrWineCarrier}/lib/libapi-ms-win-core-psm-appnotify-l1-1-1.a" \
          "${uvrWineCarrier}/lib/libacphal.a" \
          "${uvrWineCarrier}/lib/libxapu.a" \
          "${uvrWineCarrier}/lib/libchad.a" \
          "${uvrWineCarrier}/lib/libxaudio2_9.a" \
          "${uvrWineCarrier}/lib/libd3d12_xs.a" \
          -lkernel32 \
          -o "$TMPDIR/run/probe.exe"

        mkdir -p "$TMPDIR/clock/plugins" "$TMPDIR/clock-outside"
        x86_64-w64-mingw32-gcc \
          -shared -O2 -nostdlib -fno-builtin -Wall -Wextra -Werror \
          -Wl,-e,DllMain \
          "${./wine-clock-plugin.c}" -lkernel32 \
          -o "$TMPDIR/clock/clock-plugin.dll"
        cp "$TMPDIR/clock/clock-plugin.dll" "$TMPDIR/clock/plugins/clock-plugin.dll"
        cp "$TMPDIR/clock/clock-plugin.dll" "$TMPDIR/clock-outside/clock-plugin.dll"
        x86_64-w64-mingw32-gcc \
          -O2 -nostdlib -fno-builtin -Wall -Wextra -Werror \
          -I"${uvrWineCarrier}/include" \
          -Wl,-e,mainCRTStartup -Wl,--subsystem,console \
          "${./wine-clock-probe.c}" \
          "${uvrWineCarrier}/lib/libuvr_carrier.a" -lkernel32 \
          -o "$TMPDIR/clock/clock-probe.exe"

        printf 'HDR_PAD!UVR_IO_URING_COM_BRIDGE_OK_2026!TAIL_END' > "$TMPDIR/run/io_payload.bin"
        ln -s "${uvrWineCarrier}"/shims/*.dll "$TMPDIR/run/"

        export HOME="$TMPDIR/home"
        export WINEPREFIX="$TMPDIR/prefix"
        export WINEDEBUG="-all"
        export WINEDLLPATH="${uvrWineCarrier}/dlls"
        export WINEDLLOVERRIDES="$(cat "${uvrWineCarrier}/share/uvr/winedlloverrides.txt")"
        export UVR_TRACE_LOG="$TMPDIR/trace.log"
        export UVR_SHADER_TELEMETRY_LOG="$TMPDIR/shader-telemetry.log"
        export UVR_DATA_DIR="$TMPDIR/data"
        unset DISPLAY WAYLAND_DISPLAY

        python3 - "$TMPDIR/clock" <<'PY'
        import os
        import subprocess
        import sys
        import time

        clock_dir = sys.argv[1]
        for disable in (None, "1"):
            env = os.environ.copy()
            if disable is None:
                env.pop("UVR_DISABLE_STALL_CLOCK", None)
            else:
                env["UVR_DISABLE_STALL_CLOCK"] = disable
            proc = subprocess.Popen(
                ["wine", os.path.join(clock_dir, "clock-probe.exe")],
                cwd=clock_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            raw_qpc = None
            bt_at_sample = None
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("RAW_QPC="):
                    bt_at_sample = time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 100
                    raw_qpc = int(line.split("=", 1)[1].strip())
                    break
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                raise AssertionError(f"clock-probe.exe exited {proc.returncode}: {stderr}")
            if raw_qpc is None or bt_at_sample is None:
                raise AssertionError(f"missing RAW_QPC in output: {stderr!r}")
            delta_ticks = abs(bt_at_sample - raw_qpc)
            if delta_ticks >= 1_000_000:
                raise AssertionError(
                    f"Wine raw QPC {raw_qpc} drifted {delta_ticks / 10_000.0:.2f}ms from CLOCK_BOOTTIME {bt_at_sample}"
                )
        PY
        (cd "$TMPDIR/run" && wine "$TMPDIR/run/probe.exe")

        test -d "$UVR_DATA_DIR/saves"
        ! grep -q "uvr-runtime: unresolved xmem.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved xcrdapi.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved xg_xs.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved gameinput.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved api-ms-win-core-psm-appnotify-l1-1-0.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved api-ms-win-core-psm-appnotify-l1-1-1.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved twinapi.appcore.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved acphal.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved xapu.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved chad.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved xaudio2_9.dll!" "$UVR_TRACE_LOG"
        ! grep -q "uvr-runtime: unresolved d3d12_xs.dll!" "$UVR_TRACE_LOG"
        ! grep -q "unresolved com iface=" "$UVR_TRACE_LOG"
        test -f "$UVR_SHADER_TELEMETRY_LOG"
        dxbc_hdr='DXBC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x3c\x00\x00\x00\x01\x00\x00\x00\x24\x00\x00\x00SHEX\x10\x00\x00\x00'
        unused_hash="$(printf '%b%s' "$dxbc_hdr" 'BOOT_UNUSED_VS!!' | b3sum --no-names)"
        active_vs_hash="$(printf '%b%s' "$dxbc_hdr" 'ACTIVE_DRAW_VS!!' | b3sum --no-names)"
        active_ps_hash="$(printf '%b%s' "$dxbc_hdr" 'ACTIVE_DRAW_PS!!' | b3sum --no-names)"
        compute_cs_hash="$(printf '%b%s' "$dxbc_hdr" 'ACTIVE_COMP_CS!!' | b3sum --no-names)"
        mesh_ms_hash="$(printf '%b%s' "$dxbc_hdr" 'ACTIVE_MESH_MS!!' | b3sum --no-names)"
        mesh_ps_hash="$(printf '%b%s' "$dxbc_hdr" 'ACTIVE_MESH_PS!!' | b3sum --no-names)"
        jq -se \
          --arg unused "$unused_hash" \
          --arg active_vs "$active_vs_hash" \
          --arg active_ps "$active_ps_hash" \
          --arg compute_cs "$compute_cs_hash" \
          --arg mesh_ms "$mesh_ms_hash" \
          --arg mesh_ps "$mesh_ps_hash" '
          length == 3 and
          all(.[]; (.shaders | to_entries | all(.value != $unused))) and
          .[0].draw_ordinal == 0 and
          .[0].stages == 65 and
          .[0].primitive_topology == 4 and
          .[0].vertex_strides == [32] and
          .[0].index_format == 0 and
          .[0].bound_rtv_formats == [28] and
          .[0].shaders == { vs: $active_vs, fs: $active_ps } and
          .[1].draw_ordinal == 1 and
          .[1].stages == 128 and
          .[1].primitive_topology == 0 and
          .[1].index_format == 0 and
          .[1].shaders == { cs: $compute_cs } and
          .[2].draw_ordinal == 2 and
          .[2].stages == 96 and
          .[2].primitive_topology == 0 and
          .[2].index_format == 0 and
          .[2].bound_rtv_formats == [28] and
          .[2].shaders == { fs: $mesh_ps, ms: $mesh_ms }
        ' "$UVR_SHADER_TELEMETRY_LOG" > /dev/null
        touch "$out"
      '';

  workspaceTests =
    pkgs.runCommand "uvr-workspace-tests"
      {
        nativeBuildInputs = [
          pkgs.cargo
          pkgs.rustc
          pkgs.stdenv.cc
          pkgs.wayland
        ];
        SPIRV_VAL_BIN = "${pkgs.spirv-tools}/bin/spirv-val";
      }
      ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        export CARGO_TARGET_DIR="$TMPDIR/target"
        export LD_LIBRARY_PATH="${lib.makeLibraryPath [ pkgs.wayland ]}"
        mkdir -p "$CARGO_HOME"
        ln -s "${cargoOfflineConfig}" "$CARGO_HOME/config.toml"
        cargo test --offline --workspace --manifest-path "${rustWorkspaceSrc}/Cargo.toml"
        touch "$out"
      '';

  workspaceClippy =
    pkgs.runCommand "uvr-workspace-clippy"
      {
        nativeBuildInputs = [
          pkgs.cargo
          pkgs.clippy
          pkgs.rustc
          pkgs.rustfmt
          pkgs.stdenv.cc
        ];
      }
      ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        export CARGO_TARGET_DIR="$TMPDIR/target"
        mkdir -p "$CARGO_HOME"
        ln -s "${cargoOfflineConfig}" "$CARGO_HOME/config.toml"
        cargo fmt --all --manifest-path "${rustWorkspaceSrc}/Cargo.toml" -- --check
        cargo clippy --offline --workspace --all-targets --manifest-path "${rustWorkspaceSrc}/Cargo.toml" -- -D warnings
        touch "$out"
      '';

  uvrArchCheck = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-arch-check";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-arch-check"
    ];
    doCheck = false;
    meta.mainProgram = "uvr-arch-check";
  };

  archCheckSrc = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../clippy.toml
      ../crates
      ../tools/uvr-mir-check/Cargo.toml
    ];
  };

  archCheck =
    pkgs.runCommand "uvr-arch-check-run"
      {
        nativeBuildInputs = [ pkgs.cargo ];
      }
      ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        mkdir -p "$CARGO_HOME"
        ln -s "${cargoOfflineConfig}" "$CARGO_HOME/config.toml"
        "${lib.getExe uvrArchCheck}" \
          --manifest-path "${archCheckSrc}/Cargo.toml" \
          --offline \
          --locked
        touch "$out"
      '';

  mirCheckSrc = lib.fileset.toSource {
    root = ../tools/uvr-mir-check;
    fileset = lib.fileset.unions [
      ../tools/uvr-mir-check/Cargo.toml
      ../tools/uvr-mir-check/Cargo.lock
      ../tools/uvr-mir-check/build.rs
      ../tools/uvr-mir-check/src
      ../tools/uvr-mir-check/tests
    ];
  };

  mirCheckVendorDir = pkgs.rustPlatform.importCargoLock {
    lockFile = ../tools/uvr-mir-check/Cargo.lock;
  };

  mirCheckOfflineConfig = (pkgs.formats.toml { }).generate "mir-check-cargo-config.toml" {
    source = {
      crates-io.replace-with = "vendored-sources";
      vendored-sources.directory = "${mirCheckVendorDir}";
    };
  };

  uvrMirCheck = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-mir-check";
    version = "0.1.0";
    src = mirCheckSrc;
    cargoLock.lockFile = ../tools/uvr-mir-check/Cargo.lock;
    RUSTC_BOOTSTRAP = "1";
    meta.mainProgram = "uvr-mir-check";
  };

  clippyConfigDir = lib.fileset.toSource {
    root = ./..;
    fileset = ../clippy.toml;
  };

  mirCheckClippy =
    pkgs.runCommand "uvr-mir-check-clippy"
      {
        nativeBuildInputs = [
          pkgs.cargo
          pkgs.clippy
          pkgs.rustc
          pkgs.stdenv.cc
        ];
        RUSTC_BOOTSTRAP = "1";
        CLIPPY_CONF_DIR = "${clippyConfigDir}";
      }
      ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        export CARGO_TARGET_DIR="$TMPDIR/target"
        mkdir -p "$CARGO_HOME"
        ln -s "${mirCheckOfflineConfig}" "$CARGO_HOME/config.toml"
        cargo clippy --offline --all-targets --manifest-path "${mirCheckSrc}/Cargo.toml" -- -D warnings
        touch "$out"
      '';

  mirCheck =
    pkgs.runCommand "uvr-mir-check-run"
      {
        nativeBuildInputs = [
          pkgs.cargo
          pkgs.rustc
          pkgs.stdenv.cc
        ];
      }
      ''
        export CARGO_HOME="$TMPDIR/cargo-home"
        mkdir -p "$CARGO_HOME"
        ln -s "${cargoOfflineConfig}" "$CARGO_HOME/config.toml"
        "${lib.getExe uvrMirCheck}" \
          --manifest-path "${rustWorkspaceSrc}/Cargo.toml" \
          --offline \
          --locked \
          --target-dir "$TMPDIR/target"
        touch "$out"
      '';

  launcherTestSrc = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      vmLifecycleFiles
      ../scripts/common.sh
      ../scripts/launch-extension.sh
      ../scripts/launch-game.sh
      ../scripts/launch-vm.sh
      ../scripts/wine.sh
      ../scripts/launcher_test_helpers.py
      ../scripts/test_game_launcher.py
      ../scripts/test_launchers.py
    ];
  };

  launcherTests =
    pkgs.runCommand "uvr-launcher-tests"
      {
        nativeBuildInputs = [
          pkgs.bash
          pkgs.coreutils
          pkgs.findutils
          pkgs.gawk
          pkgs.jq
          pkgs.python3
          pkgs.util-linux
        ];
      }
      ''
        PYTHONPATH="${launcherTestSrc}" python3 -m unittest discover -s "${launcherTestSrc}/scripts" -p 'test_*.py' -v
        touch "$out"
      '';

  launcherRuff =
    pkgs.runCommand "uvr-launcher-ruff"
      {
        nativeBuildInputs = [ pkgs.ruff ];
      }
      ''
        ruff check --cache-dir "$TMPDIR/ruff-cache" \
          "${launcherTestSrc}/scripts/launcher_test_helpers.py" \
          "${launcherTestSrc}/scripts/test_game_launcher.py" \
          "${launcherTestSrc}/scripts/test_launchers.py" \
          "${launcherTestSrc}/vm_lifecycle"
        ruff format --check --cache-dir "$TMPDIR/ruff-cache" \
          "${launcherTestSrc}/scripts/launcher_test_helpers.py" \
          "${launcherTestSrc}/scripts/test_game_launcher.py" \
          "${launcherTestSrc}/scripts/test_launchers.py" \
          "${launcherTestSrc}/vm_lifecycle"
        touch "$out"
      '';

  launcherMypy =
    pkgs.runCommand "uvr-launcher-mypy"
      {
        nativeBuildInputs = [
          pkgs.mypy
          pkgs.python3
        ];
      }
      ''
        MYPYPATH="${launcherTestSrc}" mypy --strict --namespace-packages --explicit-package-bases --cache-dir "$TMPDIR/mypy-cache" \
          "${launcherTestSrc}/scripts/launcher_test_helpers.py" \
          "${launcherTestSrc}/scripts/test_game_launcher.py" \
          "${launcherTestSrc}/scripts/test_launchers.py" \
          "${launcherTestSrc}/vm_lifecycle"
        touch "$out"
      '';

  idleInhibitStubFiles = lib.fileset.unions [
    ../stubs/jeepney/__init__.pyi
    ../stubs/jeepney/wrappers.pyi
    ../stubs/jeepney/fds.pyi
    ../stubs/jeepney/io/__init__.pyi
    ../stubs/jeepney/io/blocking.pyi
  ];

  idleInhibitTestSrc = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      vmLifecycleFiles
      idleInhibitRuntimeFiles
      ../idle_inhibit/test_inhibit.py
      idleInhibitStubFiles
    ];
  };

  idleInhibitTests =
    pkgs.runCommand "uvr-idle-inhibit-tests"
      {
        nativeBuildInputs = [
          pkgs.dbus
          pythonWithJeepney
        ];
      }
      ''
        PYTHONPATH="${idleInhibitTestSrc}" python3 -m unittest discover -s "${idleInhibitTestSrc}/idle_inhibit" -p 'test_*.py' -v
        touch "$out"
      '';

  idleInhibitRuff =
    pkgs.runCommand "uvr-idle-inhibit-ruff"
      {
        nativeBuildInputs = [ pkgs.ruff ];
      }
      ''
        ruff check --cache-dir "$TMPDIR/ruff-cache" "${idleInhibitTestSrc}/idle_inhibit" "${idleInhibitTestSrc}/vm_lifecycle" "${idleInhibitTestSrc}/stubs"
        ruff format --check --cache-dir "$TMPDIR/ruff-cache" "${idleInhibitTestSrc}/idle_inhibit" "${idleInhibitTestSrc}/vm_lifecycle" "${idleInhibitTestSrc}/stubs"
        touch "$out"
      '';

  idleInhibitMypy =
    pkgs.runCommand "uvr-idle-inhibit-mypy"
      {
        nativeBuildInputs = [
          pkgs.mypy
          pythonWithJeepney
        ];
      }
      ''
        MYPYPATH="${idleInhibitTestSrc}/stubs" mypy --strict --cache-dir "$TMPDIR/mypy-cache" "${idleInhibitTestSrc}/idle_inhibit" "${idleInhibitTestSrc}/vm_lifecycle"
        touch "$out"
      '';

  spirvValCheck =
    pkgs.runCommand "uvr-spirv-val-check"
      {
        nativeBuildInputs = [
          pkgs.llvmPackages.llvm
          pkgs.python3
          pkgs.spirv-tools
        ];
      }
      ''
        python3 "${./spirv-val-check.py}" \
          "${lib.getExe uvrShaderTool}" \
          "${pkgs.llvmPackages.llvm}/bin/llvm-mc" \
          "${pkgs.llvmPackages.llvm}/bin/llvm-objcopy" \
          "${pkgs.spirv-tools}/bin/spirv-val" \
          "${pkgs.spirv-tools}/bin/spirv-dis"
        touch "$out"
      '';

  nixosModuleCheck = import ./nixos-module-check.nix {
    inherit
      pkgs
      lib
      nixpkgs
      system
      uvrVm
      nixosModule
      ;
  };
in
{
  inherit
    wineBridgeTest
    workspaceTests
    workspaceClippy
    archCheck
    mirCheck
    mirCheckClippy
    launcherTests
    launcherRuff
    launcherMypy
    idleInhibitTests
    idleInhibitRuff
    idleInhibitMypy
    spirvValCheck
    nixosModuleCheck
    ;
}
