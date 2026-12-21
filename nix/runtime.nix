# SPDX-License-Identifier: MIT
{
  pkgs,
  lib,
}:
let
  substituteScript =
    scriptPath: substitutions:
    builtins.replaceStrings (builtins.attrNames substitutions) (builtins.attrValues substitutions) (
      builtins.readFile scriptPath
    );

  gpuVendorFiles = lib.filterAttrs (
    name: type: type == "regular" && name != "detect.sh" && lib.hasSuffix ".sh" name
  ) (builtins.readDir ../scripts/gpu);

  gpuVendorBins = lib.mapAttrs' (
    fileName: _:
    let
      vendor = lib.removeSuffix ".sh" fileName;
    in
    lib.nameValuePair vendor (
      pkgs.writeShellApplication {
        name = vendor;
        runtimeInputs = [ pkgs.jq ];
        text = builtins.readFile (../scripts/gpu + "/${fileName}");
      }
    )
  ) gpuVendorFiles;

  gpuVendorsDir = pkgs.runCommand "uvr-gpu-vendors" { } ''
    mkdir -p "$out"
    ${lib.concatStringsSep "\n" (
      lib.mapAttrsToList (vendor: pkg: ''ln -s "${lib.getExe pkg}" "$out/${vendor}"'') gpuVendorBins
    )}
  '';

  gpuDetect = pkgs.writeShellApplication {
    name = "uvr-gpu-detect";
    runtimeInputs = [
      pkgs.coreutils
      pkgs.findutils
      pkgs.jq
    ];
    text = substituteScript ../scripts/gpu/detect.sh {
      "@gpuVendorsDir@" = "${gpuVendorsDir}";
    };
  };

  rustWorkspaceSrc = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../clippy.toml
      ../crates
    ];
  };

  workspaceCargoLock = {
    lockFile = ../Cargo.lock;
    outputHashes = {
      "bcpack-rs-0.2.0" = "sha256-3QVRhvCJ6DeQ0V5vMr506gOSgcMM7h2iZzYxLeOLrKE=";
    };
  };

  cargoVendorDir = pkgs.rustPlatform.importCargoLock workspaceCargoLock;

  cargoOfflineConfig = pkgs.runCommand "cargo-config.toml" { } ''
    substitute "${cargoVendorDir}/.cargo/config.toml" "$out" \
      --replace-fail 'directory = "cargo-vendor-dir"' 'directory = "${cargoVendorDir}"'
  '';

  gamepadHost = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-gamepad-host";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-gamepad-host"
    ];
    doCheck = false;
    meta.mainProgram = "uvr-gamepad-host";
  };

  gamepadGuest = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-gamepad-guest";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-gamepad-guest"
    ];
    doCheck = false;
    meta.mainProgram = "uvr-gamepad-guest";
  };

  uvrRuntime = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-runtime";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-runtime"
    ];
    doCheck = false;
    postInstall = ''
      test -f "$out/lib/libuvr_runtime.so"
    '';
    postFixup = ''
      patchelf --add-rpath "${
        lib.makeLibraryPath [
          pkgs.pipewire
          pkgs.vulkan-loader
          pkgs.wayland
        ]
      }" "$out/lib/libuvr_runtime.so"
    '';
  };

  uvrCarrierTools = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-carrier-tools";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-carrier-tools"
    ];
    doCheck = false;
  };

  uvrShaderTool = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-shader-tool";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-shader-tool"
    ];
    doCheck = false;
    meta.mainProgram = "uvr-shader-tool";
  };

  uvrWineWayland = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-wine-wayland";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-wine-wayland"
    ];
    doCheck = false;
    meta.mainProgram = "uvr-wine-wayland";
  };

  uvrGfxProbe = pkgs.rustPlatform.buildRustPackage {
    pname = "uvr-gfx-probe";
    version = "0.1.0";
    src = rustWorkspaceSrc;
    cargoLock = workspaceCargoLock;
    cargoBuildFlags = [
      "-p"
      "uvr-gfx-probe"
    ];
    nativeBuildInputs = [ pkgs.makeWrapper ];
    postFixup = ''
      wrapProgram "$out/bin/uvr-gfx-probe" \
        --prefix LD_LIBRARY_PATH : "${
          lib.makeLibraryPath [
            pkgs.vulkan-loader
            pkgs.wayland
          ]
        }"
    '';
    doCheck = false;
    meta.mainProgram = "uvr-gfx-probe";
  };

  mingwCc = pkgs.pkgsCross.mingw-msvcrt-x86_64.stdenv.cc;
  winePackage = pkgs.wineWow64Packages.waylandFull;

  uvrWineCarrier =
    pkgs.runCommand "uvr-wine-carrier"
      {
        nativeBuildInputs = [
          mingwCc
          winePackage
        ];
      }
      ''
        mkdir -p \
          "$TMPDIR/gen" \
          "$out/dlls/x86_64-windows" \
          "$out/dlls/x86_64-unix" \
          "$out/shims" \
          "$out/share/uvr" \
          "$out/include" \
          "$out/lib"
        "${uvrCarrierTools}/bin/uvr-shim-gen" --out-dir "$TMPDIR/gen"

        cp "$TMPDIR/gen/uvr_carrier.h" "$out/include/uvr_carrier.h"

        x86_64-w64-mingw32-gcc \
          -shared -O2 -nostdlib -fno-builtin -fno-tree-loop-distribute-patterns \
          -Wall -Wextra -Werror \
          -I"$TMPDIR/gen" \
          -Wl,-e,DllMain \
          "$TMPDIR/gen/uvr_carrier.c" "$TMPDIR/gen/uvr_carrier.def" \
          -lkernel32 \
          -o "$out/dlls/x86_64-windows/uvr_carrier.dll"
        winebuild --builtin "$out/dlls/x86_64-windows/uvr_carrier.dll"

        ln -s "${uvrRuntime}/lib/libuvr_runtime.so" "$out/dlls/x86_64-unix/uvr_carrier.so"

        x86_64-w64-mingw32-dlltool \
          -d "$TMPDIR/gen/uvr_carrier.def" \
          -D uvr_carrier.dll \
          -l "$out/lib/libuvr_carrier.a"

        while IFS= read -r stem; do
          [ -n "$stem" ] || continue
          x86_64-w64-mingw32-gcc \
            -shared -O2 -nostdlib -fno-builtin -fno-tree-loop-distribute-patterns \
            -Wall -Wextra -Werror \
            -I"$TMPDIR/gen" \
            -Wl,-e,DllMain \
            "$TMPDIR/gen/''${stem}.c" "$TMPDIR/gen/''${stem}.def" \
            "$out/lib/libuvr_carrier.a" -lkernel32 \
            -o "$out/shims/''${stem}.dll"
          x86_64-w64-mingw32-dlltool \
            -d "$TMPDIR/gen/''${stem}.def" \
            -D "''${stem}.dll" \
            -l "$out/lib/lib''${stem}.a"
        done < "$TMPDIR/gen/shims.txt"

        cp "$TMPDIR/gen/winedlloverrides.txt" "$out/share/uvr/winedlloverrides.txt"
      '';

  uvrWineProbeExe =
    pkgs.runCommand "uvr-wine-probe"
      {
        nativeBuildInputs = [ mingwCc ];
      }
      ''
        mkdir -p "$out/bin"
        x86_64-w64-mingw32-gcc \
          -O2 -nostdlib -fno-builtin -fno-tree-loop-distribute-patterns \
          -Wall -Wextra -Werror \
          -I"${uvrWineCarrier}/include" \
          -Wl,-e,mainCRTStartup -Wl,--subsystem,console \
          "${../scripts/wine_probe.c}" \
          "${uvrWineCarrier}/lib/libuvr_carrier.a" -luser32 -lkernel32 \
          -o "$out/bin/uvr-wine-probe.exe"
      '';

  vmLifecycleFiles = lib.fileset.unions [
    ../vm_lifecycle/__init__.py
    ../vm_lifecycle/inotify.py
    ../vm_lifecycle/signals.py
    ../vm_lifecycle/vm_dir.py
  ];

  vmLifecycleSrc = lib.fileset.toSource {
    root = ./..;
    fileset = vmLifecycleFiles;
  };

  pythonWithJeepney = pkgs.python3.withPackages (ps: [ ps.jeepney ]);

  idleInhibitRuntimeFiles = lib.fileset.unions [
    ../idle_inhibit/__init__.py
    ../idle_inhibit/dbus_client.py
    ../idle_inhibit/cli.py
  ];

  idleInhibitSrc = lib.fileset.toSource {
    root = ./..;
    fileset = idleInhibitRuntimeFiles;
  };

  idleInhibit = pkgs.writeShellApplication {
    name = "uvr-idle-inhibit";
    runtimeInputs = [ pythonWithJeepney ];
    text = ''
      PYTHONPATH="${idleInhibitSrc}:${vmLifecycleSrc}" exec python3 -m idle_inhibit.cli "$@"
    '';
  };

  displayAdapter = pkgs.writeShellApplication {
    name = "uvr-display";
    runtimeInputs = [
      pkgs.cage
      pkgs.coreutils
      pkgs.grim
    ];
    extraShellCheckFlags = [ "-x" ];
    text = substituteScript ../scripts/display.sh {
      "@commonSh@" = "${../scripts/common.sh}";
    };
  };

  wineRunner = pkgs.writeShellApplication {
    name = "uvr-wine";
    runtimeInputs = [
      pkgs.coreutils
      winePackage
    ];
    extraShellCheckFlags = [ "-x" ];
    text = substituteScript ../scripts/wine.sh {
      "@commonSh@" = "${../scripts/common.sh}";
      "@wineBin@" = "${winePackage}/bin/wine";
      "@wineLibDir@" = "${winePackage}/lib/wine/x86_64-windows";
      "@wineCarrierDir@" = "${uvrWineCarrier}";
    };
  };

  uvrGame = pkgs.writeShellApplication {
    name = "uvr-game";
    runtimeInputs = [
      pkgs.coreutils
      pkgs.findutils
      pkgs.jq
    ];
    extraShellCheckFlags = [ "-x" ];
    text = substituteScript ../scripts/launch-game.sh {
      "@commonSh@" = "${../scripts/common.sh}";
      "@gpuDetectBin@" = lib.getExe gpuDetect;
      "@displayBin@" = lib.getExe displayAdapter;
      "@wineBin@" = lib.getExe wineRunner;
      "@pePrepareBin@" = "${uvrCarrierTools}/bin/uvr-pe-prepare";
      "@wineCarrierDir@" = "${uvrWineCarrier}";
      "@idleInhibitBin@" = lib.getExe idleInhibit;
      "@unshareBin@" = "${pkgs.util-linux}/bin/unshare";
      "@ipBin@" = "${pkgs.iproute2}/bin/ip";
      "@setprivBin@" = "${pkgs.util-linux}/bin/setpriv";
      "@bashBin@" = "${pkgs.bash}/bin/bash";
      "@wineWaylandBin@" = lib.getExe uvrWineWayland;
      "@hudFontRegular@" =
        "${pkgs.aporetic}/share/fonts/truetype/aporetic-sans-mono-normalregularupright.ttf";
      "@hudFontBold@" = "${pkgs.aporetic}/share/fonts/truetype/aporetic-sans-mono-normalboldupright.ttf";
    };
  };

  uvrSmoke = pkgs.writeShellApplication {
    name = "uvr-smoke";
    runtimeInputs = [
      pkgs.coreutils
      pkgs.findutils
      pkgs.gawk
      pkgs.gnugrep
      pkgs.grim
      pkgs.imagemagick
      pkgs.jq
      pkgs.vulkan-tools
    ];
    extraShellCheckFlags = [ "-x" ];
    text = substituteScript ../scripts/smoke.sh {
      "@commonSh@" = "${../scripts/common.sh}";
      "@gpuDetectBin@" = lib.getExe gpuDetect;
      "@displayBin@" = lib.getExe displayAdapter;
      "@wineBin@" = lib.getExe wineRunner;
      "@wineserverBin@" = "${winePackage}/bin/wineserver";
      "@wineCarrierDir@" = "${uvrWineCarrier}";
      "@wineProbeExe@" = "${uvrWineProbeExe}/bin/uvr-wine-probe.exe";
    };
  };

  launchExtension = pkgs.writeShellApplication {
    name = "uvr-launch-extension";
    runtimeInputs = [
      pkgs.coreutils
      pkgs.util-linux
    ];
    extraShellCheckFlags = [ "-x" ];
    text = substituteScript ../scripts/launch-extension.sh {
      "@commonSh@" = "${../scripts/common.sh}";
      "@gamepadHostBin@" = lib.getExe gamepadHost;
      "@idleInhibitBin@" = lib.getExe idleInhibit;
    };
  };
in
{
  inherit
    substituteScript
    gpuVendorBins
    gpuDetect
    rustWorkspaceSrc
    workspaceCargoLock
    cargoOfflineConfig
    gamepadHost
    gamepadGuest
    uvrRuntime
    uvrCarrierTools
    uvrShaderTool
    uvrGfxProbe
    uvrWineWayland
    mingwCc
    winePackage
    uvrWineCarrier
    uvrWineProbeExe
    vmLifecycleFiles
    pythonWithJeepney
    idleInhibitRuntimeFiles
    idleInhibit
    displayAdapter
    wineRunner
    uvrGame
    uvrSmoke
    launchExtension
    ;
}
