# SPDX-License-Identifier: MIT
{
  description = "Isolated microVM and Proton/larp launcher";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    ultra-vm = {
      url = "github:xdevs23/ultra-vm";
      inputs.nixpkgs-guest.follows = "nixpkgs";
    };
  };

  outputs =
    {
      nixpkgs,
      ultra-vm,
      ...
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;

      larp = import ./nix/larp.nix { inherit pkgs; };

      substituteScript =
        scriptPath: substitutions:
        builtins.replaceStrings (builtins.attrNames substitutions) (builtins.attrValues substitutions) (
          builtins.readFile scriptPath
        );

      gpuVendorFiles = lib.filterAttrs (
        name: type: type == "regular" && name != "detect.sh" && lib.hasSuffix ".sh" name
      ) (builtins.readDir ./scripts/gpu);

      gpuVendorBins = lib.mapAttrs' (
        fileName: _:
        let
          vendor = lib.removeSuffix ".sh" fileName;
        in
        lib.nameValuePair vendor (
          pkgs.writeShellApplication {
            name = vendor;
            runtimeInputs = [ pkgs.jq ];
            text = builtins.readFile (./scripts/gpu + "/${fileName}");
          }
        )
      ) gpuVendorFiles;

      gpuVendorsDir = pkgs.runCommand "uvr-gpu-vendors" { } ''
        mkdir -p "$out"
        ${lib.concatStringsSep "\n" (
          lib.mapAttrsToList (vendor: pkg: ''ln -s "${lib.getExe pkg}" "$out/${vendor}"'') gpuVendorBins
        )}
      '';

      larpReleasesDir = pkgs.runCommand "uvr-larp-releases" { } ''
        mkdir -p "$out"
        ${lib.concatStringsSep "\n" (
          lib.mapAttrsToList (variant: pkg: ''ln -s "${pkg}" "$out/${variant}"'') larp
        )}
      '';

      gpuDetect = pkgs.writeShellApplication {
        name = "uvr-gpu-detect";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.findutils
          pkgs.jq
        ];
        text = substituteScript ./scripts/gpu/detect.sh {
          "@gpuVendorsDir@" = "${gpuVendorsDir}";
          "@larpReleasesDir@" = "${larpReleasesDir}";
        };
      };

      displayAdapter = pkgs.writeShellApplication {
        name = "uvr-display";
        runtimeInputs = [
          pkgs.cage
          pkgs.coreutils
          pkgs.grim
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/display.sh {
          "@commonSh@" = "${./scripts/common.sh}";
        };
      };

      protonRunner = pkgs.writeShellApplication {
        name = "uvr-proton";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.umu-launcher
          pkgs.util-linux
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/proton.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@protonPath@" = "${pkgs.proton-ge-bin.steamcompattool}";
        };
      };

      uvrGame = pkgs.writeShellApplication {
        name = "uvr-game";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.findutils
          pkgs.gawk
          pkgs.jq
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/launch-game.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@gpuDetectBin@" = lib.getExe gpuDetect;
          "@displayBin@" = lib.getExe displayAdapter;
          "@protonBin@" = lib.getExe protonRunner;
          "@idleInhibitBin@" = lib.getExe idleInhibit;
        };
      };

      uvrSmoke = pkgs.writeShellApplication {
        name = "uvr-smoke";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.gawk
          pkgs.gnugrep
          pkgs.grim
          pkgs.imagemagick
          pkgs.jq
          pkgs.vulkan-tools
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/smoke.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@gpuDetectBin@" = lib.getExe gpuDetect;
          "@displayBin@" = lib.getExe displayAdapter;
          "@protonBin@" = lib.getExe protonRunner;
        };
      };

      vmLifecycleFiles = lib.fileset.unions [
        ./vm_lifecycle/__init__.py
        ./vm_lifecycle/inotify.py
        ./vm_lifecycle/signals.py
        ./vm_lifecycle/vm_dir.py
      ];

      vmLifecycleSrc = lib.fileset.toSource {
        root = ./.;
        fileset = vmLifecycleFiles;
      };

      controllerWorkspaceSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./Cargo.toml
          ./Cargo.lock
          ./crates
        ];
      };

      gamepadHost = pkgs.rustPlatform.buildRustPackage {
        pname = "uvr-gamepad-host";
        version = "0.1.0";
        src = controllerWorkspaceSrc;
        cargoLock.lockFile = ./Cargo.lock;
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
        src = controllerWorkspaceSrc;
        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [
          "-p"
          "uvr-gamepad-guest"
        ];
        doCheck = false;
        meta.mainProgram = "uvr-gamepad-guest";
      };

      gamepadTests =
        pkgs.runCommand "uvr-gamepad-tests"
          {
            nativeBuildInputs = [
              pkgs.cargo
              pkgs.rustc
              pkgs.stdenv.cc
            ];
          }
          ''
            export CARGO_HOME="$TMPDIR/cargo-home"
            export CARGO_TARGET_DIR="$TMPDIR/target"
            cargo test --offline --workspace --manifest-path "${controllerWorkspaceSrc}/Cargo.toml"
            touch "$out"
          '';

      gamepadClippy =
        pkgs.runCommand "uvr-gamepad-clippy"
          {
            nativeBuildInputs = [
              pkgs.cargo
              pkgs.clippy
              pkgs.rustc
              pkgs.stdenv.cc
            ];
          }
          ''
            export CARGO_HOME="$TMPDIR/cargo-home"
            export CARGO_TARGET_DIR="$TMPDIR/target"
            cargo clippy --offline --workspace --all-targets --manifest-path "${controllerWorkspaceSrc}/Cargo.toml" -- -D warnings
            touch "$out"
          '';

      launcherTestSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          vmLifecycleFiles
          ./scripts/common.sh
          ./scripts/launch-extension.sh
          ./scripts/launch-game.sh
          ./scripts/launch-vm.sh
          ./scripts/test_launchers.py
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
            ruff check --cache-dir "$TMPDIR/ruff-cache" "${launcherTestSrc}/scripts/test_launchers.py" "${launcherTestSrc}/vm_lifecycle"
            ruff format --check --cache-dir "$TMPDIR/ruff-cache" "${launcherTestSrc}/scripts/test_launchers.py" "${launcherTestSrc}/vm_lifecycle"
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
            mypy --strict --cache-dir "$TMPDIR/mypy-cache" "${launcherTestSrc}/scripts/test_launchers.py" "${launcherTestSrc}/vm_lifecycle"
            touch "$out"
          '';

      pythonWithJeepney = pkgs.python3.withPackages (ps: [ ps.jeepney ]);

      idleInhibitRuntimeFiles = lib.fileset.unions [
        ./idle_inhibit/__init__.py
        ./idle_inhibit/dbus_client.py
        ./idle_inhibit/cli.py
      ];

      idleInhibitSrc = lib.fileset.toSource {
        root = ./.;
        fileset = idleInhibitRuntimeFiles;
      };

      idleInhibitStubFiles = lib.fileset.unions [
        ./stubs/jeepney/__init__.pyi
        ./stubs/jeepney/wrappers.pyi
        ./stubs/jeepney/fds.pyi
        ./stubs/jeepney/io/__init__.pyi
        ./stubs/jeepney/io/blocking.pyi
      ];

      idleInhibitTestSrc = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          vmLifecycleFiles
          idleInhibitRuntimeFiles
          ./idle_inhibit/test_inhibit.py
          idleInhibitStubFiles
        ];
      };

      idleInhibit = pkgs.writeShellApplication {
        name = "uvr-idle-inhibit";
        runtimeInputs = [ pythonWithJeepney ];
        text = ''
          PYTHONPATH="${idleInhibitSrc}:${vmLifecycleSrc}" exec python3 -m idle_inhibit.cli "$@"
        '';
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

      launchExtension = pkgs.writeShellApplication {
        name = "uvr-launch-extension";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.util-linux
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/launch-extension.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@gamepadHostBin@" = lib.getExe gamepadHost;
          "@idleInhibitBin@" = lib.getExe idleInhibit;
        };
      };

      vmToolset = ultra-vm.lib.${system}.toolset {
        configName = "unsolicited-vehicle-relocation";
        defaultDisplayPolicy = "on";
        enableGit = false;
        mountProject = false;
        writableStore = false;
      };
      vmStack = vmToolset.stack {
        name = "uvr-vm";
        guestModules = [ ./nix/guest.nix ];
        specialArgs = { inherit uvrGame gamepadGuest; };
        inherit launchExtension;
      };

      uvrVm = pkgs.writeShellApplication {
        name = "uvr-vm";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.findutils
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/launch-vm.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@ultraVmLauncher@" = lib.getExe vmStack.launcher;
        };
      };

      launchVmCheck = pkgs.writeShellApplication {
        name = "uvr-vm-check";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.findutils
        ];
        extraShellCheckFlags = [ "-x" ];
        text = substituteScript ./scripts/launch-vm.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@ultraVmLauncher@" = "${pkgs.coreutils}/bin/true";
        };
      };

      nixosModule = import ./nix/nixos-module.nix {
        defaultPackage = uvrVm;
      };

      evalNixosModule =
        extraConfig:
        nixpkgs.lib.nixosSystem {
          inherit system;
          modules = [
            nixosModule
            {
              fileSystems."/" = {
                device = "none";
                fsType = "tmpfs";
              };
              boot.loader.grub.enable = false;
              system.stateVersion = "25.05";
            }
            extraConfig
          ];
        };

      nixosModuleStubPackage = pkgs.writeShellScriptBin "uvr-stub" ''
        printf 'ISOLATED_VM_DETACH=%s\n' "''${ISOLATED_VM_DETACH-<unset>}"
        printf 'LARP_DISPLAY_MODE=%s\n' "''${LARP_DISPLAY_MODE-<unset>}"
        printf 'UVR_GAME_EXE=%s\n' "''${UVR_GAME_EXE-<unset>}"
        printf 'UVR_DATA_DIR=%s\n' "''${UVR_DATA_DIR-<unset>}"
        printf 'UVR_STATE_DIR=%s\n' "''${UVR_STATE_DIR-<unset>}"
        for arg in "$@"; do
          printf 'ARG=%s\n' "$arg"
        done
      '';

      nixosModuleDefaultTest = evalNixosModule { };

      nixosModuleDisabledTest = evalNixosModule {
        programs.unsolicited-vehicle-relocation.enable = false;
      };

      nixosModuleNoDesktopTest = evalNixosModule {
        programs.unsolicited-vehicle-relocation.desktopEntry.enable = false;
      };

      nixosModuleCustomTest = evalNixosModule {
        programs.unsolicited-vehicle-relocation = {
          package = nixosModuleStubPackage;
          gameDir = "/srv/example-title";
          gameExe = "Title.exe";
          dataDir = "/var/lib/example-title";
          stateDir = "/var/cache/example-title";
          extraArgs = [
            "--example-flag"
            "custom value"
          ];
          extraEnv = {
            LARP_DISPLAY_MODE = "borderless";
          };
          desktopEntry.name = "Custom Relocation";
        };
      };

      nixosModuleTerminalTest = evalNixosModule {
        programs.unsolicited-vehicle-relocation = {
          package = nixosModuleStubPackage;
          desktopEntry.terminal = true;
        };
      };

      nixosModuleCheck =
        let
          checkEnabledEval =
            eval:
            let
              cfg = eval.config.programs.unsolicited-vehicle-relocation;
              failedAssertions = builtins.map (a: a.message) (
                builtins.filter (a: !a.assertion) eval.config.assertions
              );
              systemPackages = eval.config.environment.systemPackages;
            in
            assert cfg.enable;
            assert failedAssertions == [ ];
            assert builtins.elem cfg.package systemPackages;
            assert cfg.desktopEntry.enable -> builtins.elem cfg.desktopEntry.package systemPackages;
            assert (!cfg.desktopEntry.enable) -> !(builtins.elem cfg.desktopEntry.package systemPackages);
            cfg.desktopEntry.package;

          hasFailedAssertion =
            expectedFragment: extraConfig:
            let
              eval = evalNixosModule extraConfig;
            in
            builtins.any (a: !a.assertion && lib.hasInfix expectedFragment a.message) eval.config.assertions;

          defaultDesktopPkg = checkEnabledEval nixosModuleDefaultTest;
          customDesktopPkg = checkEnabledEval nixosModuleCustomTest;
          terminalDesktopPkg = checkEnabledEval nixosModuleTerminalTest;
          noDesktopCheck = checkEnabledEval nixosModuleNoDesktopTest;
          disabledCfg = nixosModuleDisabledTest.config.programs.unsolicited-vehicle-relocation;
          disabledSystemPackages = nixosModuleDisabledTest.config.environment.systemPackages;
          udevRulesName = "70-unsolicited-vehicle-relocation-hid.rules";
          defaultUdevRulesPkgs = builtins.filter (
            pkg: (pkg.name or "") == udevRulesName
          ) nixosModuleDefaultTest.config.services.udev.packages;
          disabledUdevRulesPkgs = builtins.filter (
            pkg: (pkg.name or "") == udevRulesName
          ) nixosModuleDisabledTest.config.services.udev.packages;
        in
        assert nixosModuleDefaultTest.config.programs.unsolicited-vehicle-relocation.package == uvrVm;
        assert builtins.length defaultUdevRulesPkgs == 1;
        assert disabledUdevRulesPkgs == [ ];
        assert !(lib.hasInfix "054C:0CE6" nixosModuleDefaultTest.config.services.udev.extraRules);
        assert !(lib.hasInfix "054C:0CE6" nixosModuleDisabledTest.config.services.udev.extraRules);
        assert noDesktopCheck != null;
        assert !(builtins.elem disabledCfg.package disabledSystemPackages);
        assert !(builtins.elem disabledCfg.desktopEntry.package disabledSystemPackages);
        assert hasFailedAssertion "gameExe" {
          programs.unsolicited-vehicle-relocation.gameExe = "../bad.exe";
        };
        assert hasFailedAssertion "extraEnv" {
          programs.unsolicited-vehicle-relocation.extraEnv.UID = "0";
        };
        assert hasFailedAssertion "gameDir" {
          programs.unsolicited-vehicle-relocation.gameDir = "relative/title";
        };
        assert hasFailedAssertion "gameDir" {
          programs.unsolicited-vehicle-relocation.gameDir = "/srv/bad|title";
        };
        assert hasFailedAssertion "dataDir" {
          programs.unsolicited-vehicle-relocation.dataDir = "/var/lib/my title";
        };
        assert hasFailedAssertion "stateDir" {
          programs.unsolicited-vehicle-relocation.stateDir = "~/state";
        };
        assert hasFailedAssertion "extraArgs" {
          programs.unsolicited-vehicle-relocation.extraArgs = [ "bad\narg" ];
        };
        assert hasFailedAssertion "extraEnv.UVR_GAME_EXE" {
          programs.unsolicited-vehicle-relocation.extraEnv.UVR_GAME_EXE = "not-an-exe";
        };
        assert hasFailedAssertion "extraEnv.ISOLATED_VM_DETACH" {
          programs.unsolicited-vehicle-relocation.extraEnv.ISOLATED_VM_DETACH = "maybe";
        };
        pkgs.runCommand "uvr-nixos-module-check"
          {
            nativeBuildInputs = [
              pkgs.bash
              pkgs.coreutils
              pkgs.desktop-file-utils
              pkgs.gnugrep
            ];
          }
          ''
            validate_desktop() {
              local desktop_pkg="$1"
              local expected_name="$2"
              local expected_terminal="$3"
              local desktop_file="$desktop_pkg/share/applications/unsolicited-vehicle-relocation.desktop"

              test -f "$desktop_file"
              desktop-file-validate "$desktop_file"

              grep -Fxq "Name=$expected_name" "$desktop_file"
              grep -Fxq "Comment=Launch the title in an isolated microVM" "$desktop_file"
              grep -Fxq "Terminal=$expected_terminal" "$desktop_file"
              grep -Eq '^Categories=Game;?$' "$desktop_file"

              local exec_line
              exec_line="$(grep -E '^Exec=' "$desktop_file")"
              checked_exec="''${exec_line#Exec=}"
              test -x "$checked_exec"
              bash -n "$checked_exec"
            }

            assert_output_equals() {
              local label="$1"
              local expected="$2"
              local actual="$3"

              if [[ "$actual" != "$expected" ]]; then
                printf 'unexpected %s output:\n--- expected ---\n%s\n--- actual ---\n%s\n' "$label" "$expected" "$actual" >&2
                exit 1
              fi
            }

            validate_desktop "${defaultDesktopPkg}" "Unsolicited Vehicle Relocation" "false"
            grep -Fq -- "${lib.getExe uvrVm}" "$checked_exec"
            grep -Eq "^export ISOLATED_VM_DETACH='?1'?$" "$checked_exec"

            validate_desktop "${customDesktopPkg}" "Custom Relocation" "false"
            actual_custom_output="$(env -i "$checked_exec")"
            expected_custom_output="$(cat <<'EOF'
            ISOLATED_VM_DETACH=1
            LARP_DISPLAY_MODE=borderless
            UVR_GAME_EXE=Title.exe
            UVR_DATA_DIR=/var/lib/example-title
            UVR_STATE_DIR=/var/cache/example-title
            ARG=--game-dir
            ARG=/srv/example-title
            ARG=--
            ARG=--example-flag
            ARG=custom value
            EOF
            )"
            assert_output_equals "custom launcher" "$expected_custom_output" "$actual_custom_output"

            validate_desktop "${terminalDesktopPkg}" "Unsolicited Vehicle Relocation" "true"
            if grep -Fq -- 'ISOLATED_VM_DETACH' "$checked_exec"; then
              exit 1
            fi
            actual_terminal_output="$(env -i "$checked_exec")"
            expected_terminal_output="$(cat <<'EOF'
            ISOLATED_VM_DETACH=<unset>
            LARP_DISPLAY_MODE=<unset>
            UVR_GAME_EXE=<unset>
            UVR_DATA_DIR=<unset>
            UVR_STATE_DIR=<unset>
            EOF
            )"
            assert_output_equals "terminal launcher" "$expected_terminal_output" "$actual_terminal_output"

            udev_rules_file="${builtins.head defaultUdevRulesPkgs}/lib/udev/rules.d/70-unsolicited-vehicle-relocation-hid.rules"
            test -f "$udev_rules_file"
            grep -Fq 'KERNELS=="0003:054C:0CE6.*", TAG+="uaccess"' "$udev_rules_file"
            grep -Fq 'KERNELS=="0005:054C:0CE6.*", TAG+="uaccess"' "$udev_rules_file"

            touch "$out"
          '';
    in
    {
      nixosModules = {
        default = nixosModule;
        unsolicited-vehicle-relocation = nixosModule;
      };
      packages.${system} = {
        default = uvrVm;
        game = uvrGame;
      };

      apps.${system} = {
        default = {
          type = "app";
          program = lib.getExe uvrVm;
          meta.description = "Launch the isolated microVM";
        };
        game = {
          type = "app";
          program = lib.getExe uvrGame;
          meta.description = "Launch the title directly via larp and Proton";
        };
      };

      legacyPackages.${system} = {
        smoke = uvrSmoke;
      }
      // lib.mapAttrs' (variant: pkg: lib.nameValuePair "larp-${variant}" pkg) larp;

      checks.${system} = {
        game = uvrGame;
        smoke = uvrSmoke;
        gpu-detect = gpuDetect;
        display = displayAdapter;
        proton = protonRunner;
        gamepad-host = gamepadHost;
        gamepad-guest = gamepadGuest;
        gamepad-tests = gamepadTests;
        gamepad-clippy = gamepadClippy;
        launcher-tests = launcherTests;
        launcher-ruff = launcherRuff;
        launcher-mypy = launcherMypy;
        idle-inhibit = idleInhibit;
        idle-inhibit-tests = idleInhibitTests;
        idle-inhibit-ruff = idleInhibitRuff;
        idle-inhibit-mypy = idleInhibitMypy;
        launch-extension = launchExtension;
        launch-vm = launchVmCheck;
        nixos-module = nixosModuleCheck;
      }
      // lib.mapAttrs' (vendor: pkg: lib.nameValuePair "gpu-${vendor}" pkg) gpuVendorBins;

      devShells.${system}.default = pkgs.mkShell {
        MYPYPATH = "stubs";
        packages = [
          pkgs.cage
          pkgs.cargo
          pkgs.clippy
          pkgs.dbus
          pkgs.grim
          pkgs.imagemagick
          pkgs.jq
          pkgs.mypy
          pkgs.nixfmt
          pkgs.ruff
          pkgs.rustc
          pkgs.shellcheck
          pkgs.umu-launcher
          pkgs.vulkan-tools
          pythonWithJeepney
        ];
      };

      formatter.${system} = pkgs.nixfmt-tree;
    };
}
