# SPDX-License-Identifier: MIT
{
  description = "Isolated microVM and native Wine runtime launcher";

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

      runtime = import ./nix/runtime.nix {
        inherit pkgs lib;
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
        specialArgs = {
          inherit (runtime) uvrGame gamepadGuest;
        };
        inherit (runtime) launchExtension;
      };

      uvrVm = pkgs.writeShellApplication {
        name = "uvr-vm";
        runtimeInputs = [
          pkgs.coreutils
          pkgs.findutils
        ];
        extraShellCheckFlags = [ "-x" ];
        text = runtime.substituteScript ./scripts/launch-vm.sh {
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
        text = runtime.substituteScript ./scripts/launch-vm.sh {
          "@commonSh@" = "${./scripts/common.sh}";
          "@ultraVmLauncher@" = "${pkgs.coreutils}/bin/true";
        };
      };

      nixosModule = import ./nix/nixos-module.nix {
        defaultPackage = uvrVm;
      };

      checks = import ./nix/checks.nix {
        inherit
          pkgs
          lib
          nixpkgs
          system
          runtime
          uvrVm
          nixosModule
          ;
      };
    in
    {
      nixosModules = {
        default = nixosModule;
        unsolicited-vehicle-relocation = nixosModule;
      };

      packages.${system} = {
        default = uvrVm;
        game = runtime.uvrGame;
        uvr-runtime = runtime.uvrRuntime;
        uvr-carrier-tools = runtime.uvrCarrierTools;
        uvr-wine-carrier = runtime.uvrWineCarrier;
        uvr-gfx-probe = runtime.uvrGfxProbe;
      };

      apps.${system} = {
        default = {
          type = "app";
          program = lib.getExe uvrVm;
          meta.description = "Launch the isolated microVM";
        };
        game = {
          type = "app";
          program = lib.getExe runtime.uvrGame;
          meta.description = "Launch the title directly via vanilla Wine and native Rust runtime";
        };
      };

      legacyPackages.${system} = {
        smoke = runtime.uvrSmoke;
      };

      checks.${system} = {
        game = runtime.uvrGame;
        smoke = runtime.uvrSmoke;
        gpu-detect = runtime.gpuDetect;
        display = runtime.displayAdapter;
        wine = runtime.wineRunner;
        gamepad-host = runtime.gamepadHost;
        gamepad-guest = runtime.gamepadGuest;
        uvr-runtime = runtime.uvrRuntime;
        uvr-carrier-tools = runtime.uvrCarrierTools;
        uvr-wine-carrier = runtime.uvrWineCarrier;
        wine-bridge-test = checks.wineBridgeTest;
        workspace-tests = checks.workspaceTests;
        workspace-clippy = checks.workspaceClippy;
        arch-check = checks.archCheck;
        mir-check = checks.mirCheck;
        mir-check-clippy = checks.mirCheckClippy;
        spirv-val-check = checks.spirvValCheck;
        launcher-tests = checks.launcherTests;
        launcher-ruff = checks.launcherRuff;
        launcher-mypy = checks.launcherMypy;
        idle-inhibit = runtime.idleInhibit;
        idle-inhibit-tests = checks.idleInhibitTests;
        idle-inhibit-ruff = checks.idleInhibitRuff;
        idle-inhibit-mypy = checks.idleInhibitMypy;
        launch-extension = runtime.launchExtension;
        launch-vm = launchVmCheck;
        nixos-module = checks.nixosModuleCheck;
      }
      // lib.mapAttrs' (vendor: pkg: lib.nameValuePair "gpu-${vendor}" pkg) runtime.gpuVendorBins;

      devShells.${system}.default = pkgs.mkShell {
        MYPYPATH = "stubs";
        LD_LIBRARY_PATH = lib.makeLibraryPath [
          pkgs.vulkan-loader
          pkgs.wayland
        ];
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
          pkgs.rustfmt
          pkgs.shellcheck
          runtime.winePackage
          pkgs.vulkan-tools
          runtime.pythonWithJeepney
        ];
      };

      formatter.${system} = pkgs.nixfmt-tree;
    };
}
