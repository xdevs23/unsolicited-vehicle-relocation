# SPDX-License-Identifier: MIT
{
  pkgs,
  lib,
  nixpkgs,
  system,
  uvrVm,
  nixosModule,
}:
let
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
    printf 'UVR_EXAMPLE_ENV=%s\n' "''${UVR_EXAMPLE_ENV-<unset>}"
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
        UVR_EXAMPLE_ENV = "example-value";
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
    UVR_EXAMPLE_ENV=example-value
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
    UVR_EXAMPLE_ENV=<unset>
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
  ''
