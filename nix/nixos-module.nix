# SPDX-License-Identifier: MIT
{ defaultPackage }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.programs.unsolicited-vehicle-relocation;

  readonlyBashVars = [
    "UID"
    "EUID"
    "PPID"
    "SHELLOPTS"
    "BASHOPTS"
  ];

  validDetachValues = [
    "0"
    "1"
    "true"
    "false"
  ];

  hasLineBreak = value: lib.hasInfix "\n" value || lib.hasInfix "\r" value;

  isValidEnvName =
    name:
    builtins.match "^[A-Za-z_][A-Za-z0-9_]*$" name != null && !(builtins.elem name readonlyBashVars);

  invalidEnvNames = builtins.filter (name: !(isValidEnvName name)) (builtins.attrNames cfg.extraEnv);

  isValidGameExe =
    name:
    name != ""
    && name != "."
    && name != ".."
    && !(lib.hasInfix "/" name)
    && !(lib.hasInfix "\t" name)
    && !(hasLineBreak name)
    && !(lib.hasInfix "\"" name)
    && lib.hasSuffix ".exe" (lib.toLower name);

  isValidGameDir =
    path:
    lib.hasPrefix "/" path
    && !(lib.hasInfix "|" path)
    && !(lib.hasInfix "\t" path)
    && !(hasLineBreak path);

  isValidVoidportPath = path: builtins.match "^/[A-Za-z0-9/._-]*$" path != null;

  envVars =
    lib.optionalAttrs (!cfg.desktopEntry.terminal) {
      ISOLATED_VM_DETACH = "1";
    }
    // cfg.extraEnv
    // lib.optionalAttrs (cfg.gameExe != null) {
      UVR_GAME_EXE = cfg.gameExe;
    }
    // lib.optionalAttrs (cfg.dataDir != null) {
      UVR_DATA_DIR = cfg.dataDir;
    }
    // lib.optionalAttrs (cfg.stateDir != null) {
      UVR_STATE_DIR = cfg.stateDir;
    };

  exportLines = lib.mapAttrsToList (
    name: value: "export ${name}=${lib.escapeShellArg value}"
  ) envVars;

  launcherArgs =
    lib.optionals (cfg.gameDir != null) [
      "--game-dir"
      cfg.gameDir
    ]
    ++ lib.optionals (cfg.extraArgs != [ ]) ([ "--" ] ++ cfg.extraArgs);

  launcherWrapper = pkgs.writeShellApplication {
    name = "unsolicited-vehicle-relocation-launch";
    text = lib.concatStringsSep "\n" (
      exportLines
      ++ [
        "exec ${lib.escapeShellArgs ([ (lib.getExe cfg.package) ] ++ launcherArgs)}"
      ]
    );
  };

  registryManifest = builtins.fromTOML (builtins.readFile ../crates/controller-registry/Cargo.toml);

  enabledControllerCrates = builtins.filter (
    name: lib.hasPrefix "controller-" name && name != "controller-core"
  ) (builtins.attrNames (registryManifest.dependencies or { }));

  supportedProductFiles = builtins.filter builtins.pathExists (
    builtins.map (crate: ../crates + "/${crate}/supported-products.json") enabledControllerCrates
  );

  hidUdevRulesList = lib.concatMap (
    file:
    let
      spec = builtins.fromJSON (builtins.readFile file);
    in
    lib.concatMap (
      product:
      builtins.map (
        bus:
        ''KERNEL=="hidraw*", SUBSYSTEMS=="hid", KERNELS=="${bus}:${spec.vendor_id}:${product}.*", TAG+="uaccess"''
      ) spec.bus_ids
    ) spec.product_ids
  ) supportedProductFiles;

  hidUdevRulesPackage =
    pkgs.writeTextDir "lib/udev/rules.d/70-unsolicited-vehicle-relocation-hid.rules"
      (lib.concatStringsSep "\n" hidUdevRulesList + "\n");

  desktopItem = pkgs.makeDesktopItem (
    {
      name = "unsolicited-vehicle-relocation";
      desktopName = cfg.desktopEntry.name;
      comment = cfg.desktopEntry.comment;
      exec = lib.getExe launcherWrapper;
      categories = cfg.desktopEntry.categories;
      terminal = cfg.desktopEntry.terminal;
    }
    // lib.optionalAttrs (cfg.desktopEntry.icon != null) {
      icon = cfg.desktopEntry.icon;
    }
  );
in
{
  options.programs.unsolicited-vehicle-relocation = {
    enable = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Whether to enable the Unsolicited Vehicle Relocation isolated microVM launcher.";
    };

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      description = "Launcher package to install and run (defaults to the flake's microVM launcher).";
    };

    gameDir = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional absolute host path to the game directory or .exe file passed via --game-dir when launched from the desktop entry.";
    };

    gameExe = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional executable filename (UVR_GAME_EXE) when gameDir contains multiple .exe files.";
    };

    dataDir = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional absolute host path for persistent saves/settings directory override (UVR_DATA_DIR).";
    };

    stateDir = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional absolute host path for rebuildable runtime state/cache directory override (UVR_STATE_DIR).";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Extra arguments forwarded after -- to the title executable (for example [ \"--flag\" \"value\" ]).";
    };

    extraEnv = lib.mkOption {
      type = lib.types.attrsOf lib.types.str;
      default = { };
      description = "Extra environment variables set for the desktop launcher wrapper.";
    };

    desktopEntry = {
      enable = lib.mkOption {
        type = lib.types.bool;
        default = true;
        description = "Whether to install a desktop entry for the launcher.";
      };

      name = lib.mkOption {
        type = lib.types.str;
        default = "Unsolicited Vehicle Relocation";
        description = "Display name for the desktop entry.";
      };

      comment = lib.mkOption {
        type = lib.types.str;
        default = "Launch the title in an isolated microVM";
        description = "Tooltip comment for the desktop entry.";
      };

      icon = lib.mkOption {
        type = lib.types.nullOr (lib.types.either lib.types.path lib.types.str);
        default = "applications-games";
        description = "Icon name or path for the desktop entry.";
      };

      categories = lib.mkOption {
        type = lib.types.listOf lib.types.str;
        default = [ "Game" ];
        description = "Freedesktop desktop entry categories.";
      };

      terminal = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = "Whether to run the launcher inside a terminal window.";
      };

      package = lib.mkOption {
        type = lib.types.package;
        readOnly = true;
        default = desktopItem;
        description = "Generated desktop entry package.";
      };
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.package != defaultPackage || pkgs.stdenv.hostPlatform.system == "x86_64-linux";
        message = "programs.unsolicited-vehicle-relocation default package only supports x86_64-linux; set package explicitly on other platforms.";
      }
      {
        assertion = invalidEnvNames == [ ];
        message = "programs.unsolicited-vehicle-relocation.extraEnv contains invalid or read-only shell variable names: ${lib.concatStringsSep ", " invalidEnvNames}";
      }
      {
        assertion = cfg.gameDir == null || isValidGameDir cfg.gameDir;
        message = "programs.unsolicited-vehicle-relocation.gameDir must be an absolute path starting with / without |, tabs, or CR/LF (got ${builtins.toJSON cfg.gameDir})";
      }
      {
        assertion = cfg.dataDir == null || isValidVoidportPath cfg.dataDir;
        message = "programs.unsolicited-vehicle-relocation.dataDir must be an absolute path matching ^/[A-Za-z0-9/._-]*$ (got ${builtins.toJSON cfg.dataDir})";
      }
      {
        assertion = cfg.stateDir == null || isValidVoidportPath cfg.stateDir;
        message = "programs.unsolicited-vehicle-relocation.stateDir must be an absolute path matching ^/[A-Za-z0-9/._-]*$ (got ${builtins.toJSON cfg.stateDir})";
      }
      {
        assertion = cfg.gameExe == null || isValidGameExe cfg.gameExe;
        message = "programs.unsolicited-vehicle-relocation.gameExe must be a .exe filename without /, tabs, CR/LF, or double quotes (got ${builtins.toJSON cfg.gameExe})";
      }
      {
        assertion =
          !(cfg.extraEnv ? UVR_GAME_EXE) || cfg.gameExe != null || isValidGameExe cfg.extraEnv.UVR_GAME_EXE;
        message = "programs.unsolicited-vehicle-relocation.extraEnv.UVR_GAME_EXE must be a .exe filename without /, tabs, CR/LF, or double quotes (got ${
          builtins.toJSON (cfg.extraEnv.UVR_GAME_EXE or null)
        })";
      }
      {
        assertion =
          !(cfg.extraEnv ? ISOLATED_VM_DETACH)
          || builtins.elem cfg.extraEnv.ISOLATED_VM_DETACH validDetachValues;
        message = "programs.unsolicited-vehicle-relocation.extraEnv.ISOLATED_VM_DETACH must be one of 0, 1, true, false (got ${
          builtins.toJSON (cfg.extraEnv.ISOLATED_VM_DETACH or null)
        })";
      }
      {
        assertion = !(builtins.any hasLineBreak cfg.extraArgs);
        message = "programs.unsolicited-vehicle-relocation.extraArgs entries must not contain CR or LF characters.";
      }
    ];

    services.udev.packages = lib.optional (hidUdevRulesList != [ ]) hidUdevRulesPackage;

    environment.systemPackages = [
      cfg.package
    ]
    ++ lib.optional cfg.desktopEntry.enable cfg.desktopEntry.package;
  };
}
