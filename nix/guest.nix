# SPDX-License-Identifier: MIT
{
  config,
  lib,
  pkgs,
  uvrGame,
  gamepadGuest,
  ...
}:
let
  runtimeDir = config.isolatedVm.runtimeDir;

  gamepadGuestStart = pkgs.writeShellScript "uvr-gamepad-guest-start" ''
    set -eu
    if [ -z "''${UVR_GAMEPAD_VSOCK_PORT:-}" ]; then
      exit 0
    fi
    exec ${lib.getExe gamepadGuest} \
      --port "$UVR_GAMEPAD_VSOCK_PORT" \
      --token-file ${runtimeDir}/gamepad-token
  '';

  gameMountStart = pkgs.writeShellScript "uvr-game-mount" ''
    set -eu
    if [ "''${UVR_GAME_MOUNT_IMMUTABLE:-0}" != "1" ]; then
      exit 0
    fi
    : "''${UVR_GAME_DIR:?UVR_GAME_DIR is not set}"
    : "''${ISOLATED_VM_NAMESPACE:?ISOLATED_VM_NAMESPACE is not set}"
    mkdir -p "$UVR_GAME_DIR"
    if mountpoint -q "$UVR_GAME_DIR"; then
      exit 0
    fi
    exec ${pkgs.util-linux}/bin/mount -i -t voidport "$ISOLATED_VM_NAMESPACE" "$UVR_GAME_DIR" \
      -o "tag=${config.isolatedVm.voidportTag},path=''${UVR_GAME_DIR},immutable"
  '';
in
{
  isolatedVm.display.xwayland = false;

  isolatedVm.session = {
    name = "uvr-game";
    command = lib.getExe uvrGame;
    programs = [ (lib.getExe uvrGame) ];
  };

  hardware.uinput.enable = true;

  boot.kernelModules = [
    "ntsync"
    "snd_hda_intel"
    "snd_hda_codec_generic"
    "uhid"
    "hid_playstation"
    "hid_sony"
  ];

  services.udev.extraRules = ''
    KERNEL=="hidraw*", GROUP="input", MODE="0660"
    KERNEL=="ntsync", MODE="0666"
  '';

  boot.kernel.sysctl."vm.max_map_count" = 1048576;

  microvm.interfaces = lib.mkForce [ ];
  networking.useDHCP = lib.mkForce false;

  microvm.qemu.extraArgs = [
    "-audiodev"
    "pipewire,id=snd0,in.voices=0,out.voices=4,out.frequency=48000,out.latency=40000,out.buffer-length=40000"
    "-device"
    "ich9-intel-hda,id=sound0,msi=on"
    "-device"
    "hda-output,bus=sound0.0,audiodev=snd0"
  ];

  services.pipewire = {
    enable = true;
    systemWide = true;
    alsa.enable = true;
    pulse.enable = true;
    wireplumber.extraConfig."50-hda-output" = {
      "monitor.alsa.rules" = [
        {
          matches = [
            {
              "node.name" = "~alsa_output.*";
            }
          ];
          actions = {
            update-props = {
              "session.suspend-timeout-seconds" = 0;
              "api.alsa.headroom" = 1024;
            };
          };
        }
      ];
    };
  };

  systemd.services.isolated-vm-session = {
    wants = [
      "uvr-game-mount.service"
      "pipewire.service"
      "wireplumber.service"
    ];
    after = [
      "pipewire.service"
      "wireplumber.service"
      "sound.target"
    ];
    serviceConfig = {
      PrivateNetwork = true;
      Environment = [ "UVR_NET_PREISOLATED=1" ];
      LimitRTPRIO = 88;
      SupplementaryGroups = [
        "audio"
        "input"
        "pipewire"
      ];
    };
  };

  systemd.services.uvr-game-mount = {
    description = "UVR immutable voidport game mount";
    wantedBy = [ "multi-user.target" ];
    after = [ "isolated-vm-voidport.service" ];
    before = [
      "isolated-vm-reconcile.service"
      "isolated-vm-session.service"
    ];
    unitConfig.RequiresMountsFor = [ runtimeDir ];
    path = [
      config.isolatedVm.voidport
      pkgs.util-linux
      pkgs.coreutils
    ];
    serviceConfig = {
      Type = "oneshot";
      RemainAfterExit = true;
      EnvironmentFile = "-${runtimeDir}/env";
      ExecStart = "${gameMountStart}";
    };
  };

  systemd.services.uvr-gamepad-guest = {
    description = "UVR vsock gamepad bridge";
    wantedBy = [ "multi-user.target" ];
    after = [
      "isolated-vm-setup.service"
      "systemd-modules-load.service"
    ];
    before = [
      "isolated-vm-session.service"
    ];
    unitConfig = {
      RequiresMountsFor = [ runtimeDir ];
      ConditionPathExists = "${runtimeDir}/gamepad-token";
    };
    serviceConfig = {
      Type = "simple";
      EnvironmentFile = "-${runtimeDir}/env";
      ExecStart = "${gamepadGuestStart}";
      Restart = "no";
      NoNewPrivileges = true;
      ProtectSystem = "strict";
      ProtectHome = true;
      PrivateTmp = true;
      DevicePolicy = "closed";
      DeviceAllow = [
        "/dev/uinput rw"
        "/dev/uhid rw"
      ];
    };
  };

  environment.systemPackages = [
    uvrGame
  ];
}
