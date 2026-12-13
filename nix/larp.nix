# SPDX-License-Identifier: MIT
{ pkgs }:
let
  version = "1.3.1";

  mkLarpRelease =
    {
      variant,
      assetName,
      sha256,
    }:
    let
      archive = pkgs.fetchurl {
        url = "https://github.com/larpcity/larp/releases/download/v${version}/${assetName}";
        inherit sha256;
      };
    in
    pkgs.runCommand "larp-${variant}-${version}"
      {
        nativeBuildInputs = [ pkgs.unzip ];
      }
      ''
        mkdir -p "$TMPDIR/unpacked" "$out"
        unzip -q "${archive}" -d "$TMPDIR/unpacked"
        cp -a "$TMPDIR/unpacked/Larp/." "$out/"
        test -f "$out/bin/larp.exe"
      '';
in
{
  linux = mkLarpRelease {
    variant = "linux";
    assetName = "larp-v${version}-linux-linux-FULL.zip";
    sha256 = "f290cb841ea9287383e3ba559795ff3d44477ae27f0ca99d64f7c9e738be999e";
  };

  arc = mkLarpRelease {
    variant = "arc";
    assetName = "larp-v${version}-arc-windows-arc-FULL.zip";
    sha256 = "165a771190c5693ceb1f7d63743f861cf1ee8e04ffa4935ebc94bc4f14e17e2b";
  };
}
