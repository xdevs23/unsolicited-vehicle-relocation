# SPDX-License-Identifier: MIT
source "@commonSh@"

DEFAULT_PROTON_PATH="@protonPath@"

export PROTONPATH="${PROTONPATH:-$DEFAULT_PROTON_PATH}"
export GAMEID="${GAMEID:-umu-default}"

if [[ -z "${WINEPREFIX:-}" ]]; then
  state_dir="$(resolve_state_dir)"
  export WINEPREFIX="$state_dir/pfx"
else
  state_dir="$(realpath -m "${UVR_STATE_DIR:-$(dirname "$WINEPREFIX")}")"
fi

mkdir -p "$WINEPREFIX"

if [[ "$(id -u)" -eq 0 ]]; then
  if ! mapped_uid="$(id -u nobody 2>/dev/null)" || ! mapped_gid="$(id -g nobody 2>/dev/null)"; then
    printf 'error: running Proton as root requires the nobody user and group to exist\n' >&2
    exit 1
  fi

  export HOME="$state_dir/home"
  export XDG_CACHE_HOME="$state_dir/xdg/cache"
  export XDG_DATA_HOME="$state_dir/xdg/data"
  export XDG_CONFIG_HOME="$state_dir/xdg/config"
  mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_CONFIG_HOME"

  exec unshare --user --map-user="$mapped_uid" --map-group="$mapped_gid" umu-run "$@"
fi

exec umu-run "$@"
