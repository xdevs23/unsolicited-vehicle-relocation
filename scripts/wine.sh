# SPDX-License-Identifier: MIT
source "@commonSh@"

WINE_BIN="@wineBin@"
WINE_LIB_DIR="@wineLibDir@"
DEFAULT_WINE_CARRIER_DIR="@wineCarrierDir@"

export WINEPREFIX="${WINEPREFIX:-$(resolve_state_dir)/wine-prefix}"

if has_wayland_socket; then
  unset DISPLAY
fi

carrier_dir="${UVR_WINE_CARRIER_DIR:-$DEFAULT_WINE_CARRIER_DIR}"
export UVR_WINE_CARRIER_DIR="$carrier_dir"

carrier_dlls="$carrier_dir/dlls"
if [[ ! -d "$carrier_dlls" ]]; then
  printf 'error: wine carrier DLL directory not found at %s\n' "$carrier_dlls" >&2
  exit 1
fi
export WINEDLLPATH="${carrier_dlls}${WINEDLLPATH:+:$WINEDLLPATH}"

overrides_file="$carrier_dir/share/uvr/winedlloverrides.txt"
if [[ ! -f "$overrides_file" ]]; then
  printf 'error: wine DLL overrides file not found at %s\n' "$overrides_file" >&2
  exit 1
fi
carrier_overrides="$(tr -d '\r\n' < "$overrides_file")"
if [[ -n "$carrier_overrides" ]]; then
  export WINEDLLOVERRIDES="${carrier_overrides}${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
fi

sys32_dir="$WINEPREFIX/drive_c/windows/system32"
mkdir -p "$WINEPREFIX/dosdevices" "$sys32_dir"
if [[ ! -e "$WINEPREFIX/dosdevices/c:" && ! -L "$WINEPREFIX/dosdevices/c:" ]]; then
  ln -sfn "../drive_c" "$WINEPREFIX/dosdevices/c:"
fi
if [[ ! -e "$WINEPREFIX/dosdevices/z:" && ! -L "$WINEPREFIX/dosdevices/z:" ]]; then
  ln -sfn "/" "$WINEPREFIX/dosdevices/z:"
fi
if [[ ! -f "$WINEPREFIX/.update-timestamp" ]]; then
  printf 'disable\n' > "$WINEPREFIX/.update-timestamp"
fi
if [[ -d "$WINE_LIB_DIR" ]]; then
  stamp_file="$sys32_dir/.uvr-wine-lib"
  current_stamp=""
  if [[ -f "$stamp_file" ]]; then
    current_stamp="$(< "$stamp_file")"
  fi
  if [[ "$current_stamp" != "$WINE_LIB_DIR" || ! -e "$sys32_dir/kernel32.dll" ]]; then
    shopt -s nullglob
    for wine_entry in "$WINE_LIB_DIR"/*; do
      ln -sfn "$wine_entry" "$sys32_dir/${wine_entry##*/}"
    done
    shopt -u nullglob
    printf '%s\n' "$WINE_LIB_DIR" > "$stamp_file"
  fi
fi
if [[ -f "$carrier_dlls/x86_64-windows/uvr_carrier.dll" ]]; then
  ln -sfn "$carrier_dlls/x86_64-windows/uvr_carrier.dll" "$sys32_dir/uvr_carrier.dll"
fi

export WINEDEBUG="${WINEDEBUG:--all}"

exec "$WINE_BIN" "$@"
