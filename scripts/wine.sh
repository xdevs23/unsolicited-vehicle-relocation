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
if [[ -f "$carrier_dir/shims/mmdevapi.dll" ]]; then
  ln -sfn "$carrier_dir/shims/mmdevapi.dll" "$sys32_dir/mmdevapi.dll"
fi

has_mmdev_reg_section() {
  local reg_file="$1"
  local clsid="$2"
  local section_re='^\[SOFTWARE\\\\CLASSES\\\\CLSID\\\\\{'"$clsid"'}\\\\INPROCSERVER32\]([[:space:]]+[0-9]+)?$'
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    if [[ "${line^^}" =~ $section_re ]]; then
      return 0
    fi
  done < "$reg_file"
  return 1
}

has_running_wineserver() {
  local prefix="$1"
  local dev ino server_dir
  if [[ ! -d "$prefix" ]]; then
    return 1
  fi
  read -r dev ino < <(stat -L -c '%d %i' "$prefix")
  printf -v server_dir '/tmp/.wine-%u/server-%x-%x' "$(id -u)" "$dev" "$ino"
  [[ -S "$server_dir/socket" ]]
}

mmdev_clsid="BCDE0395-E52F-467C-8E3D-C4579291692E"
system_reg="$WINEPREFIX/system.reg"
seed_mmdev_reg=0
if [[ ! -f "$system_reg" ]]; then
  seed_mmdev_reg=1
elif ! has_mmdev_reg_section "$system_reg" "$mmdev_clsid"; then
  seed_mmdev_reg=1
fi
if [[ "$seed_mmdev_reg" -eq 1 ]]; then
  if has_running_wineserver "$WINEPREFIX"; then
    printf 'warning: wineserver is running for %s; skipping system.reg seed\n' "$WINEPREFIX" >&2
  else
    if [[ ! -f "$system_reg" ]]; then
      printf 'WINE REGISTRY Version 2\n;; All keys relative to \\\\Machine\n\n#arch=win64\n' > "$system_reg"
    fi
    printf '\n[Software\\\\Classes\\\\CLSID\\\\{%s}\\\\InprocServer32]\n@="C:\\\\windows\\\\system32\\\\mmdevapi.dll"\n"ThreadingModel"="Both"\n' "$mmdev_clsid" >> "$system_reg"
  fi
fi

export WINEDEBUG="${WINEDEBUG:--all}"

exec "$WINE_BIN" "$@"
