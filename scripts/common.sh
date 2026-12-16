# SPDX-License-Identifier: MIT
validate_game_exe_name() {
  local name="$1"
  if [[ -z "$name" || "$name" == "." || "$name" == ".." || "$name" == */* || "$name" == *$'\t'* || "$name" == *$'\r'* || "$name" == *$'\n'* || "$name" == *'"'* ]]; then
    printf 'error: invalid game executable name %q (UVR_GAME_EXE must be a filename without /, tabs, newlines, or double quotes)\n' "$name" >&2
    return 1
  fi
  if [[ "${name,,}" != *.exe ]]; then
    printf 'error: invalid game executable name %q (UVR_GAME_EXE must end in .exe)\n' "$name" >&2
    return 1
  fi
}

exe_within_dir() {
  local dir_real="$1"
  local candidate="$2"
  local exe_real
  exe_real="$(realpath -e "$candidate" 2>/dev/null)" || return 1
  [[ "$exe_real" == "${dir_real%/}"/* ]]
}

resolve_game_target() {
  local raw_path="$1"
  local env_game_exe="${2:-}"

  RESOLVED_GAME_DIR=""
  RESOLVED_GAME_EXE=""
  RESOLVED_GAME_EXE_NAME=""

  if [[ -f "$raw_path" && "${raw_path,,}" == *.exe ]]; then
    local dir name dir_real
    dir="$(dirname "$raw_path")"
    name="$(basename "$raw_path")"
    validate_game_exe_name "$name" || return 1
    dir_real="$(realpath -e "$dir")" || return 1
    if ! exe_within_dir "$dir_real" "$raw_path"; then
      printf 'error: game executable symlink escapes game directory %s: %s\n' "$dir_real" "$raw_path" >&2
      return 1
    fi
    RESOLVED_GAME_DIR="$dir_real"
    RESOLVED_GAME_EXE_NAME="$name"
    RESOLVED_GAME_EXE="${dir_real%/}/$name"
  elif [[ -d "$raw_path" ]]; then
    local dir_real
    dir_real="$(realpath -e "$raw_path")" || return 1
    if [[ -n "$env_game_exe" ]]; then
      validate_game_exe_name "$env_game_exe" || return 1
      local candidate="${dir_real%/}/$env_game_exe"
      if [[ ! -f "$candidate" ]]; then
        printf 'error: game executable not found at %s (check UVR_GAME_EXE or pass the .exe path directly)\n' "$candidate" >&2
        return 1
      fi
      if ! exe_within_dir "$dir_real" "$candidate"; then
        printf 'error: game executable symlink escapes game directory %s: %s\n' "$dir_real" "$candidate" >&2
        return 1
      fi
      RESOLVED_GAME_DIR="$dir_real"
      RESOLVED_GAME_EXE_NAME="$env_game_exe"
      RESOLVED_GAME_EXE="$candidate"
    else
      local -a raw_matches=()
      local -a exe_matches=()
      local match
      mapfile -d '' -t raw_matches < <(find -L "$dir_real" -mindepth 1 -maxdepth 1 -type f -iname '*.exe' -print0 | sort -z)
      for match in "${raw_matches[@]}"; do
        if exe_within_dir "$dir_real" "$match"; then
          exe_matches+=("$match")
        fi
      done
      if [[ "${#exe_matches[@]}" -eq 0 ]]; then
        printf 'error: no top-level .exe file found in %s (pass --game-dir <path-or-exe> or set UVR_GAME_DIR)\n' "$dir_real" >&2
        return 1
      elif [[ "${#exe_matches[@]}" -gt 1 ]]; then
        printf 'error: multiple top-level .exe files found in %s (pass the .exe path directly or set UVR_GAME_EXE):\n' "$dir_real" >&2
        for match in "${exe_matches[@]}"; do
          printf '  %s\n' "$(basename "$match")" >&2
        done
        return 1
      fi
      local name
      name="$(basename "${exe_matches[0]}")"
      validate_game_exe_name "$name" || return 1
      RESOLVED_GAME_DIR="$dir_real"
      RESOLVED_GAME_EXE_NAME="$name"
      RESOLVED_GAME_EXE="${dir_real%/}/$name"
    fi
  else
    printf 'error: game path not found or not a directory/.exe file: %s (pass --game-dir <path-or-exe> or set UVR_GAME_DIR)\n' "$(realpath -m "$raw_path")" >&2
    return 1
  fi
}

resolve_state_dir() {
  local raw_state_dir
  if [[ -n "${UVR_STATE_DIR:-}" ]]; then
    raw_state_dir="$UVR_STATE_DIR"
  elif [[ "$(id -u)" -ne 0 || -n "${XDG_CACHE_HOME:-}" ]]; then
    raw_state_dir="${XDG_CACHE_HOME:-$HOME/.cache}/unsolicited-vehicle-relocation"
  else
    raw_state_dir="$PWD/.cache/uvr-runtime"
  fi
  realpath -m "$raw_state_dir"
}

resolve_data_dir() {
  local state_dir="$1"
  local raw_data_dir
  if [[ -n "${UVR_DATA_DIR:-}" ]]; then
    raw_data_dir="$UVR_DATA_DIR"
  elif [[ "$(id -u)" -ne 0 || -n "${XDG_DATA_HOME:-}" ]]; then
    raw_data_dir="${XDG_DATA_HOME:-$HOME/.local/share}/unsolicited-vehicle-relocation"
  else
    raw_data_dir="$state_dir/data"
  fi
  realpath -m "$raw_data_dir"
}

is_flag_enabled() {
  local val="${1,,}"
  case "$val" in
    0 | off | false | no)
      return 1
      ;;
    *)
      return 0
      ;;
  esac
}

has_wayland_socket() {
  local display="${WAYLAND_DISPLAY:-}"
  [[ -n "$display" ]] || return 1

  local sock
  if [[ "$display" == /* ]]; then
    sock="$display"
  else
    [[ -n "${XDG_RUNTIME_DIR:-}" ]] || return 1
    sock="${XDG_RUNTIME_DIR%/}/$display"
  fi
  [[ -S "$sock" ]]
}
