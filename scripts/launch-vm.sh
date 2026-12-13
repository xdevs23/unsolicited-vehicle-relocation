# SPDX-License-Identifier: MIT
source "@commonSh@"

ULTRA_VM_LAUNCHER="@ultraVmLauncher@"

usage() {
  printf '%s\n' \
    'Usage: uvr-vm [--game-dir <path> | --game-dir=<path> | -g <path> | <path>] [-- <extra larp args>]' \
    '' \
    '<path> may be a game directory or a direct path to the target .exe file.' \
    'Environment: UVR_GAME_DIR (default: ./game), UVR_GAME_EXE (executable filename).'
}

cli_game_dir=""
pass_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --game-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'error: --game-dir requires a path\n' >&2
        exit 1
      fi
      cli_game_dir="$2"
      shift 2
      ;;
    --game-dir=*)
      cli_game_dir="${1#--game-dir=}"
      if [[ -z "$cli_game_dir" ]]; then
        printf 'error: --game-dir requires a path\n' >&2
        exit 1
      fi
      shift
      ;;
    -g)
      if [[ $# -lt 2 || -z "$2" ]]; then
        printf 'error: -g requires a path\n' >&2
        exit 1
      fi
      cli_game_dir="$2"
      shift 2
      ;;
    --)
      shift
      if [[ $# -gt 0 ]]; then
        pass_args=(-- "$@")
      fi
      break
      ;;
    -*)
      printf 'error: unknown option %s (pass extra larp.exe arguments after --)\n' "$1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -z "$cli_game_dir" ]]; then
        cli_game_dir="$1"
        shift
      else
        printf 'error: unexpected argument %s (pass extra larp.exe arguments after --)\n' "$1" >&2
        usage >&2
        exit 1
      fi
      ;;
  esac
done

resolve_game_target "${cli_game_dir:-${UVR_GAME_DIR:-$PWD/game}}" "${UVR_GAME_EXE:-}"

export UVR_GAME_DIR="$RESOLVED_GAME_DIR"
export UVR_GAME_EXE="$RESOLVED_GAME_EXE_NAME"
exec "$ULTRA_VM_LAUNCHER" "${pass_args[@]}"
