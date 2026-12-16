# SPDX-License-Identifier: MIT
action="${1:?missing GPU vendor action}"

case "$action" in
  pci-vendor-id)
    printf '0x8086\n'
    ;;
  icd-patterns)
    printf '%s\n' \
      'intel_icd.*.json' \
      'intel_icd.json'
    ;;
  icd-fallback-patterns)
    printf '%s\n' \
      'intel_hasvk_icd.*.json' \
      'intel_hasvk_icd.json'
    ;;
  configure-env)
    jq -n '{}'
    ;;
  *)
    printf 'error: unknown intel vendor action: %s\n' "$action" >&2
    exit 1
    ;;
esac
