#!/bin/bash
# gpu-tune.sh - RX 7800 XT memory clock and core voltage offset, in small steps. Nothing is kept across a restart.
#   ./gpu-tune.sh status          shows the current values (no root)
#   sudo ./gpu-tune.sh mem 1240   highest memory clock in MHz (stock 1218)
#   sudo ./gpu-tune.sh volt -20   core voltage offset in mV (stock 0)
#   sudo ./gpu-tune.sh reset      back to stock
set -euo pipefail
MEM_MIN=1218; MEM_MAX=1300; VOLT_MIN=-80   # this script's own limits, tighter than the driver's
die() { echo "gpu-tune: $*" >&2; exit 1; }
D=${GPU_TUNE_DEV:-}
if [[ -z $D ]]; then
    for c in /sys/class/drm/card[0-9]/device; do
        [[ $(cat "$c/vendor") == 0x1002 && $(cat "$c/device") == 0x747e ]] && D=$c && break
    done
fi
[[ -n $D ]] || die "no RX 7800 XT found"
OD=$D/pp_od_clk_voltage
bounds() { sed -n '/^OD_RANGE/,$p' "$OD" | sed -n "s/^$1: *\(-\{0,1\}[0-9]*\)[^0-9-]*\(-\{0,1\}[0-9]*\).*/\1 \2/p"; }
check() { local lo hi; read -r lo hi < <(bounds "$1") || die "the driver gives no range for $1"
          (( $2 >= lo && $2 <= hi )) || die "$2 is outside the driver's range for $1 ($lo to $hi)"; }
[[ $# -ge 1 ]] || { sed -n '2,6p' "$0"; exit 1; }
if [[ ! -e $OD ]]; then
    [[ $1 == status ]] && { echo "clock controls are off (see README.md, step 1); memory clock now:"; cat "$D/pp_dpm_mclk"; exit 0; }
    die "clock controls are off: $OD is missing (README.md, step 1)"
fi
int='^-?[0-9]+$'
case $1 in
    status) cat "$OD"; echo "memory clock now:"; cat "$D/pp_dpm_mclk" ;;
    mem)  [[ ${2:-} =~ $int ]] || die "mem needs a clock in MHz"
          (( $2 >= MEM_MIN && $2 <= MEM_MAX )) || die "mem takes $MEM_MIN to $MEM_MAX"
          check MCLK "$2"; echo "m 1 $2" > "$OD"; echo c > "$OD"; echo "memory clock limit set to $2 MHz" ;;
    volt) [[ ${2:-} =~ $int ]] || die "volt needs an offset in mV"
          (( $2 >= VOLT_MIN && $2 <= 0 )) || die "volt takes $VOLT_MIN to 0"
          check VDDGFX_OFFSET "$2"; echo "vo $2" > "$OD"; echo c > "$OD"; echo "core voltage offset set to $2 mV" ;;
    reset) echo r > "$OD"; echo c > "$OD"; echo "back to stock" ;;
    *) die "unknown command $1" ;;
esac
