#!/usr/bin/env bash
# On the box, from this folder: nb_gemm.cl's half-accumulator forms (WGM 2: 32 rows a sub-group, a 128-GRF build) at
# the engine's Qwen4 one card gate||up shape (K 2048, N 1024) against today's form (a16, 256 GRF); each one's
# barrier_count, GRF and spill from its disassembly, then on card 0 under the GPU lock the resident work-groups and
# the timing pairs at C tokens.
#   GPU_LOCK=<tools/gpu_lock.sh>  REAL=<the engine's pf_moe_i8gu_K2048_N1024.bin>  OUT=<dir>  LOG=<dir>
#   ./run_q3.sh build | occ <C> | time <C> <pairs> [arm ...]
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
REAL=${REAL:-$HOME/b70-inference-server/build/kernels/pf_moe_i8gu_K2048_N1024.bin}
OUT=${OUT:-$HOME/b70/scratch/nbarrier-q3/out}
LOG=${LOG:-$HOME/b70/logs/nbarrier/q3}
mkdir -p "$OUT" "$LOG"
# label:GRF:defines
FORMS=(
  "a16:256:-DFORM=0 -DWGN=16"
  "h16:128:-DFORM=0 -DWGN=16 -DWGM=2"
  "h16g256:256:-DFORM=0 -DWGN=16 -DWGM=2"
  "a8g128:128:-DFORM=0 -DWGN=8"
  "h16pad:128:-DFORM=0 -DWGN=16 -DWGM=2 -DSLM_PAD=20000"
  "h8:128:-DFORM=0 -DWGN=8 -DWGM=2"
  "h4:128:-DFORM=0 -DWGN=4 -DWGM=2"
  "s16p2d3:128:-DFORM=2 -DWGN=16 -DWGM=2 -DP=2 -DDEPTH=3"
  "s8p2d3:128:-DFORM=2 -DWGN=8 -DWGM=2 -DP=2 -DDEPTH=3"
  "s8p1d3:128:-DFORM=2 -DWGN=8 -DWGM=2 -DP=1 -DDEPTH=3"
  "s8p2d2:128:-DFORM=2 -DWGN=8 -DWGM=2 -DP=2 -DDEPTH=2"
  "s4p1d3:128:-DFORM=2 -DWGN=4 -DWGM=2 -DP=1 -DDEPTH=3"
  "s4p1d2:128:-DFORM=2 -DWGN=4 -DWGM=2 -DP=1 -DDEPTH=2"
)
arg_of() {   # label bin -> label=bin:wgn:p:wgm
  local l=$1 bin=$2 d wgn p wgm
  for f in "${FORMS[@]}"; do
    [ "${f%%:*}" = "$l" ] || continue
    d=${f#*:*:}
    wgn=$(sed -E 's/.*-DWGN=([0-9]+).*/\1/' <<< "$d")
    wgm=1; [[ $d == *WGM=* ]] && wgm=$(sed -E 's/.*-DWGM=([0-9]+).*/\1/' <<< "$d")
    p=0; [[ $d == *FORM=2* ]] && p=$(sed -E 's/.*-DP=([0-9]+).*/\1/' <<< "$d")
    echo "$l=$bin:$wgn:$p:$wgm"
  done
}
labels() { for f in "${FORMS[@]}"; do echo "${f%%:*}"; done; }
case ${1:-} in
build)
  g++ -O2 -o "$OUT/nb_gemm_host" nb_gemm_host.cc -lze_loader || exit 1
  for f in "${FORMS[@]}"; do
    l=${f%%:*} r=${f#*:}; grf=${r%%:*} d=${r#*:}
    [ -n "${ONLY:-}" ] && [ "$l" != "$ONLY" ] && continue
    for v in "" _occ; do
      o=nbg_$l$v
      extra=""; [ -n "$v" ] && extra="-DOCC"
      ocloc compile -file nb_gemm.cl -device bmg-g31 -output "$o" -output_no_suffix -out_dir "$OUT" \
        -options "-cl-std=CL3.0 -cl-intel-$grf-GRF-per-thread $d $extra" > "$OUT/$o.ocloc.log" 2>&1 \
        || { cat "$OUT/$o.ocloc.log"; exit 1; }
    done
    ocloc disasm -file "$OUT/nbg_$l.bin" -device bmg-g31 -dump "$OUT/dis_$l" > /dev/null
    asm=$(ls "$OUT/dis_$l"/.text.nbg*.asm 2>/dev/null | head -1)
    zi="$OUT/dis_$l/.ze_info"
    echo "$l: $(grep -E 'barrier_count|grf_count|spill_size|slm_size' "$zi" | tr -s ' ' | tr '\n' ' ') dpas $(grep -c dpas "$asm") atob $(grep -B3 'signal barrier' "$asm" | grep -c '3.58732e-43')"
  done | tee "$LOG/build.log"
  ;;
occ)
  C=$2; args=()
  for l in $(labels); do args+=("$(arg_of "$l" "$OUT/nbg_${l}_occ.bin")"); done
  "$GPU_LOCK" card 0 -- timeout 300 "$OUT/nb_gemm_host" "$C" 1 occ "${args[@]}" 2>&1 | tee -a "$LOG/occ_$C.log"
  ;;
time)
  C=$2 pairs=$3; shift 3
  sel=("$@"); [ ${#sel[@]} -eq 0 ] && sel=($(labels))
  args=()
  for l in "${sel[@]}"; do
    case $l in
      real) args+=("real=$REAL:16:0") ;;
      same:*) args+=("$(arg_of "${l#same:}" "$OUT/nbg_${l#same:}.bin" | sed 's/^/same_/')") ;;
      *) args+=("$(arg_of "$l" "$OUT/nbg_$l.bin")") ;;
    esac
  done
  "$GPU_LOCK" card 0 -- timeout ${TMO:-300} "$OUT/nb_gemm_host" "$C" "$pairs" "${args[@]}" 2>&1 | tee -a "$LOG/time_$C.log"
  ;;
*) echo "usage: $0 build | occ <C> | time <C> <pairs> [arm ...]"; exit 2 ;;
esac
