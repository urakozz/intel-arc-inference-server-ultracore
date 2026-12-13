#!/usr/bin/env bash
# On the box, from this folder: builds nb_gemm.cl's forms (and their OCC builds) for bmg-g31 at the engine's Qwen4 one
# card gate||up shape (K 2048, N 1024, 256 GRF), prints each one's barrier_count, GRF and spill from its disassembly,
# then on card 0 under the GPU lock: the resident work-groups of each, and the timing rounds at C tokens.
#   GPU_LOCK=<tools/gpu_lock.sh>  REAL=<the engine's pf_moe_i8gu_K2048_N1024.bin>  OUT=<dir>  LOG=<dir>
#   ./run_q2.sh build | occ <C> | time <C> <pairs> [arm ...]
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
REAL=${REAL:-$HOME/b70-inference-server/build/kernels/pf_moe_i8gu_K2048_N1024.bin}
OUT=${OUT:-$HOME/b70/scratch/nbarrier-q2/out}
LOG=${LOG:-$HOME/b70/logs/nbarrier/q2}
mkdir -p "$OUT" "$LOG"
# label: defines
FORMS=(
  "a16:-DFORM=0 -DWGN=16"
  "b16:-DFORM=1 -DWGN=16"
  "b3_16:-DFORM=3 -DWGN=16"
  "c16p1d2:-DFORM=2 -DWGN=16 -DP=1 -DDEPTH=2"
  "c16p1d3:-DFORM=2 -DWGN=16 -DP=1 -DDEPTH=3"
  "c16p2d2:-DFORM=2 -DWGN=16 -DP=2 -DDEPTH=2"
  "c16p2d3:-DFORM=2 -DWGN=16 -DP=2 -DDEPTH=3"
  "a8:-DFORM=0 -DWGN=8"
  "c8p1d3:-DFORM=2 -DWGN=8 -DP=1 -DDEPTH=3"
  "c8p2d3:-DFORM=2 -DWGN=8 -DP=2 -DDEPTH=3"
)
arg_of() {   # label -> label=bin:wgn:p
  local l=$1 bin=$2 d wgn p
  for f in "${FORMS[@]}"; do
    [ "${f%%:*}" = "$l" ] || continue
    d=${f#*:}
    wgn=$(sed -E 's/.*-DWGN=([0-9]+).*/\1/' <<< "$d")
    p=0; [[ $d == *FORM=2* ]] && p=$(sed -E 's/.*-DP=([0-9]+).*/\1/' <<< "$d")
    echo "$l=$bin:$wgn:$p"
  done
}
labels() { for f in "${FORMS[@]}"; do echo "${f%%:*}"; done; }
case ${1:-} in
build)
  g++ -O2 -o "$OUT/nb_gemm_host" nb_gemm_host.cc -lze_loader || exit 1
  for f in "${FORMS[@]}"; do
    l=${f%%:*} d=${f#*:}
    [ -n "${ONLY:-}" ] && [ "$l" != "$ONLY" ] && continue
    for v in "" _occ; do
      o=nbg_$l$v
      extra=""; [ -n "$v" ] && extra="-DOCC"
      ocloc compile -file nb_gemm.cl -device bmg-g31 -output "$o" -output_no_suffix -out_dir "$OUT" \
        -options "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread $d $extra" > "$OUT/$o.ocloc.log" 2>&1 \
        || { cat "$OUT/$o.ocloc.log"; exit 1; }
    done
    ocloc disasm -file "$OUT/nbg_$l.bin" -device bmg-g31 -dump "$OUT/dis_$l" > /dev/null
    asm=$(ls "$OUT/dis_$l"/.text.nbg*.asm 2>/dev/null | head -1)
    zi="$OUT/dis_$l/.ze_info"
    echo "$l: $(grep -E 'barrier_count|grf_count|spill_size|slm_size' "$zi" | tr -s ' ' | tr '\n' ' ') signals $(grep -c 'signal barrier\|barrier_signal\|sync.bar' "$asm" 2>/dev/null) dpas $(grep -c dpas "$asm")"
  done | tee "$LOG/build.log"
  ocloc disasm -file "$REAL" -device bmg-g31 -dump "$OUT/dis_real" > /dev/null
  echo "real: $(grep -E 'barrier_count|grf_count|spill_size|slm_size' "$OUT/dis_real/.ze_info" | tr -s ' ' | tr '\n' ' ')" | tee -a "$LOG/build.log"
  ;;
occ)
  C=$2; args=()
  for l in $(labels); do args+=("$(arg_of "$l" "$OUT/nbg_${l}_occ.bin")"); done
  "$GPU_LOCK" card 0 -- timeout 300 "$OUT/nb_gemm_host" "$C" 1 occ "real=$REAL:16:0" "${args[@]}" 2>&1 | tee -a "$LOG/occ_$C.log"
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
