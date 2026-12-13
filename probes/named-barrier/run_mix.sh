#!/usr/bin/env bash
# On the box, from this folder: nb_mix.cl's forms (barrier() beside an inline named barrier, and the controls), each
# built for bmg-g31 with its barrier payloads printed from the disassembly, then run on card 0 under the GPU lock.
#   GPU_LOCK=<tools/gpu_lock.sh>  OUT=<dir>  ./run_mix.sh [label ...]
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
OUT=${OUT:-$HOME/b70/scratch/nbarrier-mix}
mkdir -p "$OUT"
FORMS=(
  "nb1:"                          # inline id 1 only
  "wgb:-DWGB=1 -DID=1"            # barrier() first, inline id 1 after (the toy's hang)
  "wgb_id2:-DWGB=1 -DID=2"        # the same on inline id 2
  "wgb_after:-DWGB_AFTER -DID=1"  # inline id 1 first, barrier() last
  "wgb_res:-DWGB=1 -DID=1 -DRESERVE=1"  # the hang plus a named_barrier_init(1)
  "wgb_dead:-DWGB=1 -DID=1 -DDEAD"      # barrier() only runs; the inline rounds never do
)
g++ -O1 -o "$OUT/nb_mix_host" nb_mix_host.cc -lze_loader || exit 1
sel=("$@")
for f in "${FORMS[@]}"; do
  l=${f%%:*} d=${f#*:}
  if [ ${#sel[@]} -gt 0 ] && [[ ! " ${sel[*]} " == *" $l "* ]]; then continue; fi
  ocloc compile -file nb_mix.cl -device bmg-g31 -output mix_$l -output_no_suffix -out_dir "$OUT" \
    -options "-cl-std=CL3.0 $d" > "$OUT/mix_$l.log" 2>&1 || { cat "$OUT/mix_$l.log"; exit 1; }
  ocloc disasm -file "$OUT/mix_$l.bin" -device bmg-g31 -dump "$OUT/dis_$l" > /dev/null
  asm="$OUT/dis_$l/.text.nb_test.asm"
  echo "$l ($d): $(grep barrier_count "$OUT/dis_$l/.ze_info" | tr -s ' ') payload dw2: $(grep -B3 'signal barrier' "$asm" | grep -oE 'r[0-9]+\.2<1>:[a-z]+ +[^ ]+' | awk '{print $2}' | tr '\n' ' ')waits: $(grep -oE 'sync.bar +[^ ]+' "$asm" | awk '{print $2}' | tr '\n' ' ')"
  "$GPU_LOCK" card 0 -- timeout 120 "$OUT/nb_mix_host" "$OUT/mix_$l.bin" "${GROUPS_N:-64}" "$([[ $d == *DEAD* ]] && echo 1 || echo 0)"
done
