#!/usr/bin/env bash
# On the box, from this folder: st_shapes.cl built once a route (ocloc's exit and last lines kept), the built ones
# disassembled (the send's shape) and run on card CARD (0) under the GPU lock (st_host: the words each block wrote).
# A 16-row binary that builds runs only with RUN16=1 (the hardware's store shape is 8 rows at most: IGC's write table).
#   GPU_LOCK=<tools/gpu_lock.sh>  OUT=<dir>  LOG=<file>  CARD=<n>  [RUN16=1]  ./run_shapes.sh
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
OUT=${OUT:-$HOME/b70/scratch/dn-store/shapes}
LOG=${LOG:-$HOME/b70/logs/dn-store/shapes.log}
mkdir -p "$OUT" "$(dirname "$LOG")"
g++ -O1 -o "$OUT/st_host" st_host.cc -lze_loader || exit 1
for v in B16R O16R S16R V16R B8R32 S8R32 V8R32; do
  ocloc compile -file st_shapes.cl -device bmg-g31 -output st_$v -output_no_suffix -out_dir "$OUT" \
    -options "-cl-std=CL3.0 -D$v" > "$OUT/st_$v.log" 2>&1
  rc=$?
  msg=$(grep -v '^$' "$OUT/st_$v.log" | grep -iv 'build succeeded' | tail -3 | tr '\n' ' ')
  echo "$v: ocloc exit $rc: $msg" | tee -a "$LOG"
  [ $rc -eq 0 ] && [ -s "$OUT/st_$v.bin" ] || continue
  ocloc disasm -file "$OUT/st_$v.bin" -device bmg-g31 -dump "$OUT/dis_$v" > /dev/null 2>&1
  grep -h 'send' "$OUT"/dis_$v/.text.st.asm | sed 's/^ */  /' | tee -a "$LOG"
  case $v in *16R) bh=16 bw=16; [ "${RUN16:-0}" = 1 ] || continue ;; *) bh=8 bw=32 ;; esac
  for rows in 16 5; do
    "$GPU_LOCK" card "${CARD:-0}" -- timeout 60 "$OUT/st_host" "$OUT/st_$v.bin" $bh $bw $rows 2>&1 | tee -a "$LOG"
  done
done
