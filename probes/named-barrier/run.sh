#!/usr/bin/env bash
# On the box, from this folder: builds every named-barrier probe with ocloc for bmg-g31, disassembles it, and runs each
# on card 0 under the GPU lock with a result check (a no-barrier build of each must fail the same check).
#   GPU_LOCK=<path of tools/gpu_lock.sh>  OUT=<build dir>  ./run.sh
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
OUT=${OUT:-$HOME/b70/scratch/nbarrier-out}
LOG=${LOG:-$HOME/b70/logs/nbarrier}
mkdir -p "$OUT" "$LOG"
g++ -O1 -o "$OUT/nb_host" nb_host.cc -lze_loader || exit 1
build() {   # name output [defines]
  local n=$1 o=$2; shift 2
  ocloc compile -file "$n.cl" -device bmg-g31 -output "$o" -output_no_suffix -out_dir "$OUT" -options "-cl-std=CL3.0 $*" | tail -1
  ocloc disasm -file "$OUT/$o.bin" -device bmg-g31 -dump "$OUT/dis_$o" > /dev/null
  echo "$o: signals $(grep -c 'signal barrier' "$OUT/dis_$o/.text.nb_test.asm") sync.bar $(grep -c 'sync.bar' "$OUT/dis_$o/.text.nb_test.asm") $(grep barrier_count "$OUT/dis_$o/.ze_info")"
}
run() {     # binary groups [nsg producers]
  "$GPU_LOCK" card 0 -- timeout 120 "$OUT/nb_host" "$OUT/$1.bin" "${@:2}"
}
for n in nb_ocl nb_mb nb_visa; do
  build $n $n
  build $n ${n}_nosync -DNO_BARRIER
  run $n 64 | tee -a "$LOG/$n.log"
  run ${n}_nosync 4 | tail -1 | tee -a "$LOG/$n.log"
done
for cfg in "8 2 1" "64 1 1" "64 32 5" "8 1 31"; do
  set -- $cfg
  build nb_lim nb_lim_$1_$2_$3 -DNSG=$1 -DP=$2 -DBID=$3
  run nb_lim_$1_$2_$3 8 $1 $2 | tee -a "$LOG/limits.log"
done
build nb_split nb_split
