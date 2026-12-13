#!/usr/bin/env bash
# On the box, from an engine tree whose build has the public pf_moe_i8dn_* binaries: pf_moe_i8_dn_pipe.cl built
# with each down variant's own defines (Qwen4-35B-A3B one card, its tp card, Flash-Next's tp card), its GRF / spill
# and DPAS destination sets from the disassembly, then on card CARD (0) qwen4exp_pf_glue_test --moe-i8-against the
# public binaries (A) with the form as B: every byte equal, the down's time B / A in pairs.
#   GPU_LOCK=<tools/gpu_lock.sh>  OUT=<dir>  LOG=<file>  CARD=<n>  ROWS=<list>  ./run_pipe.sh   (from the engine tree)
set -u
OUT=${OUT:-$HOME/b70/scratch/dn-lowlevel/pipe}
LOG=${LOG:-$HOME/b70/logs/dn-lowlevel/s2-pipe.log}
GPU_LOCK=${GPU_LOCK:-tools/gpu_lock.sh}
FORM=kernels-extra/probes/dn-pipe/pf_moe_i8_dn_pipe.cl
mkdir -p "$OUT"
# variant K N EXPERTS shape gate||up column sub-groups
for v in "512 2048 256 q4m 16" "256 2048 256 q4m-tp 16" "320 2560 512 fn-tp 4"; do
  set -- $v
  name=pf_moe_i8dn_K$1_N$2_TBL
  ocloc compile -file $FORM -device bmg-g31 -output $name -output_no_suffix -out_dir "$OUT" -options \
    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -Isrc/kernels -DPF_MOE_I8_DN=1 -DK=$1 -DN=$2 -DEXPERTS=$3 -DNB=4 -DWGN=1 -DWGR=2 -DWGM=2 -DQ4_EXPERT_TABLE=1 -cl-intel-256-GRF-per-thread" \
    > "$OUT/$name.log" 2>&1 || { cat "$OUT/$name.log"; exit 1; }
  ocloc disasm -file "$OUT/$name.bin" -device bmg-g31 -dump "$OUT/dis-$1" > /dev/null 2>&1
  a=$(ls "$OUT"/dis-$1/.text.*.asm)
  echo "$name: $(grep -E 'grf_count|spill_size' "$OUT/dis-$1/.ze_info" | tr -s ' ' | tr '\n' ' ')dpas $(grep -c dpas "$a"), destination sets: $(grep dpas "$a" | awk '{print $3}' | sort -u | tr '\n' ' ')" | tee -a "$LOG"
  "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --moe-i8-against build/kernels --b-dir "$OUT" \
    --rows "${ROWS:-4096,8192}" --shapes $4 --a-geom 1x$5x2x2 --b-geom 1x$5x2x2 2>&1 | grep -E "bytes differ|FAIL|rror" | tee -a "$LOG"
done
