#!/usr/bin/env bash
# On the box, from an engine tree whose build has the public pf_moe_i8dn_* binaries and qwen4exp_pf_glue_test: a
# down form built with each down variant's own defines (Qwen4-35B-A3B one card, its tp card, Flash-Next's tp card)
# plus the arm's, its GRF / spill and send counts from the disassembly, then on card CARD (0) the identical-binary row
# and qwen4exp_pf_glue_test --moe-i8-against the public binaries (A) with the form as B: every byte equal, the down's
# time B / A in pairs (medians of 15 after a warm-up).
#   FORM=<file.cl>  ARM=<name>  XDEFS="<-D...>"  SHAPES="q4m q4m-tp fn-tp"  ROWS=2048,4096,8192  [SAME=0]
#   [CHECK=0 (an ablation: bytes wrong)]  ./run_st.sh
set -u
FORM=${FORM:-kernels-extra/probes/dn-store/pf_moe_i8_dn_st.cl}
ARM=${ARM:-st32}
OUT=${OUT:-$HOME/b70/scratch/dn-store}/$ARM
LOG=${LOG:-$HOME/b70/logs/dn-store/$ARM.log}
GPU_LOCK=${GPU_LOCK:-tools/gpu_lock.sh}
mkdir -p "$OUT" "$(dirname "$LOG")"
echo "== $ARM $(date '+%F %T') $FORM ${XDEFS:-}" >> "$LOG"
# shape: K N EXPERTS DN_A8 gate||up column sub-groups
declare -A V=([q4m]="512 2048 256 0 16" [q4m-tp]="256 2048 256 1 16" [fn-tp]="320 2560 512 1 4" [fn]="640 2560 512 0 8")
for sh in ${SHAPES:-q4m q4m-tp fn-tp}; do
  set -- ${V[$sh]}
  name=pf_moe_i8dn_K$1_N$2_TBL
  ocloc compile -file "$FORM" -device bmg-g31 -output $name -output_no_suffix -out_dir "$OUT" -options \
    "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -Isrc/kernels -DPF_MOE_I8_DN=1 -DK=$1 -DN=$2 -DEXPERTS=$3 -DNB=4 -DWGN=1 -DWGR=2 -DWGM=2 -DDN_A8=$4 -DQ4_EXPERT_TABLE=1 ${XDEFS:-} -cl-intel-256-GRF-per-thread" \
    > "$OUT/$name.log" 2>&1 || { cat "$OUT/$name.log"; exit 1; }
  ocloc disasm -file "$OUT/$name.bin" -device bmg-g31 -dump "$OUT/dis-$1" > /dev/null 2>&1
  a=$(ls "$OUT"/dis-$1/.text.*.asm)
  echo "$sh $name: $(grep -E 'grf_count|spill_size' "$OUT/dis-$1/.ze_info" | tr -s ' ' | tr '\n' ' ')store_block2d $(grep -c 'store_block2d' "$a"), load_block2d $(grep -c 'load_block2d' "$a"), sends $(grep -c 'send' "$a"), instructions $(grep -cE '^\s+(\(|[a-z])' "$a")" | tee -a "$LOG"
  g="1x$5x2x2"
  if [ "${SAME:-1}" = 1 ]; then
    "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --moe-i8-against build/kernels --same 1 \
      --rows "${ROWS:-2048,4096,8192}" --shapes $sh --b-geom $g 2>&1 | grep -E "bytes differ|FAIL|rror" | sed 's/^/identical: /' | tee -a "$LOG"
  fi
  "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --moe-i8-against build/kernels --b-dir "$OUT" \
    --rows "${ROWS:-2048,4096,8192}" --shapes $sh --a-geom $g --b-geom $g --check ${CHECK:-1} 2>&1 | grep -E "bytes differ|FAIL|rror" | tee -a "$LOG"
done
