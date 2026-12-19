#!/usr/bin/env bash
# On the box, from an engine tree whose build has the public binaries and qwen4exp_pf_glue_test with --form-against:
# one arm of an expert form built by hand with each variant's own defines plus the arm's, its GRF / spill and send
# counts from the disassembly, then on card CARD (0) the identical-binary row and --form-against the public binaries
# (A) with the arm as B: every byte equal, time B / A in pairs (medians of 15 after a warm-up).
#   FORM=<file.cl>  ARM=<name>  XDEFS="<-D...>"  SHAPES="q4m q4m-tp fn fn-tp"  ROWS=2048,4096,8192  [SAME=0]
#   KIND=dn (the bf16 down, pf_moe_q4gemm_e1.cl)  ./run_arm.sh
# e.g. the store shape alone: ARM=rne XDEFS=-DE1_HW_RNE=0 ./run_arm.sh
set -u
FORM=${FORM:-kernels-extra/pf_moe_q4gemm_e1.cl}
ARM=${ARM:-form}
KIND=${KIND:-dn}
OUT=${OUT:-$HOME/b70/scratch/expert-forms}/$ARM
LOG=${LOG:-$HOME/b70/logs/expert-forms/$ARM.log}
GPU_LOCK=${GPU_LOCK:-tools/gpu_lock.sh}
E1="-DNODB=1 -DPF_W=2 -DPF_A=1 -DAK16=1"
mkdir -p "$OUT" "$(dirname "$LOG")"
echo "== $ARM $(date '+%F %T') $FORM ${XDEFS:-}" >> "$LOG"
# shape: hidden inter EXPERTS
declare -A V=([q4m]="2048 512 256" [q4m-tp]="2048 256 256" [fn]="2560 640 512" [fn-tp]="2560 320 512")
for sh in ${SHAPES:-q4m q4m-tp fn fn-tp}; do
  set -- ${V[$sh]}
  for tb in 0 1; do
    t=""; [ $tb = 1 ] && t=_TBL
    case $KIND in
      dn) name=pf_moe_q4gemm_K$2_N$1$t; defs="-DK=$2 -DN=$1 -DEXPERTS=$3 -DQ4_EXPERT_TABLE=$tb $E1" ;;
      *) echo "KIND $KIND?"; exit 2 ;;
    esac
    ocloc compile -file "$FORM" -device bmg-g31 -output $name -output_no_suffix -out_dir "$OUT" -options \
      "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -Isrc/kernels $defs ${XDEFS:-} -cl-intel-256-GRF-per-thread" \
      > "$OUT/$name.log" 2>&1 || { cat "$OUT/$name.log"; exit 1; }
    ocloc disasm -file "$OUT/$name.bin" -device bmg-g31 -dump "$OUT/dis-$name" > /dev/null 2>&1
    a=$(ls "$OUT"/dis-$name/.text.*.asm)
    echo "$sh $name: $(grep -E 'grf_count|spill_size' "$OUT/dis-$name/.ze_info" | tr -s ' ' | tr '\n' ' ')store_block2d $(grep -c 'store_block2d' "$a"), load_block2d $(grep -c 'load_block2d' "$a"), sends $(grep -c 'send' "$a"), instructions $(grep -cE '^\s+(\(|[a-z])' "$a")" | tee -a "$LOG"
  done
  if [ "${SAME:-1}" = 1 ]; then
    "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --form-against --same 1 \
      --rows "${ROWS:-2048,4096,8192}" --shapes $sh 2>&1 | grep -E "bytes differ|FAIL|rror|SKIP" | sed 's/^/identical: /' | tee -a "$LOG"
  fi
  "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --form-against --b-dir "$OUT" \
    --rows "${ROWS:-2048,4096,8192}" --shapes $sh 2>&1 | grep -E "bytes differ|FAIL|rror|SKIP" | tee -a "$LOG"
done
