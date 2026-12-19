#!/usr/bin/env bash
# On the box, from an engine tree whose build has the public binaries and qwen4exp_pf_glue_test with --form-against:
# one arm of an expert form built by hand with each variant's own defines plus the arm's, its GRF / spill and send
# counts from the disassembly, then on card CARD (0) the identical-binary row and --form-against the public binaries
# (A) with the arm as B: every byte equal, time B / A in pairs (medians of 15 after a warm-up).
#   FORM=<file.cl>  ARM=<name>  XDEFS="<-D...>"  SHAPES="q4m q4m-tp fn fn-tp"  ROWS=2048,4096,8192  [SAME=0]
#   KIND=dn (the bf16 down, pf_moe_q4gemm_e1.cl) | shx | aix (its gate||up binaries) | gu (the int8 gate||up, pf_moe_i8_gu.cl: its _TBL binary against
#   the public one through --moe-i8-against)  ./run_arm.sh
# e.g. the store shape alone: ARM=rne XDEFS=-DE1_HW_RNE=0 ./run_arm.sh
#      the gate||up's loads alone: KIND=gu ARM=w XDEFS=-DGU_HW_RNE=0 ./run_arm.sh; its rounding alone: XDEFS=-DGU_W=0;
#      a deeper prefetch: XDEFS=-DPF_W=3
set -u
KIND=${KIND:-dn}
[ "$KIND" = gu ] && FORM=${FORM:-kernels-extra/pf_moe_i8_gu.cl}
FORM=${FORM:-kernels-extra/pf_moe_q4gemm_e1.cl}
ARM=${ARM:-form}
OUT=${OUT:-$HOME/b70/scratch/expert-forms}/$ARM
LOG=${LOG:-$HOME/b70/logs/expert-forms/$ARM.log}
GPU_LOCK=${GPU_LOCK:-tools/gpu_lock.sh}
E1="-DNODB=1 -DPF_W=2 -DPF_A=1 -DAK16=1"
mkdir -p "$OUT" "$(dirname "$LOG")"
echo "== $ARM $(date '+%F %T') $FORM ${XDEFS:-}" >> "$LOG"
# shape: hidden inter EXPERTS, the int8 gate||up's column sub-groups, row sub-groups and GRF
declare -A V=([q4m]="2048 512 256 16 1 256" [q4m-tp]="2048 256 256 16 1 256" [fn]="2560 640 512 8 2 128"
              [fn-tp]="2560 320 512 4 2 128")
for sh in ${SHAPES:-q4m q4m-tp fn fn-tp}; do
  set -- ${V[$sh]}
  for tb in 0 1; do
    t=""; [ $tb = 1 ] && t=_TBL
    grf=256
    case $KIND in
      dn) name=pf_moe_q4gemm_K$2_N$1$t; defs="-DK=$2 -DN=$1 -DEXPERTS=$3 -DQ4_EXPERT_TABLE=$tb $E1" ;;
      shx) wgn=8; [ $sh = q4m-tp ] || [ $sh = fn-tp ] && wgn=4   # the l0 gate||up, the shared rows from x
           name=pf_moe_q4gemm_K$1_N$((2 * $2))_SILU${t}_SHX
           defs="-DK=$1 -DN=$((2 * $2)) -DEXPERTS=$3 -DSILU_EPI=1 -DSILU_SIG=1 -DSH_X=1 -DWGN=$wgn -DQ4_EXPERT_TABLE=$tb $E1" ;;
      aix) [ $3 = 256 ] || continue   # the l0 gate||up through the row table: Qwen4-35B-A3B's widths only
           wgn=32; [ $sh = q4m-tp ] && wgn=16
           name=pf_moe_q4gemm_K$1_N$((2 * $2))_SILU${t}_AIX
           defs="-DK=$1 -DN=$((2 * $2)) -DEXPERTS=$3 -DSILU_EPI=1 -DSILU_SIG=1 -DA_IDX=1 -DWGN=$wgn -DQ4_EXPERT_TABLE=$tb $E1" ;;
      gu) [ $tb = 0 ] && continue   # --moe-i8-against runs the _TBL binaries
          name=pf_moe_i8gu_K$1_N$((2 * $2))$t; grf=$6
          defs="-DPF_MOE_I8_GU=1 -DK=$1 -DN=$((2 * $2)) -DEXPERTS=$3 -DSILU_SIG=1 -DWGN=$4 -DWGR=$5 -DQ4_EXPERT_TABLE=$tb" ;;
      *) echo "KIND $KIND?"; exit 2 ;;
    esac
    ocloc compile -file "$FORM" -device bmg-g31 -output $name -output_no_suffix -out_dir "$OUT" -options \
      "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -Isrc/kernels $defs ${XDEFS:-} -cl-intel-$grf-GRF-per-thread" \
      > "$OUT/$name.log" 2>&1 || { cat "$OUT/$name.log"; exit 1; }
    ocloc disasm -file "$OUT/$name.bin" -device bmg-g31 -dump "$OUT/dis-$name" > /dev/null 2>&1
    a=$(ls "$OUT"/dis-$name/.text.*.asm)
    echo "$sh $name: $(grep -E 'grf_count|spill_size' "$OUT/dis-$name/.ze_info" | tr -s ' ' | tr '\n' ' ')store_block2d $(grep -c 'store_block2d' "$a"), load_block2d $(grep -c 'load_block2d' "$a"), sends $(grep -c 'send' "$a"), instructions $(grep -cE '^\s+(\(|[a-z])' "$a")" | tee -a "$LOG"
  done
  if [ "$KIND" = gu ]; then   # A the public binaries at this build's grid geometry, B the arm's gate||up
    g="1x$4x2x2"
    if [ "${SAME:-1}" = 1 ]; then
      "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --moe-i8-against build/kernels --same 1 \
        --rows "${ROWS:-2048,4096,8192}" --shapes $sh --b-geom $g 2>&1 | grep -E "bytes differ|FAIL|rror" | sed 's/^/identical: /' | tee -a "$LOG"
    fi
    "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 env B70_EXTRA_KERNELS=0 build/tests/qwen4exp_pf_glue_test --moe-i8-against build/kernels \
      --b-dir "$OUT" --rows "${ROWS:-2048,4096,8192}" --shapes $sh --a-geom $g --b-geom $g 2>&1 | grep -E "bytes differ|FAIL|rror" | tee -a "$LOG"
    continue
  fi
  if [ "${SAME:-1}" = 1 ]; then
    "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --form-against --same 1 \
      --rows "${ROWS:-2048,4096,8192}" --shapes $sh 2>&1 | grep -E "bytes differ|FAIL|rror|SKIP" | sed 's/^/identical: /' | tee -a "$LOG"
  fi
  "$GPU_LOCK" card "${CARD:-0}" -- timeout 300 build/tests/qwen4exp_pf_glue_test --form-against --b-dir "$OUT" \
    --rows "${ROWS:-2048,4096,8192}" --shapes $sh 2>&1 | grep -E "bytes differ|FAIL|rror|SKIP" | tee -a "$LOG"
done
