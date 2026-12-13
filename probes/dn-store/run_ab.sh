#!/usr/bin/env bash
# On the box: one b70-decode A/B of the prompt pass for a mode (warm-up from A, one A, one B, each its own load under
# the GPU lock), the greedy ids of the 4k prompt from each run's load compared, the pp rows printed. A is a tree built
# without kernels-extra, B one built with it.
#   ./run_ab.sh <A tree> <B tree> <q4m|q4m-tp|fn-tp> [log dir]
set -u
A=$1 B=$2 MODE=$3
OUT=${4:-$HOME/b70/logs/dn-store}/ab-$MODE
mkdir -p "$OUT"
FLAGS="--bench --prefill-length 4096,32768 --tg 64 --max-len 33280 --prefill-backend l0-int8 --kv-cache int8"
case $MODE in
  q4m) M="urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1"; LOCK="card 0" ;;
  q4m-tp) M="urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel tp"; LOCK=box ;;
  fn-tp) M="urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ --parallel tp --n-gram-location ssd --weights-cache $HOME/b70/cache/weights"
         LOCK=box ;;
esac
run() {   # tree name extra-flags
  (cd "$1" && tools/gpu_lock.sh $LOCK -- timeout 300 build/src/cli/b70-decode $M $FLAGS $3) > "$OUT/$2.out" 2> "$OUT/$2.err"
  echo "$2 ($1, exit $?): extra forms $(ls "$1"/build/kernels | grep -c '^extra_.*\.bin$')"
  grep '^|' "$OUT/$2.out" | grep -E 'pp' | sed 's/^/  /'
}
run "$A" warm ""
run "$A" A "--ids tests/golden/prompts/q4exp_4k.ids --n 64"
run "$B" B "--ids tests/golden/prompts/q4exp_4k.ids --n 64"
grep -v '^|' "$OUT/A.out" > "$OUT/A.ids"; grep -v '^|' "$OUT/B.out" > "$OUT/B.ids"
echo "ids: $(wc -w < "$OUT/A.ids") words; $(cmp -s "$OUT/A.ids" "$OUT/B.ids" && echo equal || echo DIFFER)"
