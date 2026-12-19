#!/usr/bin/env bash
# On the box, from an engine tree that holds this repository at kernels-extra/ (tools/box.sh sync): the
# hardware-rounding shadow forms of hw_round.list, built, checked and timed, with a keep / drop table at the end.
#
#   kernels-extra/hw-round/run_hw_round.sh [step...]      no step: build check spills bytes bench table
#     build    configure, then the targets hw_round_forms (every shadow form and its public binary) and hw_round_tests
#              (the kernel tests that load one), under the build lock
#     check    hw_round_check.cl on the card: the hardware rounding against the public statements, all 2^32 patterns
#     spills   spill size and GRF count of every shadow form beside its public binary (ocloc disasm), and the forms
#              whose code is the public binary's (a variant that compiles no rounding call)
#     bytes    the tests of every listed source through ctest with the shadow forms loaded; a failing test again
#              with B70_EXTRA_KERNELS=0, and with one source's shadow forms alone to name the source
#     bench    each `bench` line of hw_round.list in pairs: B70_EXTRA_KERNELS=0 (A) against that source's shadow
#              forms alone (B), A B / B A after a warm-up, and A against A as the identical-binary row
#     table    keep_drop.tsv from the steps' results
#     restore  put back the binaries an interrupted run left hidden (bench and bytes hide the other sources' forms
#              in <kernel dir>/.hw_round_off while they run one source alone)
#   ONLY=<regex>   the sources (hw_round.list paths) to work on        CARD=0     the card of the GPU lock
#   LOCK="box"     the lock's target in place of "card $CARD" (the two-card tests skip on one card)
#   PAIRS=5        A / B pairs a bench line (15 for a result near 1.00)  SAME=0   no identical-binary row
#   TESTS_ALL=1    every test that depends on a shadowed variant, model tests included (default: kernel tests)
#   OUT=<dir>      results (default $B70_DATA/logs/hw-round/<time>); a later run of single steps names the same OUT
# Every GPU command runs alone under tools/gpu_lock.sh. Nothing is deleted.
set -u
export B70_DATA=${B70_DATA:-$HOME/b70}
TREE=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$TREE" || exit 2
HWR=kernels-extra/hw-round
BUILD=${BUILD_DIR:-build}
KDIR=$BUILD/kernels
OFF=$KDIR/.hw_round_off
OUT=${OUT:-$B70_DATA/logs/hw-round/$(date +%Y%m%d-%H%M%S)}
CARD=${CARD:-0}
LOCK=${LOCK:-card $CARD}
PAIRS=${PAIRS:-5}
ONLY=${ONLY:-.}
GPU_LOCK=${GPU_LOCK:-tools/gpu_lock.sh}
[ -f "$HWR/hw_round.list" ] || { echo "run from an engine tree with $HWR (tools/box.sh sync)"; exit 2; }
mkdir -p "$OUT"
echo "results: $OUT"

sources() { awk '$1 == "source" { print $2 }' "$HWR/hw_round.list" | grep -E -- "$ONLY"; }
gpu() { "$GPU_LOCK" $LOCK -- "$@"; }   # one GPU command under the lock

# hide every extra form but SRC's ("" hides none, "-" hides all); restore puts them back
restore() {
  [ -d "$OFF" ] || return 0
  find "$OFF" -name 'extra_*.bin' -exec mv {} "$KDIR/" \;
  rmdir "$OFF" 2>/dev/null
}
hide_except() {
  restore
  mkdir -p "$OFF"
  awk -v s="$1" '$2 == s { print "extra_" $1 ".bin" }' "$KDIR/hw_round_forms.txt" | sort > "$OUT/.keep"
  (cd "$KDIR" && ls | grep -E '^extra_.*\.bin$' | sort | comm -23 - "$OUT/.keep" | xargs -r mv -t .hw_round_off/)
}
trap restore EXIT
trap 'restore; exit 130' INT TERM

step_build() {
  mkdir -p "$B70_DATA/locks"
  (
    exec 8> "$B70_DATA/locks/build.lock"
    flock 8
    cmake -S . -B "$BUILD" > "$OUT/configure.log" 2>&1 || { tail -20 "$OUT/configure.log"; exit 1; }
    grep -E '^-- hw-round' "$OUT/configure.log"
    cmake --build "$BUILD" --target hw_round_forms hw_round_tests > "$OUT/build.log" 2>&1 || { grep -B2 -A12 -E 'FAILED|rror' "$OUT/build.log" | head -80; exit 1; }
  ) || { echo "build: FAILED ($OUT/build.log)"; return 1; }
  echo "build: $(wc -l < "$KDIR/hw_round_forms.txt") shadow forms, $(grep -c . "$KDIR/extra_forms.txt") extra forms in all"
}

step_check() {
  ocloc compile -file "$HWR/hw_round_check.cl" -device bmg-g31 -output hw_round_check -output_no_suffix -out_dir "$OUT" \
    -options "-cl-std=CL3.0 -Isrc/kernels -I$HWR" > "$OUT/check_build.log" 2>&1 || { cat "$OUT/check_build.log"; return 1; }
  g++ -O1 -o "$OUT/hw_round_check_host" "$HWR/hw_round_check_host.cc" -lze_loader || return 1
  gpu timeout 600 "$OUT/hw_round_check_host" "$OUT/hw_round_check.bin" | tee "$OUT/check.log"
}

# "<max spill_size> <max grf_count>" of a binary
ze_info() {
  local d="$OUT/dis/$1"
  mkdir -p "$d"
  ocloc disasm -file "$KDIR/$1.bin" -device bmg-g31 -dump "$d" > /dev/null 2>&1
  awk '/spill_size/ { if ($NF + 0 > s) s = $NF + 0 } /grf_count/ { if ($NF + 0 > g) g = $NF + 0 } END { print s + 0, g + 0 }' "$d/.ze_info" 2>/dev/null
}
step_spills() {
  export -f ze_info; export OUT KDIR
  sources > "$OUT/.sources"
  awk 'NR == FNR { want[$1] = 1; next } ($2 in want)' "$OUT/.sources" "$KDIR/hw_round_forms.txt" |
    xargs -r -P "${JOBS:-16}" -L 1 bash -c 'p=$(ze_info "$0"); x=$(ze_info "extra_$0"); c=differs
      cat "$OUT/dis/$0"/.text.*.asm | cmp -s - <(cat "$OUT/dis/extra_$0"/.text.*.asm) && c=same; echo "$1 $0 $p $x $c"' > "$OUT/spills.txt"
  # source variant public-spill public-grf shadow-spill shadow-grf code (same: the form is the public code again, no
  # rounding call compiled in that variant - narrow the list's only= / skip=)
  awk '{ n[$1]++; if ($5 != $3) { d[$1]++; print "spill differs: " $0 } if ($5 > 0) s[$1]++
         if ($7 == "same") { c[$1]++; print "same code: " $0 } }
       END { for (k in n) printf "spills %s: %d forms, %d with a spill, %d differ from the public binary, %d are the public code\n",
                                 k, n[k], s[k] + 0, d[k] + 0, c[k] + 0 }' \
    "$OUT/spills.txt" | sort | tee "$OUT/spills.log" | grep -Ev '^(spill differs|same code)' || true
  echo "spills: $(grep -c '^spill differs' "$OUT/spills.log") forms differ, $(grep -c '^same code' "$OUT/spills.log") are the public code ($OUT/spills.log)"
}

# source -> its test executables: hw_round_tests.txt (the kernel tests, or all with TESTS_ALL=1) and the list's `test` lines
tests_of() {
  {
    awk -v s="$1" -v all="${TESTS_ALL:-0}" '$1 == s && (all == 1 || $3 ~ /^(kernels|prefill|vision)\//) { print $2 }' "$KDIR/hw_round_tests.txt" 2>/dev/null
    awk -v s="$1" '$1 == "source" { on = ($2 == s) } on && $1 == "test" { print $2 }' "$HWR/hw_round.list"
  } | sort -u
}
# the ctest names whose command is one of the executables on stdin, as one -R regex
ctest_regex() {
  ctest --test-dir "$BUILD" --show-only=json-v1 2>/dev/null > "$OUT/ctest.json"
  python3 -c '
import json, os, sys
want = set(sys.stdin.read().split())
names = [t["name"] for t in json.load(open(sys.argv[1]))["tests"]   # the executable, or a launcher then it
         if want & {os.path.basename(c) for c in t.get("command", [])[:2]}]
print("^(" + "|".join(sorted(names)) + ")$" if names else "")' "$OUT/ctest.json"
}
# ctest log -> "<test> pass|fail|skip"
ctest_results() {
  sed -nE 's/^ *[0-9]+\/[0-9]+ Test +#[0-9]+: +([^ ]+) \.+[ *]*(Passed|Failed|Not Run|Skipped|Timeout|Exception|Subprocess aborted|SEGFAULT).*/\1 \2/p' "$1" |
    awk '{ r = ($2 == "Passed") ? "pass" : ($2 == "Skipped" || $2 == "Not") ? "skip" : "fail"; print $1, r }'
}
step_bytes() {
  restore
  : > "$OUT/bytes.txt"   # source test result [note]
  sources | while read -r s; do tests_of "$s" | sed "s|^|$s |"; done > "$OUT/source_tests.txt"
  local rx
  rx=$(awk '{ print $2 }' "$OUT/source_tests.txt" | sort -u | ctest_regex)
  [ -n "$rx" ] || { echo "bytes: no ctest runs a listed source's test (build first)"; return 1; }
  gpu ctest --test-dir "$BUILD" -R "$rx" --timeout 1800 --output-on-failure > "$OUT/bytes_forms.log" 2>&1
  ctest_results "$OUT/bytes_forms.log" > "$OUT/bytes_forms.txt"
  python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
exe = {t["name"]: {os.path.basename(c) for c in t["command"][:2]} for t in json.load(open(out + "/ctest.json"))["tests"] if t.get("command")}
res = dict(l.split() for l in open(out + "/bytes_forms.txt"))
with open(out + "/bytes.txt", "w") as f:
    for l in open(out + "/source_tests.txt"):
        s, e = l.split()
        for t, r in sorted(res.items()):
            if e in exe.get(t, ()):
                f.write(f"{s} {t} {r}\n")
PY
  # a failing test: the public binaries alone, then each of its sources' shadow forms alone
  awk '$2 == "fail" { print $1 }' "$OUT/bytes_forms.txt" | while read -r t; do
    gpu env B70_EXTRA_KERNELS=0 ctest --test-dir "$BUILD" -R "^$t\$" --timeout 1800 --output-on-failure > "$OUT/bytes_public_$t.log" 2>&1
    if ctest_results "$OUT/bytes_public_$t.log" | grep -q ' fail$'; then
      sed -i -E "s/^([^ ]+ $t) fail\$/\1 public-fails/" "$OUT/bytes.txt"
      echo "bytes: $t fails on the public binaries too"
      continue
    fi
    awk -v t="$t" '$2 == t { print $1 }' "$OUT/bytes.txt" | while read -r s; do
      hide_except "$s"
      gpu ctest --test-dir "$BUILD" -R "^$t\$" --timeout 1800 --output-on-failure > "$OUT/bytes_${t}_$(echo "$s" | tr '/.' '__').log" 2>&1
      r=$(ctest_results "$OUT/bytes_${t}_$(echo "$s" | tr '/.' '__').log" | awk '{ print $2 }')
      restore
      # alone it passes: another source's form (or a hand-written one) breaks this test, not this source's
      [ "$r" = pass ] && sed -i -E "s|^($s $t) fail\$|\1 pass-alone|" "$OUT/bytes.txt"
      echo "bytes: $t with $s alone: ${r:-?}"
    done
  done
  awk '{ n[$1 " " $3]++ } END { for (k in n) print "bytes " k ": " n[k] }' "$OUT/bytes.txt" | sort | tee "$OUT/bytes.log"
}

step_bench() {
  : > "$OUT/bench.txt"   # source<TAB>command<TAB>values<TAB>B/A geomean<TAB>min<TAB>max<TAB>identical geomean
  local i=0
  awk '$1 == "source" { s = $2 } $1 == "bench" { sub(/^bench +/, ""); print s "\t" $0 }' "$HWR/hw_round.list" |
    grep -E -- "^[^	]*($ONLY)" | while IFS=$'\t' read -r s cmd; do
    i=$((i + 1))
    local d="$OUT/bench/$i"
    mkdir -p "$d"
    printf '%s\t%s\n' "$s" "$cmd" > "$d/what"
    hide_except "$s"
    run() { gpu timeout 900 env B70_EXTRA_KERNELS="$1" $cmd > "$2" 2>&1 < /dev/null; }
    run 1 "$d/warm"
    for p in $(seq 1 "$PAIRS"); do
      if [ $((p % 2)) = 1 ]; then run 0 "$d/a$p"; run 1 "$d/b$p"; else run 1 "$d/b$p"; run 0 "$d/a$p"; fi
      [ "${SAME:-1}" = 1 ] && { run 0 "$d/s$p"; run 0 "$d/t$p"; }
    done
    restore
    python3 - "$d" "$s" "$cmd" >> "$OUT/bench.txt" <<'PY'
import glob, math, re, statistics, sys
d, src, cmd = sys.argv[1:4]
num = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:us|ms|ns|s)\b")
digits = re.compile(r"\d+(?:\.\d+)?")
def times(path):   # {(line skeleton, its occurrence): [the line's time values]}
    out, seen = {}, {}
    for line in open(path, errors="replace"):
        vals = [float(m.group(1)) for m in num.finditer(line)]
        if not vals:
            continue
        key = digits.sub("#", line.strip())
        seen[key] = seen.get(key, 0) + 1
        out[(key, seen[key])] = vals
    return out
def ratios(x, y):   # medians over the runs, y / x a time value
    xs, ys = [times(p) for p in sorted(glob.glob(f"{d}/{x}*"))], [times(p) for p in sorted(glob.glob(f"{d}/{y}*"))]
    if not xs or not ys:
        return []
    r = []
    for key in xs[0]:
        if not all(key in t and len(t[key]) == len(xs[0][key]) for t in xs + ys):
            continue
        for i in range(len(xs[0][key])):
            a, b = statistics.median(t[key][i] for t in xs), statistics.median(t[key][i] for t in ys)
            if a > 0 and b > 0:
                r.append((b / a, key[0], a, b))
    return r
gm = lambda r: math.exp(sum(math.log(v[0]) for v in r) / len(r)) if r else float("nan")
ab, same = ratios("a", "b"), ratios("s", "t")
with open(f"{d}/lines.txt", "w") as f:
    for v in sorted(ab):
        f.write(f"{v[0]:.3f}\t{v[2]:g}\t{v[3]:g}\t{v[1]}\n")
lo, hi = (min(v[0] for v in ab), max(v[0] for v in ab)) if ab else (float("nan"),) * 2
print(f"{src}\t{cmd}\t{len(ab)}\t{gm(ab):.3f}\t{lo:.3f}\t{hi:.3f}\t{gm(same):.3f}")
PY
    tail -1 "$OUT/bench.txt"
  done
  echo "bench: per-line ratios in $OUT/bench/<n>/lines.txt (B/A, A, B, the line)"
}

step_table() {
  sources > "$OUT/.sources"
  python3 - "$OUT" "$KDIR" > "$OUT/keep_drop.tsv" <<'PY'
import collections, math, os, sys
out, kdir = sys.argv[1:3]
def rows(name, sep=None):
    p = os.path.join(out, name)
    return [l.rstrip("\n").split(sep) for l in open(p)] if os.path.exists(p) else []
forms = collections.Counter(l.split()[1] for l in open(os.path.join(kdir, "hw_round_forms.txt")))
spill = collections.Counter(r[0] for r in rows("spills.txt") if len(r) >= 6 and r[4] != r[2])
same_code = collections.Counter(r[0] for r in rows("spills.txt") if len(r) >= 7 and r[6] == "same")
tests = collections.defaultdict(collections.Counter)
for r in rows("bytes.txt"):
    tests[r[0]][r[2]] += 1
bench = collections.defaultdict(list)
for r in rows("bench.txt", "\t"):
    if r[2] != "0":
        bench[r[0]].append((float(r[3]), float(r[6])))
print("source\tforms\tpublic code\tspill differs\ttests pass / fail / skip\tbytes\tbench lines\tB/A\tidentical\tverdict")
for (s,) in rows(".sources"):
    t = tests[s]
    bytes_ = "FAIL" if t["fail"] else "equal" if t["pass"] + t["pass-alone"] else "not run"
    b = bench[s]
    ratio = math.exp(sum(math.log(x[0]) for x in b) / len(b)) if b else float("nan")
    same = [x[1] for x in b if x[1] == x[1]]
    noise = max((abs(x - 1) for x in same), default=float("nan"))
    if bytes_ == "FAIL":
        verdict = "drop: bytes differ"
    elif bytes_ == "not run":
        verdict = "open: no test ran (skipped: data, or the two-card lock)"
    elif not b:
        verdict = "open: bytes equal, no kernel bench - time it through the model"
    elif noise == noise and noise > 0.01:
        verdict = "open: the identical row is off by more than 1 %, bench again"
    elif ratio < 0.995:
        verdict = "keep"
    else:
        verdict = "drop: no win"
    print(f"{s}\t{forms[s]}\t{same_code[s]}\t{spill[s]}\t{t['pass'] + t['pass-alone']} / {t['fail']} / {t['skip']}\t{bytes_}\t{len(b)}\t"
          f"{ratio:.3f}\t{'-' if noise != noise else f'{1 + noise:.3f}'}\t{verdict}")
PY
  column -t -s $'\t' "$OUT/keep_drop.tsv"
  echo "table: $OUT/keep_drop.tsv (B/A: the geometric mean over every time value the bench lines print; keep below 0.995)"
}

[ $# -gt 0 ] || set -- build check spills bytes bench table
for step in "$@"; do
  case $step in
    build | check | spills | bytes | bench | table) echo "== $step $(date '+%F %T')"; "step_$step" || echo "$step: failed" ;;
    restore) restore; echo "restored" ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
