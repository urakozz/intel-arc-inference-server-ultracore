#!/usr/bin/env bash
# On the box, from this folder: mt.cl built and disassembled, then three binaries re-assembled from the dump (ocloc
# asm): the dump as it is (the round trip's control), the mad reading t as :d (its mov :f <- :d a sync.nop keeping the
# load's wait), the mul reading t as :d; each run on card CARD (0) under the GPU lock against the host's fmaf / product.
#   GPU_LOCK=<tools/gpu_lock.sh>  OUT=<dir>  CARD=<n>  ./run_mt.sh
set -u
GPU_LOCK=${GPU_LOCK:-$HOME/b70-inference-server/tools/gpu_lock.sh}
OUT=${OUT:-$HOME/b70/scratch/dn-lowlevel/mt}/run-$(date +%H%M%S)
mkdir -p "$OUT"
g++ -O1 -o "$OUT/mt_host" mt_host.cc -lze_loader || exit 1
ocloc compile -file mt.cl -device bmg-g31 -output mt -output_no_suffix -out_dir "$OUT" -options "-cl-std=CL3.0" > "$OUT/build.log" 2>&1 || { cat "$OUT/build.log"; exit 1; }
ocloc disasm -file "$OUT/mt.bin" -device bmg-g31 -dump "$OUT/dis" > /dev/null
cp -r "$OUT/dis" "$OUT/dis_mad"
cp -r "$OUT/dis" "$OUT/dis_mul"
# "mov rA:f rB:d {$n.dst}" -> "sync.nop null {$n.dst}", and the mad's / mul's rA:f source -> rB:d
edit() {   # file
  perl -0pi -e '
    if (/^\s+mov \(16\|M0\)\s+(r\d+)\.0<1>:f\s+(r\d+)\.0<1;1,0>:d\s+\{(\$\d+\.dst)\}\n/m) {
      my ($a, $b, $w) = ($1, $2, $3);
      s/^\s+mov \(16\|M0\)\s+$a\.0<1>:f\s+$b\.0<1;1,0>:d\s+\{\$\d+\.dst\}\n/        sync.nop                             null                             {$w}\n/m;
      if ($ENV{OP} eq "mad") { s/(mad \(16\|M0\).*)$a\.0<1>:f(\s+)\{Compacted,\@1,/$1$b.0<1>:d$2\{/; }
      else { s/(mul \(16\|M0\).*)$a\.0<1;1,0>:f(\s+)\{Compacted,\@1,/$1$b.0<1;1,0>:d$2\{/; }
    }' "$1"
}
OP=mad edit "$OUT/dis_mad/.text.mt_mad.asm"
OP=mul edit "$OUT/dis_mul/.text.mt_mul.asm"
grep -hE "sync.nop|^\s+mad \(16|^\s+mul \(16" "$OUT/dis_mad/.text.mt_mad.asm" "$OUT/dis_mul/.text.mt_mul.asm"
for v in dis dis_mad dis_mul; do
  # ocloc asm writes -file inside the dump folder
  ocloc asm -file a.bin -dump "$OUT/$v" -device bmg-g31 > "$OUT/$v.asm.log" 2>&1
  [ -s "$OUT/$v/a.bin" ] || { echo "$v: ocloc asm refused"; cat "$OUT/$v.asm.log"; continue; }
  mv "$OUT/$v/a.bin" "$OUT/$v.bin"
  # the re-assembled instructions, as the hardware gets them
  ocloc disasm -file "$OUT/$v.bin" -device bmg-g31 -dump "$OUT/re_$v" > /dev/null 2>&1
  echo "$v re-assembled:"; grep -hE "^\s+(mad|mul) \(16" "$OUT/re_$v/.text.mt_mad.asm" "$OUT/re_$v/.text.mt_mul.asm"
done
"$GPU_LOCK" card "${CARD:-0}" -- timeout 60 "$OUT/mt_host" "$OUT/dis.bin" mt_mad
"$GPU_LOCK" card "${CARD:-0}" -- timeout 60 "$OUT/mt_host" "$OUT/dis.bin" mt_mul
[ -f "$OUT/dis_mad.bin" ] && "$GPU_LOCK" card "${CARD:-0}" -- timeout 60 "$OUT/mt_host" "$OUT/dis_mad.bin" mt_mad
[ -f "$OUT/dis_mul.bin" ] && "$GPU_LOCK" card "${CARD:-0}" -- timeout 60 "$OUT/mt_host" "$OUT/dis_mul.bin" mt_mul
