// Mixed int/float source probe: the down's per-group rescale acc = fma((float)t, s, acc) with t the DPAS's int32 sum.
// The compiler converts t with a mov (:f <- :d) before the mad; run_mt.sh edits the disassembly so the mad (or a mul)
// reads t as :d directly and checks the bytes against the host's fmaf.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mt_mad(global const int* t, global const float* s, global float* acc) {
  const size_t i = get_global_id(0);
  acc[i] = fma(convert_float(t[i]), s[i], acc[i]);
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void mt_mul(global const int* t, global const float* s, global float* acc) {
  const size_t i = get_global_id(0);
  acc[i] = convert_float(t[i]) * s[i];
}
