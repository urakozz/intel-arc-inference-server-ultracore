// hw_round_check.cl - hw_round_bf16.h's four rounding functions against the public statements they replace, over
// all 2^32 fp32 bit patterns (hw_round_check_host.cc launches 65,536 work items; item g holds the 65,536 patterns
// whose high word is g, so an item is one sign, one exponent and the mantissa's top 7 bits).
// out[8 g ..]: 0 hwr_rne against bf16.h's rne_bf16, values that are not NaN; 1 hwr_rne8 against q4_hc.cl's rne8, not
// NaN; 2 hwr_f2bf against the drafters' f2bf, every pattern; 3 hwr_rbf against df_select.cl's rbf, every pattern (its
// float's bits); 4 the NaN patterns whose hwr_rne word differs from rne_bf16's (allowed); 5 the same for hwr_rne8;
// 6 the lowest pattern counted in 0..3 (0xFFFFFFFF: none); 7 the item's NaN patterns.
// 0..3 must be zero everywhere. Built with -I<engine>/src/kernels: bf16.h below is the public one.
#include "bf16.h"
#include "hw_round_bf16.h"

inline ushort8 sw_rne8(float8 f) {   // q4_hc.cl's rne8
  const uint8 u = as_uint8(f);
  return convert_ushort8((u + (((u >> 16) & 1u) + 0x7FFFu)) >> 16);
}
inline ushort sw_f2bf(float f) {   // the drafters' f2bf
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float sw_rbf(float f) {   // df_select.cl's rbf
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return f;
  return as_float(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
}

__kernel void hwr_check(__global uint* restrict out) {
  const uint g = (uint)get_global_id(0);
  uint c[8] = {0, 0, 0, 0, 0, 0, 0xFFFFFFFFu, 0};
  for (uint i = 0; i < 65536u; i += 8) {
    const uint8 u8 = (uint8)((g << 16) + i) + (uint8)(0, 1, 2, 3, 4, 5, 6, 7);
    ushort hv[8], sv[8];
    vstore8(hwr_rne8(as_float8(u8)), 0, hv);
    vstore8(sw_rne8(as_float8(u8)), 0, sv);
    for (uint j = 0; j < 8; ++j) {
      const uint u = (g << 16) + i + j;
      const float f = as_float(u);
      const uint nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
      const uint d1 = hwr_rne(f) != rne_bf16(f), d8 = hv[j] != sv[j];
      const uint df = hwr_f2bf(f) != sw_f2bf(f), dr = as_uint(hwr_rbf(f)) != as_uint(sw_rbf(f));
      c[0] += d1 & (nan ^ 1u);
      c[1] += d8 & (nan ^ 1u);
      c[2] += df;
      c[3] += dr;
      c[4] += d1 & nan;
      c[5] += d8 & nan;
      c[7] += nan;
      if (((d1 | d8) & (nan ^ 1u)) | df | dr) c[6] = min(c[6], u);
    }
  }
  for (uint k = 0; k < 8; ++k) out[8 * g + k] = c[k];
}
