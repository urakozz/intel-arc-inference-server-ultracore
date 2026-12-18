// pf_moe_q4gemm_x3, private form of the engine's pf_moe_q4gemm_*_X3 variants (src/kernels/prefill/pf_moe_q4gemm.cl
// EXP_BITS 3 on the plan NODB 1, PF_A 1, AK16 1: an int3 layer's `l0` prompt-pass expert GEMMs on a tp card, the
// gate||up _SHX and the down, direct and _TBL). Same entry, arguments, launch grid, work-group and every output byte;
// what differs:
//
// - The weight tiles are prefetched into L1 PF_W groups ahead, a lane's 64-byte line of a tile, at the item's own
//   tile stride: a routed item's int3 tile is 416 bytes, lanes 0-6 (the last line at word 96), the shared expert's
//   int4 tile 544 bytes, lanes 0-8. The public _X3 variants are built without the int4 plan's prefetch (its stride is
//   the int4 tile's).
// The rest is the public source at these defines: the same words, the same DPAS chain, the same epilogues.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(EXP_BITS) || EXP_BITS != 3 || !defined(NODB) || \
    !defined(PF_A) || !defined(AK16) || defined(PF_W) || defined(WFMT) || defined(MS) || defined(A_IDX) ||     \
    defined(COMBINE_TP) || defined(OUT_BF16_LANES) || defined(Q4_CVT) || defined(NA)
#error "pf_moe_q4gemm_x3 (private form): an _X3 variant's defines (NODB, PF_A, AK16; no PF_W)"
#endif
#ifndef SILU_EPI
#define SILU_EPI 0
#endif
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#ifndef SH_X
#define SH_X 0
#endif
#ifndef NB
#define NB 2
#endif
#ifndef WGN
#define WGN 8
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#if SILU_EPI != SILU_SIG || SILU_EPI != SH_X
#error "pf_moe_q4gemm_x3 (private form): the gate||up is _SHX with the SiLU table, the down has neither"
#endif
#define PF_W 2          /* the weight tiles prefetched into L1 this many groups ahead, as the int4 plan */
#define NA 8
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136                /* an int4 tile: 128 u32 of nibbles + 8 u32 of f16 scales */
#define TILE3_U32 104               /* an int3 tile: the 2-bit plane's 64 u32, the 1-bit plane's 32, the scales' 8 */
#define TILE3_SCALES 96
#define R (8 * NA)
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * G * TILE3_U32)
#if N % WG_N != 0 || K % GROUP != 0 || (SILU_EPI && NB % 2)
#error "pf_moe_q4gemm_x3 (private form): N whole work-group blocks, K whole 64-k groups, the SiLU epilogue's atom pairs"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

// q4_exp3.h's load_tile3, verbatim: layout 1's 8 nibble words (code + 4) of the lane from an int3 tile's planes.
inline void load_tile3(const __global uint* restrict tile, uint* wv) {
  const uint4 p = intel_sub_group_block_read4(tile);        // the 2-bit plane: words 0..3 of the lane
  const uint2 q = intel_sub_group_block_read2(tile + 64);   // the 1-bit plane: words 4..5
  wv[0] = (p.s0 & 0x33333333u) + 0x44444444u + ((q.s0 & 0x11111111u) << 2);
  wv[1] = ((p.s0 >> 2) & 0x33333333u) + 0x44444444u + (((q.s0 >> 1) & 0x11111111u) << 2);
  wv[2] = (p.s1 & 0x33333333u) + 0x44444444u + (((q.s0 >> 2) & 0x11111111u) << 2);
  wv[3] = ((p.s1 >> 2) & 0x33333333u) + 0x44444444u + (((q.s0 >> 3) & 0x11111111u) << 2);
  wv[4] = (p.s2 & 0x33333333u) + 0x44444444u + ((q.s1 & 0x11111111u) << 2);
  wv[5] = ((p.s2 >> 2) & 0x33333333u) + 0x44444444u + (((q.s1 >> 1) & 0x11111111u) << 2);
  wv[6] = (p.s3 & 0x33333333u) + 0x44444444u + (((q.s1 >> 2) & 0x11111111u) << 2);
  wv[7] = ((p.s3 >> 2) & 0x33333333u) + 0x44444444u + (((q.s1 >> 3) & 0x11111111u) << 2);
}
// pf_moe_q4gemm.cl's q4_n3 / q4_n4 / q4_word / q4_half (Q4_CVT 1), verbatim.
inline float q4_n3(uint v, float4 k) { return fma(as_float((v & 0x0000F000u) | 0x4B000000u), k.s0, k.s1); }
inline float q4_n4(uint v, float4 k) { return fma(as_float((v & 0x000F0000u) | 0x4B000000u), k.s2, k.s3); }
inline float8 q4_word(uint w, float4 k) {
  const uint l12 = w << 12, l4 = w << 4, r4 = w >> 4, r12 = w >> 12;
  return (float8)(q4_n3(l12, k), q4_n4(l12, k), q4_n3(l4, k), q4_n3(w, k), q4_n4(w, k), q4_n4(r4, k), q4_n3(r12, k),
                  q4_n4(r12, k));
}
inline int8 q4_half(uint w0, uint w1, float scale) {
  const float4 k = (float4)(scale * 0x1p-12f, -2056.0f * scale, scale * 0x1p-16f, -136.0f * scale);
  return as_int8(intel_convert_bfloat1616_as_ushort16((float16)(q4_word(w0, k), q4_word(w1, k))));
}

__attribute__((reqd_work_group_size(SG * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_q4gemm(__global const uint* restrict items, __global const ushort* restrict A,
                            __global const uint* restrict W, __global const uint* restrict W_sh,
                            __global ushort* restrict out
#if SH_X
                            , __global const ushort* restrict XC, __global const uint* restrict hdr
#endif
#if SILU_SIG
                            , __global const ushort* restrict sig
#endif
                            ) {
  const uint it = get_group_id(1);
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;   // uniform; no barrier below
  if (e != EXPERTS && W == 0) return;   // no W: the shared block's items only
  const uint row0 = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = get_sub_group_id();
  const uint nb = get_group_id(0) * WG_N + CN * s;    // this sub-group's first column
  const uint mb = row0;                               // its first row (one sub-group a column block)
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  __global const ushort* restrict Ab = A + (size_t)mb * K;
#if SH_X
  if (e == EXPERTS) Ab = XC + (size_t)(mb - hdr[1]) * K;
#endif
  const int a_w = K * 2, a_p = K * 2;
  // a 64-row sub-group over a 32-row item (an expert's odd last tile) runs its first 32 rows' DPAS only - uniform
  // across the work-group; the rows it skips are past the item and never stored.
  const bool full = rows >= 64u;

  float8 acc[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);

  uint wq[NB][8];
  float sc[NB];
// a routed item's int3 tile (uniform across the work-group: one expert an item), the shared expert's int4 one
#define LOAD_GROUP(gg, WQ, SC)                                                                     \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    if (e == EXPERTS) {                                                                            \
      __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32; \
      const uint8 v = intel_sub_group_block_read8(tl);                                             \
      WQ[b][0] = v.s0; WQ[b][1] = v.s1; WQ[b][2] = v.s2; WQ[b][3] = v.s3;                          \
      WQ[b][4] = v.s4; WQ[b][5] = v.s5; WQ[b][6] = v.s6; WQ[b][7] = v.s7;                          \
      SC[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));   \
    } else {                                                                                       \
      __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE3_U32; \
      load_tile3(tl, WQ[b]);                                                                       \
      SC[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + TILE3_SCALES))); \
    }                                                                                              \
  }
  // The prefetch: group g's tile of column block 0 at pw, column block b's G tiles on, the item's tile stride tw
  // (uniform across the work-group); a lane takes its 64-byte line, lanes past the tile's last line that line.
  const uint tw = e == EXPERTS ? TILE_U32 : TILE3_U32;
  const uint pf_off = 16u * min(get_sub_group_local_id(), (tw - 1u) / 16u);
  __global const uint* pw = Wb + (size_t)(nb / 16u) * G * tw;
#define PREFETCH_GROUP(d)                                                                            \
  _Pragma("unroll") for (int b = 0; b < NB; ++b)                                                     \
    __builtin_IB_lsc_prefetch_global_uint(pw + ((size_t)b * G + (d)) * tw + pf_off, 0, LSC_LDCC_L1C_L3C);
  for (uint d = 1; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
  for (uint g = 0; g < G; ++g, pw += tw) {
    if (g + PF_W < G) { PREFETCH_GROUP(PF_W) }
    LOAD_GROUP(g, wq, sc)
#pragma unroll
    for (int h = 0; h < 2; ++h) {   // the group's two 32-k tiles, in k order
      const uint k0 = g * GROUP + (uint)h * 32u;
      if (k0 + 32u < K) {   // the next 32-k step's A
#pragma unroll
        for (int r = 0; r < NA / 4; ++r)
          if (r == 0 || full)
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)(Ab + (size_t)(32 * r) * K + k0 + 32u),
                                                           a_w - (int)(2u * k0) - 64, 32, a_p, (int2)(0, 0));
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        short8 af[NA];
        ushort afrag[NA / 4][32];   // this k16 half's A: 32 rows x 16 k a block (x 16 ks: the surface stays >= 64 B)
#pragma unroll
        for (int r = 0; r < NA / 4; ++r)
          if (r == 0 || full)
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)(Ab + (size_t)(32 * r) * K + k0),
                                                       a_w - (int)(2u * k0), 32, a_p, (int2)(16 * ks, 0), afrag[r]);
#pragma unroll
        for (int a = 0; a < NA; ++a) af[a] = as_short8(vload8(0, afrag[a / 4] + (uint)(8 * (a % 4))));
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const int8 bv = q4_half(wq[b][4 * h + 2 * ks], wq[b][4 * h + 2 * ks + 1], sc[b]);
#pragma unroll
          for (int a = 0; a < NA; ++a)
            if (a < 4 || full) acc[a][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(af[a], bv, acc[a][b]);
        }
      }
    }
  }
#undef LOAD_GROUP
#undef PREFETCH_GROUP

  // The surface ends at the item's last row: a 64-row sub-group over a 32-row item writes only its first half.
  const int live_rows = min((int)R, (int)rows);
#if SILU_EPI
  __global ushort* restrict X = out + (size_t)mb * (N / 2);
  const int x_w = N, x_h = live_rows, x_p = N;
#define PF_SILU_ROW(r)                                             \
  do {                                                             \
    const ushort g_b = rne_bf16(gv.s##r), u_b = rne_bf16(uv.s##r); \
    const ushort s_b = sig[g_b];                                   \
    xv[r] = rne_bf16(bf16f(s_b) * bf16f(u_b));                     \
  } while (0)
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      const uint ng = nb + 32u * (uint)p;
      ushort xv[8];
      PF_SILU_ROW(0); PF_SILU_ROW(1); PF_SILU_ROW(2); PF_SILU_ROW(3);
      PF_SILU_ROW(4); PF_SILU_ROW(5); PF_SILU_ROW(6); PF_SILU_ROW(7);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, x_w, x_h, x_p, (int2)((int)(ng >> 1), 8 * a), xv);
    }
#undef PF_SILU_ROW
#else
  __global ushort* restrict Y = out + (size_t)mb * N;
  const int y_w = N * 2, y_h = live_rows, y_p = N * 2;
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const float8 v = acc[a][b];
      ushort yv[8];
      yv[0] = rne_bf16(v.s0); yv[1] = rne_bf16(v.s1); yv[2] = rne_bf16(v.s2); yv[3] = rne_bf16(v.s3);
      yv[4] = rne_bf16(v.s4); yv[5] = rne_bf16(v.s5); yv[6] = rne_bf16(v.s6); yv[7] = rne_bf16(v.s7);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, y_w, y_h, y_p,
                                                 (int2)((int)(nb + 16u * (uint)b), 8 * a), yv);
    }
#endif
}
