// pf_moe_i8_dn, software-pipelined (a probe: it loses, see the commit): a form of the engine's pf_moe_i8dn_* variants (src/kernels/prefill/
// pf_moe_i8.cl's down over int8 h). Same entry, arguments, launch grid and output bytes; the work-group's shape
// differs (the host reads the binary's required size).
//
// Each sub-group is 32 rows (an item's half) x 32 columns: 64 accumulator GRF, so a 256-GRF thread holds a whole
// group's int32 sums (8 atoms x 8 GRF) beside them. Group g + 1's DPAS write their sums while group g's sums are
// rescaled: every atom's fma(convert(t_g), row scale x column scale, acc) waits on a DPAS issued a group earlier,
// not on the one just issued. Every accumulator takes the public kernel's fp32 operations in the same order (group
// by group), so the bytes are its.
//
// The variant's defines: K, N, EXPERTS, Q4_EXPERT_TABLE, WGM (items a work-group), and NB x WGN the variant's
// columns a work-group (16 NB WGN); this form spreads them over WGN_F = NB WGN / 2 column sub-groups of 32.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(PF_MOE_I8_DN)
#error "pf_moe_i8_dn_pipe: the down variant's defines"
#endif
#ifndef NB
#define NB 2
#endif
#ifndef WGN
#define WGN 8
#endif
#ifndef WGM
#define WGM 1
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#ifndef PF_W
#define PF_W 2
#endif
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * G * TILE_U32)
#define WG_N (16 * NB * WGN)      /* the variant's columns a work-group (its launch grid) */
#define WGN_F (WG_N / 32)         /* this form's column sub-groups */
#define FB 2                      /* 16-column blocks a sub-group */
#define NAH 4                     /* 8-row blocks a sub-group (32 rows) */
#if N % WG_N != 0 || K % GROUP != 0 || WG_N % 32 != 0 || G < 2
#error "pf_moe_i8_dn_pipe: whole 32-column sub-groups, whole 64-k groups, two groups or more"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);
ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

// group gg's tiles and column scales (the public LOAD_GROUP)
#define PIPE_LOAD(wt, bw, sc)                                                                        \
  _Pragma("unroll") for (int b = 0; b < FB; ++b) {                                                   \
    __global const uint* tl = (wt) + (size_t)b * G * TILE_U32;                                       \
    const uint8 v = intel_sub_group_block_read8(tl);                                                 \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                                 \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                                 \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));       \
  }
#define PIPE_PREFETCH(wt)                                                                            \
  _Pragma("unroll") for (int b = 0; b < FB; ++b) __builtin_IB_lsc_prefetch_global_uint(              \
      (wt) + (size_t)b * G * TILE_U32 + pf_off, 0, LSC_LDCC_L1C_L3C);
// block a's two k32 halves of group gg, one 8-row message
#define PIPE_A(a, gg)                                                                                \
  __builtin_IB_subgroup_block_read_flat_u16_m8k16v2((long)(Ab + (size_t)(8 * (a)) * K), K - 1, 7, K - 1, \
                                                    (int2)((int)((gg) * GROUP / 2u), 0))

__attribute__((reqd_work_group_size(SG * WGM * 2 * WGN_F, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_dn(__global const uint* restrict items, __global const uchar* restrict A,
                           __global const float* restrict hs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict out) {
  const uint it0 = get_group_id(1) * WGM;
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint mg = s / (WGN_F * 2), rh = s / WGN_F % 2, ng = s % WGN_F;   // item, row half, column sub-group
  const uint it = it0 + mg;
  const uint e = items[4 * it];
  const bool act = e != NONE && (e == EXPERTS ? W_sh != 0 : W != 0) && (rh == 0u || items[4 * it + 2] >= 64u);
  if (items[4 * it0] == NONE || !act) return;   // no barriers: an idle sub-group leaves
  const uint mb = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint nb = get_group_id(0) * WG_N + 32u * ng;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  __global const uint* wt = Wb + (size_t)(nb / 16u) * G * TILE_U32;
  __global const uchar* restrict Ab = A + (size_t)(mb + 32u * rh) * K;
  __global const float* hp = hs + (size_t)(mb / 8u + NAH * rh) * G * 8u;
  const uint pf_off = 16u * min(lane, 8u);
  float8 acc[NAH][FB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < FB; ++b) acc[a][b] = (float8)(0.0f);
  for (uint d = 0; d < PF_W && d < G; ++d) { PIPE_PREFETCH(wt + d * TILE_U32) }
  int4 bw[FB][2];
  float sc[FB];
  int8 tq[NAH][FB];   // group g's int32 sums, rescaled while group g + 1's DPAS run
  PIPE_LOAD(wt, bw, sc)
#pragma unroll
  for (int a = 0; a < NAH; ++a) {
    const ushort16 av = PIPE_A(a, 0u);
#pragma unroll
    for (int b = 0; b < FB; ++b) {
      tq[a][b] = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av.lo), bw[b][0], (int8)(0));
      tq[a][b] = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av.hi), bw[b][1], tq[a][b]);
    }
  }
  // unrolled: group g + 1's sums take fresh registers instead of a copy into tq a group
#pragma unroll
  for (uint g = 0; g + 1 < G; ++g, wt += TILE_U32, hp += 8) {
    if (g + 1 + PF_W < G) { PIPE_PREFETCH(wt + (1 + PF_W) * TILE_U32) }
    float scq[FB];
#pragma unroll
    for (int b = 0; b < FB; ++b) scq[b] = sc[b];
    PIPE_LOAD(wt + TILE_U32, bw, sc)
#pragma unroll
    for (int a = 0; a < NAH; ++a) {
      const ushort16 av = PIPE_A(a, g + 1u);
      const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
#pragma unroll
      for (int b = 0; b < FB; ++b) {
        int8 tn = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av.lo), bw[b][0], (int8)(0));
        tn = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av.hi), bw[b][1], tn);
        acc[a][b] = fma(convert_float8(tq[a][b]), xr * scq[b], acc[a][b]);
        tq[a][b] = tn;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < NAH; ++a) {   // the last group's rescale
    const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
#pragma unroll
    for (int b = 0; b < FB; ++b) acc[a][b] = fma(convert_float8(tq[a][b]), xr * sc[b], acc[a][b]);
  }
  const int live = min(64, (int)rows);
  __global ushort* restrict Y = out + (size_t)mb * N;
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < FB; ++b) {
      ushort yv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(acc[a][b][r]);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                                 (int2)((int)(nb + 16u * (uint)b), (int)(32u * rh) + 8 * a), yv);
    }
}
