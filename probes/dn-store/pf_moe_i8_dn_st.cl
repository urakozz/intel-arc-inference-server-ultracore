// pf_moe_i8_dn with 8-row x 32-column output stores: a form of the engine's pf_moe_i8dn_* variants
// (src/kernels/prefill/pf_moe_i8.cl's down over int8 h, NB 4, WGR 2, DN_A8 where the variant sets it). Same entry,
// arguments, launch grid, work-group and every output byte; only the epilogue's stores differ.
//
// Xe2's 2D block store is 8 rows at most and 64 bytes a row (IGC's write table: 16-bit words 1..8 rows x 2..32
// columns; a 16-row store is refused, and the OpenCL / SPIR-V builtins crash ocloc with -11 on it, st_shapes.cl).
// The widest bf16 store is 8 rows x 32 columns, 512 bytes: two adjacent 16-column blocks' 8 rows in one message.
// Its register image is a ushort16 a lane whose word 2 r is row r of the left block (column = lane) and word 2 r + 1
// row r of the right one, so the two blocks' accumulators convert straight into it (no lane exchange). The public
// form's 16 messages of 8 x 16 a sub-group become 8.
//   ST32 0: the public stores (8 x 16), for the identical-binary row
// The k loop (load-latency defines):
//   ONEBB 1: the loop's 8-row blocks one basic block. With WGR 2 an active sub-group always runs all four (row part
//     0's blocks are rows 0-31; row part 1 is active only on a full item), so the public per-block test
//     (act && (block < 4 || full)) is act, hoisted out of the loop: the scheduler may then interleave one block's
//     rescale with the next block's DPAS and move loads up.
//   UNROLL_G 1: the k loop unrolled whole (G <= 10): group g + 1's loads may issue above group g's DPAS (ONEBB),
//     and LPIPE's loop-carried registers need no copies at the back edge.
//   APF d: each group's A rows prefetched into L1 d groups ahead (one 2D block prefetch of 32 rows x 64 bytes).
//   LPIPE 1: the loads software-pipelined (an active sub-group's loop one basic block, as ONEBB): group g + 1's
//     weight tiles, column scales and row scales are read into registers while group g computes, and each 8-row
//     block's A (one 8-row message, as DN_A8, on every shape) is read one block ahead, across the group boundary.
//     LPIPE_A32 1: A as the public non-DN_A8 form reads it instead (32 rows a message at the group's start).
//   LPIPE 2: column block outer, 8-row block inner: each column block's tile for group g + 1 is read into the same
//     registers right after its last DPAS of group g (no second weight buffer); the four A blocks of group g + 1 are
//     read at group g's start into a second A buffer.
// Ablations (bench only, the bytes are wrong): ABL_EPI one 8 x 16 store of the accumulators' sum, ABL_A no A reads,
// ABL_W no weight reads, ABL_RS the sums added unscaled (as the public kernel's).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(PF_MOE_I8_DN)
#error "pf_moe_i8_dn_st: the down variant's defines"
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
#ifndef WGR
#define WGR 1
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#ifndef PF_W
#define PF_W 2
#endif
#ifndef DN_A8
#define DN_A8 0
#endif
#ifndef ST32
#define ST32 1
#endif
#ifndef ONEBB
#define ONEBB 0
#endif
#ifndef UNROLL_G
#define UNROLL_G 0
#endif
#ifndef APF
#define APF 0
#endif
#ifndef LPIPE
#define LPIPE 0
#endif
#ifndef LPIPE_A32
#define LPIPE_A32 0
#endif
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define NA 8
#define R 64
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * G * TILE_U32)
#define NAH (NA / WGR)
#if N % WG_N != 0 || K % GROUP != 0 || (ST32 && NB % 2) || ((ONEBB || LPIPE) && WGR != 2)
#error "pf_moe_i8_dn_st: whole work-group blocks, whole 64-k groups, column blocks in pairs, ONEBB at WGR 2"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);
#if DN_A8 || LPIPE
ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1,
                                                           int2 coord);
#endif
#if ST32
void __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(long base, int width_m1, int height_m1, int pitch_m1,
                                                        int2 coord, ushort16 val);
#endif

#define DN_LOAD(wt)                                                                                \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = (wt) + (size_t)b * G * TILE_U32;                                     \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                               \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                               \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));     \
  }
#define DN_PREFETCH(wt)                                                                                            \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      (wt) + (size_t)b * G * TILE_U32 + pf_off, 0, LSC_LDCC_L1C_L3C);
// group gg's 32 rows x 64 bytes of A into L1 (this row part's rows)
#define A_PREFETCH(gg)                                                                                      \
  intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)Ab, K, 32, K, (int2)((int)((gg) * GROUP / 2u), 0));
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
#ifdef ABL_RS
#undef GROUP_DPAS
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] += as_float8(t);                                                                                 \
  }
#endif
#ifdef ABL_W
#undef DN_LOAD
#undef DN_PREFETCH
#define DN_LOAD(wt)                                                                                            \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    bw[b][0] = (int4)((int)g + b);                                                                             \
    bw[b][1] = (int4)((int)g ^ b);                                                                             \
    sc[b] = 1.0f + (float)g;                                                                                   \
  }
#define DN_PREFETCH(wt) {}
#endif

__attribute__((reqd_work_group_size(SG * WGM * WGR * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_dn(__global const uint* restrict items, __global const uchar* restrict A,
                           __global const float* restrict hs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict out) {
  const uint it0 = get_group_id(1) * WGM;
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint mg = s / (WGN * WGR), rh = s / WGN % WGR, ng = s % WGN;
  const uint it = it0 + mg;
  const uint e = items[4 * it];
  const bool act = e != NONE && (e == EXPERTS ? W_sh != 0 : W != 0) && (rh == 0u || items[4 * it + 2] >= 64u);
  if (items[4 * it0] == NONE) return;
  const uint mb = items[4 * it + 1];
  const uint rows = act ? items[4 * it + 2] : 0u;
  const uint nb = get_group_id(0) * WG_N + CN * ng;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS || !act ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  __global const uint* wt = Wb + (size_t)(nb / 16u) * G * TILE_U32;
  __global const uchar* restrict Ab = A + (size_t)(mb + 8u * NAH * rh) * K;
  __global const float* hp = hs + (size_t)(mb / 8u + NAH * rh) * G * 8u;
  const bool full = rows >= 64u;
  const uint pf_off = 16u * min(lane, 8u);
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
  // group g's 8-row block a of A, one message straight into the DPAS operands
#define A8_READ(gg, a)                                                                                    \
  __builtin_IB_subgroup_block_read_flat_u16_m8k16v2((long)(Ab + (size_t)(8 * (a)) * K), K - 1, 7, K - 1,   \
                                                    (int2)((int)((gg) * GROUP / 2u), 0))
#if LPIPE == 1
  if (act) {
    for (uint d = 0; d < PF_W && d < G; ++d) DN_PREFETCH(wt + d * TILE_U32)
    // group 0's raw tiles, column scales, row scales and first A block
    uint8 wr[NB];
    ushort wsr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      wr[b] = intel_sub_group_block_read8(wt + (size_t)b * G * TILE_U32);
      wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(wt + (size_t)b * G * TILE_U32 + 128));
    }
    float8 xrn[NAH];
#pragma unroll
    for (int a = 0; a < NAH; ++a) xrn[a] = vload8(0, hp + (size_t)a * G * 8u);
#if !LPIPE_A32
    ushort16 avn = A8_READ(0u, 0);
#endif
#if UNROLL_G
#pragma unroll
#endif
    for (uint g = 0; g < G; ++g, wt += TILE_U32, hp += 8) {
      if (g + PF_W < G) DN_PREFETCH(wt + PF_W * TILE_U32)
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        bw[b][0] = as_int4(wr[b].lo ^ (uint4)(0x88888888u));
        bw[b][1] = as_int4(wr[b].hi ^ (uint4)(0x88888888u));
        sc[b] = (float)as_half(wsr[b]);
      }
      float8 xr[NAH];
#pragma unroll
      for (int a = 0; a < NAH; ++a) xr[a] = xrn[a];
      if (g + 1 < G) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          __global const uint* tl = wt + TILE_U32 + (size_t)b * G * TILE_U32;
          wr[b] = intel_sub_group_block_read8(tl);
          wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(tl + 128));
        }
#pragma unroll
        for (int a = 0; a < NAH; ++a) xrn[a] = vload8(0, hp + 8 + (size_t)a * G * 8u);
      }
#if LPIPE_A32
      ushort afrag[64];
      intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)Ab, K, 32, K, (int2)((int)(g * GROUP / 2u), 0), afrag);
#endif
#pragma unroll
      for (int a = 0; a < NAH; ++a) {
#if LPIPE_A32
        const short8 a0 = as_short8(vload8(0, afrag + (uint)(8 * a)));
        const short8 a1 = as_short8(vload8(0, afrag + (uint)(32 + 8 * a)));
#else
        const ushort16 av = avn;
        if (a + 1 < NAH) avn = A8_READ(g, a + 1);
        else if (g + 1 < G) avn = A8_READ(g + 1, 0);
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);
#endif
        GROUP_DPAS(a0, a1, xr[a], a)
      }
    }
  }
#elif LPIPE == 2
  if (act) {
    for (uint d = 0; d < PF_W && d < G; ++d) DN_PREFETCH(wt + d * TILE_U32)
    uint8 wr[NB];
    ushort wsr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      wr[b] = intel_sub_group_block_read8(wt + (size_t)b * G * TILE_U32);
      wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(wt + (size_t)b * G * TILE_U32 + 128));
    }
    float8 xrn[NAH];
    ushort16 avn[NAH];
#pragma unroll
    for (int a = 0; a < NAH; ++a) {
      xrn[a] = vload8(0, hp + (size_t)a * G * 8u);
      avn[a] = A8_READ(0u, a);
    }
    for (uint g = 0; g < G; ++g, wt += TILE_U32, hp += 8) {
      if (g + PF_W < G) DN_PREFETCH(wt + PF_W * TILE_U32)
      float8 xr[NAH];
      ushort16 av[NAH];
#pragma unroll
      for (int a = 0; a < NAH; ++a) {
        xr[a] = xrn[a];
        av[a] = avn[a];
      }
      if (g + 1 < G) {
#pragma unroll
        for (int a = 0; a < NAH; ++a) {
          xrn[a] = vload8(0, hp + 8 + (size_t)a * G * 8u);
          avn[a] = A8_READ(g + 1, a);
        }
      }
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int4 w0 = as_int4(wr[b].lo ^ (uint4)(0x88888888u)), w1 = as_int4(wr[b].hi ^ (uint4)(0x88888888u));
        const float s = (float)as_half(wsr[b]);
        if (g + 1 < G) {
          __global const uint* tl = wt + TILE_U32 + (size_t)b * G * TILE_U32;
          wr[b] = intel_sub_group_block_read8(tl);
          wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(tl + 128));
        }
#pragma unroll
        for (int a = 0; a < NAH; ++a) {
          int8 t = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av[a].lo), w0, (int8)(0));
          t = intel_sub_group_i8_i4_matrix_mad_k32(as_short8(av[a].hi), w1, t);
          acc[a][b] = fma(convert_float8(t), xr[a] * s, acc[a][b]);
        }
      }
    }
  }
#elif ONEBB
  // with WGR 2 an active sub-group runs all four 8-row blocks every group (see the header)
  if (act) {
    for (uint d = 0; d < PF_W && d < G; ++d) DN_PREFETCH(wt + d * TILE_U32)
#if APF
    for (uint d = 0; d < APF && d < G; ++d) A_PREFETCH(d)
#endif
#if UNROLL_G
#pragma unroll
#endif
    for (uint g = 0; g < G; ++g, wt += TILE_U32, hp += 8) {
      if (g + PF_W < G) DN_PREFETCH(wt + PF_W * TILE_U32)
#if APF
      if (g + APF < G) A_PREFETCH(g + APF)
#endif
      DN_LOAD(wt)
#if !DN_A8
      ushort afrag[64];
      intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)Ab, K, 32, K, (int2)((int)(g * GROUP / 2u), 0), afrag);
#endif
#pragma unroll
      for (int a = 0; a < NAH; ++a) {
#if DN_A8
        const ushort16 av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
            (long)(Ab + (size_t)(8 * a) * K), K - 1, 7, K - 1, (int2)((int)(g * GROUP / 2u), 0));
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);
#else
        const short8 a0 = as_short8(vload8(0, afrag + (uint)(8 * a)));
        const short8 a1 = as_short8(vload8(0, afrag + (uint)(32 + 8 * a)));
#endif
        const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
        GROUP_DPAS(a0, a1, xr, a)
      }
    }
  }
#else
  for (uint d = 0; d < PF_W && d < G; ++d) { if (act) DN_PREFETCH(wt + d * TILE_U32) }
  for (uint g = 0; g < G; ++g, wt += TILE_U32, hp += 8) {
    if (g + PF_W < G) { if (act) DN_PREFETCH(wt + PF_W * TILE_U32) }
    if (act) DN_LOAD(wt)
#if !DN_A8
    ushort afrag[NAH / 4][64];
#pragma unroll
    for (int r = 0; r < NAH / 4; ++r)
      if (act && (r == 0 || full)) {
#ifdef ABL_A
        for (int i = 0; i < 64; ++i) afrag[r][i] = (ushort)g;
#else
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)(Ab + (size_t)(32 * r) * K), K, 32, K,
                                                   (int2)((int)(g * GROUP / 2u), 0), afrag[r]);
#endif
      }
#endif
#pragma unroll
    for (int a = 0; a < NAH; ++a)
      if (act && (NAH * rh + (uint)a < 4u || full)) {
#if DN_A8
#ifdef ABL_A
        const ushort16 av = (ushort16)((ushort)g);
#else
        const ushort16 av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
            (long)(Ab + (size_t)(8 * a) * K), K - 1, 7, K - 1, (int2)((int)(g * GROUP / 2u), 0));
#endif
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);
#else
        const short8 a0 = as_short8(vload8(0, afrag[a / 4] + (uint)(8 * (a % 4))));
        const short8 a1 = as_short8(vload8(0, afrag[a / 4] + (uint)(32 + 8 * (a % 4))));
#endif
        const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
        GROUP_DPAS(a0, a1, xr, a)
      }
  }
#endif
  const int live = act ? min((int)R, (int)rows) : 0;
  __global ushort* restrict Y = out + (size_t)mb * N;
#ifdef ABL_EPI
  if (act) {
    float8 sum = acc[0][0];
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        if (a || b) sum += acc[a][b];
    ushort yv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(sum[r]);
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                               (int2)((int)nb, 8 * (int)(NAH * rh)), yv);
  }
#else
  if (act)
#pragma unroll
  for (int a = 0; a < NAH; ++a) {
#if ST32
    // two column blocks a message: word 2 r the left block's row r, word 2 r + 1 the right block's
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      ushort16 yv;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        yv[2 * r] = intel_convert_bfloat16_as_ushort(acc[a][2 * p][r]);
        yv[2 * r + 1] = intel_convert_bfloat16_as_ushort(acc[a][2 * p + 1][r]);
      }
      __builtin_IB_subgroup_block_write_flat_u16_m8k32v1((long)Y, N * 2 - 1, live - 1, N * 2 - 1,
                                                         (int2)((int)(nb + 32u * (uint)p), 8 * (int)(NAH * rh) + 8 * a),
                                                         yv);
    }
#else
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      ushort yv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(acc[a][b][r]);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                                 (int2)((int)(nb + 16u * (uint)b), 8 * (int)(NAH * rh) + 8 * a), yv);
    }
#endif
  }
#endif
}
