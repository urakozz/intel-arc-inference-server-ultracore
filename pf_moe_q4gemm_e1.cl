// pf_moe_q4gemm_e1, private form of the engine's bf16 expert GEMMs on the int4 E1 register plan (src/kernels/prefill/
// pf_moe_q4gemm.cl with NODB 1, PF_W, PF_A 1, AK16 1, int4 layout-1 blocks, Q4_CVT 1: the `l0` prompt pass's down
// pf_moe_q4gemm_K<inter>_N<hidden>[_TBL] and gate||up pf_moe_q4gemm_K<hidden>_N<2 inter>_SILU[_TBL]_SHX / _AIX
// variants of Qwen4-35B-A3B and Flash-Next, one card and a tp card). Same entry, arguments, launch grid, work-group,
// k loop (the public text: the same loads, prefetches, staging, conversions and DPAS chain) and every output byte;
// what differs is the epilogue. The down's:
//
// - The output stores: 8 rows x 32 columns a message. A sub-group's two 16-column atoms are adjacent (columns nb and
//   nb + 16), so the widest 16-bit 2D block store (8 rows x 64 bytes: README, "2D block stores of bf16") takes both
//   atoms' 8-row block in one message: 16 messages a sub-group become 8. Its register image is a ushort16 a lane whose
//   word 2 r is row r of the left atom (column = lane) and word 2 r + 1 row r of the right one, so the accumulators
//   convert straight into it (pf_moe_i8_dn.cl's store here).
// - E1_HW_RNE 1 (default): the bf16 rounding by the hardware conversion (intel_convert_bfloat16_as_ushort, one mov a
//   register) in place of bf16.h's rne_bf16 (two shifts, an and and two adds a register): round to nearest even
//   both, the same word for every finite or infinite sum (a subnormal sum included: the build never flushes
//   denormals); a NaN sum's word may differ (rne_bf16 does not handle NaN either). The public int8 down
//   (pf_moe_i8.cl) made the same step. E1_HW_RNE 0 keeps rne_bf16: the store shape alone, for the bisect.
// - A block past a 32-row item's end (a >= 4, not full) issues no store. The public form issues it and the surface's
//   height drops it; the bytes are the same, and the wide store's clipping is not relied on.
// The gate||up's (SILU_EPI, the SiLU table; _SHX: the shared expert's rows from x, _AIX: every row from x through the
// sort's row table, staged in local memory):
// - E1_HW_RNE 1: the SiLU chain's three roundings a value (the gate, the up, their product) by the hardware
//   conversion; the table index stays a ushort. Its stores keep their shape: a sub-group is one (gate, up) pair, 16
//   columns of h, with nothing adjacent to join.
//
// Xe2 toolkit (README), row by row:
// - Named barriers: does not apply: the down and the _SHX gate||up have no barrier and no data crosses sub-groups;
//   the _AIX gate||up's staging is the loop the README's row measured (1.26x-2.52x): not used.
// - Split barrier: the _AIX gate||up's, as the public form's; the others have no stage-then-compute pair (A by 2D
//   block loads).
// - 2D block loads, stores, prefetch: used: the down's 8 x 32 bf16 store (16 -> 8 store messages a sub-group); loads
//   and prefetches are the public form's; the gate||up's stores cannot join (one pair a sub-group).
// - 256-GRF mode: used as the variant's (-cl-intel-256-GRF-per-thread from its own command line); 128 GRF cannot hold
//   the 16 accumulators of 64 rows x 32 columns (128 registers).
// - Zero spills: to check in the build; the epilogue holds one ushort16 (8 registers) where the public form holds
//   two ushort[8] and rne_bf16's temporaries, so no more live registers than the public binary (spill 0 there).
// - int8 / int4 x int4 DPAS: does not apply: the bf16 pass (lossless against the bf16 reference).
// - A second DPAS against a constant matrix: does not apply: not bitwise.
// - Inline vISA: does not apply: the store has a builtin, the rounding an OpenCL C conversion.
// - Cache control: used as the public form's (weight tiles prefetched into L1 PF_W groups ahead, the next 32-k
//   step's A prefetched); nothing added.
// - Local memory staging and image block reads: the _AIX gate||up's A staging, as the public form's; nothing added
//   (the B-side staging was rejected on Qwen4 / Flash-Next: the README's row).
// - Sub-group size: 16, the variant's.
// - Copy engines: does not apply.
// Weights and scales a group ahead in registers: not taken: that is the public _DB plan this plan replaced (it
// spilled; the _DB twins are test-only).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS)
#error "pf_moe_q4gemm_e1 (private form): K, N (one expert block) and EXPERTS"
#endif
#if !defined(NODB) || !NODB || !defined(AK16) || !AK16 || !defined(PF_W) || PF_W < 1 || !defined(PF_A) || !PF_A
#error "pf_moe_q4gemm_e1 (private form): the E1 register plan (NODB 1, PF_W, PF_A 1, AK16 1)"
#endif
#if (defined(WFMT) && WFMT != 0) || (defined(MS) && MS > 1) || (defined(EXP_BITS) && EXP_BITS != 4) || \
    (defined(COMBINE_TP) && COMBINE_TP) || (defined(Q4_CVT) && !Q4_CVT) || defined(OUT_BF16_LANES)
#error "pf_moe_q4gemm_e1 (private form): the int4 blocks' plain down and SiLU gate||up only"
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
#ifndef A_IDX
#define A_IDX 0
#endif
#if SILU_EPI != SILU_SIG || ((SH_X || A_IDX) && !SILU_EPI) || (SH_X && A_IDX)
#error "pf_moe_q4gemm_e1 (private form): the gate||up reads the SiLU table and is the _SHX or the _AIX binary"
#endif
#ifndef NA
#define NA 8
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
#ifndef E1_HW_RNE
#define E1_HW_RNE 1
#endif
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define R (8 * NA)
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * (K / GROUP) * TILE_U32)
#if N % WG_N != 0 || K % GROUP != 0 || (NA != 4 && NA != 8) || NB % 2
#error "pf_moe_q4gemm_e1 (private form): whole work-group blocks, whole 64-k groups, 32 or 64 rows, atoms in pairs"
#endif
#if A_IDX
#define A_LPR (16 * WGN / (8 * NA))  /* staging lanes a row */
#define A_KPL (64 / A_LPR)           /* k a staging lane (of a 64-k group) */
#if NA != 8 || (A_KPL != 32 && A_KPL != 16 && A_KPL != 8)
#error "pf_moe_q4gemm_e1 (private form): A_IDX at 64-row sub-groups, 8, 16 or 32 of them"
#endif
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);
void __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(long base, int width_m1, int height_m1, int pitch_m1,
                                                        int2 coord, ushort16 val);

#if E1_HW_RNE
#define E1_RNE(f) intel_convert_bfloat16_as_ushort(f)
#else
#define E1_RNE(f) rne_bf16(f)
#endif

// the public Q4_CVT 1 conversion, verbatim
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
#if A_IDX
                            , __global const uint* restrict row_tok
#endif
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
  if (e != EXPERTS && W == 0) return;
  const uint row0 = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = get_sub_group_id();
  const uint nb = get_group_id(0) * WG_N + CN * s;    // this sub-group's first column
  const uint mb = row0;                               // its first row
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
  const bool full = NA == 4 || rows >= 64u;

  float8 acc[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);

  uint wq[NB][8];
  float sc[NB];
#define LOAD_GROUP(gg, WQ, SC)                                                                     \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32;  \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    WQ[b][0] = v.s0; WQ[b][1] = v.s1; WQ[b][2] = v.s2; WQ[b][3] = v.s3;                            \
    WQ[b][4] = v.s4; WQ[b][5] = v.s5; WQ[b][6] = v.s6; WQ[b][7] = v.s7;                            \
    SC[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));     \
  }
  const uint pf_off = 16u * min(get_sub_group_local_id(), 8u);
#define PREFETCH_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32 + pf_off, 0, LSC_LDCC_L1C_L3C);
  for (uint d = 1; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
#if A_IDX
  // the public staging: lane j of the work-group stages row j / A_LPR's k [A_KPL (j % A_LPR), + A_KPL) of each group:
  // image offset ((blk 4 + kk) 8 + r) 16 + k % 16 for row 8 blk + r, k = 16 kk + k % 16
  __local ushort a_slm[3][R * GROUP];
  const uint a_row = get_local_id(0) / A_LPR, a_k = A_KPL * (get_local_id(0) % A_LPR);
  const uint a_tok = a_row < rows ? row_tok[row0 + a_row] : NONE;
  const __global uint* restrict a_src = (const __global uint*)(A + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k);
  const uint a_dst = (((a_row / 8u) * 4u + a_k / 16u) * 8u + a_row % 8u) * 16u + a_k % 16u;
#if A_KPL == 32
  uint16 a_next;
#define A_STAGE(gg) a_next = a_tok == NONE ? (uint16)(0u) : vload16(0, a_src + (gg) * (GROUP / 2u))
#define A_STORE(bf)                                         \
  *(__local uint8*)(a_slm[bf] + a_dst) = a_next.lo;         \
  *(__local uint8*)(a_slm[bf] + a_dst + 128u) = a_next.hi
#elif A_KPL == 16
  uint8 a_next;
#define A_STAGE(gg) a_next = a_tok == NONE ? (uint8)(0u) : vload8(0, a_src + (gg) * (GROUP / 2u))
#define A_STORE(bf) *(__local uint8*)(a_slm[bf] + a_dst) = a_next
#else
  uint4 a_next;
#define A_STAGE(gg) a_next = a_tok == NONE ? (uint4)(0u) : vload4(0, a_src + (gg) * (GROUP / 2u))
#define A_STORE(bf) *(__local uint4*)(a_slm[bf] + a_dst) = a_next
#endif
  A_STAGE(0u);
  A_STORE(0);
  if (G > 1) { A_STAGE(1u); }
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g, wq, sc)
#if A_IDX
    if (g + 1 < G) {
      A_STORE((g + 1) % 3u);
      if (g + 2 < G) { A_STAGE(g + 2); }
    }
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    __local const ushort* restrict a_buf = a_slm[g % 3u];
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {   // the group's two 32-k tiles, in k order
      const uint k0 = g * GROUP + (uint)h * 32u;
#if !A_IDX
      if (k0 + 32u < K) {   // the next 32-k step's A
#pragma unroll
        for (int r = 0; r < NA / 4; ++r)
          if (r == 0 || full)
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)(Ab + (size_t)(32 * r) * K + k0 + 32u),
                                                           a_w - (int)(2u * k0) - 64, 32, a_p, (int2)(0, 0));
      }
#endif
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        short8 af[NA];
#if A_IDX
#pragma unroll
        for (int a = 0; a < NA; ++a)
          if (a < 4 || full)
            af[a] = as_short8(intel_sub_group_block_read_us8(a_buf + ((uint)a * 4u + 2u * (uint)h + (uint)ks) * 128u));
#else
        ushort afrag[NA / 4][32];   // this k16 half's A: 32 rows x 16 k a block
#pragma unroll
        for (int r = 0; r < NA / 4; ++r)
          if (r == 0 || full)
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)(Ab + (size_t)(32 * r) * K + k0),
                                                       a_w - (int)(2u * k0), 32, a_p, (int2)(16 * ks, 0), afrag[r]);
#pragma unroll
        for (int a = 0; a < NA; ++a) af[a] = as_short8(vload8(0, afrag[a / 4] + (uint)(8 * (a % 4))));
#endif
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const int8 bv = q4_half(wq[b][4 * h + 2 * ks], wq[b][4 * h + 2 * ks + 1], sc[b]);
#pragma unroll
          for (int a = 0; a < NA; ++a)
            if (a < 4 || full) acc[a][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(af[a], bv, acc[a][b]);
        }
      }
    }
#if A_IDX
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
#endif
  }
#undef LOAD_GROUP
#undef PREFETCH_GROUP
#undef A_STAGE
#undef A_STORE

#if SILU_EPI
  // the public SiLU chain (atom 2p gate, 2p + 1 its up) -> h bf16 [rows][N / 2], its roundings through E1_RNE
  const int live_rows = min((int)R, (int)rows);
  __global ushort* restrict X = out + (size_t)mb * (N / 2);
  const int x_w = N, x_h = live_rows, x_p = N;
#define PF_SILU_ROW(r)                                             \
  do {                                                             \
    const ushort g_b = E1_RNE(gv.s##r), u_b = E1_RNE(uv.s##r);     \
    const ushort s_b = sig[g_b];                                   \
    xv[r] = E1_RNE(bf16f(s_b) * bf16f(u_b));                       \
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
  // y = rne(acc) [rows][N]: two atoms a message, word 2 r the left atom's row r, word 2 r + 1 the right one's. The
  // surface ends at the item's last row; a block past it is not stored.
  const int live_rows = min((int)R, (int)rows);
  __global ushort* restrict Y = out + (size_t)mb * N;
#pragma unroll
  for (int a = 0; a < NA; ++a) {
    if (a < 4 || full) {
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort16 yv;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          yv[2 * r] = E1_RNE(acc[a][2 * p][r]);
          yv[2 * r + 1] = E1_RNE(acc[a][2 * p + 1][r]);
        }
        __builtin_IB_subgroup_block_write_flat_u16_m8k32v1((long)Y, N * 2 - 1, live_rows - 1, N * 2 - 1,
                                                           (int2)((int)(nb + 32u * (uint)p), 8 * a), yv);
      }
    }
  }
#endif
}
