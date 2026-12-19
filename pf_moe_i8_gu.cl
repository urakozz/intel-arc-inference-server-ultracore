// pf_moe_i8_gu, private form of the engine's int4 pf_moe_i8gu_* variants (src/kernels/prefill/pf_moe_i8.cl's
// gate||up + SiLU x up + int8 h of the l0-int8 prompt pass, EXP_BITS 4, the SiLU table: Qwen4-35B-A3B and Flash-Next,
// one card and a tp card, the bf16-operand binaries and the _F32 ones). Same entries (pf_moe_i8_gu, pf_moe_i8_quant),
// arguments, launch grid, work-group, staging scheme and every output byte; what differs:
//
// - The weight loads leave the DPAS's way (GU_W). The public form reads a group's tiles and scales at the group's
//   top and converts them at once (the xor 8, the f16 scale to fp32), so the thread waits for the loads before it
//   stages or arrives at the barrier. GU_W 2 (default at one row sub-group, WGR 1: the 256-GRF binaries): group
//   g + 1's raw tiles and scales are read into registers while group g computes (2 NB tile registers of 8 and NB
//   scale words more, 18 at NB 2), as pf_moe_i8_dn.cl's tp loop here. GU_W 1 (default at WGR 2: the 128-GRF binaries,
//   whose 64 accumulator registers leave no room for a second group): the reads are issued at the group's top and
//   converted after the staging stores and the barrier arrive, no register more. GU_W 0: the public order.
// - GU_HW_RNE 1 (default): the SiLU chain's bf16 roundings by the hardware conversion
//   (intel_convert_bfloat16_as_ushort, one mov a register) in place of bf16.h's rne_bf16 (two shifts, an and and two
//   adds a register), three a value (two with H_F32) and the bf16 rows' store with H_F32: round to nearest even
//   both, the same word for every finite or infinite value (subnormals included: the build never flushes
//   denormals); a NaN's word may differ (rne_bf16 does not handle NaN either; the table index stays a ushort). The
//   public down (pf_moe_i8_dn) rounds this way already. GU_HW_RNE 0 keeps rne_bf16, for the bisect.
// The stores keep their shape: a sub-group is one (gate, up) pair, 16 columns of h, so no two blocks of one sub-group
// are adjacent and the 8 x 32 store has nothing to join.
//
// Xe2 toolkit (README), row by row:
// - Named barriers: tried: 1.26x-2.52x at this kernel's k loop (the README's row, a closed negative); not used.
// - Split barrier: used as the public form's (every sub-group stages one group ahead, arrives, computes, waits).
// - 2D block loads, stores, prefetch: the public form's (8-row int8 and bf16 stores, the tiles' L1 prefetch); the
//   8 x 32 store does not apply (one pair a sub-group); gathered A with 2D block loads is a public negative
//   (gather + gate||up 1.17-1.47x).
// - 256-GRF mode: the variant's own: 256 at WGR 1, 128 at WGR 2 (the public A/B per shape); GU_W follows it.
// - Zero spills: to check in the build. GU_W 2 holds 18 registers more than the public form across the DPAS (public
//   at WGR 1: 128 accumulator registers + about 60); GU_W 1 none more.
// - int8 / int4 x int4 DPAS: used: the int8 x int4 DPAS, the public form's operands and chain.
// - A second DPAS against a constant matrix: does not apply: not bitwise.
// - Inline vISA: does not apply: the reordered loads and the rounding are OpenCL C; the software-pipelined DPAS
//   (next group's DPAS beside this group's rescale) lost on the down (1.08-1.49x) and is not repeated here.
// - Cache control: the public form's L1 prefetch PF_W groups ahead. With GU_W 2 a tile is read one group after its
//   prefetch (two in the public form): -DPF_W=3 is the arm to try.
// - Local memory staging and image block reads: the public form's staging (three buffers); nothing added.
// - Sub-group size: 16, the variant's.
// - Copy engines: does not apply.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(PF_MOE_I8_GU)
#error "pf_moe_i8_gu (private form): the gate||up variant's defines"
#endif
#if (defined(EXP_BITS) && EXP_BITS != 4) || (defined(INK_S4) && INK_S4) || defined(RQ_DUMP) || !defined(SILU_SIG) || \
    !SILU_SIG
#error "pf_moe_i8_gu (private form): the int4 layout-1 blocks, the SiLU table, no dump"
#endif
#ifndef NB
#define NB 2
#endif
#ifndef WGN
#define WGN 8
#endif
#ifndef WGR
#define WGR 1
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#ifndef PF_W
#define PF_W 2   /* the weight tiles prefetched into L1 this many groups ahead */
#endif
#ifndef QUANT_F32
#define QUANT_F32 0
#endif
#ifndef H_F32
#define H_F32 0
#endif
#ifndef GU_W
#define GU_W (WGR == 1 ? 2 : 1)
#endif
#ifndef GU_HW_RNE
#define GU_HW_RNE 1
#endif
#if WGR != 1 && WGR != 2
#error "pf_moe_i8_gu (private form): WGR 1 or 2"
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
#if N % WG_N != 0 || K % GROUP != 0
#error "pf_moe_i8_gu (private form): N whole work-group blocks, K whole 64-k groups"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

#if GU_HW_RNE
#define GU_RNE(f) intel_convert_bfloat16_as_ushort(f)
#else
#define GU_RNE(f) rne_bf16(f)
#endif

// group gg's tile of column block b
#define W_TILE(gg, b) (Wb + ((size_t)((nb + 16u * (uint)(b)) / 16u) * G + (gg)) * TILE_U32)
// the public order: group gg's 16 NB columns read and converted at once
#define LOAD_GROUP(gg)                                                                             \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = W_TILE(gg, b);                                                       \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                               \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                               \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));     \
  }
// the same reads, raw (8 words a lane: its column's 64 nibbles; the column's f16 scale), and their conversion apart
#define W_READ(gg)                                                                                 \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = W_TILE(gg, b);                                                       \
    wr[b] = intel_sub_group_block_read8(tl);                                                       \
    wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(tl + 128));                    \
  }
#define W_CVT()                                                                                    \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    bw[b][0] = as_int4(wr[b].lo ^ (uint4)(0x88888888u));                                           \
    bw[b][1] = as_int4(wr[b].hi ^ (uint4)(0x88888888u));                                           \
    sc[b] = (float)as_half(wsr[b]);                                                                \
  }
// a lane's 64-byte line of a tile (544 bytes: lanes 0-8), into L1
#define PREFETCH_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      W_TILE(gg, b) + pf_off, 0, LSC_LDCC_L1C_L3C);
// one group's DPAS: rows' 8-row block a (its two k32 halves a0, a1, its rows' scales xr) against every column block
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }

#define HN (N / 2)
#define HG (HN / GROUP)                         /* h's 64-column groups: the down's scales a row */
#define SPG (2 * GROUP / CN)                    /* sub-groups a 64-column group of h */
#define NAH (NA / WGR)                         /* 8-row blocks a sub-group */
#define A_LPR (WGN * WGR >= 32 ? 8 : WGN * WGR >= 16 ? 4 : 2) /* staging lanes a row */
#define A_KPL (GROUP / A_LPR)                   /* bytes a staging lane (of a row's 64-k group) */
#if NB % 2 || WG_N % (2 * GROUP) || CN > 2 * GROUP || WGN * WGR < 8 || WGN > 32
#error "pf_moe_i8_gu (private form): the public form's shapes"
#endif
#if A_KPL == 32
#define AV uint8
#define AV_LOAD vload8
#elif A_KPL == 16
#define AV uint4
#define AV_LOAD vload4
#else
#define AV uint2
#define AV_LOAD vload2
#endif

__attribute__((reqd_work_group_size(SG * WGN * WGR, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_gu(__global const uint* restrict items, __global const uchar* restrict xq,
                           __global const float* restrict xs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict h,
                           __global uchar* restrict hq, __global float* restrict hs,
                           __global const uint* restrict row_tok, uint bf16_rows,
                           __global const ushort* restrict sig) {
  const uint it = get_group_id(1);
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;   // uniform; the barriers below follow
  if (e != EXPERTS && W == 0) return;
  const uint row0 = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = WGR == 1 ? get_sub_group_id() : get_sub_group_id() % WGN;   // column sub-group
  const uint rh = WGR == 1 ? 0u : get_sub_group_id() / WGN, lane = get_sub_group_local_id();   // row sub-group
  const uint nb = get_group_id(0) * WG_N + CN * s;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  const bool full = rows >= 64u;
  const uint pf_off = 16u * min(lane, (uint)(TILE_U32 - 1) / 16u);
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
#if GU_W
  uint8 wr[NB];
  ushort wsr[NB];
#endif
  // A image of a group: row 8 blk + r, byte j of the 64 at ((blk 2 + j / 32) 8 + r) 32 + j % 32 - lane l of a k32
  // DPAS operand holds row r's bytes 2 l, 2 l + 1
  __local uint a_slm[3][R * GROUP / 4];
  __local float x_slm[3][R];
  const uint lid = get_local_id(0);
  const bool stager = lid < R * A_LPR;
  const uint a_row = lid / A_LPR, a_k = A_KPL * (lid % A_LPR);
  const uint a_tok = stager && a_row < rows ? row_tok[row0 + a_row] : NONE;
  const __global uchar* restrict a_src = xq + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k;
  const uint a_dst = (((a_row / 8u) * 2u + a_k / 32u) * 8u + a_row % 8u) * 32u + a_k % 32u;
  AV a_next;
  float x_next = 0.0f;
#define A_STAGE(gg)                                                                              \
  do {                                                                                           \
    a_next = a_tok == NONE ? (AV)(0u) : AV_LOAD(0, (const __global uint*)(a_src + (gg) * GROUP)); \
    if (a_k == 0) x_next = a_tok == NONE ? 0.0f : xs[(size_t)a_tok * G + (gg)];                  \
  } while (0)
#define A_STORE(bf)                                                                   \
  do {                                                                                \
    if (stager) {                                                                     \
      *(__local AV*)((__local uchar*)a_slm[bf] + a_dst) = a_next;                     \
      if (a_k == 0) x_slm[bf][a_row] = x_next;                                        \
    }                                                                                 \
  } while (0)
  for (uint d = 0; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
  A_STAGE(0u);
  A_STORE(0);
  if (G > 1) A_STAGE(1u);
#if GU_W == 2
  W_READ(0u)   // group 0's tiles and scales, behind the first barrier
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
#if GU_W == 2
    W_CVT()                            // group g's, read while group g - 1 computed
    if (g + 1 < G) { W_READ(g + 1) }   // group g + 1's, read while group g computes
#elif GU_W == 1
    W_READ(g)                          // converted after the arrive
#else
    LOAD_GROUP(g)
#endif
    if (g + 1 < G) {
      A_STORE((g + 1) % 3u);
      if (g + 2 < G) A_STAGE(g + 2);
    }
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
#if GU_W == 1
    W_CVT()
#endif
    __local const ushort* restrict ab = (__local const ushort*)a_slm[g % 3u];
    __local const float* restrict xb = x_slm[g % 3u];
#pragma unroll
    for (int a = 0; a < NAH; ++a)
      if (rh * NAH + (uint)a < 4u || full) {   // this sub-group's 8-row block rh NAH + a
        const uint ag = rh * NAH + (uint)a;
        const short8 a0 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag) * 128u));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag + 1u) * 128u));
        const float8 xr = vload8(0, xb + 8u * ag);
        GROUP_DPAS(a0, a1, xr, a)
      }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }
#undef A_STAGE
#undef A_STORE

  // the public SiLU chain (atom 2p gate, 2p + 1 its up; h's value back into the gate's accumulator), its roundings
  // through GU_RNE
  const int live = min((int)R, (int)rows);
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      float8 hv;
#if H_F32
#define PF_SILU_ROW(r) hv.s##r = bf16f(sig[GU_RNE(gv.s##r)]) * bf16f(GU_RNE(uv.s##r));
#else
#define PF_SILU_ROW(r) hv.s##r = bf16f(GU_RNE(bf16f(sig[GU_RNE(gv.s##r)]) * bf16f(GU_RNE(uv.s##r))));
#endif
      PF_SILU_ROW(0) PF_SILU_ROW(1) PF_SILU_ROW(2) PF_SILU_ROW(3) PF_SILU_ROW(4) PF_SILU_ROW(5) PF_SILU_ROW(6)
      PF_SILU_ROW(7)
#undef PF_SILU_ROW
      acc[a][2 * p] = hv;
    }
#if H_F32
  if (e == EXPERTS && bf16_rows == 1u) {   // uniform: the shared expert's rows bf16 into h
#else
  if (bf16_rows == 2u || (e == EXPERTS && bf16_rows == 1u)) {   // uniform: the rows bf16 into h
#endif
    __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort xv[8];
#pragma unroll
#if H_F32
        for (int r = 0; r < 8; ++r) xv[r] = GU_RNE(acc[a][2 * p][r]);
#else
        for (int r = 0; r < 8; ++r) xv[r] = (ushort)(as_uint(acc[a][2 * p][r]) >> 16);
#endif
        intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, N, live, N,
                                                   (int2)((int)((nb + 32u * (uint)p) >> 1),
                                                          8 * (int)(rh * NAH) + 8 * a), xv);
      }
    return;
  }
  // each row's max |h| over this sub-group's columns (lanes 0-7 store a block's eight), then lane l takes rows l,
  // l + 16, l + 32, l + 48 (of its row sub-group's: l + 16 (rh RI + i)): the max over the SPG sub-groups of its
  // 64-column group, the factor 127 / max
#define RI (R / SG / WGR)   /* rows a lane */
  __local float red[WGN][R];
#pragma unroll
  for (int a = 0; a < NAH; ++a) {
    float8 m = fabs(acc[a][0]);
#pragma unroll
    for (int p = 1; p < NB / 2; ++p) m = fmax(m, fabs(acc[a][2 * p]));
    float mine = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float mr = sub_group_reduce_max(m[r]);
      mine = lane == (uint)r ? mr : mine;
    }
    if (lane < 8u) red[s][8u * (rh * NAH + (uint)a) + lane] = mine;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint s0 = s / SPG * SPG;
  const uint hc = nb / 2u;   // this sub-group's first h column
  float inv[RI];
#pragma unroll
  for (int i = 0; i < RI; ++i) {
    const uint row = lane + SG * (rh * RI + (uint)i);
    float gm = red[s0][row];
#pragma unroll
    for (uint j = 1; j < SPG; ++j) gm = fmax(gm, red[s0 + j][row]);
    inv[i] = gm > 0.0f ? 127.0f / gm : 0.0f;
    if (s == s0 && row < (uint)live) {   // the group's scale
      const uint rr = row0 + row;
      hs[((size_t)(rr / 8u) * HG + hc / GROUP) * 8u + rr % 8u] = gm / 127.0f;
    }
  }
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      uchar qv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r)
        qv[r] = (uchar)convert_char_sat_rte(acc[a][2 * p][r] * intel_sub_group_shuffle(inv[(8 * a + r) / SG], (8 * a + r) % SG));
      intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)(hq + (size_t)row0 * HN), HN, live, HN,
                                                (int2)((int)(hc + 16u * (uint)p), 8 * (int)(rh * NAH) + 8 * a), qv);
    }
#undef RI
}

// pf_moe_i8_quant, the public text (the binary's second entry): x [C][K] bf16 (QUANT_F32: fp32) -> int8 a token and
// 64-k group, xq [C][K] and xs [C][K / 64].
#if K % 128 != 0
#error "pf_moe_i8_quant: K whole 128-column pairs of 64-k groups"
#endif
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#if QUANT_F32
__kernel void pf_moe_i8_quant(__global const float* restrict x, __global uchar* restrict xq, __global float* restrict xs,
                              uint C) {
#else
__kernel void pf_moe_i8_quant(__global const ushort* restrict x, __global uchar* restrict xq, __global float* restrict xs,
                              uint C) {
#endif
  const uint t = get_group_id(0) * 4u + get_sub_group_id();
  if (t >= C) return;
  const uint lane = get_sub_group_local_id();
#pragma unroll 4
  for (uint g = 0; g < G; g += 2) {
#if QUANT_F32
    const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)(x + (size_t)t * K + g * GROUP)));
    const float4 fa = v.lo, fb = v.hi;
#else
    const ushort8 v = intel_sub_group_block_read_us8(x + (size_t)t * K + g * GROUP);
    const float4 fa = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float4 fb = (float4)(bf16f(v.s4), bf16f(v.s5), bf16f(v.s6), bf16f(v.s7));
#endif
    const float ma = sub_group_reduce_max(fmax(fmax(fabs(fa.s0), fabs(fa.s1)), fmax(fabs(fa.s2), fabs(fa.s3))));
    const float mb = sub_group_reduce_max(fmax(fmax(fabs(fb.s0), fabs(fb.s1)), fmax(fabs(fb.s2), fabs(fb.s3))));
    const float inva = ma > 0.0f ? 127.0f / ma : 0.0f;
    const float invb = mb > 0.0f ? 127.0f / mb : 0.0f;
    uchar8 qv;
    qv.s0123 = as_uchar4(convert_char4_sat_rte(fa * inva));
    qv.s4567 = as_uchar4(convert_char4_sat_rte(fb * invb));
    intel_sub_group_block_write_uc8(xq + (size_t)t * K + g * GROUP, qv);
    if (lane == 0u) {
      xs[(size_t)t * G + g] = ma / 127.0f;
      xs[(size_t)t * G + g + 1u] = mb / 127.0f;
    }
  }
}
