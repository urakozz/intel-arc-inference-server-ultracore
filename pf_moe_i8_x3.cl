// pf_moe_i8_x3, private form of the engine's pf_moe_i8gu_*_X3 and pf_moe_i8dn_*_X3 variants (src/kernels/prefill/
// pf_moe_i8.cl EXP_BITS 3: an int3 layer's int8 experts, the routed items' int3 tiles, the shared expert's int4). Same
// entries, arguments, launch grids, work-groups and every output byte; what differs:
//
// - The item's tile form is chosen once, before the group loop, and each loop is built for one form: the tile stride,
//   the scale word and the prefetch lanes are constants in it. The public form picks them by e == EXPERTS inside the
//   loop (a run-time stride in every tile address, a branch a tile read).
// - An int3 tile's s4 operands straight from the planes. The public form makes layout 1's nibble words (code + 4) in
//   a private array, loads them back as a vector and xors 8; code + 4 xor 8 is the 2-bit plane's bits with NOT the
//   1-bit plane's bit in bits 2 and 3 of the nibble, so a word is (plane2 | 0xCCCCCCCC) ^ (plane1 bit x 12): the same
//   words, no array.
// - The down (WGR 2, DN_A8): an active sub-group runs all four 8-row blocks (row part 1 runs only on a full item), so
//   the public per-block test is the hoisted act, as pf_moe_i8_dn.cl here.
// - X3_HW_RNE 1 (default): the SiLU chain's three bf16 roundings a value by the hardware conversion
//   (intel_convert_bfloat16_as_ushort, one mov a register) in place of bf16.h's rne_bf16, as pf_moe_i8_gu.cl's
//   GU_HW_RNE: the same word for every finite value, the infinities and the denormals; a NaN's word may differ (the
//   table index stays a ushort). X3_HW_RNE 0 keeps rne_bf16, the form as it was registered.
// The shared expert's items run the public int4 loop, so one binary still serves the whole item list.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(EXP_BITS) || EXP_BITS != 3 || defined(INK_S4)
#error "pf_moe_i8_x3 (private form): an _X3 variant's defines"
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
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#ifndef PF_W
#define PF_W 2
#endif
#ifndef DN_A8
#define DN_A8 0
#endif
#ifndef X3_HW_RNE
#define X3_HW_RNE 1
#endif
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136                /* an int4 tile: 128 u32 of nibbles + 8 u32 of f16 scales */
#define TILE3_U32 104               /* an int3 tile: the 2-bit plane's 64 u32, the 1-bit plane's 32, the scales' 8 */
#define TILE3_SCALES 96
#define NA 8
#define R 64
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK3_U32 ((size_t)(N / 16) * G * TILE3_U32)
#define NAH (NA / WGR)
#if N % WG_N != 0 || K % GROUP != 0
#error "pf_moe_i8_x3 (private form): N whole work-group blocks, K whole 64-k groups"
#endif

#include "bf16.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

#if X3_HW_RNE
#define X3_RNE(f) intel_convert_bfloat16_as_ushort(f)
#else
#define X3_RNE(f) rne_bf16(f)
#endif

// a routed block's address (the _TBL binaries: W the layer's table row, block e's address at W[e])
#if Q4_EXPERT_TABLE
#define ROUTED_BLOCK(e) ((__global const uint*)(intptr_t)((__global const ulong*)W)[e])
#else
#define ROUTED_BLOCK(e) (W + (size_t)(e) * BLK3_U32)
#endif
// A k32 half's four s4 words of an int3 tile: 2-bit plane words pa, pb (word j's codes at bits 4 p + 2 (j % 2)) and
// the half's 1-bit plane word qq (word j's bit at 4 p + j % 4) - q4_exp3.h's nibble words xor 8.
#define T3_HALF(pa, pb, qq)                                                                    \
  as_int4((((uint4)(pa, pa, pb, pb) >> (uint4)(0u, 2u, 0u, 2u)) | (uint4)(0xCCCCCCCCu)) ^     \
          ((((uint4)(qq) >> (uint4)(0u, 1u, 2u, 3u)) & (uint4)(0x11111111u)) * 12u))
// column block b's s4 operands and f16 scale from its tile tl: an int4 tile, an int3 one
#define TILE4_LOAD(tl, b)                                                                          \
  {                                                                                                \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                               \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                               \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)((tl) + 128)));   \
  }
#define TILE3_LOAD(tl, b)                                                                                  \
  {                                                                                                        \
    const uint4 p = intel_sub_group_block_read4(tl);                                                       \
    const uint2 q = intel_sub_group_block_read2((tl) + 64);                                                \
    bw[b][0] = T3_HALF(p.s0, p.s1, q.s0);                                                                  \
    bw[b][1] = T3_HALF(p.s2, p.s3, q.s1);                                                                  \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)((tl) + TILE3_SCALES)));  \
  }
// one group's DPAS: rows' 8-row block a (its two k32 halves a0, a1, its rows' scales xr) against every column block
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }

#ifdef PF_MOE_I8_GU
// ---- gate||up + SiLU + int8 h ---------------------------------------------------------------------------------
#define HN (N / 2)
#define HG (HN / GROUP)
#define SPG (2 * GROUP / CN)
#define A_LPR (WGN * WGR >= 32 ? 8 : WGN * WGR >= 16 ? 4 : 2)
#define A_KPL (GROUP / A_LPR)
#if NB % 2 || WG_N % (2 * GROUP) || CN > 2 * GROUP || WGN * WGR < 8 || WGN > 32 || !SILU_SIG
#error "pf_moe_i8_x3 gate||up (private form): the public form's shapes, the SiLU table"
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

#define A_STAGE(gg)                                                                              \
  do {                                                                                           \
    a_next = a_tok == NONE ? (AV)(0u) : AV_LOAD(0, (const __global uint*)(a_src + (gg) * GROUP)); \
    if (a_k == 0) x_next = a_tok == NONE ? 0.0f : xs_a[(size_t)a_tok * G + (gg)];                \
  } while (0)
#define A_STORE(bf)                                                                   \
  do {                                                                                \
    if (stager) {                                                                     \
      *(__local AV*)((__local uchar*)a_slm[bf] + a_dst) = a_next;                     \
      if (a_k == 0) x_slm[bf][a_row] = x_next;                                        \
    }                                                                                 \
  } while (0)
// The item's groups over block Wb, tiles of TW words read by LOAD, a lane's 64-byte line of a tile prefetched into L1
// PF_W groups ahead (lanes 0..PFL cover the tile): the public form's sequence, the A rows staged one group ahead
// (three buffers and the split barrier).
#define GU_GROUPS(Wb, TW, PFL, LOAD)                                                                               \
  {                                                                                                                \
    __global const uint* wt = (Wb) + (size_t)(nb / 16u) * G * TW;   /* group 0's tile of column block 0 */         \
    const uint pf_off = 16u * min(lane, PFL);                                                                      \
    for (uint d = 0; d < PF_W && d < G; ++d) {                                                                     \
      _Pragma("unroll") for (int b = 0; b < NB; ++b)                                                               \
        __builtin_IB_lsc_prefetch_global_uint(wt + ((size_t)b * G + d) * TW + pf_off, 0, LSC_LDCC_L1C_L3C);        \
    }                                                                                                              \
    A_STAGE(0u);                                                                                                   \
    A_STORE(0);                                                                                                    \
    if (G > 1) A_STAGE(1u);                                                                                        \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    for (uint g = 0; g < G; ++g, wt += TW) {                                                                       \
      if (g + PF_W < G) {                                                                                          \
        _Pragma("unroll") for (int b = 0; b < NB; ++b)                                                             \
          __builtin_IB_lsc_prefetch_global_uint(wt + ((size_t)b * G + PF_W) * TW + pf_off, 0, LSC_LDCC_L1C_L3C);   \
      }                                                                                                            \
      _Pragma("unroll") for (int b = 0; b < NB; ++b) LOAD(wt + (size_t)b * G * TW, b)                              \
      if (g + 1 < G) {                                                                                             \
        A_STORE((g + 1) % 3u);                                                                                     \
        if (g + 2 < G) A_STAGE(g + 2);                                                                             \
      }                                                                                                            \
      intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);                                                        \
      __local const ushort* restrict ab = (__local const ushort*)a_slm[g % 3u];                                    \
      __local const float* restrict xb = x_slm[g % 3u];                                                            \
      _Pragma("unroll") for (int a = 0; a < NAH; ++a)                                                              \
        if (rh * NAH + (uint)a < 4u || full) {   /* this sub-group's 8-row block rh NAH + a */                     \
          const uint ag = rh * NAH + (uint)a;                                                                      \
          const short8 a0 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag) * 128u));                      \
          const short8 a1 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag + 1u) * 128u));                 \
          const float8 xr = vload8(0, xb + 8u * ag);                                                               \
          GROUP_DPAS(a0, a1, xr, a)                                                                                \
        }                                                                                                          \
      intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                                          \
    }                                                                                                              \
  }

__attribute__((reqd_work_group_size(SG * WGN * WGR, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_gu(__global const uint* restrict items, __global const uchar* restrict xq,
                           __global const float* restrict xs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict h,
                           __global uchar* restrict hq, __global float* restrict hs,
                           __global const uint* restrict row_tok, uint bf16_rows,
                           __global const ushort* restrict sig, __global const uchar* restrict xqr,
                           __global const float* restrict xsr) {
  const uint it = get_group_id(1);
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;   // uniform; the barriers below follow
  if (e != EXPERTS && W == 0) return;
  const uint row0 = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = WGR == 1 ? get_sub_group_id() : get_sub_group_id() % WGN;   // column sub-group
  const uint rh = WGR == 1 ? 0u : get_sub_group_id() / WGN, lane = get_sub_group_local_id();   // row sub-group
  const uint nb = get_group_id(0) * WG_N + CN * s;
  const bool full = rows >= 64u;
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
  // A image of a group: row 8 blk + r, byte j of the 64 at ((blk 2 + j / 32) 8 + r) 32 + j % 32 - lane l of a k32
  // DPAS operand holds row r's bytes 2 l, 2 l + 1
  __local uint a_slm[3][R * GROUP / 4];
  __local float x_slm[3][R];
  const uint lid = get_local_id(0);
  const bool stager = lid < R * A_LPR;
  const uint a_row = lid / A_LPR, a_k = A_KPL * (lid % A_LPR);
  const uint a_tok = stager && a_row < rows ? row_tok[row0 + a_row] : NONE;
  // a routed item reads the rotated rows
  const __global uchar* restrict a_src = (e == EXPERTS ? xq : xqr) + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k;
  const __global float* restrict xs_a = e == EXPERTS ? xs : xsr;
  const uint a_dst = (((a_row / 8u) * 2u + a_k / 32u) * 8u + a_row % 8u) * 32u + a_k % 32u;
  AV a_next;
  float x_next = 0.0f;
  if (e == EXPERTS) {   // uniform across the work-group: one expert an item
    GU_GROUPS(W_sh, TILE_U32, 8u, TILE4_LOAD)
  } else {
    GU_GROUPS(ROUTED_BLOCK(e), TILE3_U32, 6u, TILE3_LOAD)
  }

  // pf_moe_gemm.cl's SiLU chain: atom 2p gate, 2p + 1 its up; h's bf16 value back into the gate's accumulator
  const int live = min((int)R, (int)rows);
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      float8 hv;
#define PF_SILU_ROW(r) hv.s##r = bf16f(X3_RNE(bf16f(sig[X3_RNE(gv.s##r)]) * bf16f(X3_RNE(uv.s##r))));
      PF_SILU_ROW(0) PF_SILU_ROW(1) PF_SILU_ROW(2) PF_SILU_ROW(3) PF_SILU_ROW(4) PF_SILU_ROW(5) PF_SILU_ROW(6)
      PF_SILU_ROW(7)
#undef PF_SILU_ROW
      acc[a][2 * p] = hv;
    }
  if (bf16_rows == 2u || (e == EXPERTS && bf16_rows == 1u)) {   // uniform: the rows bf16 into h
    __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort xv[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) xv[r] = (ushort)(as_uint(acc[a][2 * p][r]) >> 16);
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
        qv[r] = (uchar)convert_char_sat_rte(acc[a][2 * p][r] *
                                            intel_sub_group_shuffle(inv[(8 * a + r) / SG], (8 * a + r) % SG));
      intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)(hq + (size_t)row0 * HN), HN, live, HN,
                                                (int2)((int)(hc + 16u * (uint)p), 8 * (int)(rh * NAH) + 8 * a), qv);
    }
#undef RI
}

// The variant's other two entries, the public source's verbatim.
// x [C][K] bf16 -> int8 a token and 64-k group, xq [C][K] and xs [C][K / 64] (s = max |x| / 127, 0 for an all-zero
// group): one sub-group a token, two 64-k groups a step.
#if K % 128 != 0
#error "pf_moe_i8_quant: K whole 128-column pairs of 64-k groups"
#endif
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_quant(__global const ushort* restrict x, __global uchar* restrict xq,
                              __global float* restrict xs, uint C) {
  const uint t = get_group_id(0) * 4u + get_sub_group_id();
  if (t >= C) return;
  const uint lane = get_sub_group_local_id();
#pragma unroll 4
  for (uint g = 0; g < G; g += 2) {
    const ushort8 v = intel_sub_group_block_read_us8(x + (size_t)t * K + g * GROUP);
    const float4 fa = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float4 fb = (float4)(bf16f(v.s4), bf16f(v.s5), bf16f(v.s6), bf16f(v.s7));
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
// h bf16 [rows][N / 2] -> hq int8 [rows][N / 2] and hs [rows / 8][N / 128][8]: the gate||up epilogue's quantisation,
// one sub-group a row.
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_hquant(__global const ushort* restrict h, __global uchar* restrict hq,
                               __global float* restrict hs, uint rows) {
  const uint r = get_group_id(0) * 4u + get_sub_group_id();
  if (r >= rows) return;
  const uint lane = get_sub_group_local_id();
  for (uint g = 0; g < HG; ++g) {
    const ushort4 v = intel_sub_group_block_read_us4(h + (size_t)r * HN + g * GROUP);
    const float4 f = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float m = sub_group_reduce_max(fmax(fmax(fabs(f.s0), fabs(f.s1)), fmax(fabs(f.s2), fabs(f.s3))));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    intel_sub_group_block_write_uc4(hq + (size_t)r * HN + g * GROUP, as_uchar4(convert_char4_sat_rte(f * inv)));
    if (lane == 0u) hs[((size_t)(r / 8u) * HG + g) * 8u + r % 8u] = m / 127.0f;
  }
}
#endif  // PF_MOE_I8_GU

#ifdef PF_MOE_I8_DN
// ---- down over int8 h -----------------------------------------------------------------------------------------
#if WGR != 2 || !DN_A8
#error "pf_moe_i8_x3 down (private form): WGR 2, the 8-row A messages (DN_A8)"
#endif
ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1,
                                                           int2 coord);
// The sub-group's groups over block Wb, tiles of TW words read by LOAD, a lane's 64-byte line of a tile prefetched
// into L1 PF_W groups ahead (lanes 0..PFL cover the tile); an 8-row block of A a message, straight into the DPAS
// operands.
#define DN_GROUPS(Wb, TW, PFL, LOAD)                                                                               \
  {                                                                                                                \
    __global const uint* wt = (Wb) + (size_t)(nb / 16u) * G * TW;   /* group g's tile of column block 0 */         \
    __global const float* hp = hs + (size_t)(mb / 8u + NAH * rh) * G * 8u;   /* the first 8-row block's scales */   \
    const uint pf_off = 16u * min(lane, PFL);                                                                      \
    for (uint d = 0; d < PF_W && d < G; ++d) {                                                                     \
      _Pragma("unroll") for (int b = 0; b < NB; ++b)                                                               \
        __builtin_IB_lsc_prefetch_global_uint(wt + ((size_t)b * G + d) * TW + pf_off, 0, LSC_LDCC_L1C_L3C);        \
    }                                                                                                              \
    for (uint g = 0; g < G; ++g, wt += TW, hp += 8) {                                                              \
      if (g + PF_W < G) {                                                                                          \
        _Pragma("unroll") for (int b = 0; b < NB; ++b)                                                             \
          __builtin_IB_lsc_prefetch_global_uint(wt + ((size_t)b * G + PF_W) * TW + pf_off, 0, LSC_LDCC_L1C_L3C);   \
      }                                                                                                            \
      _Pragma("unroll") for (int b = 0; b < NB; ++b) LOAD(wt + (size_t)b * G * TW, b)                              \
      _Pragma("unroll") for (int a = 0; a < NAH; ++a) {                                                            \
        const ushort16 av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(                                     \
            (long)(Ab + (size_t)(8 * a) * K), K - 1, 7, K - 1, (int2)((int)(g * GROUP / 2u), 0));                  \
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);                                                 \
        const float8 xr = vload8(0, hp + (size_t)a * G * 8u);                                                      \
        GROUP_DPAS(a0, a1, xr, a)                                                                                  \
      }                                                                                                            \
    }                                                                                                              \
  }

__attribute__((reqd_work_group_size(SG * WGM * WGR * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_dn(__global const uint* restrict items, __global const uchar* restrict A,
                           __global const float* restrict hs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict out) {
  const uint it0 = get_group_id(1) * WGM;   // WGM items a work-group, the scan padded NONE to a multiple
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint mg = s / (WGN * WGR), rh = s / WGN % WGR, ng = s % WGN;   // item, row part, column block
  const uint it = it0 + mg;
  const uint e = items[4 * it];
  // the second row part of a 32-row item idles as an absent item does
  const bool act = e != NONE && (e == EXPERTS ? W_sh != 0 : W != 0) && (rh == 0u || items[4 * it + 2] >= 64u);
  if (items[4 * it0] == NONE) return;   // uniform: the NONE tail is contiguous
  if (!act) return;                     // uniform across the sub-group; no barrier here
  const uint mb = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint nb = get_group_id(0) * WG_N + CN * ng;
  __global const uchar* restrict Ab = A + (size_t)(mb + 8u * NAH * rh) * K;   // this row part's first row
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
  if (e == EXPERTS) {   // uniform across the sub-group: one expert an item
    DN_GROUPS(W_sh, TILE_U32, 8u, TILE4_LOAD)
  } else {
    DN_GROUPS(ROUTED_BLOCK(e), TILE3_U32, 6u, TILE3_LOAD)
  }
  // the bf16 rounding is the hardware's (to nearest even, as rne_bf16 on every finite sum): one mov a register
  const int live = min((int)R, (int)rows);
  __global ushort* restrict Y = out + (size_t)mb * N;
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      ushort yv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(acc[a][b][r]);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                                 (int2)((int)(nb + 16u * (uint)b), 8 * (int)(NAH * rh) + 8 * a), yv);
    }
}
#endif  // PF_MOE_I8_DN
