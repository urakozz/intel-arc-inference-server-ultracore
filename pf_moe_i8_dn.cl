// pf_moe_i8_dn, private form of the engine's pf_moe_i8dn_* variants (src/kernels/prefill/pf_moe_i8.cl's down over
// int8 h: NB 4, WGR 2, WGM 2, DN_A8 on the tp cards). Same entry, arguments, launch grid, work-group and every output
// byte (qwen4exp_pf_glue_test --moe-i8-against the public binaries); what differs:
//
// - The output stores: 8 rows x 32 columns a message. Xe2's 2D block store is at most 8 rows and 64 bytes a row
//   (IGC's write table: 16-bit words 1..8 rows x 2..32 columns), so the widest bf16 store is two adjacent 16-column
//   blocks' 8 rows, 512 bytes; the public form stores 8 x 16. Its register image is a ushort16 a lane whose word 2 r
//   is row r of the left block (column = lane) and word 2 r + 1 row r of the right one: the two blocks' accumulators
//   convert straight into it. 16 messages a sub-group become 8. (probes/dn-store: the store shapes, st_shapes.cl.)
// - DN_A8 (the tp cards: K 256 / 320): the loads software-pipelined. An active sub-group's loop is one basic block
//   (with WGR 2 an active sub-group runs all four 8-row blocks: row part 0 is rows 0-31, row part 1 runs only on a
//   full item, so the public per-block test is the hoisted act); group g + 1's weight tiles, column scales and row
//   scales are read into registers while group g computes, and each 8-row block's A is read one block ahead, across
//   the group boundary. On one card's shapes (K 512 / 640, A in 32-row messages) the same pipelining loses (8-row A
//   messages 1.04-1.09x at 8192 rows; with 32-row A it spills), so they keep the public loop.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS) || !defined(PF_MOE_I8_DN)
#error "pf_moe_i8_dn (private form): the down variant's defines"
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
#if N % WG_N != 0 || K % GROUP != 0 || NB % 2 || WGR != 2
#error "pf_moe_i8_dn (private form): whole work-group blocks, whole 64-k groups, column blocks in pairs, WGR 2"
#endif

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);
ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1,
                                                           int2 coord);
void __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(long base, int width_m1, int height_m1, int pitch_m1,
                                                        int2 coord, ushort16 val);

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
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
// group gg's 8-row block a of A, one message straight into the DPAS operands
#define A8_READ(gg, a)                                                                                    \
  __builtin_IB_subgroup_block_read_flat_u16_m8k16v2((long)(Ab + (size_t)(8 * (a)) * K), K - 1, 7, K - 1,   \
                                                    (int2)((int)((gg) * GROUP / 2u), 0))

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
  const uint pf_off = 16u * min(lane, 8u);
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
#if DN_A8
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
    ushort16 avn = A8_READ(0u, 0);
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
      if (g + 1 < G) {   // group g + 1's tiles and scales, read while group g computes
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          __global const uint* tl = wt + TILE_U32 + (size_t)b * G * TILE_U32;
          wr[b] = intel_sub_group_block_read8(tl);
          wsr[b] = intel_sub_group_block_read_us((__global const ushort*)(tl + 128));
        }
#pragma unroll
        for (int a = 0; a < NAH; ++a) xrn[a] = vload8(0, hp + 8 + (size_t)a * G * 8u);
      }
#pragma unroll
      for (int a = 0; a < NAH; ++a) {
        const ushort16 av = avn;   // the next block's A, read one block ahead
        if (a + 1 < NAH) avn = A8_READ(g, a + 1);
        else if (g + 1 < G) avn = A8_READ(g + 1, 0);
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);
        GROUP_DPAS(a0, a1, xr[a], a)
      }
    }
  }
#else
  const bool full = rows >= 64u;
  for (uint d = 0; d < PF_W && d < G; ++d) { if (act) DN_PREFETCH(wt + d * TILE_U32) }
  for (uint g = 0; g < G; ++g, wt += TILE_U32, hp += 8) {
    if (g + PF_W < G) { if (act) DN_PREFETCH(wt + PF_W * TILE_U32) }
    if (act) DN_LOAD(wt)
    // 32 rows x 64 int8 k a message: afrag[c 32 + i] = the k32 half c of row i
    ushort afrag[64];
    if (act)
      intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)Ab, K, 32, K, (int2)((int)(g * GROUP / 2u), 0),
                                                 afrag);
#pragma unroll
    for (int a = 0; a < NAH; ++a)
      if (act && (NAH * rh + (uint)a < 4u || full)) {
        const short8 a0 = as_short8(vload8(0, afrag + (uint)(8 * a)));
        const short8 a1 = as_short8(vload8(0, afrag + (uint)(32 + 8 * a)));
        const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
        GROUP_DPAS(a0, a1, xr, a)
      }
  }
#endif
  // two column blocks a message: word 2 r the left block's row r, word 2 r + 1 the right block's; the bf16
  // rounding is the hardware's, as the public form's
  const int live = act ? min((int)R, (int)rows) : 0;
  __global ushort* restrict Y = out + (size_t)mb * N;
  if (act)
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort16 yv;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          yv[2 * r] = intel_convert_bfloat16_as_ushort(acc[a][2 * p][r]);
          yv[2 * r + 1] = intel_convert_bfloat16_as_ushort(acc[a][2 * p + 1][r]);
        }
        __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(
            (long)Y, N * 2 - 1, live - 1, N * 2 - 1, (int2)((int)(nb + 32u * (uint)p), 8 * (int)(NAH * rh) + 8 * a),
            yv);
      }
}
