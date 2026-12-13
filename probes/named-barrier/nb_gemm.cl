// The gate||up k-loop of the engine's pf_moe_i8_gu (int8 rows x int4 expert blocks on the int8 DPAS, one sort item of
// 64 rows a work-group, WGN sub-groups of 32 columns, A staged through local memory as the DPAS register image), in
// four forms that differ only in who stages A and how the stage is handed over:
//   FORM 0  every sub-group stages and computes: three buffers and the split work-group barrier (the engine's loop)
//   FORM 1  every sub-group stages and computes: two buffers and one named barrier (id 1) a group, all signal + wait
//   FORM 3  FORM 0's three buffers with the split barrier on named barrier 1 (signal, compute, wait; IGC lowers
//           FORM 0's split barrier to the same id 1), the prologue's barrier on it too; MIX keeps the prologue's
//           barrier() and hangs the card (IGC marks it active-threads-only beside an inline named barrier: README)
//   FORM 2  P extra sub-groups only stage, the WGN only compute: DEPTH buffers, buffer j full on id 1 + j (P producers,
//           WGN consumers) and empty on id 1 + DEPTH + j (WGN producers, P consumers)
// WGM 2 (any form): two row sub-groups a column block, 32 rows each (half the accumulators: a 128-GRF build fits),
// WGN x WGM computing sub-groups.
// Every form computes the same int32 sums in the same k order and the same fp32 rescale; the epilogue folds each
// 8-row block's 8 accumulators (bits) of a lane into one word: out[((item 8 + 8-row block) (N / 16) + 16-column
// block) 16 + lane], the same words whatever the sub-group layout.
// OCC: lid 0 counts the work-groups resident at once (occ[0] live, occ[1] the peak).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#ifndef FORM
#define FORM 0
#endif
#ifndef K
#define K 2048
#endif
#ifndef N
#define N 1024
#endif
#ifndef EXPERTS
#define EXPERTS 256
#endif
#ifndef WGN
#define WGN 16
#endif
#ifndef WGM
#define WGM 1
#endif
#ifndef P
#define P 2
#endif
#ifndef DEPTH
#define DEPTH 3
#endif
#define NB 2
#define PF_W 2
#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define NA 8
#define NAH (NA / WGM)   /* 8-row blocks a sub-group */
#define NC (WGN * WGM)   /* computing sub-groups */
#define R 64
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#define BLK_U32 ((size_t)(N / 16) * G * TILE_U32)
#define STR_(x) #x
#define STR(x) STR_(x)
#if FORM == 2
#define WG_SG (NC + P)
#else
#define WG_SG NC
#endif

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

#define LOAD_GROUP(gg)                                                                             \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32;  \
    const uint8 v = intel_sub_group_block_read8(tl);                                               \
    bw[b][0] = as_int4(v.lo ^ (uint4)(0x88888888u));                                               \
    bw[b][1] = as_int4(v.hi ^ (uint4)(0x88888888u));                                               \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + 128)));     \
  }
#define PREFETCH_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * TILE_U32 + pf_off, 0, LSC_LDCC_L1C_L3C);
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i4_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i4_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
// one 64-k group's DPAS over buffer bf's A image and row scales
#define COMPUTE(bf)                                                                              \
  do {                                                                                           \
    __local const ushort* restrict ab = (__local const ushort*)a_slm[bf];                        \
    __local const float* restrict xb = x_slm[bf];                                                \
    _Pragma("unroll") for (int a = 0; a < NAH; ++a) if (m * NAH + a < 4 || full) {               \
      const uint ag = m * NAH + (uint)a;                                                         \
      const short8 a0 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag) * 128u));         \
      const short8 a1 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag + 1u) * 128u));    \
      const float8 xr = vload8(0, xb + 8u * ag);                                                 \
      GROUP_DPAS(a0, a1, xr, a)                                                                  \
    }                                                                                            \
  } while (0)

// named barriers through inline vISA: type 0 all signal (n threads), 1 producer, 2 consumer
#define NB_SIGNAL_ALL(id, n) do { mem_fence(CLK_LOCAL_MEM_FENCE); \
  __asm__ volatile("nbarrier.signal " STR(id) ":ub " STR(n) ":ub\n" ::: "memory"); } while (0)
#define NB_WAIT(id) __asm__ volatile("nbarrier.wait " STR(id) ":ub\n" ::: "memory")
#define NB_PRODUCE(id, p, c) do { mem_fence(CLK_LOCAL_MEM_FENCE); \
  __asm__ volatile("nbarrier.signal " STR(id) ":ub 1:uw " STR(p) ":ub " STR(c) ":ub\n" ::: "memory"); } while (0)
#define NB_CONSUME(id, p, c) \
  __asm__ volatile("nbarrier.signal " STR(id) ":ub 2:uw " STR(p) ":ub " STR(c) ":ub\n" "nbarrier.wait " STR(id) ":ub\n" ::: "memory")

__attribute__((reqd_work_group_size(SG * WG_SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void nbg(__global const uint* restrict items, __global const uchar* restrict xq,
                  __global const float* restrict xs, __global const uint* restrict W,
                  __global const uint* restrict W_sh, __global uint* restrict out,
                  __global const uint* restrict row_tok, __global volatile uint* occ) {
  const uint it = get_group_id(1);
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;
  const uint row0 = items[4 * it + 1];
  const uint rows = items[4 * it + 2];
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint cs = s % WGN, m = s / WGN;   // column block, row half (stagers: m >= WGM)
  const uint nb = get_group_id(0) * WG_N + CN * cs;
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
  const bool full = rows >= 64u;
  const uint pf_off = 16u * min(lane, 8u);
#ifdef OCC
  if (get_local_id(0) == 0) atomic_max(&occ[1], atomic_inc(&occ[0]) + 1u);
#endif
#ifdef SLM_PAD   /* debug: SLM_PAD words more local memory a work-group (fewer work-groups an Xe-core) */
  __local uint pad[SLM_PAD];
  if (occ == 0) { pad[get_local_id(0)] = 1u; out[0] = pad[(get_local_id(0) + 1u) % SLM_PAD]; }
#endif
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  int4 bw[NB][2];
  float sc[NB];
#if FORM == 1
#define NBUF 2
#elif FORM == 2
#define NBUF DEPTH
#else
#define NBUF 3
#endif
  __local uint a_slm[NBUF][R * GROUP / 4];
  __local float x_slm[NBUF][R];

#if FORM != 2
  // ---- every sub-group stages: the engine's staging (A_LPR lanes a row, A_KPL bytes a lane)
#define A_LPR (NC >= 32 ? 8 : NC >= 16 ? 4 : 2)
#define A_KPL (GROUP / A_LPR)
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
#if FORM == 1
  NB_SIGNAL_ALL(1, NC);
  NB_WAIT(1);
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g)
    if (g + 1 < G) {
      A_STORE((g + 1) % 2u);
      if (g + 2 < G) A_STAGE(g + 2);
    }
    COMPUTE(g % 2u);
    NB_SIGNAL_ALL(1, NC);
    NB_WAIT(1);
  }
#else
#if FORM == 3 && !defined(MIX)
  NB_SIGNAL_ALL(1, NC);
  NB_WAIT(1);
#else
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g)
    if (g + 1 < G) {
      A_STORE((g + 1) % 3u);
      if (g + 2 < G) A_STAGE(g + 2);
    }
#if FORM == 3
    NB_SIGNAL_ALL(1, NC);
#else
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
#endif
    COMPUTE(g % 3u);
#if FORM == 3
    NB_WAIT(1);
#else
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
#endif
  }
#endif
#else
  // ---- FORM 2: sub-groups NC.. stage, 0..NC-1 compute
#define FULL_ID(j) (1 + (j))
#define EMPTY_ID(j) (1 + DEPTH + (j))
#define PRW (R / (4 * P))   /* rows a producer lane: 4 lanes a row, 16 bytes a lane */
  if (s >= NC) {
    const uint pl = (s - NC) * SG + lane;
    const uint a_k = 16u * (pl % 4u), rb = pl / 4u;
    uint tok[PRW];
    uint4 av[PRW];
    float xv[PRW];
#pragma unroll
    for (int i = 0; i < PRW; ++i) {
      const uint row = rb + 4u * P * (uint)i;
      tok[i] = row < rows ? row_tok[row0 + row] : NONE;
    }
#define P_LOAD(gg)                                                                                         \
    _Pragma("unroll") for (int i = 0; i < PRW; ++i) {                                                      \
      av[i] = tok[i] == NONE ? (uint4)(0u) : vload4(0, (const __global uint*)(xq + (size_t)tok[i] * K + (gg) * GROUP + a_k)); \
      xv[i] = tok[i] == NONE || a_k != 0u ? 0.0f : xs[(size_t)tok[i] * G + (gg)];                        \
    }
#define P_STORE(bf)                                                                                        \
    _Pragma("unroll") for (int i = 0; i < PRW; ++i) {                                                      \
      const uint row = rb + 4u * P * (uint)i;                                                              \
      *(__local uint4*)((__local uchar*)a_slm[bf] + (((row / 8u) * 2u + a_k / 32u) * 8u + row % 8u) * 32u + a_k % 32u) = av[i]; \
      if (a_k == 0u) x_slm[bf][row] = xv[i];                                                               \
    }
#define P_STEP(j)                                                                 \
    if (g + (j) < G) {                                                            \
      if (g + (j) >= DEPTH) NB_CONSUME(EMPTY_ID(j), NC, P);                      \
      P_STORE(j)                                                                  \
      NB_PRODUCE(FULL_ID(j), P, NC);                                             \
      if (g + (j) + 1 < G) { P_LOAD(g + (j) + 1) }                                \
    }
    P_LOAD(0u)
    for (uint g = 0; g < G; g += DEPTH) {
      P_STEP(0)
      P_STEP(1)
#if DEPTH > 2
      P_STEP(2)
#endif
#if DEPTH > 3
      P_STEP(3)
#endif
    }
    // take the last DEPTH empty phases, so every phase of every id has all its members
    // the last DEPTH groups' empty ids, oldest first
    _Pragma("unroll") for (int q = DEPTH; q >= 1; --q) {
      if (G >= q) {
        const uint lj = (G - q) % DEPTH;
        if (lj == 0) NB_CONSUME(EMPTY_ID(0), NC, P);
        else if (lj == 1) NB_CONSUME(EMPTY_ID(1), NC, P);
#if DEPTH > 2
        else if (lj == 2) NB_CONSUME(EMPTY_ID(2), NC, P);
#endif
#if DEPTH > 3
        else NB_CONSUME(EMPTY_ID(3), NC, P);
#endif
      }
    }
    return;
  }
  for (uint d = 0; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
#define C_STEP(j)                                                                 \
  if (g + (j) < G) {                                                              \
    if (g + (j) + PF_W < G) { PREFETCH_GROUP(g + (j) + PF_W) }                    \
    LOAD_GROUP(g + (j))                                                           \
    NB_CONSUME(FULL_ID(j), P, NC);                                               \
    COMPUTE(j);                                                                   \
    NB_PRODUCE(EMPTY_ID(j), NC, P);                                              \
  }
  for (uint g = 0; g < G; g += DEPTH) {
    C_STEP(0)
    C_STEP(1)
#if DEPTH > 2
    C_STEP(2)
#endif
#if DEPTH > 3
    C_STEP(3)
#endif
  }
#endif

#ifdef OCC
  if (get_local_id(0) == 0) atomic_dec(&occ[0]);
#endif
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      uint hsh = 0x811C9DC5u;
#pragma unroll
      for (int r = 0; r < 8; ++r) hsh = (hsh ^ as_uint(acc[a][b][r])) * 0x01000193u;
      out[(((size_t)it * NA + m * NAH + (uint)a) * (N / 16) + (nb / 16u + (uint)b)) * SG + lane] = hsh;
    }
}
