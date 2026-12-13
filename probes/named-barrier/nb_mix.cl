// The smallest kernel that mixes IGC's work-group barrier (barrier(), id 0) with an inline vISA named barrier.
// 8 sub-groups of 16; each lane reads the lane 16 above it after a barrier: once after WGB's barrier (barrier() when
// WGB 1, else the inline one), then ROUNDS times through the inline named barrier ID.
//   WGB 1      the first barrier is barrier()
//   WGB_AFTER  barrier() comes after the inline rounds instead
//   ID         the inline named barrier's id (default 1)
//   RESERVE n  a named_barrier_init(n) that is never waited on: IGC then counts the kernel's named barriers
//   DEAD       the inline rounds sit in a branch that never runs (out null): only the barrier count is raised
// out[g 128 + lid] = ((lid + 16) & 127) + the sum over rounds of val(r, (lid + 16) & 127).
#define ROUNDS 8
#ifndef ID
#define ID 1
#endif
#ifndef WGB
#define WGB 0
#endif
#define STR_(x) #x
#define STR(x) STR_(x)
#define NB_ALL(id, n) do { mem_fence(CLK_LOCAL_MEM_FENCE); \
  __asm__ volatile("nbarrier.signal " STR(id) ":ub " STR(n) ":ub\n" "nbarrier.wait " STR(id) ":ub\n" ::: "memory"); } while (0)
inline int val(int r, int i) { return (r + 1) * 1000 + i; }
__attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  local int t0[128], t1[128];
  const uint lid = get_local_id(0), nb = (lid + 16) & 127;
  out += get_group_id(0) * 128;
#ifdef RESERVE
  local NamedBarrier_t *reserve = named_barrier_init(RESERVE);
  if (out == 0) work_group_named_barrier(reserve, CLK_LOCAL_MEM_FENCE);
#endif
  t0[lid] = lid;
#if WGB
  barrier(CLK_LOCAL_MEM_FENCE);
#else
  NB_ALL(ID, 8);
#endif
  int acc = t0[nb];
#ifdef DEAD
  if (out == 0)
#endif
  for (int r = 0; r < ROUNDS; ++r) {
    t1[lid] = val(r, lid);
    NB_ALL(ID, 8);
    acc += t1[nb];
    NB_ALL(ID, 8);
  }
#ifdef WGB_AFTER
  t0[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  acc = t0[lid];
#endif
  out[lid] = acc;
}
