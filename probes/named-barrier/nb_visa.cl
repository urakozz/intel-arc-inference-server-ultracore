// Route 4: inline vISA (__asm__ in OpenCL C): nbarrier.signal / nbarrier.wait on barrier ids picked here.
// The OpenCL builtin named_barrier_init is called once only to make IGC reserve the kernel's named-barrier count.
#include "nb_common.h"
#ifdef NO_BARRIER
#define ARRIVE(id, p, c) ((void)0)
#define WAIT(id, p, c) ((void)0)
#define ARRIVEWAIT(id, n) ((void)0)
#else
// the gateway signal does not fence SLM: the writes land first
#define ARRIVE(id, p, c) do { mem_fence(CLK_LOCAL_MEM_FENCE); \
  __asm__ volatile("nbarrier.signal " #id ":ub 1:uw " #p ":ub " #c ":ub\n"); } while (0)
#define WAIT(id, p, c) do { \
  __asm__ volatile("nbarrier.signal " #id ":ub 2:uw " #p ":ub " #c ":ub\n" "nbarrier.wait " #id ":ub\n"); } while (0)
#define ARRIVEWAIT(id, n) do { mem_fence(CLK_LOCAL_MEM_FENCE); \
  __asm__ volatile("nbarrier.signal " #id ":ub " #n ":ub\n" "nbarrier.wait " #id ":ub\n"); } while (0)
#endif
__attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  out += get_group_id(0) * 96;
  local int tile[32];
  local int tile2[64];
#ifdef RESERVE
  local NamedBarrier_t *reserve = named_barrier_init(RESERVE);
  if (out == 0) work_group_named_barrier(reserve, CLK_LOCAL_MEM_FENCE);
#endif
  uint sg = get_sub_group_id();
  uint lane = get_sub_group_local_id();
  int acc = 0;
  if (sg < 2) {
    for (int r = 0; r < ROUNDS; ++r) {
      if (r > 0) WAIT(2, 2, 2);
      int x = 0;
      for (int s = 0; s < SPIN; ++s) x += s ^ r;
      tile[sg * 16 + lane] = val(r, sg * 16 + lane) + (x == 12345);
      ARRIVE(1, 2, 2);
    }
  } else if (sg < 4) {
    for (int r = 0; r < ROUNDS; ++r) {
      WAIT(1, 2, 2);
      acc += tile[(sg - 2) * 16 + lane];
      ARRIVE(2, 2, 2);
    }
    out[(sg - 2) * 16 + lane] = acc;
  } else {
    for (int r = 0; r < ROUNDS; ++r) {
      tile2[(sg - 4) * 16 + lane] = val(r, (sg - 4) * 16 + lane);
      ARRIVEWAIT(3, 4);
      acc += tile2[((sg - 4 + 1) & 3) * 16 + lane];
      ARRIVEWAIT(3, 4);
    }
    out[32 + (sg - 4) * 16 + lane] = acc;
  }
}
