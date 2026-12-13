// Route 1: OpenCL C named_barrier_init / work_group_named_barrier (IGC's NamedBarriersResolution).
#include "nb_common.h"
#ifdef NO_BARRIER
#define NB_SYNC(b) ((void)0)
#else
#define NB_SYNC(b) work_group_named_barrier(b, CLK_LOCAL_MEM_FENCE)
#endif
__attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  out += get_group_id(0) * 96;
  local int tile[32];
  local int tile2[64];
  local NamedBarrier_t *setA = named_barrier_init(4);   // sub-groups 0..3
  local NamedBarrier_t *setB = named_barrier_init(4);   // sub-groups 4..7
  uint sg = get_sub_group_id();
  uint lane = get_sub_group_local_id();
  int acc = 0;
  if (sg < 4) {
    for (int r = 0; r < ROUNDS; ++r) {
      if (sg < 2) {
        int x = 0;
        for (int s = 0; s < SPIN; ++s) x += s ^ r;       // make producers late
        tile[sg * 16 + lane] = val(r, sg * 16 + lane) + (x == 12345);
      }
      NB_SYNC(setA);
      if (sg >= 2) acc += tile[(sg - 2) * 16 + lane];
      NB_SYNC(setA);
    }
    if (sg >= 2) out[(sg - 2) * 16 + lane] = acc;
  } else {
    for (int r = 0; r < ROUNDS; ++r) {
      tile2[(sg - 4) * 16 + lane] = val(r, (sg - 4) * 16 + lane);
      NB_SYNC(setB);
      acc += tile2[((sg - 4 + 1) & 3) * 16 + lane];
      NB_SYNC(setB);
    }
    out[32 + (sg - 4) * 16 + lane] = acc;
  }
}
