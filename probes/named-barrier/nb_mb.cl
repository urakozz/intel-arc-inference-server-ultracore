// Route 2: IGC's manageable barriers (intel_manageable_barrier_*), the asymmetric form: producers only arrive,
// consumers wait, on the hardware named barrier an id from a per-group pool picks.
#include "nb_common.h"
#ifdef NO_BARRIER
#define ARRIVE(b) ((void)0)
#define WAIT(b) ((void)0)
#define ARRIVEWAIT(b) ((void)0)
#else
#define ARRIVE(b) intel_manageable_barrier_arrive(b)
#define WAIT(b) intel_manageable_barrier_wait(b)
#define ARRIVEWAIT(b) intel_manageable_barrier_arrivewait(b)
#endif
__attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  out += get_group_id(0) * 96;
  local int tile[32];
  local int tile2[64];
  manageable_barrier_t *full = intel_manageable_barrier_init(2, 2);    // sub-groups 0,1 arrive; 2,3 wait
  manageable_barrier_t *empty = intel_manageable_barrier_init(2, 2);   // sub-groups 2,3 arrive; 0,1 wait
  manageable_barrier_t *setB = intel_manageable_barrier_init(4, 4);    // sub-groups 4..7, all arrive and wait
  uint sg = get_sub_group_id();
  uint lane = get_sub_group_local_id();
  int acc = 0;
  if (sg < 2) {
    for (int r = 0; r < ROUNDS; ++r) {
      if (r > 0) WAIT(empty);
      int x = 0;
      for (int s = 0; s < SPIN; ++s) x += s ^ r;         // make producers late
      tile[sg * 16 + lane] = val(r, sg * 16 + lane) + (x == 12345);
      ARRIVE(full);
    }
  } else if (sg < 4) {
    for (int r = 0; r < ROUNDS; ++r) {
      WAIT(full);
      acc += tile[(sg - 2) * 16 + lane];
      ARRIVE(empty);
    }
    out[(sg - 2) * 16 + lane] = acc;
  } else {
    for (int r = 0; r < ROUNDS; ++r) {
      tile2[(sg - 4) * 16 + lane] = val(r, (sg - 4) * 16 + lane);
      ARRIVEWAIT(setB);
      acc += tile2[((sg - 4 + 1) & 3) * 16 + lane];
      ARRIVEWAIT(setB);
    }
    out[32 + (sg - 4) * 16 + lane] = acc;
  }
}
