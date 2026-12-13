// Limits of the hardware named barrier through inline vISA: NSG sub-groups of 16 in a work-group, sub-groups 0..P-1
// produce into SLM and arrive on barrier BID; the other NSG-P wait on it and read what all producers wrote.
// Defines: NSG (sub-groups), P (producers), BID (barrier id). out[g * NSG * 16 + sg * 16 + lane] for the consumers.
#define STR_(x) #x
#define STR(x) STR_(x)
#ifndef BID
#define BID 1
#endif
#define C (NSG - P)
__attribute__((reqd_work_group_size(NSG * 16, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  out += get_group_id(0) * NSG * 16;
  local int tile[P * 16];
  uint sg = get_sub_group_id();
  uint lane = get_sub_group_local_id();
  if (sg < P) {
    int x = 0;
    for (int s = 0; s < 4000; ++s) x += s ^ sg;
    tile[sg * 16 + lane] = 1000 * (sg + 1) + lane + (x == 12345);
    mem_fence(CLK_LOCAL_MEM_FENCE);
    __asm__ volatile("nbarrier.signal " STR(BID) ":ub 1:uw " STR(P) ":ub " STR(C) ":ub\n");
  } else {
    __asm__ volatile("nbarrier.signal " STR(BID) ":ub 2:uw " STR(P) ":ub " STR(C) ":ub\n"
                     "nbarrier.wait " STR(BID) ":ub\n");
    int acc = 0;
    for (int p = 0; p < P; ++p) acc += tile[p * 16 + lane];
    out[sg * 16 + lane] = acc;
  }
}
