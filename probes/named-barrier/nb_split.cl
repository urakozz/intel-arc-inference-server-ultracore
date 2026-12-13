// Reference: what cl_intel_split_work_group_barrier (the form pf_moe_i8_gu uses) lowers to on bmg-g31.
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
__attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void nb_test(global int *out) {
  local int t[128];
  t[get_local_id(0)] = get_local_id(0);
  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
  out[get_global_id(0)] = 1;
  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  out[get_global_id(0)] += t[(get_local_id(0) + 16) & 127];
}
