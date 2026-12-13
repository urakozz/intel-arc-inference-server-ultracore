// Host for the named-barrier probes: loads a native bmg-g31 binary (ocloc output), runs kernel nb_test once with one
// work-group of 128 (8 sub-groups of 16) and checks the 96 ints it writes against the host sums.
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); return 2; } } while (0)

static int val(int r, int i) { return (r + 1) * 1000 + i; }

int main(int argc, char **argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: nb_host <binary.bin> [groups]\n"); return 2; }
  int groups = argc > 2 ? std::atoi(argv[2]) : 1;
  int nsg = argc > 3 ? std::atoi(argv[3]) : 0;   // 0: the 8-sub-group nb_ probes; else nb_lim: nsg sub-groups, argv[4] producers
  int np = argc > 4 ? std::atoi(argv[4]) : 1;
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  CK(zeInit(0));
  uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr));
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
  ze_device_handle_t dev = devs[0];   // the lock's affinity mask leaves the card it granted as device 0
  ze_device_properties_t dp = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; CK(zeDeviceGetProperties(dev, &dp));
  ze_device_compute_properties_t cp = {ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES}; CK(zeDeviceGetComputeProperties(dev, &cp));
  std::printf("device: maxTotalGroupSize %u, maxGroupSize %u, subslices/slice %u slices %u, threads/EU %u EUs/subslice %u, subgroup sizes",
              cp.maxTotalGroupSize, cp.maxGroupSizeX, dp.numSubslicesPerSlice, dp.numSlices, dp.numThreadsPerEU, dp.numEUsPerSubslice);
  for (uint32_t i = 0; i < cp.numSubGroupSizes; ++i) std::printf(" %u", cp.subGroupSizes[i]);
  std::printf("\n");
  ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE;
  md.inputSize = bin.size(); md.pInputModule = (const uint8_t *)bin.data();
  ze_module_handle_t mod; ze_module_build_log_handle_t log = nullptr;
  ze_result_t rm = zeModuleCreate(ctx, dev, &md, &mod, &log);
  if (rm != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "zeModuleCreate -> 0x%x\n", (unsigned)rm); return 2; }
  ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = "nb_test";
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
  const int N = nsg ? nsg * 16 : 96;
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  int *out; CK(zeMemAllocHost(ctx, &hd, groups * N * sizeof(int), 64, (void **)&out));
  std::memset(out, 0xff, groups * N * sizeof(int));
  CK(zeKernelSetArgumentValue(k, 0, sizeof(out), &out));
  CK(zeKernelSetGroupSize(k, nsg ? nsg * 16 : 128, 1, 1));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  ze_command_list_handle_t cl; ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  CK(zeCommandListCreate(ctx, dev, &ld, &cl));
  ze_group_count_t gc = {(uint32_t)groups, 1, 1};
  CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
  CK(zeCommandListClose(cl));
  ze_command_queue_handle_t q; CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  CK(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr));
  CK(zeCommandQueueSynchronize(q, 20ull * 1000000000ull));
  int bad = 0;
  if (nsg) {
    for (int g = 0; g < groups; ++g) for (int sg = np; sg < nsg; ++sg) for (int l = 0; l < 16; ++l) {
      int e = 0; for (int p = 0; p < np; ++p) e += 1000 * (p + 1) + l;
      int got = out[g * N + sg * 16 + l];
      if (got != e && bad++ < 8) std::printf("group %d sg %d lane %d: got %d want %d\n", g, sg, l, got, e);
    }
    std::printf("%s: %d groups of %d sub-groups, %d producers, %d wrong\n", bad ? "FAIL" : "PASS", groups, nsg, np, bad);
    return bad ? 1 : 0;
  }
  for (int g = 0; g < groups; ++g) {
    const int *o = out + g * N;
    for (int c = 0; c < 2; ++c) for (int l = 0; l < 16; ++l) {
      int e = 0; for (int r = 0; r < 8; ++r) e += val(r, c * 16 + l);
      if (o[c * 16 + l] != e && bad++ < 8) std::printf("group %d consumer %d lane %d: got %d want %d\n", g, c, l, o[c * 16 + l], e);
    }
    for (int s = 0; s < 4; ++s) for (int l = 0; l < 16; ++l) {
      int e = 0; for (int r = 0; r < 8; ++r) e += val(r, ((s + 1) & 3) * 16 + l);
      if (o[32 + s * 16 + l] != e && bad++ < 8) std::printf("group %d set B sg %d lane %d: got %d want %d\n", g, s + 4, l, o[32 + s * 16 + l], e);
    }
  }
  std::printf("%s: %d groups, %d wrong of %d\n", bad ? "FAIL" : "PASS", groups, bad, groups * N);
  return bad ? 1 : 0;
}
