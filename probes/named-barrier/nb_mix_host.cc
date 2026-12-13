// Host for nb_mix.cl: <groups> work-groups of 128, one launch, a 10 s wait; prints PASS / FAIL (and the first wrong
// words) or HANG (the launch did not finish; the process exits and the driver resets the engine).
//   nb_mix_host <binary.bin> <groups> [dead]
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); return 2; } } while (0)

int main(int argc, char **argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: nb_mix_host <binary.bin> <groups>\n"); return 2; }
  const int groups = std::atoi(argv[2]);
  const bool dead = argc > 3 && std::atoi(argv[3]);   // the DEAD build: no inline rounds ran
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  CK(zeInit(0));
  uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 1; ze_device_handle_t dev; CK(zeDeviceGet(drv, &ndev, &dev));
  ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE;
  md.inputSize = bin.size(); md.pInputModule = (const uint8_t *)bin.data();
  ze_module_handle_t mod; CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = "nb_test";
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  int *out; CK(zeMemAllocHost(ctx, &hd, groups * 128 * sizeof(int), 64, (void **)&out));
  std::memset(out, 0xff, groups * 128 * sizeof(int));
  CK(zeKernelSetArgumentValue(k, 0, sizeof(out), &out));
  CK(zeKernelSetGroupSize(k, 128, 1, 1));
  ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC}; ze_command_list_handle_t cl;
  CK(zeCommandListCreate(ctx, dev, &ld, &cl));
  ze_group_count_t gc = {(uint32_t)groups, 1, 1};
  CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
  CK(zeCommandListClose(cl));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; ze_command_queue_handle_t q;
  CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  CK(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr));
  const ze_result_t rs = zeCommandQueueSynchronize(q, 10ull * 1000000000ull);
  if (rs != ZE_RESULT_SUCCESS) { std::printf("HANG: %s, %d groups (synchronize 0x%x after 10 s)\n", argv[1], groups, (unsigned)rs); std::fflush(stdout); std::_Exit(3); }
  int bad = 0;
  for (int g = 0; g < groups; ++g)
    for (int l = 0; l < 128; ++l) {
      const int nb = (l + 16) & 127;
      int e = nb; if (!dead) for (int r = 0; r < 8; ++r) e += (r + 1) * 1000 + nb;
      if (out[g * 128 + l] != e && bad++ < 4) std::printf("group %d lane %d: got %d want %d\n", g, l, out[g * 128 + l], e);
    }
  std::printf("%s: %s, %d groups, %d wrong of %d\n", bad ? "FAIL" : "PASS", argv[1], groups, bad, groups * 128);
  return bad ? 1 : 0;
}
