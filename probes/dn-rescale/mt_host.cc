// Host for mt.cl: loads a native bmg-g31 binary, runs <kernel> (mt_mad or mt_mul) over n elements and checks every
// output word against the host's fmaf((float)t, s, acc) or (float)t * s. t is mostly the down's int32 range (|t| <=
// 64 x 127 x 8), every 16th element past 2^24 (the conversion rounds there).
#include <level_zero/ze_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); return 2; } } while (0)

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: mt_host <binary.bin> <mt_mad|mt_mul> [n]\n"); return 2; }
  const std::string kn = argv[2];
  const size_t n = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : (1u << 20);
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  CK(zeInit(0));
  uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr));
  std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
  ze_device_handle_t dev = devs[0];
  ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE;
  md.inputSize = bin.size(); md.pInputModule = (const uint8_t*)bin.data();
  ze_module_handle_t mod; CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str();
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  int* t; float *s, *acc;
  CK(zeMemAllocHost(ctx, &hd, n * 4, 64, (void**)&t));
  CK(zeMemAllocHost(ctx, &hd, n * 4, 64, (void**)&s));
  CK(zeMemAllocHost(ctx, &hd, n * 4, 64, (void**)&acc));
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> small(-65024, 65024), big(-(1 << 30), 1 << 30);
  std::uniform_real_distribution<float> sd(-1e-3f, 1e-3f), ad(-4.0f, 4.0f);
  std::vector<float> want(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = i % 16 == 15 ? big(rng) : small(rng);
    s[i] = sd(rng);
    acc[i] = ad(rng);
    want[i] = kn == "mt_mad" ? std::fmaf((float)t[i], s[i], acc[i]) : (float)t[i] * s[i];
  }
  CK(zeKernelSetArgumentValue(k, 0, sizeof(t), &t));
  CK(zeKernelSetArgumentValue(k, 1, sizeof(s), &s));
  CK(zeKernelSetArgumentValue(k, 2, sizeof(acc), &acc));
  CK(zeKernelSetGroupSize(k, 256, 1, 1));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  ze_command_list_handle_t cl; ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  CK(zeCommandListCreate(ctx, dev, &ld, &cl));
  ze_group_count_t gc = {(uint32_t)(n / 256), 1, 1};
  CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
  CK(zeCommandListClose(cl));
  ze_command_queue_handle_t q; CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  CK(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr));
  CK(zeCommandQueueSynchronize(q, 20ull * 1000000000ull));
  size_t bad_small = 0, bad_big = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &acc[i], 4);
    std::memcpy(&b, &want[i], 4);
    if (a != b) {
      if (i % 16 == 15) ++bad_big; else if (bad_small++ < 4)
        std::printf("  i %zu t %d s %a: got %a want %a\n", i, t[i], s[i], acc[i], want[i]);
    }
  }
  std::printf("%s %s: %zu of %zu words differ with |t| <= 65024, %zu of %zu past 2^24\n", argv[1], kn.c_str(), bad_small,
              n - n / 16, bad_big, n / 16);
  return bad_small ? 1 : 0;
}
