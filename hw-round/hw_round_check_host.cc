// Host of hw_round_check.cl: loads the native bmg-g31 binary, runs hwr_check over all 2^32 fp32 bit patterns on the
// card the GPU lock granted and prints, by float class, how many patterns round differently in hardware and in the
// public software statements. Exit 0 when only NaN words of rne_bf16 / rne8 differ.
#include <level_zero/ze_api.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); return 2; } } while (0)

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: hw_round_check_host <hw_round_check.bin>\n"); return 2; }
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bin.empty()) { std::fprintf(stderr, "%s: empty or missing\n", argv[1]); return 2; }
  CK(zeInit(0));
  uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 1; ze_device_handle_t dev; CK(zeDeviceGet(drv, &ndev, &dev));   // the lock's card is device 0
  ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE;
  md.inputSize = bin.size(); md.pInputModule = (const uint8_t*)bin.data();
  ze_module_handle_t mod; CK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = "hwr_check";
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
  const uint32_t G = 65536;
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  uint32_t* out; CK(zeMemAllocHost(ctx, &hd, size_t(G) * 8 * sizeof(uint32_t), 64, (void**)&out));
  for (uint32_t i = 0; i < G * 8; ++i) out[i] = 0xDEADBEEFu;
  CK(zeKernelSetArgumentValue(k, 0, sizeof(out), &out));
  CK(zeKernelSetGroupSize(k, 256, 1, 1));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  ze_command_queue_handle_t q; CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC}; ze_command_list_handle_t cl;
  CK(zeCommandListCreate(ctx, dev, &ld, &cl));
  ze_group_count_t gc = {G / 256, 1, 1};
  CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
  CK(zeCommandListClose(cl));
  CK(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr));
  CK(zeCommandQueueSynchronize(q, UINT64_MAX));

  // An item's class by its high word: the exponent; the inf / NaN items split by the kernel's NaN count.
  enum { ZERO_SUB, NORMAL, INF, NAN_, CLASSES };
  const char* names[CLASSES] = {"zero + subnormal", "normal", "infinite", "NaN"};
  uint64_t n[CLASSES] = {}, bad[CLASSES][6] = {};
  uint32_t first = 0xFFFFFFFFu, unwritten = 0;
  for (uint32_t g = 0; g < G; ++g) {
    const uint32_t* c = out + size_t(g) * 8;
    if (c[0] == 0xDEADBEEFu) { ++unwritten; continue; }
    const uint32_t e = (g >> 7) & 0xFF;
    const int cls = e == 0 ? ZERO_SUB : e == 255 ? NAN_ : NORMAL;
    if (cls == NAN_) {   // counters 2, 3 cover the item's one infinity as well; a difference there shows in `first`
      n[NAN_] += c[7];
      n[INF] += 65536 - c[7];
      for (int i = 0; i < 2; ++i) bad[INF][i] += c[i];
      for (int i = 2; i < 4; ++i) bad[NAN_][i] += c[i];
      for (int i = 4; i < 6; ++i) bad[NAN_][i - 4] += c[i];
    } else {
      n[cls] += 65536;
      for (int i = 0; i < 4; ++i) bad[cls][i] += c[i];
    }
    if (c[6] < first) first = c[6];
  }
  std::printf("%-17s %13s %12s %12s %12s %12s\n", "class", "patterns", "rne_bf16", "rne8", "f2bf", "rbf");
  uint64_t fail = unwritten;
  for (int cls = 0; cls < CLASSES; ++cls) {
    std::printf("%-17s %13llu %12llu %12llu %12llu %12llu\n", names[cls], (unsigned long long)n[cls],
                (unsigned long long)bad[cls][0], (unsigned long long)bad[cls][1], (unsigned long long)bad[cls][2],
                (unsigned long long)bad[cls][3]);
    for (int i = 0; i < 4; ++i)
      if (!(cls == NAN_ && i < 2)) fail += bad[cls][i];   // a NaN's rne_bf16 / rne8 word may differ
  }
  if (unwritten) std::printf("%u work items wrote nothing\n", unwritten);
  if (first != 0xFFFFFFFFu) std::printf("lowest differing pattern 0x%08X\n", first);
  std::printf("%s: hardware rounding against the public statements, 2^32 patterns (differences are counts of "
              "patterns; only the NaN row's rne_bf16 and rne8 may be non-zero)\n", fail ? "FAIL" : "PASS");
  return fail ? 1 : 0;
}
