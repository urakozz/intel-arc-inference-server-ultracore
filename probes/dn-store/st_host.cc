// Host for st_shapes.cl: loads a native bmg-g31 binary, runs kernel st with two work-groups of one sub-group into a
// 16 x 64 word buffer set to 0xFFFF (surface height `rows`), and prints which words each block wrote: the rows of
// the block whose words are right, the words written wrong, and the words written outside the block.
//   st_host <binary.bin> <block rows 8|16> <block columns 16|32> [rows]
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); return 2; } } while (0)

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: st_host <binary.bin> <block rows> <block columns> [rows]\n"); return 2; }
  const int bh = std::atoi(argv[2]), bw = std::atoi(argv[3]), rows = argc > 4 ? std::atoi(argv[4]) : 16;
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
  ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = "st";
  ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
  const int H = 16, W = 64;
  ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
  uint16_t* out;
  CK(zeMemAllocHost(ctx, &hd, (H + 16) * W * 2, 64, (void**)&out));   // 16 spare rows past the surface
  for (int i = 0; i < (H + 16) * W; ++i) out[i] = 0xFFFF;
  CK(zeKernelSetArgumentValue(k, 0, sizeof(out), &out));
  CK(zeKernelSetArgumentValue(k, 1, sizeof(int), &rows));
  CK(zeKernelSetGroupSize(k, 16, 1, 1));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  ze_command_list_handle_t cl; ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  CK(zeCommandListCreate(ctx, dev, &ld, &cl));
  ze_group_count_t gc = {2, 1, 1};
  CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
  CK(zeCommandListClose(cl));
  ze_command_queue_handle_t q; CK(zeCommandQueueCreate(ctx, dev, &qd, &q));
  CK(zeCommandQueueExecuteCommandLists(q, 1, &cl, nullptr));
  CK(zeCommandQueueSynchronize(q, 20ull * 1000000000ull));
  int wrong = 0, outside = 0, missing = 0;
  std::string good;
  for (int r = 0; r < H + 16; ++r) {
    int ok = 0;
    for (int c = 0; c < W; ++c) {
      const uint16_t v = out[r * W + c];
      const bool in = r < bh && r < rows && c < 2 * 32 && c % 32 < bw;
      if (in) {
        if (v == (uint16_t)(r * 256 + c)) ++ok;
        else if (v == 0xFFFF) ++missing;
        else ++wrong;
      } else if (v != 0xFFFF) ++outside;
    }
    if (ok) good += " " + std::to_string(r) + (ok == 2 * bw ? "" : "(" + std::to_string(ok) + ")");
  }
  std::printf("%s: %dx%d block, surface rows %d: rows right:%s; %d words missing, %d wrong, %d written outside\n",
              argv[1], bh, bw, rows, good.c_str(), missing, wrong, outside);
  return wrong || outside || missing ? 1 : 0;
}
