// Host for nb_gemm.cl: one sort item list of C tokens (top 8 of 256 random experts a token, tiles of 32 rows paired
// into items of 64, the shared expert's C rows last, NONE to the items bound), random int8 rows and int4 blocks, and
// several binaries ("arms") timed in turn in one process. A barrier follows every launch (a regular list's launches
// may otherwise overlap, and the copy-back read a launch's tail before it ran).
//   nb_gemm_host <C> <pairs> [occ] <label>=<binary>:<wgn>:<producers>[:<wgm>] ...
// A label starting with "real" is the engine's pf_moe_i8_gu binary (its own arguments; int8 h, timed only). Every other
// arm is an nbg form: its out words are compared with the first nbg arm's. The timing: a list of 10 launches an arm,
// each arm against the first in turn (A B, B A ...: three warm-up pairs, then <pairs> pairs); an arm's median us a
// launch and the median of its pairs' time / the first arm's. "occ" instead runs each (OCC-built) arm once and prints
// the peak count of work-groups resident at once, and the driver's zeKernelSuggestMaxCooperativeGroupCount.
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)r_); std::exit(2); } } while (0)

static const uint32_t E = 256, TK = 8, K = 2048, NC = 1024, G = K / 64, TM = 32, MI = 64, NONE = 0xFFFFFFFFu;
static const size_t BLK = size_t(NC / 16) * G * 136;   // words an expert block

static ze_context_handle_t ctx;
static ze_device_handle_t dev;
static ze_command_queue_handle_t q;

static void* dalloc(size_t n) {
  ze_device_mem_alloc_desc_t d = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
  void* p; CK(zeMemAllocDevice(ctx, &d, n, 64, dev, &p));
  return p;
}
static ze_command_list_handle_t newlist() {
  ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
  ze_command_list_handle_t l; CK(zeCommandListCreate(ctx, dev, &ld, &l));
  return l;
}
static void run(ze_command_list_handle_t l) {
  CK(zeCommandQueueExecuteCommandLists(q, 1, &l, nullptr));
  CK(zeCommandQueueSynchronize(q, UINT64_MAX));
}
static void copy(void* dst, const void* src, size_t n) {
  ze_command_list_handle_t l = newlist();
  CK(zeCommandListAppendMemoryCopy(l, dst, src, n, nullptr, 0, nullptr));
  CK(zeCommandListClose(l));
  run(l);
  CK(zeCommandListDestroy(l));
}
template <class T> static T* up(const std::vector<T>& v) {
  T* p = (T*)dalloc(v.size() * sizeof(T));
  copy(p, v.data(), v.size() * sizeof(T));
  return p;
}
static void fill0(void* p, size_t n) {
  ze_command_list_handle_t l = newlist();
  const uint8_t z = 0;
  CK(zeCommandListAppendMemoryFill(l, p, &z, 1, n, nullptr, 0, nullptr));
  CK(zeCommandListClose(l));
  run(l);
  CK(zeCommandListDestroy(l));
}

struct Arm {
  std::string label;
  bool real;
  uint32_t wgn, p, wgm;
  ze_module_handle_t mod;
  ze_kernel_handle_t k;
  uint32_t* out;
};

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: nb_gemm_host <C> <pairs> [occ] label=bin:wgn:p ...\n"); return 2; }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const uint32_t C = std::atoi(argv[1]);
  const int pairs = std::atoi(argv[2]);
  int ai = 3;
  const bool occ = std::string(argv[3]) == "occ";
  if (occ) ++ai;
  CK(zeInit(0));
  uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 1; CK(zeDeviceGet(drv, &ndev, &dev));   // the lock's affinity mask leaves its card as device 0
  ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC}; CK(zeContextCreate(drv, &cd, &ctx));
  ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
  CK(zeCommandQueueCreate(ctx, dev, &qd, &q));

  // the sort: expert-major rows in tiles of 32 (NONE padding), the shared expert last; items pair an expert's tiles
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E);
  std::iota(ids.begin(), ids.end(), 0u);
  std::vector<std::vector<uint32_t>> rows_of(E + 1);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) rows_of[ids[j]].push_back(t);
    rows_of[E].push_back(t);
  }
  std::vector<uint32_t> row_tok, items;
  for (uint32_t e = 0; e <= E; ++e) {
    const uint32_t r0 = row_tok.size(), n = rows_of[e].size(), tiles = (n + TM - 1) / TM;
    for (uint32_t i = 0; i < tiles * TM; ++i) row_tok.push_back(i < n ? rows_of[e][i] : NONE);
    for (uint32_t t = 0; t < tiles; t += MI / TM) {
      const uint32_t nt = std::min(tiles - t, MI / TM);
      items.insert(items.end(), {e, r0 + t * TM, nt * TM, 0u});
    }
  }
  const uint32_t n_raw = items.size() / 4;
  const uint32_t bound = (C * TK + E * (MI - 1)) / MI + (C + MI - 1) / MI;
  while (items.size() / 4 < bound || (items.size() / 4) % 2) items.insert(items.end(), {NONE, 0u, 0u, 0u});
  const uint32_t n_it = items.size() / 4;
  std::printf("C %u: %u items (%u with NONE), %zu sorted rows\n", C, n_raw, n_it, row_tok.size());

  std::vector<uint8_t> hx(size_t(C) * K);
  std::vector<float> hxs(size_t(C) * G);
  std::vector<uint32_t> hw((E + 1) * BLK);
  std::mt19937 r2(7);
  for (auto& v : hx) v = uint8_t(r2());
  for (auto& v : hxs) v = 1.0f / 127.0f * (0.5f + float(r2() % 1000) / 1000.0f);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = r2();
  for (uint32_t e = 0; e <= E; ++e)   // each tile's f16 scale word: 2^-10 .. 2^-9
    for (size_t t = 0; t < size_t(NC / 16) * G; ++t) hw[e * BLK + t * 136 + 128] = 0x14001400u | (r2() & 0x01FF01FFu);
  uint32_t* d_items = up(items);
  uint32_t* d_rt = up(row_tok);
  uint8_t* d_x = up(hx);
  float* d_xs = up(hxs);
  uint32_t* d_w = up(hw);
  uint32_t* d_wsh = d_w + size_t(E) * BLK;
  const size_t nout = size_t(n_it) * 8 * (NC / 16) * 16;   // a word an 8-row block, 16-column block and lane
  const size_t RT = row_tok.size();
  void* d_h = dalloc(RT * NC);   // the real kernel's h, hq + hs, and its sig table
  void* d_hq = dalloc(RT * NC / 2 + RT * (NC / 128) * 4 + 64);
  void* d_hs = (uint8_t*)d_hq + RT * NC / 2;
  void* d_sig = dalloc(65536 * 2);
  fill0(d_sig, 65536 * 2);
  uint32_t* d_occ = (uint32_t*)dalloc(64);

  std::vector<Arm> arms;
  for (int i = ai; i < argc; ++i) {
    std::string a = argv[i];
    const size_t eq = a.find('='), c1 = a.find(':', eq), c2 = a.find(':', c1 + 1), c3 = a.find(':', c2 + 1);
    Arm ar{a.substr(0, eq), a.rfind("real", 0) == 0, (uint32_t)std::stoul(a.substr(c1 + 1, c2 - c1 - 1)),
           (uint32_t)std::stoul(a.substr(c2 + 1, c3 == std::string::npos ? std::string::npos : c3 - c2 - 1)),
           c3 == std::string::npos ? 1u : (uint32_t)std::stoul(a.substr(c3 + 1)), nullptr, nullptr, nullptr};
    std::ifstream f(a.substr(eq + 1, c1 - eq - 1), std::ios::binary);
    std::vector<char> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bin.empty()) { std::fprintf(stderr, "no binary %s\n", a.c_str()); return 2; }
    ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE;
    md.inputSize = bin.size(); md.pInputModule = (const uint8_t*)bin.data();
    CK(zeModuleCreate(ctx, dev, &md, &ar.mod, nullptr));
    ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = ar.real ? "pf_moe_i8_gu" : "nbg";
    CK(zeKernelCreate(ar.mod, &kd, &ar.k));
    CK(zeKernelSetGroupSize(ar.k, 16 * (ar.wgn * ar.wgm + ar.p), 1, 1));
    if (ar.real) {
      const uint32_t bf = 0;
      void* ptrs[9] = {d_items, d_x, d_xs, d_w, d_wsh, d_h, d_hq, d_hs, d_rt};
      for (int j = 0; j < 9; ++j) CK(zeKernelSetArgumentValue(ar.k, j, sizeof(void*), &ptrs[j]));
      CK(zeKernelSetArgumentValue(ar.k, 9, 4, &bf));
      CK(zeKernelSetArgumentValue(ar.k, 10, sizeof(void*), &d_sig));
    } else {
      ar.out = (uint32_t*)dalloc(nout * 4);
      void* ptrs[8] = {d_items, d_x, d_xs, d_w, d_wsh, ar.out, d_rt, d_occ};
      for (int j = 0; j < 8; ++j) CK(zeKernelSetArgumentValue(ar.k, j, sizeof(void*), &ptrs[j]));
    }
    ze_kernel_properties_t kp = {ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES}; CK(zeKernelGetProperties(ar.k, &kp));
    uint32_t coop = 0; CK(zeKernelSuggestMaxCooperativeGroupCount(ar.k, &coop));
    std::printf("arm %-10s wg %u lanes, SLM %u B, spill %u B, private %u B, max cooperative groups %u (%.2f an Xe-core)\n",
                ar.label.c_str(), 16 * (ar.wgn * ar.wgm + ar.p), kp.localMemSize, kp.spillMemSize, kp.privateMemSize, coop,
                coop / 32.0);
    arms.push_back(ar);
  }
  const auto launch = [&](ze_command_list_handle_t l, const Arm& ar) {
    ze_group_count_t gc = {NC / (32 * ar.wgn), n_it, 1};
    CK(zeCommandListAppendLaunchKernel(l, ar.k, &gc, nullptr, 0, nullptr));
  };

  if (occ) {
    for (const Arm& ar : arms) {
      fill0(d_occ, 64);
      ze_command_list_handle_t l = newlist();
      launch(l, ar);
      CK(zeCommandListClose(l));
      run(l);
      uint32_t o[2];
      ze_command_list_handle_t c = newlist();
      CK(zeCommandListAppendMemoryCopy(c, o, d_occ, 8, nullptr, 0, nullptr));
      CK(zeCommandListClose(c));
      run(c);
      std::printf("occ %-10s peak %u work-groups resident (%.2f an Xe-core), live at end %u\n", ar.label.c_str(), o[1],
                  o[1] / 32.0, o[0]);
    }
    return 0;
  }

  // the check: every nbg arm's words equal the first nbg arm's
  const Arm* ref = nullptr;
  std::vector<uint32_t> want(nout), got(nout);
  int bad_arms = 0;
  for (Arm& ar : arms) {
    if (ar.real) continue;
    fill0(ar.out, nout * 4);
    std::printf("run %s\n", ar.label.c_str());
    ze_command_list_handle_t l = newlist();
    launch(l, ar);
    CK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));   // the copy after the whole launch
    CK(zeCommandListAppendMemoryCopy(l, ref ? got.data() : want.data(), ar.out, nout * 4, nullptr, 0, nullptr));
    CK(zeCommandListClose(l));
    run(l);
    CK(zeCommandListDestroy(l));
    if (!ref) { ref = &ar; continue; }
    size_t bad = 0, live = 0, by_blk[8] = {}, by_lane[16] = {}, full_items = 0, bad_items = 0;
    for (size_t i = 0; i < nout; ++i) {
      bad += got[i] != want[i];
      live += want[i] != 0;
      if (got[i] != want[i]) { ++by_blk[(i / (NC / 16 * 16)) % 8]; ++by_lane[i % 16]; }
    }
    if (getenv("DIFF_DETAIL") && bad) {
      const size_t per_item = 8 * (NC / 16) * 16;
      for (uint32_t it = 0; it < n_it; ++it) {
        bool b = false;
        for (size_t i = it * per_item; i < (it + 1) * per_item; ++i) b |= got[i] != want[i];
        bad_items += b;
        full_items += items[4 * it] != NONE && items[4 * it + 2] >= 64;
      }
      std::printf("  by 8-row block:");
      for (int a = 0; a < 8; ++a) std::printf(" %zu", by_blk[a]);
      std::printf("\n  by lane:");
      for (int a = 0; a < 16; ++a) std::printf(" %zu", by_lane[a]);
      std::printf("\n  items with a wrong word %zu of %u (%zu items of 64 rows)\n", bad_items, n_it, full_items);
    }
    std::printf("check %-10s against %s: %zu of %zu words differ (%zu written)\n", ar.label.c_str(), ref->label.c_str(),
                bad, nout, live);
    bad_arms += bad != 0;
  }

  std::vector<ze_command_list_handle_t> lists;
  for (const Arm& ar : arms) {
    ze_command_list_handle_t l = newlist();
    for (int i = 0; i < 10; ++i) {   // one after another, as the engine's in-order lists run them
      launch(l, ar);
      CK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
    }
    CK(zeCommandListClose(l));
    lists.push_back(l);
  }
  // each arm against the first, in turn (A B, B A, ...): three warm-up pairs, then <pairs> pairs
  const size_t na = arms.size();
  std::vector<std::vector<double>> t(na), ratio(na);
  const auto once = [&](size_t a) {
    const auto t0 = std::chrono::steady_clock::now();
    run(lists[a]);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
  };
  for (size_t b = 1; b < na; ++b)
    for (int p = 0; p < 3 + pairs; ++p) {
      double x, y;
      if (p % 2 == 0) { x = once(0); y = once(b); } else { y = once(b); x = once(0); }
      if (p < 3) continue;
      t[0].push_back(x);
      t[b].push_back(y);
      ratio[b].push_back(y / x);
    }
  ratio[0].push_back(1.0);
  const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  // int8 TOP/s: every item's rows (padding rows included, as the DPAS runs them) x N x K x 2
  double ops = 0;
  for (uint32_t i = 0; i < n_raw; ++i) ops += 2.0 * items[4 * i + 2] * NC * K;
  std::printf("C %u, %d pairs, medians (us a launch, ratio to %s, int8 TOP/s, %% of 367):\n", C, pairs,
              arms[0].label.c_str());
  for (size_t a = 0; a < na; ++a) {
    const double m = med(t[a]);
    std::printf("  %-10s %9.1f us  %.3fx  %6.1f TOP/s  %4.1f %%\n", arms[a].label.c_str(), m, med(ratio[a]),
                ops / m * 1e-6, ops / m * 1e-6 / 367.0 * 100.0);
  }
  return bad_arms ? 1 : 0;
}
