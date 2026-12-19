# IAIS Ultracore (intel-arc-inference-server-ultracore)

Private kernel forms for the B70 engine (named barriers, inline vISA, fused forms). The engine's build picks them up
where this repository sits at its tree's `kernels-extra/`; a build without it uses the public kernels.

Rules:
- A form replaces one public variant (`add_extra_form`) with the same entries, the same arguments and the same output
  bytes; a byte test against the public binary comes with it.
- A fused form that replaces a chain of public launches needs its call site in the engine to ask for it; the same
  bytes rule holds for the chain's last output.
- `tools/box.sh sync` copies this repository into each box tree's `kernels-extra/` (the engine main checkout's `.env`:
  `B70_ULTRACORE`); release images and tarballs are built with it.

Named barriers beside the compiler's barriers (bmg-g31, IGC 2.43.9; probes/named-barrier/nb_mix.cl, run_mix.sh):
- IGC sets the "active threads only" bit (bit 8 of the gateway payload's dword 2, `mov rN.2 0x100` before
  `signal barrier`) on its own work-group barriers - `barrier()`, the split barrier's arrive, the work-group
  collectives - in every OpenCL kernel it believes has no named barriers. It counts only `named_barrier_init`; an
  inline vISA `nbarrier` is invisible to that decision, yet it raises the kernel's `barrier_count`. On bmg-g31 an
  active-only barrier never completes in a kernel with `barrier_count` above 1: one work-group of 128 hangs even when
  the inline barrier sits in a branch that never runs, on id 1 or id 2, before or after it. The same binary with only
  that bit cleared (ocloc disasm, edit, ocloc asm) passes. An IGC defect (allowATOB ignores inline vISA barriers).
- So a private kernel with inline `nbarrier` either has no compiler barrier at all (every barrier inline, ids from 1),
  or declares named barriers to IGC: `local NamedBarrier_t *nb_off = named_barrier_init(1);
  if (<never true at run time>) work_group_named_barrier(nb_off, CLK_LOCAL_MEM_FENCE);` turns the bit off.
- Ids: IGC's work-group barrier is id 0; the split barrier is id 0 alone and id 1 beside a work-group barrier;
  `named_barrier_init(n)` takes ids 1..n. Inline ids start above every id the compiler uses.
- Check every build: the disassembly's `signal barrier` payloads carry no 0x100 (it prints as `3.58732e-43:f`).

2D block stores of bf16 on bmg-g31 (IGC 2.43.9; probes/dn-store/st_shapes.cl, run_shapes.sh):
- The hardware's store shapes are 1..8 rows and at most 64 bytes a row, one block (16-bit words: up to 8 x 32). A
  16-row store named through `intel_sub_group_2d_block_write_16b_16r16x1c` or `__spirv_Subgroup2DBlockStoreINTEL`
  crashes ocloc with -11: IGC rejects the shape, leaves the call unresolved and segfaults before printing the error.
- The 8 x 32 store from OpenCL C: `void __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(long base, int width_m1,
  int height_m1, int pitch_m1, int2 coord, ushort16 val);` (bytes - 1, rows - 1). Its register image is the ushort16
  a lane: word 2 r is row r of the left 16 columns (column = lane), word 2 r + 1 row r of the right 16, so two DPAS
  column blocks' accumulators convert straight into it. Inline vISA does the same:
  `lsc_store_block2d.ugm (M1, 1) flat[base,width-1,height-1,pitch-1,x,y] %0:d16.32x8nn`.

## Hardware bf16 rounding for the public kernels (hw-round/)

The public kernels round fp32 to bf16 in software (`rne_bf16` of the engine's bf16.h, q4_hc.cl's `rne8`, the drafters'
`f2bf` / `rbf`). `hw-round/` gives the listed ones the hardware convert without a hand-written form and without a change
to the public source:
- `hw_round.list` names public sources. `hw_round.cmake` (included at the end of CMakeLists.txt) builds, for every
  variant of a listed source that no form above holds, `extra_<variant>` from a generated two-line wrapper -
  `#include "hw_round_bf16.h"`, then the public source - with the variant's own defines and options, registered like
  `add_extra_form` (`extra_forms.txt`; `B70_EXTRA_KERNELS=0` runs the public binary).
- `hw_round_bf16.h` takes the public bf16.h's include guard and defines its two functions with the hardware convert, so
  the public source's own include adds nothing whatever the include order. A source's own rounding function is replaced
  by name (`local=` in the list): the name becomes a macro whose first expansion, the public definition, keeps the
  software body under `<name>_sw`, and every later one calls the hardware function. The drafters' NaN handling stays
  (f2bf: every NaN to 0x7FC0), so their bytes hold for NaN too; elsewhere only a NaN's word may differ.
- `run_hw_round.sh` (on the box, from the engine tree) builds the forms, runs `hw_round_check.cl` (the four functions
  against the public statements over all 2^32 bit patterns), prints spills, runs each source's tests with the forms
  loaded and each `bench` line in pairs against `B70_EXTRA_KERNELS=0`, and writes `keep_drop.tsv`. A source that loses
  or whose bytes differ leaves the list; one that wins in part keeps its winners through `only=` / `skip=`.
- The list also holds the public sources that have a hardware-convert define of their own (`I8_CVT`, `GDN_CVT`,
  `CVT`) for the variants built with it off, the weight dequant at load, the tap mean and Kolibri-1's `kol_prep.cl`
  (`tables=all`: the one source whose forms are built for a `skip-tables` table).
- `-DB70_HW_ROUND=OFF` builds none of them; `-DB70_HW_ROUND_ONLY=<regex>` one source's alone (a model A/B of it).
- When a listed public source changes, its shadow forms rebuild from the new source by themselves: no stale private
  code, only the bytes and the bench to re-run.
- Measured on the box: all 66 sources, 3,925 shadow forms, build with ocloc (the name override holds for all eight
  `local=` sources); the 2^32-pattern check differs only on NaN rows of rne_bf16 / rne8; every form's code differs from
  the public binary's, 12 change their spill (7 attn_verify_dpas M7 KV8 1152 -> 0 B, the rest +64 B or 0 -> 128 B);
  every test that loads a form passes on one card and on two (prefill_turns skips without its data). Every form is kept.
  b70-decode --bench, every extra form against B70_EXTRA_KERNELS=0, one A and one B after a warm-up, prompt pass 4k /
  32k t/s, then decode t/s: Qwen4-35B-A3B one card 9,979 -> 10,236 / 9,156 -> 9,436, decode 150.96 -> 152.13; tp 13,584
  -> 14,234 / 15,601 -> 16,372, decode level; Flash-Next tp 5,500 -> 5,759 / 7,049 -> 7,200, decode 92.13 -> 92.44;
  Qwen3.8-27B one card 2,113 -> 2,129 / 1,728 -> 1,739, tp 3,174 -> 3,190 / 2,669 -> 2,701, decode level; Inkling 2 Mini
  one card 5,392 -> 5,412 / 4,637 -> 4,709, decode level. Per-kernel paired benches come later, only for the groups that
  matter.

## Xe2 toolkit (bmg-g31): what each low-level technique gave here

Every form's brief names this section; the form's commit says, for each line below, "used", "tried: <number>" or
"does not apply: <why>". Results hold for the driver they were measured on (IGC 2.43.x, compute-runtime 26.4x); the
engine runs the newest runtime only, so a driver bump re-runs the probes a form depends on (see "Driver bumps").

| Technique | How to reach it | Measured here | Untried / open |
|---|---|---|---|
| Named barriers (sync a subset of sub-groups on an id) | `named_barrier_init(n)` + `work_group_named_barrier`, or inline vISA `nbarrier` under the rule above | Reach the hardware (probes/named-barrier). Expert gate\|\|up k-loop: every named-barrier form lost to the split barrier, which IGC already lowers to named barrier 1 - two buffers on one barrier 1.26x, staging sub-groups 1.29x (8 + 2) to 2.52x (16 + 2), 1.68x with 16 compute at 256 GRF (PERF-PF-4 rejected there) | Prompt attention, a barrier per sub-group pair where no data crosses pairs (PERF-PF-10, Qwen3.8 + Inkling, probe first); verify GEMMs at 16-32 rows once a prompt form wins (PERF-DE-16) |
| Split barrier (arrive early, wait late) | `intel_work_group_barrier_arrive` / `_wait` | Every sub-group staging on it at the Qwen4 gate\|\|up shape: 0.996 / 0.967 (16 column sub-groups) and 0.979 / 0.953 (8) of today's form at 4096 / 8192 rows (c505857) | Any public kernel with a stage-then-compute barrier pair |
| 2D block loads, stores, prefetch (LSC) | `intel_sub_group_2d_block_read/prefetch_*`, `__builtin_IB_subgroup_block_write_flat_u16_m8k32v1`, vISA `lsc_*_block2d` | Stores are 1..8 rows x <= 64 B; the 8 x 32 bf16 store halves the down's store messages: down 0.82-0.93x, Qwen4 tp 4k 14,962 -> 15,217 (pf_moe_i8_dn, registered). The same store in the l0 pass's bf16 expert down (pf_moe_q4gemm_e1, with the hardware bf16 rounding): every byte equal, Qwen4 0.80-0.87x one card / 0.60-0.70x tp card, Flash-Next 0.84-0.94x / 0.71-0.75x (registered). Tile-strided prefetch: int3 l0 gate\|\|up 0.91-0.98x in the kernel but lost the model A/B (probes/int3-q4gemm). A prefetched two groups ahead: worse | V's four positions in one read (PERF-DE-18); HC down / up-mix rows by 2D reads (PERF-DE-19) |
| 256-GRF mode | `-ze-opt-large-register-file` / the variant's GRF option | Qwen4, Flash-Next, Inkling merged where it wins; Qwen3.8 rows lose (PERF-157). 256 GRF halves threads an Xe-core (64 -> 32): count threads before any split | Every new hot form: A/B both modes |
| Hardware bf16 conversion in place of a software round-to-nearest-even | `convert_bfloat16` / vISA `mov` to bf, where its rounding is the same bits | Byte-equal wherever tried. l0 gate\|\|up SiLU chain: _AIX 0.977-0.990x (registered), _SHX 1.07-1.17x (not registered); l0-int8 gate\|\|up (pf_moe_i8_gu, with its weight loads ahead of the DPAS, GU_W 2 at 256 GRF / GU_W 1 at 128): 0.947-0.997x (registered) | The remaining rne_bf16 sites (hw-round) |
| Zero spills | the disassembly's spill size | A bound kernel with a spill loses; fixed on Qwen4 / Flash-Next (PERF-179). The int3 int8 gate\|\|up form wins despite 1,088 B (9f830d0) | Check every form |
| int8 / int4 x int4 DPAS (367 / 734 TIOP/s) | `intel_sub_group_i8_i8_matrix_mad_k32`, int4 packed DPAS | int8 is the l0-int8 pass. W4A4 on main linears fails accuracy (PERF-116..118); kept where an exact step follows (indexer scores, drafter, candidate head) | The reserved lossy lever (owner) |
| A second DPAS against a constant matrix (int4 zero point) | DPAS with a constant B | Not bitwise (PERF-208 rejected) | - |
| Inline vISA | `__asm__` with vISA text | Mixed int / float sources: a `mad` with an int32 src2 is refused by IGA, a `mul` with an int32 source runs but is wrong (no conversion) - convert with `mov` first (probes/dn-rescale). Software-pipelined down (next group's DPAS beside this group's rescale): every byte equal but 1.08-1.49x (probes/dn-pipe) - the XVE's other threads already fill the XMX | Nibble decode on byte regions for the int4 decode loop (PERF-DE-17) |
| Cache control (L1 / L3 hints, non-allocating writes, warming) | LSC cache-control load / store variants | Fewer dirty lines ahead of the expert stream: negative (PERF-145); next layer's small tensors warmed: level (PERF-143) | Next MoE layer's experts prefetched during attention (PERF-142, Qwen4 / Flash-Next) |
| Local memory staging and image block reads | SLM double buffer, image reads of B | Inkling FP-code expert GEMM merged (+1.2 %, gate\|\|up 202 -> 181 ms); rejected on Qwen4 / Flash-Next (PERF-128) | - |
| Sub-group size | `intel_reqd_sub_group_size` | Only 16 and 32 exist on bmg-g31 | - |
| Hardware fp32 -> bf16 convert | `intel_convert_bfloat16_as_ushort`, `intel_convert_bfloat16<N>_as_ushort<N>` (one mov to a :bf register for bf16.h's two shifts, an and and two adds) | In the hand forms' epilogues and SiLU chains, never timed alone. As shadow forms of the public sources (hw-round/): 3,925 forms of 66 sources, every byte equal, no model loses (prompt pass 4k / 32k: Qwen4 one card +2.6 / +3.1 %, tp +4.8 / +4.9 %, Flash-Next tp +4.7 / +2.1 %, Qwen3.8 one card +0.7 / +0.7 %, tp +0.5 / +1.2 %, Inkling +0.4 / +1.6 %; decode level), all kept | Each source of hw-round/hw_round.list, kept where its paired bench wins |
| Copy engines | L0 copy queues | BMG has one copy engine: a second copy queue cannot pay | - |

## Driver bumps

- The engine supports only the newest Intel runtime (host and image the same version); an older driver is not
  supported once a newer one is out, so no form keeps a path for an older compiler.
- After every compute-runtime / IGC bump, before the forms ship: rebuild, run every registered form's byte test
  against its public binary and its paired bench, and re-run the probes behind the rules above (`run_mix.sh` for the
  barrier bit, `run_shapes.sh` for the store shapes, `run_mt.sh` for mixed sources). A rule the new compiler no longer
  needs (a fixed IGC defect, a new store shape, a new builtin) is updated here, and every technique that lost on the
  old compiler gets one re-probe: a compiler that schedules differently can turn a loss into a win.
- New builtins, extensions or vISA instructions in a release are read from its notes and IGC's commits and added to the
  table as "untried".

