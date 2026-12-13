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
