# Working in IAIS Ultracore

Private low-level kernel forms for the B70 engine (`~/CLionProjects/b70-inference-server`): named barriers, inline
vISA, hand-scheduled forms the OpenCL compiler will not produce. README.md holds the form rules and the named-barrier
rule; read it before writing a kernel here.

## What a form must be

- A form replaces one public variant through `add_extra_form(<variant> SOURCE <file>)` in CMakeLists.txt (the engine's
  `src/kernels/CMakeLists.txt`, section "Extra kernel forms"): same entries, same arguments, every output byte equal to
  the public binary's. The public kernel's own test checks it (`qwen4exp_pf_glue_test --moe-i8-against <dir>` style:
  an against-mode that loads both binaries in one process).
- It must win against the public kernel in a paired bench: both binaries in one process, A B / B A after a warm-up,
  medians of 15 or more pairs; an identical-binary row reading 1.00 within 1 % comes first. Then one `b70-decode`
  A/B per model and mode it binds in (warm-up, one A, one B, greedy ids equal).
- A form shadows its public variant on every box run. When the public kernel changes (the engine's `box.sh build` prints
  the affected variants), the form is re-checked against the new public binary at once (the byte test; then the
  paired bench), and updated or removed: a stale form hides the public change from every box test and timing.
  `B70_EXTRA_KERNELS=0` runs the public binaries in the same build.
- A form that does not pay stays a probe under `probes/` with its numbers in the commit message, not a registered form.

## bf16 rounding: hardware whenever possible (owner 2026-12-19)

Every Ultracore form rounds to bf16 with the hardware convert (`intel_convert_bfloat16_as_ushort`), never the
software `rne_bf16`, wherever its bytes equal the public binary's (every finite, infinite and subnormal value; a
NaN's word may differ, except where the public code pins NaN, e.g. the drafters' 0x7FC0, which the form keeps).
Where that does not hold or does not win its paired bench, the public form stays. A kernel that cannot be an
Ultracore form at all (the override cannot reach it, or no form of it ships) gets the hardware rounding in the public
kernel instead, where its bytes hold: hardware rounding everywhere it is possible, private first, public otherwise.
`hw-round/` carries this to the public kernels no hand-written form holds (README.md, "Hardware bf16 rounding for the
public kernels"): a `source` line in `hw-round/hw_round.list`, checked and timed by `hw-round/run_hw_round.sh`.

## Every form's brief and commit go through the toolkit

- README.md's "Xe2 toolkit" table lists every low-level technique with what it gave here. A brief for a form names it;
  the writer reads it before writing and says in the hand-back and the commit, for each row, "used", "tried: <number>"
  or "does not apply: <why>". The reviewer checks that answer against the kernel. A new measurement updates its row in
  the same commit.
- After a driver bump, README.md's "Driver bumps" steps run before the forms ship.

## Who writes a form (HARD RULE, owner 2026-12-16)

- A form here is written ONLY by a Fable subagent (`model: fable`, `effort: medium`, a short write task: the kernel
  and its `add_extra_form` line), then reviewed by an Opus subagent (bytes against the basic variant, registers and
  spills, barriers, the disassembly where it matters) before the paired bench or a merge. Opus and Sonnet never write
  kernel source, here or in the engine (owner 2026-12-18: the engine's basic kernels are written by Fable too); they
  write host code, tests and benches.
- A form starts from a basic variant that already runs correctly in the engine: a model or mode is brought up on
  basic kernels first, then its hot kernels get forms here one at a time.
- These forms are what the Docker image and the tarball ship; the public engine builds and runs without them.

## Named barriers and vISA

- Every kernel with inline `nbarrier` follows README.md's "Named barriers beside the compiler's barriers": no compiler
  barrier at all, or `named_barrier_init(1)` plus a never-run `work_group_named_barrier`. Check the disassembly
  (`ocloc disasm -file X.bin -device bmg-g31 -dump <dir>`): no `signal barrier` payload carries 0x100.
- Compile probes with `-output_no_suffix` (the `_bmg.bin` suffix form is rejected by `zeModuleCreate`).
- At 256 GRF a Xe-core holds 32 threads, at 128 GRF 64: a sub-group that only stages or only waits takes a thread a
  DPAS sub-group could use. Count threads before designing a split (the gate||up staging split lost for that reason).
- Probe templates: `probes/named-barrier/` (`nb_visa.cl` pattern, `nb_host.cc` / `nb_gemm_host.cc` L0 hosts,
  `run*.sh` build, disasm and timing steps).

## Box and git

- The engine's CLAUDE.md files (and the private tools repo's, which it imports) hold the box rules: every GPU command
  through `tools/gpu_lock.sh card N -- timeout 300 ...`, tiny sizes first, a hang or DEVICE_LOST is root-caused, never
  `rm` on the box, never print the box's name or addresses.
- `~/CLionProjects/intel-arc-inference-server-tools/tools/box.sh sync` (from an engine checkout or worktree) copies this
  repository into that tree's `kernels-extra/` on the box (`B70_ULTRACORE` in the engine main checkout's `.env`).
- The public engine repo never names this repository and never carries named-barrier or vISA code.
- Commits are signed, no trailers: `git -c gpg.program=$(brew --prefix)/bin/gpg commit -S -m "..."`. A form that
  passed its review is committed and pushed without asking (private repo, owner 2026-12-17).
