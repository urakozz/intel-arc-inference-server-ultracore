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
