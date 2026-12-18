# Extra kernel forms for the B70 engine. The build host places this repository at the engine tree's kernels-extra/;
# the engine's src/kernels/CMakeLists.txt adds it there. Each line:
#   add_extra_form(<variant> SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/<file>.cl)
# builds <variant>'s own defines and options from <file>.cl as extra_<variant>; the engine loads that binary in place
# of the variant's. A form keeps the variant's entries and arguments and writes every output byte the same: its test
# here compares the two binaries on the same inputs.

# pf_moe_i8_dn (the l0-int8 prompt pass's expert down): 8-row x 32-column output stores everywhere, the loads
# software-pipelined on the tp cards (DN_A8). Down time / the public kernel's at 2048 / 4096 / 8192 rows, every byte
# equal (qwen4exp_pf_glue_test --moe-i8-against): Qwen4-35B-A3B one card 0.911 / 0.926 / 0.956, its tp card 0.812 /
# 0.821 / 0.842, Flash-Next tp card 0.901 / 0.893 / 0.898, Flash-Next one card 0.931 / 0.941 / 0.973.
foreach(_v K512_N2048 K256_N2048 K320_N2560 K640_N2560)
  foreach(_t "" _TBL)
    add_extra_form(pf_moe_i8dn_${_v}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_i8_dn.cl)
  endforeach()
endforeach()

# An int3 layer's int8 experts (the l0-int8 prompt pass on a tp card, pf_moe_i8.cl EXP_BITS 3): the item's tile form
# chosen once before the group loop (the routed items' int3 loop and the shared expert's int4 loop each with constant
# strides), an int3 tile's s4 operands straight from the planes. Every byte the public binary's by construction; not
# yet byte-tested or benched on the card (qwen4exp_pf_glue_test --moe-i8-x3 with and without B70_EXTRA_KERNELS=0).
# pf_moe_i8dn_K320_N2560[_TBL] (the int4 down) keeps pf_moe_i8_dn.cl above.
foreach(_t "" _TBL)
  add_extra_form(pf_moe_i8gu_K2560_N640${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_i8_x3.cl)
  add_extra_form(pf_moe_i8dn_K320_N2560${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_i8_x3.cl)
endforeach()

# An int3 layer's l0 prompt-pass expert GEMMs on a tp card (pf_moe_q4gemm.cl EXP_BITS 3): the weight tiles prefetched
# into L1 two groups ahead at the item's own tile stride (an int3 tile's 416 bytes: lanes 0-6). The same words and
# DPAS chain; not yet byte-tested or benched on the card.
foreach(_t "" _TBL)
  add_extra_form(pf_moe_q4gemm_K2560_N640_SILU${_t}_SHX_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm_x3.cl)
  add_extra_form(pf_moe_q4gemm_K320_N2560${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm_x3.cl)
endforeach()
