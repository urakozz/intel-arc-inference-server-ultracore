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

# An int3 layer's int8 gate||up (the l0-int8 prompt pass on a tp card, pf_moe_i8.cl EXP_BITS 3): the item's tile form
# chosen once before the group loop (the routed items' int3 loop and the shared expert's int4 loop each with constant
# strides), an int3 tile's s4 operands straight from the planes. Every byte equal (qwen4exp_pf_glue_test --x3-against
# i8); gate||up 0.949x / 0.935x / 0.932x at 512 / 2048 / 8192 rows. The source's down (pf_moe_i8dn_K320_N2560[_TBL]_X3)
# is not registered: 1.008x / 1.019x / 1.007x, slower than the public binary.
# Flash-Next int3 tp export (layers 0-11), b70-decode --prefill-backend l0-int8 at 4k: 4,034 -> 4,056 t/s, ids equal.
# Those numbers are with rne_bf16 in the SiLU chain (X3_HW_RNE 0). The chain's three roundings a value are now the
# hardware convert (X3_HW_RNE 1, the source's default): written, not yet built, byte-tested or benched on the card;
# --x3-against i8 again (every byte, then the paired gate||up times), and the source's default goes back to 0 if
# either does not hold.
foreach(_t "" _TBL)
  add_extra_form(pf_moe_i8gu_K2560_N640${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_i8_x3.cl)
endforeach()

# pf_moe_q4gemm_e1 (the l0 prompt pass's bf16 expert down on the E1 register plan): 8-row x 32-column output stores
# (16 store messages a sub-group become 8) and the hardware's bf16 rounding in place of rne_bf16 (E1_HW_RNE 0 keeps
# rne_bf16: the store shape alone). Qwen4-35B-A3B one card K512_N2048, its tp card K256_N2048, Flash-Next one card
# K640_N2560, its tp card K320_N2560. Written, not yet built, byte-tested or benched on the card: the byte test and
# the paired bench are the engine's qwen4exp_pf_glue_test --form-against (every byte equal, A B / B A); the public
# tests that hold the same bytes through this form are its --q4m (against the _CVT0 twins) and its default run's
# plan part (against the _DB twins).
foreach(_v K512_N2048 K256_N2048 K640_N2560 K320_N2560)
  foreach(_t "" _TBL)
    add_extra_form(pf_moe_q4gemm_${_v}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm_e1.cl)
  endforeach()
endforeach()
# The same source's gate||up (the l0 pass's _SHX and _AIX binaries): the SiLU chain's three bf16 roundings a value by
# the hardware conversion; with E1_HW_RNE 0 it is the public kernel statement for statement. Qwen4-35B-A3B one card
# K2048_N1024 and its tp card K2048_N512 (_SHX, _AIX), Flash-Next one card K2560_N1280 and its tp card K2560_N640
# (_SHX). Written, not yet built, byte-tested or benched on the card: qwen4exp_pf_glue_test --form-against.
foreach(_t "" _TBL)
  foreach(_v K2048_N1024 K2048_N512)
    foreach(_x _SHX _AIX)
      add_extra_form(pf_moe_q4gemm_${_v}_SILU${_t}${_x} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm_e1.cl)
    endforeach()
  endforeach()
  foreach(_v K2560_N1280 K2560_N640)
    add_extra_form(pf_moe_q4gemm_${_v}_SILU${_t}_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm_e1.cl)
  endforeach()
endforeach()

# pf_moe_i8_gu (the l0-int8 prompt pass's int4 gate||up + SiLU + int8 h): the weight loads out of the DPAS's way
# (GU_W 2, the 256-GRF binaries: the next group's tiles and scales read while this one computes; GU_W 1, the 128-GRF
# binaries: read at the group's top, converted after the barrier arrive) and the SiLU chain's bf16 roundings by the
# hardware conversion (GU_HW_RNE). Qwen4-35B-A3B one card K2048_N1024 and its tp card K2048_N512 (GU_W 2), Flash-Next
# one card K2560_N1280 and its tp card K2560_N640 (GU_W 1); the bf16-operand binaries and the _F32 ones. Written, not
# yet built, byte-tested or benched on the card: qwen4exp_pf_glue_test --moe-i8-against <this build's kernel dir>
# (the _TBL binaries: int8 h + scales and bf16 h, every byte, A B / B A) and --fp32-ops (the _F32 binaries against
# the CPU reference, through the form).
foreach(_v K2048_N1024 K2048_N512 K2560_N1280 K2560_N640)
  foreach(_t "" _TBL)
    foreach(_f "" _F32)
      add_extra_form(pf_moe_i8gu_${_v}${_t}${_f} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_i8_gu.cl)
    endforeach()
  endforeach()
endforeach()

# The hardware's bf16 rounding for the public variants no form above holds: shadow forms built from the public sources
# with hw-round/hw_round_bf16.h in place of the software rounding (hw-round/hw_round.list names the sources).
include(${CMAKE_CURRENT_SOURCE_DIR}/hw-round/hw_round.cmake)
