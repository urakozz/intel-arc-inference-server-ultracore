# Extra kernel forms for the B70 engine. The build host places this repository at the engine tree's kernels-extra/;
# the engine's src/kernels/CMakeLists.txt adds it there. Each line:
#   add_extra_form(<variant> SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/<file>.cl)
# builds <variant>'s own defines and options from <file>.cl as extra_<variant>; the engine loads that binary in place
# of the variant's. A form keeps the variant's entries and arguments and writes every output byte the same: its test
# here compares the two binaries on the same inputs.
