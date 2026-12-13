// The 2D block stores of 16-bit words a sub-group can name on bmg-g31 (IGC 2.43.9), one route a define, and what
// run_shapes.sh found:
//   O16R   intel_sub_group_2d_block_write_16b_16r16x1c (declared overloadable here: the OpenCL header has none):
//          ocloc crashes, "Build failed with error code: -11". IGC's 2D block lowering
//          (Subgroup2DBlockIoResolution) checks the shape against the hardware's write table - 16-bit words 1..8
//          rows x 2..32 columns, one block - records "unsupported block configuration", leaves the call to the
//          undefined builtin in place and goes on; the backend then segfaults before the error is printed.
//   S16R   __spirv_Subgroup2DBlockStoreINTEL, 16 x 16: the same check, the same crash.
//   B16R   __builtin_IB_subgroup_block_write_flat_u16_m16k16v1, V16R inline vISA lsc_store_block2d d16.16x16nn: no
//          check on these routes, both build a store_block2d with 16 rows, a shape outside the hardware's table (not
//          run: RUN16=1).
//   B8R32  __builtin_IB_subgroup_block_write_flat_u16_m8k32v1 (ushort16 a lane): 8 x 32, every word right, the
//          surface height clips rows.
//   V8R32  inline vISA "lsc_store_block2d.ugm (M1, 1) flat[base,127,rows-1,127,x,0] %0:d16.32x8nn": the same.
//   S8R32  __spirv_Subgroup2DBlockStoreINTEL, 8 x 32: builds, but reads its private array in another order (4
//          words of 32 a row right).
// The widest 16-bit store is 8 x 32 (512 bytes, as a 16 x 16 would be).
// Each work-group of one sub-group writes one block of out [rows][W] (W 64 words a row) at column 32 x group: word
// (r, c) = r * 256 + c of the block. A lane holds 16 words: word 2 i + h of lane l is the block's row i, column
// 16 h + l (the 8 x 32 register image) or word i is row i, column l (16 x 16).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define W 64
#if defined(B16R)
void __builtin_IB_subgroup_block_write_flat_u16_m16k16v1(long base, int width_m1, int height_m1, int pitch_m1,
                                                         int2 coord, ushort16 val);
#elif defined(B8R32)
void __builtin_IB_subgroup_block_write_flat_u16_m8k32v1(long base, int width_m1, int height_m1, int pitch_m1,
                                                        int2 coord, ushort16 val);
#elif defined(O16R)
void __attribute__((overloadable)) intel_sub_group_2d_block_write_16b_16r16x1c(__global void* base, int width,
                                                                               int height, int pitch, int2 coord,
                                                                               private ushort* val);
#elif defined(S16R) || defined(S8R32)
__attribute__((convergent)) void __spirv_Subgroup2DBlockStoreINTEL(int elem_size, int block_width, int block_height,
                                                                   int block_count, private void* src,
                                                                   global void* base, int width, int height, int pitch,
                                                                   int2 coord);
#endif
__attribute__((reqd_work_group_size(16, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
kernel void st(global ushort* out, int rows) {
  const int l = get_sub_group_local_id(), x = 32 * get_group_id(0);
  ushort16 v;
#if defined(B16R) || defined(O16R) || defined(S16R) || defined(V16R)
  for (int i = 0; i < 16; ++i) v[i] = (ushort)(i * 256 + x + l);
#else
  for (int i = 0; i < 16; ++i) v[i] = (ushort)((i / 2) * 256 + x + 16 * (i % 2) + l);
#endif
#if defined(B16R)
  __builtin_IB_subgroup_block_write_flat_u16_m16k16v1((long)out, W * 2 - 1, rows - 1, W * 2 - 1, (int2)(x, 0), v);
#elif defined(B8R32)
  __builtin_IB_subgroup_block_write_flat_u16_m8k32v1((long)out, W * 2 - 1, rows - 1, W * 2 - 1, (int2)(x, 0), v);
#elif defined(O16R)
  intel_sub_group_2d_block_write_16b_16r16x1c(out, W * 2, rows, W * 2, (int2)(x, 0), (private ushort*)&v);
#elif defined(S16R)
  __spirv_Subgroup2DBlockStoreINTEL(2, 16, 16, 1, &v, out, W * 2, rows, W * 2, (int2)(x, 0));
#elif defined(S8R32)
  __spirv_Subgroup2DBlockStoreINTEL(2, 32, 8, 1, &v, out, W * 2, rows, W * 2, (int2)(x, 0));
#elif defined(V16R)
  // flat[base, surface width - 1, height - 1, pitch - 1 (bytes, rows), x, y]
  __asm__ volatile("lsc_store_block2d.ugm (M1, 1) flat[%1,127,%2,127,%3,0] %0:d16.16x16nn"
                   :: "rw"(v), "rw.u"(out), "rw.u"(rows - 1), "rw.u"(x));
#elif defined(V8R32)
  __asm__ volatile("lsc_store_block2d.ugm (M1, 1) flat[%1,127,%2,127,%3,0] %0:d16.32x8nn"
                   :: "rw"(v), "rw.u"(out), "rw.u"(rows - 1), "rw.u"(x));
#endif
}
