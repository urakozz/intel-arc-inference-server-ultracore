// hw_round_bf16.h - the hardware's fp32 -> bf16 rounding in place of the public kernels' software rounding, for the
// shadow forms hw_round.cmake builds from the public sources (hw_round.list names them). A shadow form's source is a
// generated wrapper: this header, then the public source. Nothing in the public source changes.
//
// - rne_bf16 (the engine's src/kernels/bf16.h): this header takes that header's include guard and defines its two
//   functions, so the public source's own #include "bf16.h" (and every header's) adds nothing, whatever the include
//   order and wherever the compiler looks first. rne_bf16 is one intel_convert_bfloat16_as_ushort (a mov to a :bf
//   register) in place of two shifts, an and and two adds: the same word for every zero, subnormal, normal and
//   infinite value; a NaN's word may differ.
// - A source's own rounding function (q4_hc.cl's rne8, the drafters' f2bf, df_select.cl's rbf) is replaced by name:
//   the wrapper sets HWR_LOCAL_<name>, which makes <name> a macro whose first expansion in the translation unit - the
//   public definition, which comes before every call - keeps the public body under the name <name>_sw (unused), and
//   every later one names the hardware function below. __COUNTER__ tells the first from the rest, so one such name a
//   source, in a source that uses __COUNTER__ nowhere else; a call before the definition or past HWR_PICKS calls
//   does not compile.
// - f2bf and rbf keep the drafters' NaN handling: f2bf sends every NaN to 0x7FC0, rbf returns a NaN as it came, so
//   every byte stays the public binary's, NaN included.
// hw_round_check.cl holds each function below against the public statements over all 2^32 bit patterns.
#ifndef HW_ROUND_BF16_H
#define HW_ROUND_BF16_H

inline ushort hwr_rne(float f) { return intel_convert_bfloat16_as_ushort(f); }
inline ushort8 hwr_rne8(float8 f) { return intel_convert_bfloat168_as_ushort8(f); }
inline ushort hwr_f2bf(float f) {
  if ((as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;   // NaN, as the drafters' f2bf
  return intel_convert_bfloat16_as_ushort(f);
}
inline float hwr_rbf(float f) {
  if ((as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u) return f;   // NaN stays NaN, as df_select.cl's rbf
  return as_float(((uint)intel_convert_bfloat16_as_ushort(f)) << 16);
}

// The public bf16.h's place: its guard and its API. HWR_NO_BF16_API (the list's bf16f=own): a source that defines bf16f
// itself and includes no bf16.h (the drafters).
#ifndef B70_BF16_H
#define B70_BF16_H
#ifndef HWR_NO_BF16_API
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
inline ushort rne_bf16(float f) { return hwr_rne(f); }
#endif
#endif

#if defined(HWR_LOCAL_rne8) || defined(HWR_LOCAL_f2bf) || defined(HWR_LOCAL_rbf)
#define HWR_CAT_(a, b) a##b
#define HWR_CAT(a, b) HWR_CAT_(a, b)
#define HWR_PICKS 255
#define HWR_P0(sw, hw) sw
#define HWR_P1(sw, hw) hw
#define HWR_P2(sw, hw) hw
#define HWR_P3(sw, hw) hw
#define HWR_P4(sw, hw) hw
#define HWR_P5(sw, hw) hw
#define HWR_P6(sw, hw) hw
#define HWR_P7(sw, hw) hw
#define HWR_P8(sw, hw) hw
#define HWR_P9(sw, hw) hw
#define HWR_P10(sw, hw) hw
#define HWR_P11(sw, hw) hw
#define HWR_P12(sw, hw) hw
#define HWR_P13(sw, hw) hw
#define HWR_P14(sw, hw) hw
#define HWR_P15(sw, hw) hw
#define HWR_P16(sw, hw) hw
#define HWR_P17(sw, hw) hw
#define HWR_P18(sw, hw) hw
#define HWR_P19(sw, hw) hw
#define HWR_P20(sw, hw) hw
#define HWR_P21(sw, hw) hw
#define HWR_P22(sw, hw) hw
#define HWR_P23(sw, hw) hw
#define HWR_P24(sw, hw) hw
#define HWR_P25(sw, hw) hw
#define HWR_P26(sw, hw) hw
#define HWR_P27(sw, hw) hw
#define HWR_P28(sw, hw) hw
#define HWR_P29(sw, hw) hw
#define HWR_P30(sw, hw) hw
#define HWR_P31(sw, hw) hw
#define HWR_P32(sw, hw) hw
#define HWR_P33(sw, hw) hw
#define HWR_P34(sw, hw) hw
#define HWR_P35(sw, hw) hw
#define HWR_P36(sw, hw) hw
#define HWR_P37(sw, hw) hw
#define HWR_P38(sw, hw) hw
#define HWR_P39(sw, hw) hw
#define HWR_P40(sw, hw) hw
#define HWR_P41(sw, hw) hw
#define HWR_P42(sw, hw) hw
#define HWR_P43(sw, hw) hw
#define HWR_P44(sw, hw) hw
#define HWR_P45(sw, hw) hw
#define HWR_P46(sw, hw) hw
#define HWR_P47(sw, hw) hw
#define HWR_P48(sw, hw) hw
#define HWR_P49(sw, hw) hw
#define HWR_P50(sw, hw) hw
#define HWR_P51(sw, hw) hw
#define HWR_P52(sw, hw) hw
#define HWR_P53(sw, hw) hw
#define HWR_P54(sw, hw) hw
#define HWR_P55(sw, hw) hw
#define HWR_P56(sw, hw) hw
#define HWR_P57(sw, hw) hw
#define HWR_P58(sw, hw) hw
#define HWR_P59(sw, hw) hw
#define HWR_P60(sw, hw) hw
#define HWR_P61(sw, hw) hw
#define HWR_P62(sw, hw) hw
#define HWR_P63(sw, hw) hw
#define HWR_P64(sw, hw) hw
#define HWR_P65(sw, hw) hw
#define HWR_P66(sw, hw) hw
#define HWR_P67(sw, hw) hw
#define HWR_P68(sw, hw) hw
#define HWR_P69(sw, hw) hw
#define HWR_P70(sw, hw) hw
#define HWR_P71(sw, hw) hw
#define HWR_P72(sw, hw) hw
#define HWR_P73(sw, hw) hw
#define HWR_P74(sw, hw) hw
#define HWR_P75(sw, hw) hw
#define HWR_P76(sw, hw) hw
#define HWR_P77(sw, hw) hw
#define HWR_P78(sw, hw) hw
#define HWR_P79(sw, hw) hw
#define HWR_P80(sw, hw) hw
#define HWR_P81(sw, hw) hw
#define HWR_P82(sw, hw) hw
#define HWR_P83(sw, hw) hw
#define HWR_P84(sw, hw) hw
#define HWR_P85(sw, hw) hw
#define HWR_P86(sw, hw) hw
#define HWR_P87(sw, hw) hw
#define HWR_P88(sw, hw) hw
#define HWR_P89(sw, hw) hw
#define HWR_P90(sw, hw) hw
#define HWR_P91(sw, hw) hw
#define HWR_P92(sw, hw) hw
#define HWR_P93(sw, hw) hw
#define HWR_P94(sw, hw) hw
#define HWR_P95(sw, hw) hw
#define HWR_P96(sw, hw) hw
#define HWR_P97(sw, hw) hw
#define HWR_P98(sw, hw) hw
#define HWR_P99(sw, hw) hw
#define HWR_P100(sw, hw) hw
#define HWR_P101(sw, hw) hw
#define HWR_P102(sw, hw) hw
#define HWR_P103(sw, hw) hw
#define HWR_P104(sw, hw) hw
#define HWR_P105(sw, hw) hw
#define HWR_P106(sw, hw) hw
#define HWR_P107(sw, hw) hw
#define HWR_P108(sw, hw) hw
#define HWR_P109(sw, hw) hw
#define HWR_P110(sw, hw) hw
#define HWR_P111(sw, hw) hw
#define HWR_P112(sw, hw) hw
#define HWR_P113(sw, hw) hw
#define HWR_P114(sw, hw) hw
#define HWR_P115(sw, hw) hw
#define HWR_P116(sw, hw) hw
#define HWR_P117(sw, hw) hw
#define HWR_P118(sw, hw) hw
#define HWR_P119(sw, hw) hw
#define HWR_P120(sw, hw) hw
#define HWR_P121(sw, hw) hw
#define HWR_P122(sw, hw) hw
#define HWR_P123(sw, hw) hw
#define HWR_P124(sw, hw) hw
#define HWR_P125(sw, hw) hw
#define HWR_P126(sw, hw) hw
#define HWR_P127(sw, hw) hw
#define HWR_P128(sw, hw) hw
#define HWR_P129(sw, hw) hw
#define HWR_P130(sw, hw) hw
#define HWR_P131(sw, hw) hw
#define HWR_P132(sw, hw) hw
#define HWR_P133(sw, hw) hw
#define HWR_P134(sw, hw) hw
#define HWR_P135(sw, hw) hw
#define HWR_P136(sw, hw) hw
#define HWR_P137(sw, hw) hw
#define HWR_P138(sw, hw) hw
#define HWR_P139(sw, hw) hw
#define HWR_P140(sw, hw) hw
#define HWR_P141(sw, hw) hw
#define HWR_P142(sw, hw) hw
#define HWR_P143(sw, hw) hw
#define HWR_P144(sw, hw) hw
#define HWR_P145(sw, hw) hw
#define HWR_P146(sw, hw) hw
#define HWR_P147(sw, hw) hw
#define HWR_P148(sw, hw) hw
#define HWR_P149(sw, hw) hw
#define HWR_P150(sw, hw) hw
#define HWR_P151(sw, hw) hw
#define HWR_P152(sw, hw) hw
#define HWR_P153(sw, hw) hw
#define HWR_P154(sw, hw) hw
#define HWR_P155(sw, hw) hw
#define HWR_P156(sw, hw) hw
#define HWR_P157(sw, hw) hw
#define HWR_P158(sw, hw) hw
#define HWR_P159(sw, hw) hw
#define HWR_P160(sw, hw) hw
#define HWR_P161(sw, hw) hw
#define HWR_P162(sw, hw) hw
#define HWR_P163(sw, hw) hw
#define HWR_P164(sw, hw) hw
#define HWR_P165(sw, hw) hw
#define HWR_P166(sw, hw) hw
#define HWR_P167(sw, hw) hw
#define HWR_P168(sw, hw) hw
#define HWR_P169(sw, hw) hw
#define HWR_P170(sw, hw) hw
#define HWR_P171(sw, hw) hw
#define HWR_P172(sw, hw) hw
#define HWR_P173(sw, hw) hw
#define HWR_P174(sw, hw) hw
#define HWR_P175(sw, hw) hw
#define HWR_P176(sw, hw) hw
#define HWR_P177(sw, hw) hw
#define HWR_P178(sw, hw) hw
#define HWR_P179(sw, hw) hw
#define HWR_P180(sw, hw) hw
#define HWR_P181(sw, hw) hw
#define HWR_P182(sw, hw) hw
#define HWR_P183(sw, hw) hw
#define HWR_P184(sw, hw) hw
#define HWR_P185(sw, hw) hw
#define HWR_P186(sw, hw) hw
#define HWR_P187(sw, hw) hw
#define HWR_P188(sw, hw) hw
#define HWR_P189(sw, hw) hw
#define HWR_P190(sw, hw) hw
#define HWR_P191(sw, hw) hw
#define HWR_P192(sw, hw) hw
#define HWR_P193(sw, hw) hw
#define HWR_P194(sw, hw) hw
#define HWR_P195(sw, hw) hw
#define HWR_P196(sw, hw) hw
#define HWR_P197(sw, hw) hw
#define HWR_P198(sw, hw) hw
#define HWR_P199(sw, hw) hw
#define HWR_P200(sw, hw) hw
#define HWR_P201(sw, hw) hw
#define HWR_P202(sw, hw) hw
#define HWR_P203(sw, hw) hw
#define HWR_P204(sw, hw) hw
#define HWR_P205(sw, hw) hw
#define HWR_P206(sw, hw) hw
#define HWR_P207(sw, hw) hw
#define HWR_P208(sw, hw) hw
#define HWR_P209(sw, hw) hw
#define HWR_P210(sw, hw) hw
#define HWR_P211(sw, hw) hw
#define HWR_P212(sw, hw) hw
#define HWR_P213(sw, hw) hw
#define HWR_P214(sw, hw) hw
#define HWR_P215(sw, hw) hw
#define HWR_P216(sw, hw) hw
#define HWR_P217(sw, hw) hw
#define HWR_P218(sw, hw) hw
#define HWR_P219(sw, hw) hw
#define HWR_P220(sw, hw) hw
#define HWR_P221(sw, hw) hw
#define HWR_P222(sw, hw) hw
#define HWR_P223(sw, hw) hw
#define HWR_P224(sw, hw) hw
#define HWR_P225(sw, hw) hw
#define HWR_P226(sw, hw) hw
#define HWR_P227(sw, hw) hw
#define HWR_P228(sw, hw) hw
#define HWR_P229(sw, hw) hw
#define HWR_P230(sw, hw) hw
#define HWR_P231(sw, hw) hw
#define HWR_P232(sw, hw) hw
#define HWR_P233(sw, hw) hw
#define HWR_P234(sw, hw) hw
#define HWR_P235(sw, hw) hw
#define HWR_P236(sw, hw) hw
#define HWR_P237(sw, hw) hw
#define HWR_P238(sw, hw) hw
#define HWR_P239(sw, hw) hw
#define HWR_P240(sw, hw) hw
#define HWR_P241(sw, hw) hw
#define HWR_P242(sw, hw) hw
#define HWR_P243(sw, hw) hw
#define HWR_P244(sw, hw) hw
#define HWR_P245(sw, hw) hw
#define HWR_P246(sw, hw) hw
#define HWR_P247(sw, hw) hw
#define HWR_P248(sw, hw) hw
#define HWR_P249(sw, hw) hw
#define HWR_P250(sw, hw) hw
#define HWR_P251(sw, hw) hw
#define HWR_P252(sw, hw) hw
#define HWR_P253(sw, hw) hw
#define HWR_P254(sw, hw) hw
#define HWR_P255(sw, hw) hw
#endif
#ifdef HWR_LOCAL_rne8
#define rne8 HWR_CAT(HWR_P, __COUNTER__)(rne8_sw, hwr_rne8)
#endif
#ifdef HWR_LOCAL_f2bf
#define f2bf HWR_CAT(HWR_P, __COUNTER__)(f2bf_sw, hwr_f2bf)
#endif
#ifdef HWR_LOCAL_rbf
#define rbf HWR_CAT(HWR_P, __COUNTER__)(rbf_sw, hwr_rbf)
#endif

#endif
