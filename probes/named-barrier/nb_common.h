// Shared body of the named-barrier probes: 8 sub-groups of 16. Sub-groups 0,1 produce, 2,3 consume, 4..7 only run
// their own barrier set. The barrier flavour is picked by the including .cl (NB_FULL_* / NB_EMPTY_* macros).
#define ROUNDS 8
#define SPIN 2000

inline int val(int r, int i) { return (r + 1) * 1000 + i; }

// out[0..31]: sum over rounds of what consumer sub-groups 2,3 read (lane i of consumer c reads slot (c*16+i));
// out[32 + sg*16 + lane] for sg 4..7: sum over rounds of a value exchanged only inside that set.
// Each work-group writes its own 96 ints: out += get_group_id(0) * 96.
