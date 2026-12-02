// The supplied native library enables these x86 arithmetic flags at load time.
// Expose them explicitly so Python can scope and restore them around one fit.
#include <xmmintrin.h>

extern "C" unsigned lf_get_arithmetic_mode() { return _mm_getcsr(); }
extern "C" void lf_set_arithmetic_mode(unsigned mode) { _mm_setcsr(mode); }
