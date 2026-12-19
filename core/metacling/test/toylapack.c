/*
 * Stand-in for the OpenBLAS that the numpy and scipy wheels each vendor, used
 * by TClingSharedLibScopeTests.cxx.
 *
 * Built twice, like scipy-openblas64 (numpy) and scipy-openblas32 (scipy):
 *
 *   -DTOYINT=int64_t -DTOY_LWORK_QUERY=toy64_lwork_query  ->  libtoylapack64.so
 *   -DTOYINT=int32_t -DTOY_LWORK_QUERY=toy32_lwork_query  ->  libtoylapack32.so
 *
 * As in the wheels, the public entry point is renamed per build, but the
 * internal helper in toylapack_roundup.c is not.
 */
#include <stdint.h>

double toy_roundup_lwork(const TOYINT *lwork);

/* Public entry point. In the wheels: the dgesdd_ workspace query, where the
 * local variables MAXWRK and MINMN end up next to each other on the stack. */
double TOY_LWORK_QUERY(void)
{
   TOYINT locals[2] = {6406 /* maxwrk */, 2 /* minmn */};
   return toy_roundup_lwork(&locals[0]);
}
