/*
 * Internal helper of the toy LAPACK in toylapack.c. In the wheels:
 * droundup_lwork_, which takes a Fortran INTEGER by reference, so 8 bytes in
 * numpy's OpenBLAS and 4 in scipy's.
 *
 * It has a file of its own so that the call from toylapack.c is left to the
 * dynamic linker, as in OpenBLAS. In the same file, clang inlines it and the
 * toy can't go wrong anymore.
 */
#include <stdint.h>

double toy_roundup_lwork(const TOYINT *lwork)
{
   return (double)*lwork;
}
