#ifdef __ROOTCLING__
#include "twoInts.h"
// Issue #7708: "::*" patterns used to select classes with an empty name,
// producing a dictionary which does not compile.
#pragma link C++ class TwoInts+;
#pragma link C++ class Holder<TwoInts>+;
#pragma link C++ class Holder<TwoInts>::*+;

#endif
