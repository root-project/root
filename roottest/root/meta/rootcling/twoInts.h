#ifndef TWOINTS_H
#define TWOINTS_H

struct TwoInts {
   int a = 0;
   int b = 0;
};

// These two template classes are here to mimic RVec
template <typename T>
struct HolderBase {
   T fFirst;
};

template <typename T>
struct Holder : public HolderBase<T> {
   using value_type = T;
   using Base_t = HolderBase<T>;
   T fSecond;
};

#endif
