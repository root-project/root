#ifndef ROOT_TREE_TEST_BASEOFFSET_H
#define ROOT_TREE_TEST_BASEOFFSET_H

#include <Rtypes.h>

// A base without a vtable in a class with one: the base does not start at the start of the object.
class OffsetBase {
public:
   int x = 123;
   ClassDefNV(OffsetBase, 1);
};

class OffsetDerived : public OffsetBase {
public:
   int y = 456;
   virtual ~OffsetDerived() = default;
   ClassDef(OffsetDerived, 1);
};

// Multiple inheritance: the first base starts at the start of the object, the second does not.
struct OffsetFirst {
   int a = 11;
   ClassDefNV(OffsetFirst, 1);
};

struct OffsetSecond {
   int b = 22;
   ClassDefNV(OffsetSecond, 1);
};

struct OffsetBoth : OffsetFirst, OffsetSecond {
   int c = 33;
   ClassDefNV(OffsetBoth, 1);
};

#endif
