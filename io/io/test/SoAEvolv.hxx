#ifndef ROOT_TEST_SOAEVOLV_HXX
#define ROOT_TEST_SOAEVOLV_HXX

#include <Rtypes.h>

#include <vector>

struct Example {
   int fB = 0;

   ClassDefNV(Example, 2);
};

// The layout written to the file; read back as SoAEvolv by a rename rule.
struct SoAEvolvV2 {
   int fElements = 0;
   int *fA = nullptr;     //[fElements]
   Example *fE = nullptr; //[fElements]
   Example *fFixed[2]{};  //[fElements]
   int fTail = 0;

   ClassDefNV(SoAEvolvV2, 2);
};

struct SoAEvolv {
   int fElements = 0;
   int *fA = nullptr; //[fElements]
   int fTail = 0;

   ClassDefNV(SoAEvolv, 3);
};

struct SoAEvolvHolderV2 {
   std::vector<SoAEvolvV2> fEntries;

   ClassDefNV(SoAEvolvHolderV2, 1);
};

struct SoAEvolvHolder {
   std::vector<SoAEvolv> fEntries;

   ClassDefNV(SoAEvolvHolder, 1);
};

#endif
