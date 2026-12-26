#include "TError.h"
#include "TFile.h"
#include "Rtypes.h"

#include <memory>

// A single rule covers both on-file versions. Its generated function looks up
// the offset of onfile.fA; that offset differs between the two on-file layouts
// and must not be reused from one version to the other.
class MultiVersionSource {
public:
   int fB = 0;
   ClassDef(MultiVersionSource, 3);
};

#ifdef __ROOTCLING__
#pragma read sourceClass = "MultiVersionSource" targetClass = "MultiVersionSource" version = "[1-2]" \
   source = "int fA" target = "fB" code = "{ fB = onfile.fA; }"
#endif

static int readOne(const char *filename, int expected)
{
   TFile file(filename);
   if (file.IsZombie())
      return 1;
   std::unique_ptr<MultiVersionSource> obj(file.Get<MultiVersionSource>("obj"));
   if (!obj) {
      Error("readMultiVersion", "could not read the object from %s", filename);
      return 2;
   }
   if (obj->fB != expected) {
      Error("readMultiVersion", "%s: fB is %d instead of %d", filename, obj->fB, expected);
      return 3;
   }
   return 0;
}

// The offset is looked up on the first call of the rule, so test both orders,
// each in its own process.
int readMultiVersion(bool v2First = false)
{
   if (v2First)
      return readOne("multiVersionSource_v2.root", 22) + 10 * readOne("multiVersionSource_v1.root", 11);
   return readOne("multiVersionSource_v1.root", 11) + 10 * readOne("multiVersionSource_v2.root", 22);
}
