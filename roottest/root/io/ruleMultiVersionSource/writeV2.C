#include "TFile.h"
#include "Rtypes.h"

// Same source member as version 1, but at a different offset in the on-file layout.
class MultiVersionSource {
public:
   int fPad[4] = {-1, -1, -1, -1};
   int fA = 22;
   ClassDef(MultiVersionSource, 2);
};

int writeV2()
{
   TFile file("multiVersionSource_v2.root", "RECREATE");
   MultiVersionSource obj;
   file.WriteObject(&obj, "obj");
   return 0;
}
