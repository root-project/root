#include "TFile.h"
#include "Rtypes.h"

class MultiVersionSource {
public:
   int fA = 11;
   ClassDef(MultiVersionSource, 1);
};

int writeV1()
{
   TFile file("multiVersionSource_v1.root", "RECREATE");
   MultiVersionSource obj;
   file.WriteObject(&obj, "obj");
   return 0;
}
