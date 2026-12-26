#include "TFile.h"
#include "TObject.h"

class TargetOnlyRule : public TObject {
public:
   int fA = 1;
   int fB = 2;
   int fC = 3;
   ClassDefOverride(TargetOnlyRule, 1);
};

int writeTargetOnlyRule()
{
   TFile file("targetOnlyRule.root", "RECREATE");
   TargetOnlyRule obj;
   obj.fB = 7;
   file.WriteObject(&obj, "obj");
   return 0;
}
