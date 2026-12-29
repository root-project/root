#ifndef ROOT_TTree_Test_EvolutionIoRule
#define ROOT_TTree_Test_EvolutionIoRule

#include <Rtypes.h>
#include <TClonesArray.h>
#include <TObject.h>

#include <vector>

// Version 2 of these classes is defined in evolution_iorule.cxx

struct EvolutionItem : public TObject {
   int fPz = 0;
   int fCanary1 = 33; ///<! Marked transient must be unchanged.
   int fCanary2 = 66; ///<! Marked transient must be unchanged.
   int fCombined = 0;

   ClassDefOverride(EvolutionItem, 3);
};

struct EvolutionHolder : public TObject {
   TClonesArray fClones{"EvolutionItem"};
   std::vector<EvolutionItem> fVector;

   ClassDefOverride(EvolutionHolder, 3);
};

#endif
