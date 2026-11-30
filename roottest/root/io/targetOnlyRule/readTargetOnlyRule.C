#include "TClass.h"
#include "TError.h"
#include "TFile.h"
#include "TKey.h"
#include "TObjArray.h"
#include "TStreamerElement.h"
#include "TStreamerInfo.h"

#include <cstring>
#include <new>
#include <vector>

// Version 2 has a rule that only sets fB: the on-file fB must be skipped, not
// read at the kMissing offset.
class TargetOnlyRule : public TObject {
public:
   int fA = 1;
   int fB = 2;
   int fC = 3;
   ClassDefOverride(TargetOnlyRule, 2);
};

#ifdef __ROOTCLING__
#pragma read sourceClass = "TargetOnlyRule" targetClass = "TargetOnlyRule" version = "[1]" source = "" target = \
   "fB" code = "{ fB = 42; }"
#endif

int readTargetOnlyRule()
{
   TFile file("targetOnlyRule.root");
   if (file.IsZombie())
      return 1;
   auto key = file.GetKey("obj");
   if (!key)
      return 2;

   // Read into a large zeroed buffer to detect any write at this + kMissing.
   constexpr int sentinel = 0x5a5a5a5a;
   std::vector<char> buffer(TStreamerInfo::kMissing + 64, 0);
   std::memcpy(buffer.data() + TStreamerInfo::kMissing, &sentinel, sizeof(sentinel));
   auto obj = new (buffer.data()) TargetOnlyRule;
   key->Read(obj);

   int result = 0;
   if (obj->fA != 1 || obj->fB != 42 || obj->fC != 3) {
      Error("readTargetOnlyRule", "unexpected values fA=%d fB=%d fC=%d", obj->fA, obj->fB, obj->fC);
      result = 3;
   }
   int atMissing = 0;
   std::memcpy(&atMissing, buffer.data() + TStreamerInfo::kMissing, sizeof(atMissing));
   if (atMissing != sentinel) {
      Error("readTargetOnlyRule", "on-file fB was written at offset kMissing (found %d)", atMissing);
      result = 4;
   }

   auto info = static_cast<TStreamerInfo *>(TClass::GetClass("TargetOnlyRule")->GetStreamerInfo(1));
   auto element = info ? static_cast<TStreamerElement *>(info->GetElements()->FindObject("fB")) : nullptr;
   if (!element || element->GetOffset() != TStreamerInfo::kMissing ||
       element->GetNewType() != TStreamerInfo::kNoType) {
      Error("readTargetOnlyRule", "fB is not marked missing: offset=%d newType=%d", element ? element->GetOffset() : 0,
            element ? element->GetNewType() : 0);
      result = 5;
   }
   obj->~TargetOnlyRule();
   return result;
}
