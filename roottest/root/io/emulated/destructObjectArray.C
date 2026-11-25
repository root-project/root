#include "TClass.h"
#include "TError.h"
#include "TFile.h"
#include "TObjArray.h"
#include "TStreamerElement.h"
#include "TStreamerInfo.h"

int destructObjectArray(int count)
{
   const char *name = count == 1 ? "DestructorArrayOne" : "DestructorArrayMany";
   if (count != 1 && count != 3) {
      Error("destructObjectArray", "unsupported array length %d", count);
      return 1;
   }
   if (TClass::GetClass(name, false, true)) {
      Error("destructObjectArray", "%s unexpectedly exists before opening the file", name);
      return 1;
   }

   TFile file("destructorObjectArrays.root");
   auto *cl = TClass::GetClass(name, false, true);
   auto *info = cl ? cl->GetStreamerInfo() : nullptr;
   auto *elements = info ? info->GetElements() : nullptr;
   auto *element = elements ? static_cast<TStreamerElement *>(elements->FindObject("items")) : nullptr;
   if (file.IsZombie() || !cl || cl->GetState() != TClass::kEmulated || !element ||
       element->GetArrayLength() != count) {
      Error("destructObjectArray", "failed to load emulated class %s with %d array elements", name, count);
      return 1;
   }
   const auto type = element->GetNewType() == TStreamerInfo::kNoType ? element->GetType() : element->GetNewType();
   if (type != TStreamerInfo::kObject + TStreamerInfo::kOffsetL &&
       type != TStreamerInfo::kAny + TStreamerInfo::kOffsetL) {
      Error("destructObjectArray", "unexpected array element type %d", type);
      return 1;
   }
   auto *itemClass = element->GetNewClass() ? element->GetNewClass() : element->GetClassPointer();
   if (!itemClass || itemClass->GetState() != TClass::kEmulated) {
      Error("destructObjectArray", "array element class is not emulated");
      return 1;
   }

   auto *obj = cl->New();
   if (!obj) {
      Error("destructObjectArray", "could not construct %s", name);
      return 1;
   }
   // The old unsigned reverse loop cannot finish (and may instead crash).
   cl->Destructor(obj);
   return 0;
}
