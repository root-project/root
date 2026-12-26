#include "TClass.h"
#include "TError.h"
#include "TFile.h"
#include "TObjArray.h"
#include "TStreamerElement.h"
#include "TStreamerInfo.h"

#include <string>

namespace {
std::string gCollisionError;

void CaptureCollisionError(int level, Bool_t abort, const char *location, const char *message)
{
   if (level >= kError && location && message && std::string(location).find("BuildOld") != std::string::npos &&
       std::string(message).find("fTooMany") != std::string::npos &&
       std::string(message).find(std::to_string(TStreamerInfo::kMissing)) != std::string::npos) {
      gCollisionError = message;
      return;
   }
   DefaultErrorHandler(level, abort, location, message);
}
} // namespace

int readMissingOffset()
{
   // This process deliberately has no declaration or dictionary for the class.
   if (TClass::GetClass("BuildOldMissingOffsetLarge", false, true)) {
      Error("readMissingOffset", "class unexpectedly exists before reading the file");
      return 1;
   }

   gCollisionError.clear();
   auto previousHandler = SetErrorHandler(CaptureCollisionError);
   TFile file("buildOldMissingOffset.root");
   auto *cl = TClass::GetClass("BuildOldMissingOffsetLarge", false, true);
   auto *info = cl ? cl->GetStreamerInfo() : nullptr;
   SetErrorHandler(previousHandler);
   if (file.IsZombie() || !cl || cl->GetState() != TClass::kEmulated || !info) {
      Error("readMissingOffset", "failed to load emulated class and streamer info");
      return 1;
   }

   auto *elements = info->GetElements();
   auto *start = static_cast<TStreamerElement *>(elements->FindObject("start"));
   auto *padding = static_cast<TStreamerElement *>(elements->FindObject("padding"));
   auto *collision = static_cast<TStreamerElement *>(elements->FindObject("fTooMany"));
   auto *end = static_cast<TStreamerElement *>(elements->FindObject("end"));
   auto *tail = static_cast<TStreamerElement *>(elements->FindObject("tail"));
   if (!start || !padding || !collision || !end || !tail) {
      Error("readMissingOffset", "a streamer element is missing");
      return 1;
   }

   const auto afterArray = TStreamerInfo::kMissing + 200000;
   const auto endOffset = (afterArray + alignof(int) - 1) / alignof(int) * alignof(int);
   if (gCollisionError.empty() || collision->GetOffset() != TStreamerInfo::kMissing ||
       collision->GetNewType() != TStreamerInfo::kNoType || start->GetOffset() != sizeof(TStreamerInfo *) ||
       padding->GetOffset() != sizeof(TStreamerInfo *) + sizeof(int) || end->GetOffset() != endOffset ||
       tail->GetOffset() != endOffset + sizeof(int)) {
      Error("readMissingOffset", "bad collision handling or offsets: error=%s, start=%d, padding=%d, "
                                 "collision=%d (type %d), end=%d, tail=%d",
            gCollisionError.c_str(), start->GetOffset(), padding->GetOffset(), collision->GetOffset(),
            collision->GetNewType(), end->GetOffset(), tail->GetOffset());
      return 1;
   }

   // The member without storage must not be described as real data.
   cl->BuildRealData();
   if (cl->GetRealData("fTooMany[200000]") || !cl->GetRealData("end")) {
      Error("readMissingOffset", "unexpected real data for BuildOldMissingOffsetLarge");
      return 1;
   }

   // When the last element is the missing one, the size must come from the previous element.
   gCollisionError.clear();
   previousHandler = SetErrorHandler(CaptureCollisionError);
   auto *lastCl = TClass::GetClass("BuildOldMissingOffsetLast", false, true);
   auto *lastInfo = lastCl ? lastCl->GetStreamerInfo() : nullptr;
   SetErrorHandler(previousHandler);
   if (!lastCl || lastCl->GetState() != TClass::kEmulated || !lastInfo || gCollisionError.empty()) {
      Error("readMissingOffset", "failed to load BuildOldMissingOffsetLast");
      return 1;
   }
   auto *lastPadding = static_cast<TStreamerElement *>(lastInfo->GetElements()->FindObject("padding"));
   const auto expectedSize = lastPadding ? (lastPadding->GetOffset() + lastPadding->GetSize() + alignof(int) - 1) /
                                              alignof(int) * alignof(int)
                                         : 0;
   if (!lastPadding || lastCl->Size() != expectedSize) {
      Error("readMissingOffset", "BuildOldMissingOffsetLast has size %d instead of %d", lastCl->Size(),
            (int)expectedSize);
      return 1;
   }
   return 0;
}
