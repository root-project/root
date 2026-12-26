#include "TClass.h"
#include "TError.h"
#include "TFile.h"
#include "TInterpreter.h"
#include "TStreamerInfo.h"

#include <string>
#include <utility>

int writeMissingOffset()
{
   // Emulated classes have a hidden TStreamerInfo pointer before their members.
   // Keep the writer's offset distinct from kMissing, but make the reader's
   // calculated offset for fTooMany collide with it.
   const auto padding = TStreamerInfo::kMissing - sizeof(TStreamerInfo *) - sizeof(int);
   const auto declaration =
      "struct BuildOldMissingOffsetLarge { int start; char padding[" + std::to_string(padding) +
      "]; unsigned char fTooMany[200000]; int end; int tail; };";
   if (!gInterpreter->Declare(declaration.c_str())) {
      Error("writeMissingOffset", "cannot declare test class");
      return 1;
   }

   // Same collision, but on the last element.
   const auto lastDeclaration = "struct BuildOldMissingOffsetLast { int start; char padding[" +
                                std::to_string(padding) + "]; unsigned char fTooMany[16]; };";
   if (!gInterpreter->Declare(lastDeclaration.c_str())) {
      Error("writeMissingOffset", "cannot declare test class");
      return 1;
   }

   TFile file("buildOldMissingOffset.root", "RECREATE");
   if (file.IsZombie())
      return 1;
   for (auto [className, keyName] : {std::pair{"BuildOldMissingOffsetLarge", "large"},
                                     std::pair{"BuildOldMissingOffsetLast", "last"}}) {
      auto *cl = TClass::GetClass(className);
      if (!cl)
         return 1;
      auto *obj = cl->New();
      if (!obj)
         return 1;
      const auto written = file.WriteObjectAny(obj, cl, keyName);
      cl->Destructor(obj);
      if (written <= 0) {
         Error("writeMissingOffset", "failed to write %s", className);
         return 1;
      }
   }
   file.Close();
   return 0;
}
