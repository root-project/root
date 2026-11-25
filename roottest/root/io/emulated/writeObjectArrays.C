#include "TClass.h"
#include "TError.h"
#include "TFile.h"
#include "TInterpreter.h"

#include <initializer_list>

int writeObjectArrays()
{
   if (!gInterpreter->Declare(R"cpp(
      struct DestructorArrayItem { int value; };
      struct DestructorArrayOne { DestructorArrayItem items[1]; };
      struct DestructorArrayMany { DestructorArrayItem items[3]; };
   )cpp")) {
      Error("writeObjectArrays", "could not declare the test classes");
      return 1;
   }

   TFile file("destructorObjectArrays.root", "RECREATE");
   if (file.IsZombie()) {
      Error("writeObjectArrays", "could not create the test file");
      return 1;
   }

   for (const char *name : {"DestructorArrayOne", "DestructorArrayMany"}) {
      auto *cl = TClass::GetClass(name);
      auto *obj = cl ? cl->New() : nullptr;
      if (!obj) {
         Error("writeObjectArrays", "could not construct %s", name);
         return 1;
      }
      const auto written = file.WriteObjectAny(obj, cl, name);
      cl->Destructor(obj);
      if (written <= 0) {
         Error("writeObjectArrays", "could not write %s", name);
         return 1;
      }
   }
   return 0;
}
