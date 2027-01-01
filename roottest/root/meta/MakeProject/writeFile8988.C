#include "classes8988.h"
int writeFile8988()
{
   gSystem->Load("classes8988");
   auto myclass8988 = new Class8988();
   auto f = make_unique<TFile>("fileA.root", "RECREATE");
   f->WriteObjectAny(myclass8988, "Class8988", "theObj8988");
   return 0;
}
