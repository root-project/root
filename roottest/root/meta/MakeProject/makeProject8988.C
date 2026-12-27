int makeProject8988()
{
   auto f = make_unique<TFile>("fileA.root");
   f->MakeProject("8988", "Class8988", "recreate++");
   auto cl = TClass::GetClass("Class8988");
   if (!cl) {
      std::cerr << "ERROR: Class Class8988 does not exist!" << std::endl;
      return 1;
   }
   if (!cl->HasDictionary()) {
      std::cerr << "ERROR: Class Class8988 does not have a dictionary!" << std::endl;
      return 2;
   }
   return 0;
}