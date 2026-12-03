// Load `lib` in a new process and check whether single_C got loaded with it,
// which it does if `lib` depends on it.
int assertSingleLoaded(const char *lib, bool expected)
{
   if (gSystem->Load(lib) < 0)
      return 1;

   const bool loaded = TString(gSystem->GetLibraries()).Contains("single_C");
   if (loaded != expected) {
      Error("assertSingleLoaded", "%s %s on single_C", lib, loaded ? "depends" : "does not depend");
      return 1;
   }
   return 0;
}
