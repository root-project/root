// Build the three libraries one after the other in the same process, so that
// each of them is linked while the previous ones are loaded.
int link()
{
   for (const char *script : {"single.C++", "script1.C++", "script2.C++"}) {
      if (gROOT->LoadMacro(script) != 0)
         return 1;
   }
   return 0;
}
