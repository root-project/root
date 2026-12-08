#include "TError.h"
#include "TROOT.h"

int func() {
   Info("RecursiveMessage", "We are before the start of main, gROOT is not yet initialized");
   return 0;
}

// This will print a message before main() and read Root.ErrorIgnoreLevel
// from gEnv. This used to trigger the initialization of gROOT and
// a nested Warning due to the duplicate rootmap file, which could cause
// a deadlock (recursively taking the non-recursive lock GetErrorMutex()).
auto i = func();

int main(int, char**)
{
  return 0;
}
