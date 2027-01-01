#include "TEnv.h"
#include "TError.h"
#include "TROOT.h"

// An environment that initializes the interpreter on the first lookup.
class InterpreterEnv : public TEnv {
public:
   using TEnv::GetValue;
   using TEnv::TEnv;
   const char *GetValue(const char *name, const char *dflt) const override
   {
      (void)gROOT;
      return TEnv::GetValue(name, dflt);
   }
};

int func() {
   gEnv = new InterpreterEnv(".rootrc");
   Info("RecursiveMessage", "We are before the start of main, gROOT is not yet initialized");
   return 0;
}

// This will print a message before main(), which reads Root.ErrorIgnoreLevel
// from gEnv. The lookup starts the interpreter, which prints a nested Warning
// due to the duplicate rootmap file. This used to cause a deadlock
// (recursively taking the non-recursive lock GetErrorMutex()).
auto i = func();

int main(int, char**)
{
  return 0;
}
