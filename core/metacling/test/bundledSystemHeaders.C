// Checks that the interpreter parses the standard library headers bundled with it (build
// option bundle_system_headers), also those that are not part of a C++ module, and prints
// its include path, which the test checks for the bundled directories.

#include "TInterpreter.h"
#include "TString.h"

#include <iostream>

int bundledSystemHeaders()
{
   int failures = 0;
   for (const char *header : {"shared_mutex", "sys/socket.h"}) {
      if (!gInterpreter->Declare(TString::Format("#include <%s>", header))) {
         std::cerr << "cannot include <" << header << ">\n";
         ++failures;
      }
   }
   std::cout << std::flush;
   gInterpreter->ProcessLine(".I");
   return failures;
}
