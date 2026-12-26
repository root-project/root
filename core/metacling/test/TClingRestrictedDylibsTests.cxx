#include "TSystem.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>

// ACLiC links the libraries it builds against all loaded libraries. The macOS linker refuses to link against a
// library that restricts which binaries may link against it (LC_SUB_CLIENT). Having such a library loaded, like the
// libffi-trampolines.dylib that Python's ctypes loads with some libffi installations, must not make ACLiC fail.
TEST(TClingRestrictedDylibs, ACLiC)
{
   ASSERT_EQ(gSystem->Load(RESTRICTED_CLIENTS_DYLIB), 0);
   // The system's copy from issue #21606, if this macOS version has one on disk.
   const char *systemTrampolines = "/usr/lib/libffi-trampolines.dylib";
   if (!gSystem->AccessPathName(systemTrampolines))
      ASSERT_EQ(gSystem->Load(systemTrampolines), 0);

   const char *macroFile = "TClingRestrictedDylibsMacro.C";
   {
      std::ofstream macro{macroFile};
      macro << "int TClingRestrictedDylibsMacro() { return 42; }\n";
   }
   EXPECT_EQ(gSystem->CompileMacro(macroFile, "f"), 1);

   std::remove(macroFile);
}
