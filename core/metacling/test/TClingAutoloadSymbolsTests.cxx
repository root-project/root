#include <cstring>

#include <gtest/gtest.h>

#include <ROOT/TestSupport.hxx>

#include "TInterpreter.h"
#include "TROOT.h"
#include "TSystem.h"

// With C++ modules, the declaration of TH1F comes from the module and libHist
// is not loaded until the JIT needs one of its symbols, e.g. TH1F::~TH1F().
// Check that libHist is loaded through the class TH1F instead of reading every
// library in the search path, and that gRandom, which is resolved together and
// has no class, is found in libMathCore once libHist is loaded.
TEST(TClingAutoloadSymbols, LibraryOfClass)
{
   ASSERT_EQ(std::strstr(gSystem->GetLibraries(), "libHist"), nullptr);

   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.requiredDiag(kInfo, "TCling::AutoLoad", "for TH1F", /*matchFullMessage=*/false);

   gInterpreter->Declare("bool TClingAutoloadSymbolsTest() { TH1F h; return gRandom != nullptr; }");
   gDebug = 1;
   TInterpreter::EErrorCode error = TInterpreter::kNoError;
   auto result = gInterpreter->Calc("TClingAutoloadSymbolsTest()", &error);
   gDebug = 0;
   EXPECT_EQ(error, TInterpreter::kNoError);
   EXPECT_EQ(result, 1);
}
