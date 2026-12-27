#include "TStreamerElement.h"

#include "gtest/gtest.h"

#include <string>

namespace {

/// Return the include that TFile::MakeProject generates for `typeName fData; //[fN]`.
std::string GetLoopInclude(const char *typeName)
{
   TStreamerLoop loop("fData", "[fN]", /*offset=*/0, "fN", "Holder", /*countVersion=*/1, typeName);
   return loop.GetInclude();
}

} // namespace

// https://github.com/root-project/root/issues/8988
TEST(TStreamerLoop, GetInclude)
{
   // Classes without dictionary: MakeProject generates a header with the name of the class.
   EXPECT_EQ(GetLoopInclude("NoDict8988**"), "\"NoDict8988.h\"");
   EXPECT_EQ(GetLoopInclude("NoDict8988*"), "\"NoDict8988.h\"");

   // Classes with dictionary: the header they are declared in, possibly with a path.
   EXPECT_NE(GetLoopInclude("TNamed**").find("TNamed.h\""), std::string::npos);
   EXPECT_NE(GetLoopInclude("TString*").find("TString.h"), std::string::npos);

   // Fundamental types do not need a header.
   EXPECT_EQ(GetLoopInclude("double**"), "");
}
