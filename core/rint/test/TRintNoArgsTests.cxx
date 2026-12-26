#include "gtest/gtest.h"

#include "TRint.h"

// Only one TApplication can exist per process, hence this separate test executable.
TEST(TRint, NoArgs)
{
   // Some applications create a TRint without any command line arguments
   int argc{0};
   char **argv{nullptr};

   TRint app{"App", &argc, argv, nullptr, 0, /*noLogo=*/true};

   EXPECT_EQ(argc, 0);
   EXPECT_EQ(app.Argc(), 0);
}
