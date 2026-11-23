#include "gtest/gtest.h"

#include "TSystem.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace {
namespace fs = std::filesystem;

class CompileMacroPcmTest : public ::testing::Test {
protected:
   fs::path fDir;

   void SetUp() override
   {
      for (unsigned int i = 0; i < 1000; ++i) {
         auto candidate = fs::path("compile_macro_pcm_" + std::to_string(gSystem->GetPid()) + "_" + std::to_string(i));
         std::error_code ec;
         if (fs::create_directory(candidate, ec)) {
            fDir = candidate;
            return;
         }
         ASSERT_FALSE(ec) << candidate << ": " << ec.message();
      }
      FAIL() << "Could not create a private ACLiC test directory";
   }

   void TearDown() override
   {
      if (!fDir.empty()) {
         std::error_code ec;
         fs::remove_all(fDir, ec);
         EXPECT_FALSE(ec) << ec.message();
      }
   }
};
} // namespace

TEST_F(CompileMacroPcmTest, ReuseLibraryWithCompanionPcmAndRebuildWithoutIt)
{
   const auto macro = fDir / "compileMacroPcm.C";
   const auto library = fDir / (std::string("compileMacroPcm_C.") + gSystem->GetSoExt());
   const auto pcm = fDir / "compileMacroPcm_C_ACLiC_dict_rdict.pcm";
   {
      std::ofstream source(macro);
      ASSERT_TRUE(source);
      source << "int compileMacroPcm() { return 42; }\n";
      source.close();
      ASSERT_TRUE(source);
   }

   // Keep the artifacts, do not load the library, and use a flat build directory.
   ASSERT_TRUE(gSystem->CompileMacro(macro.string().c_str(), "kc-", "", fDir.string().c_str()));
   ASSERT_TRUE(fs::exists(library));
   ASSERT_TRUE(fs::exists(pcm));

   // ACLiC compares timestamps at one-second resolution, including dependencies.
   // Place the library safely in the future so the second call is unambiguously up to date.
   std::error_code ec;
   fs::last_write_time(library, fs::file_time_type::clock::now() + std::chrono::hours(1), ec);
   ASSERT_FALSE(ec) << ec.message();
   const auto originalTime = fs::last_write_time(library, ec);
   ASSERT_FALSE(ec) << ec.message();

   ASSERT_TRUE(gSystem->CompileMacro(macro.string().c_str(), "kc-", "", fDir.string().c_str()));
   const auto reusedTime = fs::last_write_time(library, ec);
   ASSERT_FALSE(ec) << ec.message();
   EXPECT_EQ(originalTime, reusedTime) << "An up-to-date library with its companion PCM was rebuilt";
   ASSERT_TRUE(fs::exists(pcm));

   // Keep the missing-PCM check independent of the outcome of the reuse check.
   fs::last_write_time(library, originalTime, ec);
   ASSERT_FALSE(ec) << ec.message();
   ASSERT_TRUE(fs::remove(pcm, ec));
   ASSERT_FALSE(ec) << ec.message();
   ASSERT_TRUE(gSystem->CompileMacro(macro.string().c_str(), "kc-", "", fDir.string().c_str()));
   EXPECT_TRUE(fs::exists(pcm)) << "Missing companion PCM was not regenerated";
   const auto rebuiltTime = fs::last_write_time(library, ec);
   ASSERT_FALSE(ec) << ec.message();
   EXPECT_NE(originalTime, rebuiltTime) << "The library was not rebuilt after removing its PCM";
}
