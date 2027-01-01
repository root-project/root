#include "gtest/gtest.h"

#include "TROOT.h"
#include "TString.h"
#include "TSystem.h"
#include "TSystemDirectory.h"
#include "TSystemFile.h"

#include <atomic>
#include <string>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <streambuf>
#include <thread>
#include <vector>

// https://github.com/root-project/root/issues/24844
// Keep this test first so that HostName() has not been warmed up before threads start.
TEST(TSystem, HostNameThreadSafety)
{
   ROOT::EnableThreadSafety();

   constexpr std::size_t nThreads = 12;
   std::atomic<bool> go{false};
   std::vector<const char *> ptrs(nThreads, nullptr);
   std::vector<std::string> names(nThreads);
   std::vector<std::thread> threads;
   threads.reserve(nThreads);

   for (std::size_t k = 0; k < nThreads; ++k) {
      threads.emplace_back([&, k] {
         while (!go.load(std::memory_order_acquire)) {
         }
         ptrs[k] = gSystem->HostName();
         names[k] = ptrs[k] ? ptrs[k] : "";
         for (int i = 0; i < 20; ++i)
            gSystem->IsPathLocal("root://localhost//x");
      });
   }

   go.store(true, std::memory_order_release);
   for (auto &t : threads)
      t.join();

   ASSERT_NE(ptrs[0], nullptr);
   EXPECT_FALSE(names[0].empty());
   for (std::size_t k = 1; k < nThreads; ++k) {
      EXPECT_EQ(ptrs[k], ptrs[0]);
      EXPECT_EQ(names[k], names[0]);
   }
}

TEST(TSystem, TempFile)
{
   TString fname = "root_test_";
   auto ftmp = gSystem->TempFileName(fname);

   EXPECT_TRUE(fname.Length() > 10);
   EXPECT_TRUE(ftmp != nullptr);

   std::string content = "test_temp_file_content";
   auto res_write = fwrite(content.data(), 1, content.length(), ftmp);
   EXPECT_EQ(res_write, content.length());

   auto res_close = fclose(ftmp);
   EXPECT_EQ(res_close, 0);

   std::ifstream fread(fname.Data());
   std::string str((std::istreambuf_iterator<char>(fread)), std::istreambuf_iterator<char>());
   EXPECT_STREQ(content.c_str(), str.c_str());

   gSystem->Unlink(fname);
}

TEST(TSystem, TempFileSuffix)
{
   TString fname = "root_suffix_test_";
   const char *suffix = ".txt";
   auto ftmp = gSystem->TempFileName(fname, nullptr, suffix);

   EXPECT_TRUE(fname.Length() > 16);
   EXPECT_TRUE(ftmp != nullptr);

   // check that suffix really at the end of the file name
   EXPECT_STREQ(fname(fname.Length() - strlen(suffix), strlen(suffix)).Data(), suffix);

   std::string content = "test_temp_file_content_suffix";
   auto res_write = fwrite(content.data(), 1, content.length(), ftmp);
   EXPECT_EQ(res_write, content.length());

   auto res_close = fclose(ftmp);
   EXPECT_EQ(res_close, 0);

   std::ifstream fread(fname.Data());
   std::string str((std::istreambuf_iterator<char>(fread)), std::istreambuf_iterator<char>());
   EXPECT_STREQ(content.c_str(), str.c_str());

   gSystem->Unlink(fname);
}

TEST(TSystemDirectory, FilePathConsistency)
{
   /*
  This is the tree we work on:
   D TempDirectory (it has a system dependent name)
      D testDir
        D subdir
        F file.txt
   */
   TString tmpBase = gSystem->TempDirectory();
   const auto testDirNameC = "testDir";
   TString testDir = testDirNameC;
   gSystem->PrependPathName(tmpBase, testDir);
   const auto subDirNameC = "subdir";
   TString subDir = subDirNameC;
   gSystem->PrependPathName(testDir, subDir);
   const auto fileNameC = "file.txt";
   TString subFile = fileNameC;
   gSystem->PrependPathName(testDir, subFile);

   struct DirRAII {
      TString fDirName;
      DirRAII(const char *dirname) : fDirName(dirname) { gSystem->mkdir(fDirName, kTRUE); }
      ~DirRAII() { gSystem->Unlink(fDirName); }
   };
   DirRAII dirRAII(testDir);
   gSystem->mkdir(subDir, kTRUE);
   {
      std::ofstream out(subFile);
      out << "test\n";
   }

   // Ensure working directory is NOT testDir so TSystemFile must use fTitle
   ASSERT_NE(gSystem->WorkingDirectory(), testDir);

   TSystemDirectory dir(testDirNameC, testDir);
   std::unique_ptr<TList> entries(dir.GetListOfFiles());
   ASSERT_NE(entries, nullptr);

   auto dotDot = dynamic_cast<TSystemDirectory *>(entries->FindObject(".."));
   ASSERT_NE(dotDot, nullptr);
   EXPECT_STREQ(dotDot->GetTitle(), gSystem->GetDirName(testDir));

   auto regFile = dynamic_cast<TSystemFile *>(entries->FindObject(fileNameC));
   ASSERT_NE(regFile, nullptr);
   EXPECT_FALSE(regFile->IsDirectory());

   auto subEntry = dynamic_cast<TSystemDirectory *>(entries->FindObject(subDirNameC));
   ASSERT_NE(subEntry, nullptr);
   EXPECT_TRUE(subEntry->IsDirectory());
}