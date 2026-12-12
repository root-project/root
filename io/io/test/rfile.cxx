#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include <TFile.h>
#include <TH1D.h>
#include <TKey.h>
#include <TRandom3.h>
#include <TROOT.h>
#include <TSystem.h>
#include <TTree.h>
#include <RZip.h>
#include <ROOT/RError.hxx>
#include <ROOT/RFile.hxx>
#include <ROOT/TestSupport.hxx>
#include <ROOT/RLogger.hxx>
#include <ROOT/RNTuple.hxx>
#include <ROOT/RNTupleReader.hxx>
#include <ROOT/RNTupleWriter.hxx>

#include "RFileTestIncludes.hxx"

using ROOT::RFile;
using ROOT::TestSupport::FileRaii;

static std::string JoinKeyNames(const ROOT::RFileKeyIterable &iterable)
{
   auto beg = iterable.begin();
   if (beg == iterable.end())
      return std::string("");
   return std::accumulate(std::next(beg), iterable.end(), (*beg).GetPath(),
                          [](const auto &a, const auto &b) { return a + ", " + b.GetPath(); });
};

TEST(RFile, DecomposePath)
{
   using ROOT::Detail::DecomposePath;

   auto Pair = [](std::string_view a, std::string_view b) { return std::make_pair(a, b); };

   EXPECT_EQ(DecomposePath("/foo/bar/baz"), Pair("/foo/bar/", "baz"));
   EXPECT_EQ(DecomposePath("/foo/bar/baz/"), Pair("/foo/bar/baz/", ""));
   EXPECT_EQ(DecomposePath("foo/bar/baz"), Pair("foo/bar/", "baz"));
   EXPECT_EQ(DecomposePath("foo"), Pair("", "foo"));
   EXPECT_EQ(DecomposePath("/"), Pair("/", ""));
   EXPECT_EQ(DecomposePath("////"), Pair("////", ""));
   EXPECT_EQ(DecomposePath(""), Pair("", ""));
   EXPECT_EQ(DecomposePath("asd/"), Pair("asd/", ""));
   EXPECT_EQ(DecomposePath("  "), Pair("", "  "));
   EXPECT_EQ(DecomposePath("/  "), Pair("/", "  "));
   EXPECT_EQ(DecomposePath("  /"), Pair("  /", ""));
}

TEST(RFile, Open)
{
   FileRaii fileGuard("test_rfile_read.root");

   // Create a root file to open
   {
      auto tfile = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      TH1D hist("hist", "", 100, -10, 10);
      hist.FillRandom("gaus", 1000);
      tfile->WriteObject(&hist, "hist");
   }

   auto file = RFile::Open(fileGuard.GetPath());
   auto hist = file->Get<TH1D>("hist");
   EXPECT_TRUE(hist);

   EXPECT_FALSE(file->Get<TH1D>("inexistent"));
   EXPECT_FALSE(file->Get<TH1F>("hist"));
   EXPECT_TRUE(file->Get<TH1>("hist"));

   std::string foo = "foo";
   EXPECT_THROW(file->Put("foo", foo), ROOT::RException);

   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 1);
}

TEST(RFile, OpenWithoutGlobalRegistration)
{
   FileRaii fileGuard("test_rfile_read.root");

   // Create a root file to open
   {
      auto tfile = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      TH1D hist("hist", "", 100, -10, 10);
      hist.FillRandom("gaus", 1000);
      tfile->WriteObject(&hist, "hist");
   }

   auto openOpts = RFile::ROpenOptions();
   openOpts.fEnableBrowsability = false;
   auto file = RFile::Open(fileGuard.GetPath(), openOpts);
   auto hist = file->Get<TH1D>("hist");
   EXPECT_TRUE(hist);

   EXPECT_FALSE(file->Get<TH1D>("inexistent"));
   EXPECT_FALSE(file->Get<TH1F>("hist"));
   EXPECT_TRUE(file->Get<TH1>("hist"));

   std::string foo = "foo";
   EXPECT_THROW(file->Put("foo", foo), ROOT::RException);

   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 0);
}

TEST(RFile, OpenInexistent)
{
   FileRaii fileGuard("does_not_exist.root");

   ROOT::TestSupport::CheckDiagsRAII diags;
   diags.optionalDiag(kSysError, "TFile::TFile", "", false);
   diags.optionalDiag(kError, "TFile::TFile", "", false);

   try {
      auto f = RFile::Open("does_not_exist.root");
      FAIL() << "trying to open an inexistent file should throw";
   } catch (const ROOT::RException &e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("failed to open file"));
   }
   try {
      auto f = RFile::Update("/a/random/directory/that/definitely/does_not_exist.root");
      FAIL() << "trying to update a file under an inexistent directory should throw";
   } catch (const ROOT::RException &e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("failed to open file"));
   }
   try {
      auto f = RFile::Recreate("/a/random/directory/that/definitely/does_not_exist.root");
      FAIL() << "trying to create a file under an inexistent directory should throw";
   } catch (const ROOT::RException &e) {
      EXPECT_THAT(e.what(), testing::HasSubstr("failed to open file"));
   }

   // This succeeds because Update creates the file if it doesn't exist.
   FileRaii fileGuard2("created_by_update.root");
   // in case a previous run of the test failed to clean up, make sure the file doesn't exist:
   gSystem->Unlink(fileGuard2.GetPath().c_str());
   EXPECT_NO_THROW(RFile::Update(fileGuard2.GetPath()));
}

TEST(RFile, OpenForWriting)
{
   FileRaii fileGuard("test_rfile_write.root");

   auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
   hist->FillRandom("gaus", 1000);

   auto file = RFile::Recreate(fileGuard.GetPath());
   file->Put("hist", *hist);
   EXPECT_TRUE(file->Get<TH1D>("hist"));

   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 1);
}

TEST(RFile, OpenForWritingWithoutGlobalRegistration)
{
   FileRaii fileGuard("test_rfile_write.root");

   auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
   hist->FillRandom("gaus", 1000);

   auto rOpts = RFile::RRecreateOptions();
   rOpts.fEnableBrowsability = false;
   auto file = RFile::Recreate(fileGuard.GetPath(), rOpts);
   file->Put("hist", *hist);
   EXPECT_TRUE(file->Get<TH1D>("hist"));

   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 0);
}

TEST(RFile, CheckNoAutoRegistrationWrite)
{
   FileRaii fileGuard("test_rfile_noautoreg_write.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   EXPECT_EQ(gDirectory, gROOT);
   auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
   file->Put("hist", *hist);
   TDirectory const *expectedDir = ROOT::Experimental::ObjectAutoRegistrationEnabled() ? gROOT : nullptr;
   EXPECT_EQ(hist->GetDirectory(), expectedDir);
   file->Close();
   EXPECT_EQ(hist->GetDirectory(), expectedDir);
   hist.reset();
   // no double free should happen when ROOT exits
}

TEST(RFile, CheckNoAutoRegistrationRead)
{
   FileRaii fileGuard("test_rfile_noautoreg_read.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
      hist->Fill(4);
      file->Put("hist", *hist);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_EQ(gDirectory, gROOT);
      auto hist = file->Get<TH1D>("hist");
      ASSERT_NE(hist, nullptr);
      EXPECT_EQ(hist->GetDirectory(), nullptr);
      EXPECT_FLOAT_EQ(hist->GetEntries(), 1);
   }
   // no double free should happen when ROOT exits
}

TEST(RFile, CheckNoAutoRegistrationUpdate)
{
   FileRaii fileGuard("test_rfile_noautoreg_update.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
      hist->Fill(4);
      file->Put("hist", *hist);
   }

   {
      auto file = RFile::Update(fileGuard.GetPath());
      EXPECT_EQ(gDirectory, gROOT);
      auto hist = file->Get<TH1D>("hist");
      ASSERT_NE(hist, nullptr);
      EXPECT_EQ(hist->GetDirectory(), nullptr);
      EXPECT_FLOAT_EQ(hist->GetEntries(), 1);
   }
   // no double free should happen when ROOT exits
}

TEST(RFile, WriteInvalidPaths)
{
   FileRaii fileGuard("test_rfile_write_invalid.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string a;
   EXPECT_THROW(file->Put("", a), ROOT::RException);
   EXPECT_THROW(file->Put("..", a), ROOT::RException);
   EXPECT_THROW(file->Put(" a", a), ROOT::RException);
   EXPECT_THROW(file->Put("a\n", a), ROOT::RException);
   EXPECT_THROW(file->Put(".", a), ROOT::RException);
   EXPECT_THROW(file->Put("\0", a), ROOT::RException);
   EXPECT_THROW(file->Put(".a", a), ROOT::RException);
   EXPECT_THROW(file->Put("a..", a), ROOT::RException);
}

TEST(RFile, OpenForUpdating)
{
   FileRaii fileGuard("test_rfile_update.root");

   {
      TH1D hist("hist", "", 100, -10, 10);
      hist.FillRandom("gaus", 1000);
      auto file = RFile::Recreate(fileGuard.GetPath());
      file->Put("hist", hist);
   }

   auto file = RFile::Update(fileGuard.GetPath());
   EXPECT_TRUE(file->Get<TH1D>("hist"));
   {
      auto hist2 = std::make_unique<TH1D>("hist2", "a different hist", 10, -1, 1);
      file->Put("hist2", *hist2);
   }
   EXPECT_TRUE(file->Get<TH1D>("hist2"));
   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 1);
}

TEST(RFile, OpenForUpdatingWithoutGlobalRegistration)
{
   FileRaii fileGuard("test_rfile_update.root");

   {
      TH1D hist("hist", "", 100, -10, 10);
      hist.FillRandom("gaus", 1000);
      auto file = RFile::Recreate(fileGuard.GetPath());
      file->Put("hist", hist);
   }

   auto uOpts = RFile::RUpdateOptions();
   uOpts.fEnableBrowsability = false;
   auto file = RFile::Update(fileGuard.GetPath(), uOpts);
   EXPECT_TRUE(file->Get<TH1D>("hist"));
   {
      auto hist2 = std::make_unique<TH1D>("hist2", "a different hist", 10, -1, 1);
      file->Put("hist2", *hist2);
   }
   EXPECT_TRUE(file->Get<TH1D>("hist2"));
   EXPECT_EQ(ROOT::GetROOT()->GetListOfFiles()->GetSize(), 0);
}

TEST(RFile, PutOverwrite)
{
   FileRaii fileGuard("test_rfile_putoverwrite.root");

   auto file = RFile::Recreate(fileGuard.GetPath());

   {
      TH1D hist("hist", "", 100, -10, 10);
      hist.FillRandom("gaus", 1000);
      file->Put("hist", hist, "My Histo");
   }

   {
      auto hist = file->Get<TH1D>("hist");
      ASSERT_TRUE(hist);
      EXPECT_EQ(static_cast<int>(hist->GetEntries()), 1000);
      auto key = file->GetKeyInfo("hist").value();
      EXPECT_EQ(key.GetTitle(), "My Histo");
   }

   // Try putting another object at the same path, should fail
   TH1D hist2("hist2", "a different hist", 10, -1, 1);
   hist2.FillRandom("gaus", 10);
   EXPECT_THROW(file->Put("hist", hist2), ROOT::RException);

   // Try with Overwrite, should work (and preserve the old object)
   file->Overwrite("hist", hist2);
   {
      auto hist = file->Get<TH1D>("hist");
      ASSERT_TRUE(hist);
      EXPECT_EQ(static_cast<int>(hist->GetEntries()), 10);

      hist = file->Get<TH1D>("hist;1");
      ASSERT_TRUE(hist);
      EXPECT_EQ(static_cast<int>(hist->GetEntries()), 1000);
   }

   // Now try overwriting without preserving the existing object
   std::string s;
   file->Overwrite("hist", s, ROOT::RFile::kOverwrite_NoNewCycle);
   {
      // the previous cycle should be gone...
      auto hist = file->Get<TH1D>("hist;2");
      EXPECT_EQ(hist, nullptr);
      // ...but any cycle before the latest should still be there!
      hist = file->Get<TH1D>("hist;1");
      EXPECT_NE(hist, nullptr);
      auto key = file->GetKeyInfo("hist;1").value();
      EXPECT_EQ(key.GetTitle(), "My Histo");
   }
}

TEST(RFile, WrongExtension)
{
   ROOT::RLogScopedVerbosity logVerb(ROOT::ELogLevel::kInfo);
   // Root files with unconventional extensions are supported.
   {
      FileRaii fileGuard("test_rfile_wrong.root.1");
      RFile::Recreate(fileGuard.GetPath());
   }

   // XML files are not supported.
   FileRaii fileGuardXml("test_rfile_wrong.xml");
   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuardXml.GetPath().c_str(), "RECREATE"));
      TH1D h("h", "h", 10, 0, 1);
      file->WriteObject(&h, "h");
   }
   {
      EXPECT_THROW(RFile::Open(fileGuardXml.GetPath()), ROOT::RException);
      EXPECT_THROW(RFile::Update(fileGuardXml.GetPath()), ROOT::RException);
      EXPECT_THROW(RFile::Recreate(fileGuardXml.GetPath()), ROOT::RException);
   }
}

TEST(RFile, WriteReadInDir)
{
   FileRaii fileGuard("test_rfile_dir.root");

   {
      auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
      hist->FillRandom("gaus", 1000);
      auto file = RFile::Recreate(fileGuard.GetPath());
      file->Put("a/b/hist", *hist);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_TRUE(file->Get<TH1D>("a/b/hist"));
   }
}

TEST(RFile, WriteReadInTFileDir)
{
   FileRaii fileGuard("test_rfile_tfile_dir.root");

   {
      auto hist = std::make_unique<TH1D>("hist", "", 100, -10, 10);
      hist->FillRandom("gaus", 1000);
      TFile file(fileGuard.GetPath().c_str(), "RECREATE");
      auto *d = file.mkdir("a/b");
      d->WriteObject(hist.get(), "hist");
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_TRUE(file->Get<TH1D>("a/b/hist"));
      // We won't find any object with a '/' in its name through RFile.
      EXPECT_FALSE(file->Get<TH1D>("a/b/c/d"));
   }
}

TEST(RFile, IterateKeys)
{
   FileRaii fileGuard("test_rfile_iteratekeys.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      TH1D a;
      auto b = std::make_unique<std::string>();
      std::string c = "0";
      file->Put("a", a);
      file->Put("b", *b);
      file->Put("c", c);
      file->Put("/foo/bar/c", c);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      const auto expected = "a,b,c,foo/bar/c,";
      std::string s = "";
      for (const auto &key : file->ListKeys()) {
         s += key.GetPath() + ",";
      }
      EXPECT_EQ(expected, s);

      // verify the expected iterator operations work
      const auto expected2 = "b,c,foo/bar/c,";
      s = "";
      auto iterable = file->ListKeys();
      auto it = iterable.begin();
      std::advance(it, 1);
      for (; it != iterable.end(); ++it) {
         s += (*it).GetPath() + ",";
      }
      EXPECT_EQ(expected2, s);
   }
}

TEST(RFile, SaneHierarchy)
{
   // verify that we can't create weird hierarchies like:
   //
   // (root)
   //   `--- "a/b": object
   //   |
   //   `--- "a": dir
   //         |
   //         `--- "b": object
   //
   // (who should "a/b" be in this case??)
   //

   FileRaii fileGuard("test_rfile_sane_hierarchy.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("a", s);
      EXPECT_THROW(file->Put("a/b", s), ROOT::RException);
      file->Put("b/c", s);
      file->Put("b/d", s);
      EXPECT_THROW(file->Put("b/c/d", s), ROOT::RException);
      EXPECT_THROW(file->Put("b", s), ROOT::RException);

      EXPECT_NE(file->Get<std::string>("a"), nullptr);
      EXPECT_EQ(file->Get<std::string>("a/b"), nullptr);
      EXPECT_NE(file->Get<std::string>("b/c"), nullptr);
      EXPECT_NE(file->Get<std::string>("b/d"), nullptr);
      EXPECT_EQ(file->Get<std::string>("b/c/d"), nullptr);
      EXPECT_EQ(file->Get<std::string>("b"), nullptr);
   }
}

TEST(RFile, RefuseToCreateDirOverLeaf)
{
   FileRaii fileGuard("test_rfile_dir_over_leaf.root");
   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string s;
   file->Put("a/b", s);
   try {
      file->Put("a/b/c", s);
      FAIL() << "creating a directory over a leaf path should fail.";
   } catch (const ROOT::RException &ex) {
      EXPECT_THAT(ex.what(), testing::HasSubstr("'a/b'"));
      EXPECT_THAT(ex.what(), testing::HasSubstr("name already taken"));
   }
}

TEST(RFile, IterateKeysRecursive)
{
   FileRaii fileGuard("test_rfile_iteratekeys_recursive.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("a/c", s);
      file->Put("a/b/d", s);
      file->Put("e/f", s);
      file->Put("e/c/g", s);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_EQ(JoinKeyNames(file->ListKeys()), "a/c, a/b/d, e/f, e/c/g");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a")), "a/c, a/b/d");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b")), "a/b/d");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b/c")), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("e/c")), "e/c/g");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("e/f")), "e/f");
   }
}

TEST(RFile, IterateKeysNonRecursive)
{
   FileRaii fileGuard("test_rfile_iteratekeys_nonrecursive.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("h", s);
      file->Put("a/c", s);
      file->Put("a/b/d", s);
      file->Put("e/f", s);
      file->Put("e/c/g", s);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_EQ(JoinKeyNames(file->ListKeys("", RFile::kListObjects)), "h");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a", RFile::kListObjects)), "a/c");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b", RFile::kListObjects)), "a/b/d");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b/c", RFile::kListObjects)), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("e", RFile::kListObjects)), "e/f");
   }
}

TEST(RFile, IterateKeysOnlyDirs)
{
   FileRaii fileGuard("test_rfile_iteratekeys_onlydirs.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("h", s);
      file->Put("a/c", s);
      file->Put("a/b/d", s);
      file->Put("e/f", s);
      file->Put("e/c/g", s);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_EQ(JoinKeyNames(file->ListKeys("", RFile::kListDirs | RFile::kListRecursive)), "a, a/b, e, e/c");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a", RFile::kListDirs | RFile::kListRecursive)), "a/b");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b", RFile::kListDirs | RFile::kListRecursive)), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b/c", RFile::kListDirs | RFile::kListRecursive)), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("e", RFile::kListDirs | RFile::kListRecursive)), "e/c");
   }
}

TEST(RFile, IterateKeysOnlyDirsNonRecursive)
{
   FileRaii fileGuard("test_rfile_iteratekeys_onlydirs_nonrec.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("h", s);
      file->Put("a/c", s);
      file->Put("a/b/d", s);
      file->Put("e/f", s);
      file->Put("e/c/g", s);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_EQ(JoinKeyNames(file->ListKeys("", RFile::kListDirs)), "a, e");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a", RFile::kListDirs)), "a/b");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b", RFile::kListDirs)), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("a/b/c", RFile::kListDirs)), "");
      EXPECT_EQ(JoinKeyNames(file->ListKeys("e", RFile::kListDirs)), "e/c");
   }
}

// TODO: this test could in principle also run without davix: need to figure out a way to detect if we have
// remote access capabilities.
#if defined(R__HAS_DAVIX) || defined(R__HAS_CURL)
TEST(RFile, RemoteRead)
{
   constexpr const char *kFileName = "https://root.cern/files/rootcode.root";

   auto file = RFile::Open(kFileName);
   auto content = file->Get<TDirectoryFile>("root");
   ASSERT_NE(content, nullptr);
}
#endif

TEST(RFile, ComplexExample)
{
   FileRaii fileGuard("test_rfile_complex.root");

   auto file = RFile::Recreate(fileGuard.GetPath());

   const std::string topLevelDirs[] = {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"};
   for (const auto &dir : topLevelDirs) {
      const auto kNRuns = 5;
      for (int runIdx = 0; runIdx < kNRuns; ++runIdx) {
         const auto runDir = dir + "/run" + (runIdx + 1);

         const auto kNHist = 10;
         for (int i = 0; i < kNHist; ++i) {
            const auto histName = std::string("h") + (i + 1);
            const auto histPath = runDir + "/hists/" + histName;
            const auto histTitle = std::string("Histogram #") + (i + 1);
            TH1D hist(histName, histTitle, 100, -10 * (i + 1), 10 * (i + 1));
            file->Put(histPath, hist);
         }
      }
   }
}

TEST(RFile, Closing)
{
   FileRaii fileGuard("test_rfile_closing.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s;
      file->Put("s", s);
      EXPECT_TRUE(file->IsOpen());
      // Explicitly close the file
      file->Close();
      EXPECT_FALSE(file->IsOpen());
      EXPECT_THROW(file->Put("ss", s), ROOT::RException);
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      EXPECT_NE(file->Get<std::string>("s"), nullptr);
      EXPECT_TRUE(file->IsOpen());
      file->Close();
      EXPECT_FALSE(file->IsOpen());
      EXPECT_THROW(file->Get<std::string>("s"), ROOT::RException);
   }
}

TEST(RFile, GetAfterOverwriteNoBackup)
{
   FileRaii fileGuard("test_rfile_getafternobackup.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string s = "foo";
   file->Put("s", s);
   s = "bar";
   file->Overwrite("s", s, ROOT::RFile::kOverwrite_NoNewCycle);
   auto ss = file->Get<std::string>("s");
   EXPECT_EQ(*ss, s);

   std::vector<ROOT::RKeyInfo> keys;
   for (const auto &key : file->ListKeys())
      keys.push_back(key);

   ASSERT_EQ(keys.size(), 1);
}

TEST(RFile, InvalidPaths)
{
   FileRaii fileGuard("test_rfile_invalidpaths.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string obj = "obj";

   static const char *const kKeyWhitespaces = "my path with spaces/foo";
   EXPECT_THROW(file->Put(kKeyWhitespaces, obj), ROOT::RException);

   static const char *const kKeyCtrlChars = "my\tpath\nwith\bcontrolcharacters";
   EXPECT_THROW(file->Put(kKeyCtrlChars, obj), ROOT::RException);

   static const char *const kKeyDot = "my/./path";
   EXPECT_THROW(file->Put(kKeyDot, obj), ROOT::RException);
   static const char *const kKeyDot2 = "my/.path";
   EXPECT_THROW(file->Put(kKeyDot2, obj), ROOT::RException);
   static const char *const kKeyDot3 = "../my/path";
   EXPECT_THROW(file->Put(kKeyDot3, obj), ROOT::RException);

   EXPECT_THROW(file->Put("", obj), ROOT::RException);

   // ';' is banned while writing
   EXPECT_THROW(file->Put("myobj;2", obj), ROOT::RException);

   static const char *const kKeyBackslash = "this\\actually\\works!";
   EXPECT_NO_THROW(file->Put(kKeyBackslash, obj));
}

TEST(RFile, LongKeyName)
{
   FileRaii fileGuard("test_rfile_longkey.root");

   auto file = RFile::Recreate(fileGuard.GetPath());

   static const char kKeyLong[] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
   static_assert(std::size(kKeyLong) > 256);
   std::string obj = "obj";
   EXPECT_NO_THROW(file->Put(kKeyLong, obj));

   auto keys = file->ListKeys();
   auto it = keys.begin();
   EXPECT_EQ((*it).GetPath(), kKeyLong);

   static const char *const kKeyFragmentLong =
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
   EXPECT_NO_THROW(file->Put(kKeyFragmentLong, obj));

   static const char *const kKeyFragmentOk =
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
      "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/AAAAAAAAAAAAAAAAAAAAAAAAAAAA";
   EXPECT_NO_THROW(file->Put(kKeyFragmentOk, obj));
}

TEST(RFile, NormalizedPaths)
{
   FileRaii fileGuard("test_rfile_normalizedpaths.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string obj = "obj";
   file->Put("/s", obj);
   // "a" and "/a" are equivalent paths, so we cannot overwrite it using Put()...
   EXPECT_THROW(file->Put("s", obj), ROOT::RException);
   // ...and this is true no matter how many leading slashes we have.
   EXPECT_THROW(file->Put("////s", obj), ROOT::RException);
   EXPECT_EQ(*file->Get<std::string>("s"), obj);
   EXPECT_EQ(*file->Get<std::string>("//s"), obj);

   TH1D h("h", "h", 10, -10, 10);
   // Cannot write directory 's': already taken by `obj`.
   EXPECT_THROW(file->Put("s/b//c", h), ROOT::RException);
   file->Put("a/b//c", h);
   EXPECT_THROW(file->Put("a/b/c", h), ROOT::RException);
   EXPECT_NE(file->Get<TH1D>("a/b/c"), nullptr);
   EXPECT_NE(file->Get<TH1D>("//a////b/c"), nullptr);
   EXPECT_THROW(file->Get<TH1D>("a/b/c/"), ROOT::RException);
}

TEST(RFile, GetKeyInfo)
{
   FileRaii fileGuard("test_rfile_getkeyinfo.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   std::string obj = "obj";
   file->Put("/s", obj);
   file->Put("a/b/c", obj);
   file->Put("b", obj);
   file->Put("/a/d", obj);

   EXPECT_EQ(file->GetKeyInfo("foo"), std::nullopt);

   for (const std::string_view path : {"/s", "a/b/c", "b", "/a/d"}) {
      auto key = file->GetKeyInfo(path);
      ASSERT_NE(key, std::nullopt);
      EXPECT_EQ(key->GetPath(), path[0] == '/' ? path.substr(1) : path);
      EXPECT_EQ(key->GetClassName(), "string");
      EXPECT_EQ(key->GetTitle(), "");
      EXPECT_EQ(key->GetCycle(), 1);
   }
}

TEST(RFile, RNTuple)
{
   FileRaii fileGuard("test_rfile_rntuple.root");

   // Writing
   {
      auto file = RFile::Recreate(fileGuard.GetPath());

      auto model = ROOT::RNTupleModel::Create();
      *model->MakeField<float>("x") = 42;

      auto writer = ROOT::RNTupleWriter::Append(std::move(model), "data", *file);
      writer->Fill();
   }

   // Reading back
   auto file = RFile::Open(fileGuard.GetPath());
   auto ntuple = file->Get<ROOT::RNTuple>("data");
   ASSERT_NE(ntuple, nullptr);
   auto reader = ROOT::RNTupleReader::Open(*ntuple);
   EXPECT_EQ(reader->GetNEntries(), 1);
   EXPECT_FLOAT_EQ(reader->GetView<float>("x")(0), 42);
}

TEST(RFile, TTreeRead)
{
   FileRaii fileGuard("test_rfile_ttree_read.root");

   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "tree");
      int x;
      tree->Branch("x", &x);
      for (int i = 0; i < 10; ++i) {
         x = i;
         tree->Fill();
      }
      tree->Write();
   }

   {
      auto file = ROOT::RFile::Open(fileGuard.GetPath());
      auto tree = file->Get<TTree>("tree");
      ASSERT_NE(tree, nullptr);
      EXPECT_EQ(tree->GetEntries(), 10);
      int x;
      tree->SetBranchAddress("x", &x);
      for (auto i = 0u; i < tree->GetEntries(); ++i) {
         tree->GetEntry(i);
         EXPECT_EQ(x, i);
      }
   }
}

TEST(RFile, TTreeReadAfterClose)
{
   FileRaii fileGuard("test_rfile_ttree_read_after_close.root");

   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTree>("tree", "tree");
      int x;
      tree->Branch("x", &x);
      for (int i = 0; i < 10; ++i) {
         x = i;
         tree->Fill();
      }
      tree->Write();
   }

   {
      auto file = ROOT::RFile::Open(fileGuard.GetPath());
      auto tree = file->Get<TTree>("tree");
      file.reset(); // close the file
      ASSERT_NE(tree, nullptr);
      EXPECT_EQ(tree->GetEntries(), 10);
      EXPECT_EQ(tree->GetEntry(0), -1); // -1 means "I/O error"
   }
}

TEST(RFile, TTreeNoDoubleFree)
{
   FileRaii fileGuard("test_rfile_ttree_read_no_double_free.root");

   TTreeDestructorCounter::ResetTimesDestructed();

   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str(), "RECREATE"));
      auto tree = std::make_unique<TTreeDestructorCounter>("tree", "tree");
      int x;
      tree->Branch("x", &x);
      for (int i = 0; i < 10; ++i) {
         x = i;
         tree->Fill();
      }
      tree->Write();
   }
   EXPECT_EQ(TTreeDestructorCounter::GetTimesDestructed(), 1);

   {
      auto file = ROOT::RFile::Open(fileGuard.GetPath());
      auto tree = file->Get<TTreeDestructorCounter>("tree");
      file.reset(); // close the file (does not delete the three)
      // tree is deleted here
   }

   // destructed once during writing, once during reading.
   EXPECT_EQ(TTreeDestructorCounter::GetTimesDestructed(), 2);
}

TEST(RFile, Compression)
{
   FileRaii fileGuard("test_rfile_compression.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      std::string s = "foo";
      file->Put("foo", s);
   }
   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str()));
      EXPECT_EQ(file->GetCompressionSettings(), ROOT::RCompressionSetting::EDefaults::kUseGeneralPurpose);
   }
   {
      auto opts = RFile::RRecreateOptions();
      opts.fCompressionSettings = 0;
      auto file = RFile::Recreate(fileGuard.GetPath(), opts);
      std::string s = "foo";
      file->Put("foo", s);
   }
   {
      auto file = std::unique_ptr<TFile>(TFile::Open(fileGuard.GetPath().c_str()));
      EXPECT_EQ(file->GetCompressionSettings(), 0);
   }
}

TEST(RFile, PutTNamed)
{
   FileRaii fileGuard("test_rfile_put_tnamed.root");

   {
      TNamed named1("named1", "title 1"), named2("named2", "title 2");
      auto file = RFile::Recreate(fileGuard.GetPath());
      file->Put(named1);
      // Put named2 under a dir
      file->Put(named2, "my");
   }

   {
      auto file = RFile::Open(fileGuard.GetPath());
      auto named1 = file->Get<TNamed>("named1");
      auto named2 = file->Get<TNamed>("my/named2");
      EXPECT_STREQ(named1->GetTitle(), "title 1");
      EXPECT_STREQ(named2->GetTitle(), "title 2");
      auto key1 = file->GetKeyInfo("named1").value();
      auto key2 = file->GetKeyInfo("my/named2").value();
      EXPECT_EQ(key1.GetTitle(), "title 1");
      EXPECT_EQ(key2.GetTitle(), "title 2");
   }
}

TEST(RFile, PutTNamedInvalid)
{
   FileRaii fileGuard("test_rfile_put_tnamed_invalid.root");

   {
      TNamed named1("my/funny/name", "title 1");
      TNamed named2("", "title 2");
      TNamed named3("invalid.name", "title 3");
      auto file = RFile::Recreate(fileGuard.GetPath());
      try {
         file->Put(named1);
         FAIL() << "putting objects with a slash in their name should fail.";
      } catch (const ROOT::RException &ex) {
         EXPECT_THAT(ex.what(), testing::HasSubstr("cannot have '/'"));
      }
      try {
         file->Put(named2, "my/dir");
         FAIL() << "putting objects with an empty name should fail.";
      } catch (const ROOT::RException &ex) {
         EXPECT_THAT(ex.what(), testing::HasSubstr("Invalid object path"));
      }
      try {
         file->Put(named2);
         FAIL() << "putting objects with an empty name should fail.";
      } catch (const ROOT::RException &ex) {
         EXPECT_THAT(ex.what(), testing::HasSubstr("Invalid object path"));
      }
      try {
         file->Put(named3);
         FAIL() << "putting objects with an invalid name should fail.";
      } catch (const ROOT::RException &ex) {
         EXPECT_THAT(ex.what(), testing::HasSubstr("Invalid object path"));
      }
   }
}

TEST(RFile, GetHeader)
{
   FileRaii fileGuard("test_rfile_getheader.root");

   auto file = RFile::Recreate(fileGuard.GetPath());
   const auto header = file->GetFileHeader();
   EXPECT_EQ(header.GetBEGIN(), 100);
   EXPECT_EQ(header.GetCompression(), RFile::RRecreateOptions().fCompressionSettings);
   EXPECT_EQ(header.GetVersion(), gROOT->GetVersionInt());
}

// Covers GitHub issue #24570
TEST(RFile, PutWithTitleKeyConsistency)
{
   FileRaii fileGuard("test_rfile_put_title_keylen.root");

   {
      auto file = RFile::Recreate(fileGuard.GetPath());
      TNamed obj("obj", "my object title");
      file->Put(obj);
   }

   TFile f(fileGuard.GetPath().c_str());
   auto *key = static_cast<TKey *>(f.GetListOfKeys()->FindObject("obj"));
   ASSERT_NE(key, nullptr);
   EXPECT_STREQ(key->GetTitle(), "my object title");
   EXPECT_EQ(key->GetKeylen(), key->Sizeof());

   std::vector<char> buf(key->GetKeylen());
   f.Seek(key->GetSeekKey());
   f.ReadBuffer(buf.data(), buf.size());

   TKey record(&f);
   char *p = buf.data();
   record.ReadKeyBuffer(p);
   EXPECT_STREQ(record.GetTitle(), "my object title");
   EXPECT_EQ(record.GetKeylen(), key->GetKeylen());
   EXPECT_EQ(record.Sizeof(), key->Sizeof());

   {
      auto file = RFile::Open(fileGuard.GetPath());
      auto obj = file->Get<TNamed>("obj");
      ASSERT_NE(obj, nullptr);
      EXPECT_STREQ(obj->GetTitle(), "my object title");
      auto keyInfo = file->GetKeyInfo("obj");
      ASSERT_TRUE(keyInfo.has_value());
      EXPECT_EQ(keyInfo->GetTitle(), "my object title");
   }
}
