#include <memory>
#include <vector>
#include <string>
#include <array>
#include <fstream>
#include <iterator>

#include "gtest/gtest.h"

#include <ROOT/TestSupport.hxx>

#include "TFile.h"
#include "TMemFile.h"
#include "TDirectory.h"
#include "TKey.h"
#include "TNamed.h"
#include "TPluginManager.h"
#include "TROOT.h" // gROOT
#include "TSystem.h"
#include "TEnv.h" // gEnv

TEST(TFile, WriteObjectTObject)
{
   auto filename{"tfile_writeobject_tobject.root"};
   auto tnamed_name{"mytnamed_name"};
   auto tnamed_title{"mytnamed_title"};

   {
      TNamed mytnamed{tnamed_name, tnamed_title};
      TFile f{filename, "recreate"};
      f.WriteObject(&mytnamed, mytnamed.GetName());
      f.Close();
   }

   TFile input{filename};
   auto named = input.Get<TNamed>(tnamed_name);
   auto keyptr = static_cast<TKey *>(input.GetListOfKeys()->At(0));

   EXPECT_STREQ(named->GetName(), tnamed_name);
   EXPECT_STREQ(named->GetTitle(), tnamed_title);
   EXPECT_STREQ(keyptr->GetName(), tnamed_name);
   EXPECT_STREQ(keyptr->GetTitle(), tnamed_title);

   input.Close();
   gSystem->Unlink(filename);
}

TEST(TFile, WriteObjectVector)
{
   auto filename{"tfile_writeobject_vector.root"};
   auto vec_name{"object name"}; // Decided arbitrarily

   {
      std::vector<int> myvec{1, 2, 3, 4, 5};
      TFile f{filename, "recreate"};
      f.WriteObject(&myvec, vec_name);
      f.Close();
   }

   TFile input{filename};
   auto retvecptr = input.Get<std::vector<int>>(vec_name);
   const auto &retvec = *retvecptr;
   auto retkey = static_cast<TKey *>(input.GetListOfKeys()->At(0));

   std::vector<int> expected{1, 2, 3, 4, 5};

   ASSERT_EQ(retvec.size(), expected.size());
   for (std::size_t i = 0; i < retvec.size(); ++i) {
      EXPECT_EQ(retvec[i], expected[i]);
   }

   EXPECT_STREQ(retkey->GetName(), vec_name);
   EXPECT_STREQ(retkey->GetTitle(), ""); // Objects that don't derive from TObject have no title

   input.Close();
   gSystem->Unlink(filename);
}

TEST(TFile, WriteObjectAnyWithBufferSize)
{
   TMemFile f("tfile_writeobjectany_bufsize.root", "RECREATE");
   std::vector<int> myvec{1, 2, 3};
   EXPECT_GT(f.WriteObject(&myvec, "vec", "", 1000), 0);
   auto retvec = f.Get<std::vector<int>>("vec");
   ASSERT_NE(retvec, nullptr);
   EXPECT_EQ(*retvec, myvec);
}

// Tests ROOT-9857
TEST(TFile, ReadFromSameFile)
{
   const auto filename = "ReadFromSameFile.root";
   const auto objname = "foo";
   const auto objpath = "./ReadFromSameFile.root/foo";
   {
      TFile f(filename, "RECREATE");
      TObject obj;
      f.WriteObject(&obj, objname);
   }

   TFile f1(filename);
   auto o1 = f1.Get(objname);

   TFile f2(filename);
   auto o2 = f2.Get(objpath);

   EXPECT_TRUE(o1 != o2) << "Same objects read from two different files have the same pointer!";
}

TEST(TFile, ReadWithoutGlobalRegistrationLocal)
{
   const auto localFile = "TFileTestReadWithoutGlobalRegistrationLocal.root";

   // create local input file
   {
      std::unique_ptr<TFile> input{TFile::Open(localFile, "RECREATE")};
      ASSERT_TRUE(input != nullptr);
      ASSERT_FALSE(input->IsZombie());
   }

   // test that with READ_WITHOUT_GLOBALREGISTRATION the file does not end up in the global list of files
   std::unique_ptr<TFile> f{TFile::Open(localFile, "READ_WITHOUT_GLOBALREGISTRATION")};
   EXPECT_TRUE(f != nullptr);
   EXPECT_FALSE(f->IsZombie());
   EXPECT_TRUE(gROOT->GetListOfFiles()->FindObject(localFile) == nullptr);

   gSystem->Unlink(localFile);
}

void TestReadWithoutGlobalRegistrationIfPossible(const char *fname)
{
   TPluginHandler *h;
   if ((h = gROOT->GetPluginManager()->FindHandler("TFile", fname))) {
      if (h->LoadPlugin() == -1)
         return;
   }

   // test that with READ_WITHOUT_GLOBALREGISTRATION the file does not end up in the global list of files
   std::unique_ptr<TFile> f{TFile::Open(fname, "READ_WITHOUT_GLOBALREGISTRATION")};
   EXPECT_TRUE(f != nullptr);
   EXPECT_FALSE(f->IsZombie());
   EXPECT_TRUE(gROOT->GetListOfFiles()->FindObject(fname) == nullptr);
}

// https://github.com/root-project/root/issues/10742
#if defined(R__HAS_DAVIX) || defined(R__HAS_CURL)
TEST(TFile, ReadWithoutGlobalRegistrationWeb)
{
   const auto webFile = "http://root.cern/files/h1/dstarmb.root";
   TestReadWithoutGlobalRegistrationIfPossible(webFile);
}
TEST(TFile, ReadWithoutGlobalRegistrationNet)
{
   const auto netFile = "root://eospublic.cern.ch//eos/root-eos/h1/dstarmb.root";
   TestReadWithoutGlobalRegistrationIfPossible(netFile);
}
TEST(TFile, ReadWithCacheWithoutGlobalRegistration)
{
   const auto webFile = "http://root.cern/files/h1/dstarmb.root";
   TFile::SetCacheFileDir(".");
   delete TFile::Open(webFile, "READ_WITHOUT_GLOBALREGISTRATION");
   EXPECT_TRUE(gSystem->AccessPathName("./files/h1/dstarmb.root"));
   TFile::SetCacheFileDir("");
   gSystem->Unlink("./files");
}
#endif

// https://github.com/root-project/root/issues/16189
TEST(TFile, k630forwardCompatibility)
{
   gEnv->SetValue("TFile.v630forwardCompatibility", 1);
   const std::string filename{"filek30.root"};
   // Testing that the flag is also set when creating the file from scratch (as opposed to "UPDATE")
   TFile filec{filename.c_str(), "RECREATE"};
   ASSERT_EQ(filec.TestBit(TFile::k630forwardCompatibility), true);
   filec.Close();
   TFile filer{filename.c_str(), "READ"};
   ASSERT_EQ(filer.TestBit(TFile::k630forwardCompatibility), true);
   filer.Close();
   TFile fileu{filename.c_str(), "UPDATE"};
   ASSERT_EQ(fileu.TestBit(TFile::k630forwardCompatibility), true);
   fileu.Close();
   gSystem->Unlink(filename.c_str());
}

// https://github.com/root-project/root/issues/17824
TEST(TFile, MakeSubDirectory)
{
   // create test file
   TMemFile outFile("dirTest17824.root", "RECREATE");
   // create test dir
   auto d = outFile.mkdir("test");
   // check if returned pointer points to test dir
   EXPECT_EQ(std::string(d->GetName()), "test");
   // move to dir and check
   d->cd();
   EXPECT_EQ(std::string(gDirectory->GetPath()), "dirTest17824.root:/test");
   EXPECT_EQ(std::string(gDirectory->GetName()), "test");

   // make test2 subdir
   auto d2 = outFile.mkdir("test/test2");
   // check if returned pointer points to test2 subdir
   EXPECT_NE(d2, d);
   EXPECT_EQ(std::string(d2->GetName()), "test2");
   // move to test2 subdir
   d2->cd();
   EXPECT_EQ(d2, gDirectory);
   EXPECT_EQ(std::string(gDirectory->GetPath()), "dirTest17824.root:/test/test2");
   EXPECT_EQ(std::string(gDirectory->GetName()), "test2");
   // rebase (because paths in cd() are relative) and move to test2 subdir via gDirectory and explicit path
   outFile.cd();
   gDirectory->cd("test/test2");
   // check location again
   EXPECT_EQ(d2, gDirectory);
   EXPECT_EQ(std::string(gDirectory->GetPath()), "dirTest17824.root:/test/test2");
   EXPECT_EQ(std::string(gDirectory->GetName()), "test2");
   // test now three-level as in the doxygen docu
   outFile.cd();
   auto c = outFile.mkdir("a/b/c");
   EXPECT_EQ(std::string(c->GetPath()), "dirTest17824.root:/a/b/c");
   EXPECT_EQ(std::string(c->GetName()), "c");
   gDirectory->cd("a/b/c");
   EXPECT_EQ(c, gDirectory);
   EXPECT_EQ(std::string(gDirectory->GetPath()), "dirTest17824.root:/a/b/c");
   EXPECT_EQ(std::string(gDirectory->GetName()), "c");
}

TEST(TFile, WalkTKeys)
{
   struct FileRaii {
      std::string fFilename;
      FileRaii(std::string_view fname) : fFilename(fname) {}
      ~FileRaii() { gSystem->Unlink(fFilename.c_str()); }
   } fileGuard("tfile_walk_tkeys.root");

   TFile outFile(fileGuard.fFilename.c_str(), "RECREATE");

   std::string foo = "foo";
   outFile.WriteObject(&foo, "foo");

   // Write an object with an extremely long name (> 128 chars but < 256)
   static const char kLongKey[] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
   static_assert(std::size(kLongKey) > 128);
   static_assert(std::size(kLongKey) < 256);
   outFile.WriteObject(&foo, kLongKey);

   // Write an object with an even longer name (> 256 chars)
   static const char kLongerKey[] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
   static_assert(std::size(kLongerKey) > 256);
   outFile.WriteObject(&foo, kLongerKey);
   outFile.Close();

   TFile inFile(fileGuard.fFilename.c_str(), "READ");
   auto keys = inFile.WalkTKeys();
   auto it = keys.begin();
   EXPECT_EQ(it->fKeyName, "tfile_walk_tkeys.root");
   EXPECT_EQ(it->fClassName, "TFile");
   ++it;
   EXPECT_EQ(it->fKeyName, "foo");
   EXPECT_EQ(it->fClassName, "string");
   ++it;
   EXPECT_EQ(it->fKeyName, kLongKey);
   EXPECT_EQ(it->fClassName, "string");
   ++it;
   EXPECT_EQ(it->fKeyName, kLongerKey);
   EXPECT_EQ(it->fClassName, "string");
}

// https://its.cern.ch/jira/browse/ROOT-10352
TEST(TDirectoryFile, SeekParent)
{
   // create test file
   TMemFile f("subdirTest10352.root", "RECREATE");
   auto dir1 = f.mkdir("dir-1");
   dir1->cd();
   auto dir11 = dir1->mkdir("dir-11");
   dir11->cd();
   f.Write();
   dir1 = static_cast<TDirectory*>(f.Get("dir-1"));
   EXPECT_EQ(dir1->GetSeekDir(), 239);
   EXPECT_EQ(dir1->GetSeekParent(), 100);
   dir11 = static_cast<TDirectory*>(dir1->Get("dir-11"));
   EXPECT_EQ(dir11->GetSeekDir(), 348);
   EXPECT_EQ(dir11->GetSeekParent(), 239);
}

TEST(TDirectoryFile, RecursiveMkdir)
{
   TMemFile f("mkdirtest.root", "RECREATE");
   auto dir1 = f.mkdir("a/b/c", "my dir");
   EXPECT_NE(dir1, nullptr);
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kError, "TDirectoryFile::mkdir","An object with name c exists already");
      auto dir2 = f.mkdir("a/b/c", "", /* returnExisting = */ false);
      EXPECT_EQ(dir2, nullptr);
   }
   auto dir3 = f.mkdir("a/b/c", "foobar", /* returnExisting = */ true);
   EXPECT_EQ(dir3, dir1);
   EXPECT_STREQ(dir3->GetTitle(), "my dir");
   auto dirB = dir3->GetMotherDir();
   ASSERT_NE(dirB, nullptr);
   EXPECT_STREQ(dirB->GetTitle(), "b");
   auto dirA = dirB->GetMotherDir();
   ASSERT_NE(dirA, nullptr);
   EXPECT_STREQ(dirA->GetTitle(), "a");
}

// Returning a non-TObject from TDirectory::Get should warn, so it can be deprecated later.
TEST(TDirectoryFile, GetNonTObject)
{
   TMemFile f("getnontobject.root", "RECREATE");
   const std::vector<int> expected{1, 2, 3};
   f.WriteObject(&expected, "vec");
   TNamed named{"named", "title"};
   f.WriteObject(&named, named.GetName());
   auto sub = f.mkdir("sub");
   ASSERT_NE(sub, nullptr);
   sub->WriteObject(&expected, "vec");

   // Non-TObject via Get(): warns, but still returns a valid object
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kWarning, "TMemFile::Get", "does not derive from TObject", /*matchFullMessage=*/false);
      std::unique_ptr<std::vector<int>> vec{reinterpret_cast<std::vector<int> *>(f.Get("vec"))};
      ASSERT_NE(vec, nullptr);
      EXPECT_EQ(*vec, expected);
   }

   // Same for an object in a subdirectory, but call is routed through different interfaces
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kWarning, "TDirectoryFile::Get", "does not derive from TObject", /*matchFullMessage=*/false);
      std::unique_ptr<std::vector<int>> vec{reinterpret_cast<std::vector<int> *>(f.Get("sub/vec"))};
      ASSERT_NE(vec, nullptr);
      EXPECT_EQ(*vec, expected);
   }

   // Again, but via TDirectory::Get
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kWarning, "TDirectoryFile::Get", "does not derive from TObject", /*matchFullMessage=*/false);
      std::unique_ptr<std::vector<int>> vec{reinterpret_cast<std::vector<int> *>(f.GetDirectory("sub")->Get("vec"))};
      ASSERT_NE(vec, nullptr);
      EXPECT_EQ(*vec, expected);
   }

   // Read using the template or checked methods:
   {
      ROOT::TestSupport::CheckDiagsRAII diags;

      std::unique_ptr<std::vector<int>> vec{f.Get<std::vector<int>>("vec")};
      ASSERT_NE(vec, nullptr);
      EXPECT_EQ(*vec, expected);

      std::unique_ptr<std::vector<int>> vecChecked{
         static_cast<std::vector<int> *>(f.GetObjectChecked("vec", "vector<int>"))};
      ASSERT_NE(vecChecked, nullptr);
      EXPECT_EQ(*vecChecked, expected);

      std::unique_ptr<TObject> obj{f.Get("named")};
      ASSERT_NE(obj, nullptr);
      EXPECT_NE(dynamic_cast<TNamed *>(obj.get()), nullptr);
      EXPECT_STREQ(obj->GetName(), "named");
      EXPECT_STREQ(obj->GetTitle(), "title");
   }
}

// https://its.cern.ch/jira/browse/ROOT-10581
TEST(TFile, PersistTObjectStdArray)
{
   auto filename = "foo10581.root";
   {
      std::array<TObject *, 2> arr;
      arr[0] = new TObject();
      arr[0]->SetUniqueID(123);
      arr[1] = new TObject();
      arr[1]->SetUniqueID(456);
      TFile f(filename, "RECREATE");
      f.WriteObject(&arr, "array");
      f.Close();
      delete arr[0];
      delete arr[1];
   }
   {
      TFile ff(filename, "READ");
      std::array<TObject *, 2> *arr2 = nullptr;
      ff.GetObject("array", arr2);
      EXPECT_EQ((*arr2)[0]->GetUniqueID(), 123);
      EXPECT_EQ((*arr2)[1]->GetUniqueID(), 456);
   }
   gSystem->Unlink(filename);
}

TEST(TFile, UUID)
{
   TMemFile f("uuidtest.root", "RECREATE");
   EXPECT_EQ('4', f.GetUUID().AsString()[14]);
}

namespace {
// Replace the length of the string `str`, stored at or after `begin` in file `fname`, with a long-form
// length (0xFF, then 4 bytes) that points far beyond the end of the file.
void CorruptStringLength(const char *fname, const std::string &str, Long64_t begin)
{
   std::fstream f(fname, std::ios::in | std::ios::out | std::ios::binary);
   std::string content{std::istreambuf_iterator<char>(f), {}};
   auto pos = content.find(char(str.size()) + str, begin);
   ASSERT_NE(pos, std::string::npos);
   const char longLength[] = {char(0xff), 0x7f, char(0xff), char(0xff), 0x00};
   f.seekp(pos);
   f.write(longLength, sizeof(longLength));
}
} // namespace

TEST(TFile, InitCorruptKeyString)
{
   auto filename = "tfile_init_corrupt.root";
   {
      TFile f(filename, "RECREATE", "title of the file");
      TNamed a("a", "title of a");
      f.WriteObject(&a, "a");
   }
   CorruptStringLength(filename, "title of the file", 0);
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kError, "TString::ReadBuffer", "given buffer is too small", false);
      diags.requiredDiag(kError, "TFile::Init", "cannot read directory info", false);
      TFile f(filename);
      EXPECT_TRUE(f.IsZombie());
   }
   gSystem->Unlink(filename);
}

TEST(TDirectoryFile, ReadKeysCorruptKeyString)
{
   auto filename = "tdirectoryfile_readkeys_corrupt.root";
   Long64_t seekKeys = 0;
   {
      TFile f(filename, "RECREATE");
      TNamed a("a", "title of a");
      TNamed b("b", "title of b");
      f.WriteObject(&a, "a");
      f.WriteObject(&b, "b");
   }
   {
      TFile f(filename);
      seekKeys = f.GetSeekKeys();
   }
   CorruptStringLength(filename, "title of b", seekKeys);
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kError, "TString::ReadBuffer", "given buffer is too small", false);
      diags.requiredDiag(kError, "TFile::ReadKeys", "reading illegal key, exiting after 1 keys");
      TFile f(filename);
      EXPECT_EQ(f.GetNkeys(), 1);
      auto a = f.Get<TNamed>("a");
      ASSERT_NE(a, nullptr);
      EXPECT_STREQ(a->GetTitle(), "title of a");
   }
   gSystem->Unlink(filename);
}

TEST(TDirectoryFile, ReadKeysNbytesKeysBeyondEOF)
{
   auto filename = "tdirectoryfile_readkeys_nbyteskeys.root";
   Long64_t seekDir = 0;
   Long64_t seekKeys = 0;
   {
      TFile f(filename, "RECREATE");
      TNamed a("a", "title of a");
      f.WriteObject(&a, "a");
   }
   {
      TFile f(filename);
      seekDir = f.GetSeekDir();
      seekKeys = f.GetSeekKeys();
   }
   {
      // The top directory record stores fNbytesKeys, fNbytesName, fSeekDir, fSeekParent and fSeekKeys.
      auto be32 = [](Int_t v) {
         std::string s(4, '\0');
         for (int i = 0; i < 4; ++i)
            s[i] = char((v >> (24 - 8 * i)) & 0xff);
         return s;
      };
      std::fstream f(filename, std::ios::in | std::ios::out | std::ios::binary);
      std::string content{std::istreambuf_iterator<char>(f), {}};
      auto pos = content.find(be32(seekDir) + be32(0) + be32(seekKeys));
      ASSERT_NE(pos, std::string::npos);
      f.seekp(pos - 8);
      f.write(be32(0x7fffff00).data(), 4);
   }
   {
      ROOT::TestSupport::CheckDiagsRAII diags;
      diags.requiredDiag(kError, "TFile::ReadKeys", "extends beyond the end of the file", false);
      TFile f(filename);
      EXPECT_FALSE(f.IsZombie());
      auto a = f.Get<TNamed>("a");
      ASSERT_NE(a, nullptr);
      EXPECT_STREQ(a->GetTitle(), "title of a");
   }
   gSystem->Unlink(filename);
}
