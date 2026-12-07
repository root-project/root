#include "gtest/gtest.h"

#include "TROOT.h"
#include "TSystem.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

TEST(TROOT, Version)
{
   ASSERT_TRUE(gROOT);

   std::string versionString = gROOT->GetVersion();
   EXPECT_EQ(7, versionString.size());

   std::stringstream versionStream(versionString);
   std::string buf;
   char del = '.';
   auto tokCounter = 0;
   const std::vector<size_t> refLength{1, 2, 2};
   while (getline(versionStream, buf, del)) {
      EXPECT_EQ(refLength[tokCounter++], buf.size());
   }
   EXPECT_EQ(3, tokCounter);
}

// TROOT::GetSharedLibDir() is fundamental to resolve all the directories
// relevant for ROOT, because it can be inferred without environment variables
// like ROOTSYS by locating libCore, which is loaded by definition when using
// ROOT. Therefore, GetSharedLibDir() serves as an anchor to resolve all other
// directories, using the correct relative paths for either the build or
// install tree. Given this fundamental role, we need to test that it works.
TEST(TROOT, GetSharedLibDir)
{
   namespace fs = std::filesystem;

   // Use std::filesystem for automatic path normalization.
   fs::path libDir = gROOT->GetSharedLibDir().Data();
   fs::path libDirRef = EXPECTED_SHARED_LIBRARY_DIR;

   EXPECT_EQ(libDir, libDirRef);
}

TEST(TROOT, GetIncludeDir)
{
   namespace fs = std::filesystem;

   fs::path includeDir = gROOT->GetIncludeDir().Data();
   fs::path includeDirRef = EXPECTED_INCLUDE_DIR;

   EXPECT_EQ(includeDir, includeDirRef);
}

namespace {

// The same directory can be spelled in different ways, e.g. with symbolic links
std::filesystem::path Canonical(const TString &dir)
{
   return std::filesystem::weakly_canonical(dir.Data());
}

} // namespace

// ROOT doesn't need ROOTSYS, but sets it for the code of users if it's not in
// the environment.
TEST(TROOT, RootSysEnvVar)
{
   ASSERT_TRUE(gROOT);

   ASSERT_NE(std::getenv("ROOTSYS"), nullptr);

#ifndef _WIN32
   // The environment of this test might have ROOTSYS: see what a ROOT process
   // without it gets. The variable has to be there before the rootrc files
   // are read, because variables in their values are expanded right away. The
   // value of the last statement of the code is the exit status.
   const std::string dir = "RootSysEnvVarTest";
   gSystem->mkdir(dir.c_str());
   {
      std::ofstream rootrc{dir + "/.rootrc"};
      rootrc << "RootSysEnvVarTest.Value: $(ROOTSYSENVVARTEST):$(ROOTSYS)\n";
   }
   const std::string rootExe = std::string{"\""} + TROOT::GetBinDir().Data() + "/root.exe\"";
   const std::string code =
      R"(const char *env = std::getenv("ROOTSYS"); )"
      R"(std::cout << "ROOTSYS=" << (env ? env : "") << std::endl; )"
      R"(std::cout << "rootrc=" << gEnv->GetValue("RootSysEnvVarTest.Value", "") << std::endl; 0;)";
   const TString out = gSystem->GetFromPipe(
      ("cd " + dir + " && env -u ROOTSYS ROOTSYSENVVARTEST=x " + rootExe + " -l -b -q -n -e '" + code + "' 2>&1")
         .c_str());
   gSystem->Unlink((dir + "/.rootrc").c_str());
   gSystem->Unlink(dir.c_str());

   std::istringstream lines{out.Data()};
   std::string envLine;
   std::string rootrcLine;
   std::getline(lines, envLine);
   std::getline(lines, rootrcLine);

   ASSERT_EQ(envLine.rfind("ROOTSYS=", 0), 0u) << out;
   const std::string rootSys = envLine.substr(8);
   EXPECT_EQ(Canonical(rootSys.c_str()), Canonical(TROOT::GetRootSys()));
   EXPECT_EQ(rootrcLine, "rootrc=x:" + rootSys);
#endif
}

TEST(TROOT, AutoRegistrationTLS)
{
   using namespace ROOT::Experimental;
   using namespace std::chrono_literals;

   const auto initialState = ObjectAutoRegistrationEnabled();
   auto enabler = [&]() {
      const auto innerState = ObjectAutoRegistrationEnabled();
      EXPECT_EQ(innerState, initialState);
      EnableObjectAutoRegistration();
      EXPECT_EQ(ObjectAutoRegistrationEnabled(), true);
      std::this_thread::sleep_for(10ms);
      EXPECT_EQ(ObjectAutoRegistrationEnabled(), true);
   };
   auto disabler = [&]() {
      const auto innerState = ObjectAutoRegistrationEnabled();
      EXPECT_EQ(innerState, initialState);
      DisableObjectAutoRegistration();
      EXPECT_EQ(ObjectAutoRegistrationEnabled(), false);
      std::this_thread::sleep_for(10ms);
      EXPECT_EQ(ObjectAutoRegistrationEnabled(), false);
   };

   std::thread t1{enabler};
   std::thread t2{disabler};

   DisableObjectAutoRegistration();
   EXPECT_EQ(ObjectAutoRegistrationEnabled(), false);

   std::thread t3{enabler};
   std::thread t4{disabler};

   EnableObjectAutoRegistration();
   EXPECT_EQ(ObjectAutoRegistrationEnabled(), true);

   for (auto thread : {&t1, &t2, &t3, &t4}) {
      thread->join();
   }
}
