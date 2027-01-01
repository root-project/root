// https://github.com/root-project/root/issues/24555 without Python, numpy or
// scipy: two dlopen(RTLD_LOCAL) calls with ROOT in between. The two libraries
// are toylapack.c, built with 64-bit and 32-bit integers.

#include <gtest/gtest.h>

#include <TSystem.h>

#include <dlfcn.h>

TEST(TClingSharedLibScope, LocalLibraryStaysLocal)
{
   // Like `import numpy`.
   void *lib64 = dlopen(TOYLAPACK64, RTLD_NOW | RTLD_LOCAL);
   ASSERT_NE(lib64, nullptr) << dlerror();
   ASSERT_EQ(dlsym(RTLD_DEFAULT, "toy_roundup_lwork"), nullptr);

   // Like `ROOT.TH1F`. TSystem::Load() asks TCling for the list of shared
   // libraries, and TCling must not re-dlopen lib64 with RTLD_GLOBAL on that
   // occasion.
   ASSERT_GE(gSystem->Load("libHist"), 0);
   EXPECT_EQ(dlsym(RTLD_DEFAULT, "toy_roundup_lwork"), nullptr) << "ROOT put lib64 into the global scope";

   // Like `import scipy`. If lib64 is in the global scope by now, the call to
   // toy_roundup_lwork() inside lib32 binds to the 64-bit copy in lib64.
   void *lib32 = dlopen(TOYLAPACK32, RTLD_NOW | RTLD_LOCAL);
   ASSERT_NE(lib32, nullptr) << dlerror();
   auto query = reinterpret_cast<double (*)()>(dlsym(lib32, "toy32_lwork_query"));
   ASSERT_NE(query, nullptr) << dlerror();
   EXPECT_EQ(query(), 6406);
}
