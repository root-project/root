#include "gtest/gtest.h"

#include "TEnv.h"
#include "TROOT.h"
#include "TString.h"
#include "TSystem.h"

TEST(TEnv, GetValueDoesNotStartInterpreter)
{
   ASSERT_NE(nullptr, gEnv);
   ASSERT_FALSE(TROOT::Initialized());

   gEnv->GetValue("Some.Setting", 0);

   EXPECT_FALSE(TROOT::Initialized());
}

TEST(TEnv, PrefixedKeys)
{
   TROOT *root = ROOT::Internal::gROOTLocal;
   ASSERT_NE(nullptr, root);
   ASSERT_FALSE(TROOT::Initialized());

   const TString oldName = root->GetName();
   TEnv env;
   env.SetValue(oldName + ".Test.Name", 1);
   env.SetValue(TString::Format("%s.%s.Test.SystemAndName", gSystem->GetName(), oldName.Data()), 2);
   EXPECT_EQ(1, env.GetValue("Test.Name", 0));
   EXPECT_EQ(2, env.GetValue("Test.SystemAndName", 0));

   // TApplication renames the TROOT object
   root->SetName("MyApp");
   env.SetValue("MyApp.Test.Renamed", 3);
   EXPECT_EQ(3, env.GetValue("Test.Renamed", 0));
   root->SetName(oldName);

   EXPECT_FALSE(TROOT::Initialized());
}
