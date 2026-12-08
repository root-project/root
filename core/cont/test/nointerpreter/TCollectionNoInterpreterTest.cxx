#include "gtest/gtest.h"

#include "THashList.h"
#include "TMap.h"
#include "TNamed.h"
#include "TObjString.h"
#include "TROOT.h"

TEST(THashList, AddTObjStringDoesNotStartInterpreter)
{
   ASSERT_FALSE(TROOT::Initialized());

   {
      THashList list;
      list.SetOwner();
      list.Add(new TObjString("key"));
   }

   EXPECT_FALSE(TROOT::Initialized());
}

TEST(THashList, AddTNamedDoesNotStartInterpreter)
{
   ASSERT_FALSE(TROOT::Initialized());

   {
      THashList list;
      list.SetOwner();
      list.Add(new TNamed("name", "title"));
   }

   EXPECT_FALSE(TROOT::Initialized());
}

TEST(TMap, AddDoesNotStartInterpreter)
{
   ASSERT_FALSE(TROOT::Initialized());

   {
      TMap map;
      map.Add(new TObjString("key"), new TObjString("value"));
      EXPECT_NE(nullptr, map.GetValue("key"));
      map.DeleteAll();
   }

   EXPECT_FALSE(TROOT::Initialized());
}
