#include "SoAEvolv.hxx"

#include <TFile.h>

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

TEST(TStreamerInfo, RemovedVariableLengthObjectArray)
{
   const char *fileName = "TStreamerInfoSchemaEvolution.root";
   const std::array<std::vector<int>, 3> expected{{{7, -3}, {}, {19, 2, 11}}};
   {
      TFile file(fileName, "RECREATE");
      ASSERT_FALSE(file.IsZombie());
      std::array<std::vector<int>, 3> values = expected;
      std::array<std::vector<Example>, 3> objects;
      SoAEvolvHolderV2 holder;
      holder.fEntries.resize(expected.size());
      for (std::size_t i = 0; i < expected.size(); ++i) {
         objects[i].assign(expected[i].size(), Example{37});
         auto &entry = holder.fEntries[i];
         entry.fElements = static_cast<int>(expected[i].size());
         entry.fA = values[i].data();
         entry.fE = objects[i].data();
         entry.fFixed[0] = objects[i].data();
         entry.fFixed[1] = objects[i].data();
         entry.fTail = 100 + static_cast<int>(i);
         ASSERT_GT(file.WriteObject(&entry, std::to_string(i).c_str()), 0);
      }
      ASSERT_GT(file.WriteObject(&holder, "holder"), 0);
      for (auto &entry : holder.fEntries)
         entry = SoAEvolvV2{};
   }

   TFile file(fileName, "READ");
   ASSERT_FALSE(file.IsZombie());
   auto check = [&](SoAEvolv &entry, std::size_t i) {
      SCOPED_TRACE(i);
      std::unique_ptr<int[]> values(entry.fA);
      ASSERT_EQ(entry.fElements, static_cast<int>(expected[i].size()));
      for (std::size_t j = 0; j < expected[i].size(); ++j)
         EXPECT_EQ(values[j], expected[i][j]);
      EXPECT_EQ(entry.fTail, 100 + static_cast<int>(i));
   };
   for (std::size_t i = 0; i < expected.size(); ++i) {
      auto entry = std::unique_ptr<SoAEvolv>(file.Get<SoAEvolv>(std::to_string(i).c_str()));
      ASSERT_NE(entry, nullptr);
      check(*entry, i);
   }

   // Member-wise streaming reads all entries of the collection in one ReadBuffer call.
   auto holder = std::unique_ptr<SoAEvolvHolder>(file.Get<SoAEvolvHolder>("holder"));
   ASSERT_NE(holder, nullptr);
   ASSERT_EQ(holder->fEntries.size(), expected.size());
   for (std::size_t i = 0; i < expected.size(); ++i)
      check(holder->fEntries[i], i);
}
