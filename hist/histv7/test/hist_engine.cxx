#include "hist_test.hxx"

#include <array>
#include <iterator>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

static_assert(std::is_nothrow_move_constructible_v<RHistEngine<int>>);
static_assert(std::is_nothrow_move_assignable_v<RHistEngine<int>>);

TEST(RHistEngine, Constructor)
{
   static constexpr std::size_t BinsX = 20;
   const RRegularAxis regularAxis(BinsX, {0, BinsX});
   static constexpr std::size_t BinsY = 30;
   std::vector<double> bins;
   for (std::size_t i = 0; i < BinsY; i++) {
      bins.push_back(i);
   }
   bins.push_back(BinsY);
   const RVariableBinAxis variableBinAxis(bins);
   const std::vector<std::string> categories = {"a", "b", "c"};
   const RCategoricalAxis categoricalAxis(categories);

   // The most generic constructor takes a vector of axis objects.
   const std::vector<RAxisVariant> axes = {regularAxis, variableBinAxis, categoricalAxis};
   RHistEngine<int> engine(axes);
   EXPECT_EQ(engine.GetNDimensions(), 3);
   {
      const auto &engineAxes = engine.GetAxes();
      ASSERT_EQ(engineAxes.size(), 3);
      EXPECT_TRUE(engineAxes[0].GetRegularAxis() != nullptr);
      EXPECT_TRUE(engineAxes[1].GetVariableBinAxis() != nullptr);
      EXPECT_TRUE(engineAxes[2].GetCategoricalAxis() != nullptr);
   }

   // All axes include underflow and overflow bins.
   EXPECT_EQ(engine.GetTotalNBins(), (BinsX + 2) * (BinsY + 2) * (categories.size() + 1));

   // Test other constructors, including move-assignment.
   engine = RHistEngine<int>(BinsX, {0, BinsX});
   ASSERT_EQ(engine.GetNDimensions(), 1);
   auto *regular = engine.GetAxes()[0].GetRegularAxis();
   ASSERT_TRUE(regular != nullptr);
   EXPECT_EQ(regular->GetNNormalBins(), BinsX);
   EXPECT_EQ(regular->GetLow(), 0);
   EXPECT_EQ(regular->GetHigh(), BinsX);
   // std::make_pair will take the types of the arguments, std::size_t in this case.
   engine = RHistEngine<int>(BinsX, std::make_pair(0, BinsX));
   EXPECT_EQ(engine.GetNDimensions(), 1);

   // Brace-enclosed initializer list
   engine = RHistEngine<int>({variableBinAxis});
   EXPECT_EQ(engine.GetNDimensions(), 1);
   engine = RHistEngine<int>({variableBinAxis, categoricalAxis});
   EXPECT_EQ(engine.GetNDimensions(), 2);

   // Templated constructors
   engine = RHistEngine<int>(variableBinAxis);
   EXPECT_EQ(engine.GetNDimensions(), 1);
   engine = RHistEngine<int>(variableBinAxis, categoricalAxis);
   EXPECT_EQ(engine.GetNDimensions(), 2);
   engine = RHistEngine<int>(variableBinAxis, categoricalAxis, regularAxis);
   EXPECT_EQ(engine.GetNDimensions(), 3);
}

TEST(RHistEngine, GetBinContentInvalidNumberOfArguments)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   const RHistEngine<int> engine1({axis});
   ASSERT_EQ(engine1.GetNDimensions(), 1);
   const RHistEngine<int> engine2({axis, axis});
   ASSERT_EQ(engine2.GetNDimensions(), 2);

   EXPECT_NO_THROW(engine1.GetBinContent(1));
   EXPECT_THROW(engine1.GetBinContent(1, 2), std::invalid_argument);

   EXPECT_THROW(engine2.GetBinContent(1), std::invalid_argument);
   EXPECT_NO_THROW(engine2.GetBinContent(1, 2));
   EXPECT_THROW(engine2.GetBinContent(1, 2, 3), std::invalid_argument);

   const std::vector<RBinIndex> indicesV1 = {1};
   const std::vector<RBinIndex> indicesV2 = {1, 2};
   const std::vector<RBinIndex> indicesV3 = {1, 2, 3};

   EXPECT_NO_THROW(engine1.GetBinContent(indicesV1));
   EXPECT_THROW(engine1.GetBinContent(indicesV2), std::invalid_argument);

   EXPECT_THROW(engine2.GetBinContent(indicesV1), std::invalid_argument);
   EXPECT_NO_THROW(engine2.GetBinContent(indicesV2));
   EXPECT_THROW(engine2.GetBinContent(indicesV3), std::invalid_argument);
}

TEST(RHistEngine, GetBinContentNotFound)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   const RHistEngine<int> engine({axis});

   EXPECT_THROW(engine.GetBinContent(Bins), std::invalid_argument);

   const std::vector<RBinIndex> indicesV = {Bins};
   EXPECT_THROW(engine.GetBinContent(indicesV), std::invalid_argument);
}

TEST(RHistEngine, GetFullMultiDimRange)
{
   static constexpr std::size_t Bins = 20;
   RHistEngine<int> engine(Bins, {0, Bins});

   std::mt19937 gen;
   std::uniform_real_distribution<double> dist(0, Bins);
   static constexpr std::size_t Entries = 1000;
   for (std::size_t i = 0; i < Entries; i++) {
      engine.Fill(dist(gen));
   }

   auto range = engine.GetFullMultiDimRange();
   EXPECT_EQ(std::distance(range.begin(), range.end()), Bins + 2);

   int entries = 0;
   for (auto &&indices : range) {
      entries += engine.GetBinContent(indices);
   }
   EXPECT_EQ(entries, Entries);
}

TEST(RHistEngine, SetBinContent)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});

   const RBinIndex index(7);
   engine.SetBinContent(index, 42);
   EXPECT_EQ(engine.GetBinContent(index), 42);

   const std::array<RBinIndex, 1> indices = {index};
   engine.SetBinContent(indices, 43);
   EXPECT_EQ(engine.GetBinContent(indices), 43);

   const std::vector<RBinIndex> indicesV = {index};
   engine.SetBinContent(indicesV, 44);
   EXPECT_EQ(engine.GetBinContent(indicesV), 44);

   // This also works if the value must be converted to the bin content type.
   RHistEngine<float> engineF({axis});
   engineF.SetBinContent(index, 42);
   EXPECT_EQ(engineF.GetBinContent(index), 42);

   engineF.SetBinContent(indices, 43);
   EXPECT_EQ(engineF.GetBinContent(indices), 43);
}

TEST(RHistEngine, SetBinContentInvalidNumberOfArguments)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine1({axis});
   ASSERT_EQ(engine1.GetNDimensions(), 1);
   RHistEngine<int> engine2({axis, axis});
   ASSERT_EQ(engine2.GetNDimensions(), 2);

   EXPECT_NO_THROW(engine1.SetBinContent(1, 0));
   EXPECT_THROW(engine1.SetBinContent(1, 2, 0), std::invalid_argument);

   EXPECT_THROW(engine2.SetBinContent(1, 0), std::invalid_argument);
   EXPECT_NO_THROW(engine2.SetBinContent(1, 2, 0));
   EXPECT_THROW(engine2.SetBinContent(1, 2, 3, 0), std::invalid_argument);

   const std::vector<RBinIndex> indicesV1 = {1};
   const std::vector<RBinIndex> indicesV2 = {1, 2};
   const std::vector<RBinIndex> indicesV3 = {1, 2, 3};

   EXPECT_NO_THROW(engine1.SetBinContent(indicesV1, 0));
   EXPECT_THROW(engine1.SetBinContent(indicesV2, 0), std::invalid_argument);

   EXPECT_THROW(engine2.SetBinContent(indicesV1, 0), std::invalid_argument);
   EXPECT_NO_THROW(engine2.SetBinContent(indicesV2, 0));
   EXPECT_THROW(engine2.SetBinContent(indicesV3, 0), std::invalid_argument);
}

TEST(RHistEngine, SetBinContentNotFound)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});

   EXPECT_THROW(engine.SetBinContent(Bins, 0), std::invalid_argument);

   const std::vector<RBinIndex> indicesV = {Bins};
   EXPECT_THROW(engine.GetBinContent(indicesV), std::invalid_argument);
}

TEST(RHistEngine, Add)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engineA({axis});
   RHistEngine<int> engineB({axis});
   RHistEngine<int> engineC({axis});

   engineA.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engineA.Fill(i + 0.5);
      engineA.Fill(i + 0.5);
      engineB.Fill(i + 0.5);
   }
   engineB.Fill(100);

   engineC.Add(engineA);
   engineC.Add(engineB);

   engineA.Add(engineB);

   EXPECT_EQ(engineA.GetBinContent(RBinIndex::Underflow()), 1);
   EXPECT_EQ(engineB.GetBinContent(RBinIndex::Underflow()), 0);
   EXPECT_EQ(engineC.GetBinContent(RBinIndex::Underflow()), 1);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engineA.GetBinContent(index), 3);
      EXPECT_EQ(engineB.GetBinContent(index), 1);
      EXPECT_EQ(engineC.GetBinContent(index), 3);
   }
   EXPECT_EQ(engineA.GetBinContent(RBinIndex::Overflow()), 1);
   EXPECT_EQ(engineB.GetBinContent(RBinIndex::Overflow()), 1);
   EXPECT_EQ(engineC.GetBinContent(RBinIndex::Overflow()), 1);
}

TEST(RHistEngine, AddDifferent)
{
   // The equality operators of RAxes and the axis objects are already unit-tested separately, so here we only check one
   // case with different the number of bins.
   RHistEngine<int> engineA(10, {0, 1});
   RHistEngine<int> engineB(20, {0, 1});

   EXPECT_THROW(engineA.Add(engineB), std::invalid_argument);
}

TEST(RHistEngine, Clear)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});

   engine.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5);
   }
   engine.Fill(100);

   engine.Clear();

   EXPECT_EQ(engine.GetBinContent(RBinIndex::Underflow()), 0);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engine.GetBinContent(index), 0);
   }
   EXPECT_EQ(engine.GetBinContent(RBinIndex::Overflow()), 0);
}

TEST(RHistEngine, Clone)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engineA({axis});

   engineA.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engineA.Fill(i + 0.5);
   }
   engineA.Fill(100);

   RHistEngine<int> engineB = engineA.Clone();
   ASSERT_EQ(engineB.GetNDimensions(), 1);
   ASSERT_EQ(engineB.GetTotalNBins(), Bins + 2);

   EXPECT_EQ(engineB.GetBinContent(RBinIndex::Underflow()), 1);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engineB.GetBinContent(index), 1);
   }
   EXPECT_EQ(engineB.GetBinContent(RBinIndex::Overflow()), 1);

   // Check that we can continue filling the clone.
   for (std::size_t i = 0; i < Bins; i++) {
      engineB.Fill(i + 0.5);
   }

   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engineA.GetBinContent(index), 1);
      EXPECT_EQ(engineB.GetBinContent(index), 2);
   }
}

TEST(RHistEngine, Convert)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engineI({axis});

   engineI.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engineI.Fill(i);
      if (i % 2 == 0) {
         engineI.Fill(i);
      }
   }
   engineI.Fill(100);
   engineI.Fill(100);

   RHistEngine<float> engineF = engineI.Convert<float>();
   ASSERT_EQ(engineF.GetNDimensions(), 1);
   ASSERT_EQ(engineF.GetTotalNBins(), Bins + 2);

   EXPECT_EQ(engineF.GetBinContent(RBinIndex::Underflow()), 1);
   for (auto index : axis.GetNormalRange()) {
      if (index.GetIndex() % 2 == 0) {
         EXPECT_EQ(engineF.GetBinContent(index), 2);
      } else {
         EXPECT_EQ(engineF.GetBinContent(index), 1);
      }
   }
   EXPECT_EQ(engineF.GetBinContent(RBinIndex::Overflow()), 2);
}

TEST(RHistEngine, Fill)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});

   engine.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5);
   }
   engine.Fill(100);

   EXPECT_EQ(engine.GetBinContent(RBinIndex::Underflow()), 1);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engine.GetBinContent(index), 1);
   }
   EXPECT_EQ(engine.GetBinContent(RBinIndex::Overflow()), 1);
}

TEST(RHistEngine, FillDiscard)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins}, /*enableFlowBins=*/false);
   RHistEngine<int> engine({axis});

   engine.Fill(-100);
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5);
   }
   engine.Fill(100);

   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engine.GetBinContent(index), 1);
   }
}

TEST(RHistEngine, FillOnlyInner)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});
   const RRegularAxis axisNoFlowBins(Bins, {0, Bins}, /*enableFlowBins=*/false);
   RHistEngine<int> engineNoFlowBins({axisNoFlowBins});

   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5);
      engineNoFlowBins.Fill(i + 0.5);
   }

   EXPECT_EQ(engine.GetBinContent(RBinIndex::Underflow()), 0);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_EQ(engine.GetBinContent(index), 1);
      EXPECT_EQ(engineNoFlowBins.GetBinContent(index), 1);
   }
   EXPECT_EQ(engine.GetBinContent(RBinIndex::Overflow()), 0);
}

TEST(RHistEngine, FillTuple)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine({axis});

   engine.Fill(std::make_tuple(-100));
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(std::make_tuple(i + 0.5));
   }
   engine.Fill(std::make_tuple(100));

   std::array<RBinIndex, 1> indices = {RBinIndex::Underflow()};
   EXPECT_EQ(engine.GetBinContent(indices), 1);
   for (auto index : axis.GetNormalRange()) {
      indices[0] = index;
      EXPECT_EQ(engine.GetBinContent(indices), 1);
   }
   indices[0] = RBinIndex::Overflow();
   EXPECT_EQ(engine.GetBinContent(indices), 1);
}

TEST(RHistEngine, FillInvalidNumberOfArguments)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<int> engine1({axis});
   ASSERT_EQ(engine1.GetNDimensions(), 1);
   RHistEngine<int> engine2({axis, axis});
   ASSERT_EQ(engine2.GetNDimensions(), 2);

   EXPECT_NO_THROW(engine1.Fill(1));
   EXPECT_THROW(engine1.Fill(1, 2), std::invalid_argument);

   EXPECT_THROW(engine2.Fill(1), std::invalid_argument);
   EXPECT_NO_THROW(engine2.Fill(1, 2));
   EXPECT_THROW(engine2.Fill(1, 2, 3), std::invalid_argument);
}

TEST(RHistEngine, FillWeight)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine({axis});

   engine.Fill(-100, RWeight(0.25));
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5, RWeight(0.1 + i * 0.03));
   }
   engine.Fill(100, RWeight(0.75));

   EXPECT_FLOAT_EQ(engine.GetBinContent(RBinIndex::Underflow()), 0.25);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_FLOAT_EQ(engine.GetBinContent(index), 0.1 + index.GetIndex() * 0.03);
   }
   EXPECT_EQ(engine.GetBinContent(RBinIndex::Overflow()), 0.75);
}

TEST(RHistEngine, FillTupleWeight)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine({axis});

   engine.Fill(std::make_tuple(-100), RWeight(0.25));
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(std::make_tuple(i + 0.5), RWeight(0.1 + i * 0.03));
   }
   engine.Fill(std::make_tuple(100), RWeight(0.75));

   std::array<RBinIndex, 1> indices = {RBinIndex::Underflow()};
   EXPECT_FLOAT_EQ(engine.GetBinContent(indices), 0.25);
   for (auto index : axis.GetNormalRange()) {
      indices[0] = index;
      EXPECT_FLOAT_EQ(engine.GetBinContent(indices), 0.1 + index.GetIndex() * 0.03);
   }
   indices[0] = RBinIndex::Overflow();
   EXPECT_EQ(engine.GetBinContent(indices), 0.75);
}

TEST(RHistEngine, FillWeightInvalidNumberOfArguments)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine1({axis});
   ASSERT_EQ(engine1.GetNDimensions(), 1);
   RHistEngine<float> engine2({axis, axis});
   ASSERT_EQ(engine2.GetNDimensions(), 2);

   EXPECT_NO_THROW(engine1.Fill(1, RWeight(1)));
   EXPECT_THROW(engine1.Fill(1, 2, RWeight(1)), std::invalid_argument);

   EXPECT_THROW(engine2.Fill(1, RWeight(1)), std::invalid_argument);
   EXPECT_NO_THROW(engine2.Fill(1, 2, RWeight(1)));
   EXPECT_THROW(engine2.Fill(1, 2, 3, RWeight(1)), std::invalid_argument);
}

TEST(RHistEngine, FillTupleWeightInvalidNumberOfArguments)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine1({axis});
   ASSERT_EQ(engine1.GetNDimensions(), 1);
   RHistEngine<float> engine2({axis, axis});
   ASSERT_EQ(engine2.GetNDimensions(), 2);

   EXPECT_NO_THROW(engine1.Fill(std::make_tuple(1), RWeight(1)));
   EXPECT_THROW(engine1.Fill(std::make_tuple(1, 2), RWeight(1)), std::invalid_argument);

   EXPECT_THROW(engine2.Fill(std::make_tuple(1), RWeight(1)), std::invalid_argument);
   EXPECT_NO_THROW(engine2.Fill(std::make_tuple(1, 2), RWeight(1)));
   EXPECT_THROW(engine2.Fill(std::make_tuple(1, 2, 3), RWeight(1)), std::invalid_argument);
}

TEST(RHistEngine, FillWeightNegative)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine({axis});

   engine.Fill(1.5, RWeight(1));
   ASSERT_EQ(engine.GetBinContent(RBinIndex(1)), 1);

   engine.Fill(1.5, RWeight(-1));
   EXPECT_EQ(engine.GetBinContent(RBinIndex(1)), 0);
}

TEST(RHistEngine, FillForward)
{
   static constexpr std::size_t Bins = 20;
   RHistEngine<float> engine(Bins, {0, Bins});

   std::tuple<CopyArgument> args(1.5);
   engine.Fill(args);
   engine.Fill(args, RWeight(0.5));
   EXPECT_EQ(engine.GetBinContent(1), 1.5);

   ASSERT_FALSE(CopyArgument::HasBeenCopied());

   CopyArgument arg(2.5);
   engine.Fill(arg);
   engine.Fill(arg, RWeight(0.5));
   EXPECT_EQ(engine.GetBinContent(2), 1.5);

   ASSERT_FALSE(CopyArgument::HasBeenCopied());
}

TEST(RHistEngine, Scale)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<float> engine({axis});

   engine.Fill(-100, RWeight(0.25));
   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5, RWeight(0.1 + i * 0.03));
   }
   engine.Fill(100, RWeight(0.75));

   static constexpr double Factor = 0.8;
   engine.Scale(Factor);

   EXPECT_FLOAT_EQ(engine.GetBinContent(RBinIndex::Underflow()), Factor * 0.25);
   for (auto index : axis.GetNormalRange()) {
      EXPECT_FLOAT_EQ(engine.GetBinContent(index), Factor * (0.1 + index.GetIndex() * 0.03));
   }
   EXPECT_FLOAT_EQ(engine.GetBinContent(RBinIndex::Overflow()), Factor * 0.75);
}

TEST(RHistEngine, GetPtr)
{
   static constexpr std::size_t Bins = 20;
   RHistEngine<int> engine(Bins, {0, Bins});

   auto *ptr = ROOT::Experimental::Internal::GetPtr(engine, false);
   ASSERT_TRUE(ptr != nullptr);
   EXPECT_EQ(*ptr, 0);
}

TEST(RHistEngine_RBinWithError, Add)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<RBinWithError> engineA({axis});
   RHistEngine<RBinWithError> engineB({axis});

   for (std::size_t i = 0; i < Bins; i++) {
      engineA.Fill(i + 0.5, RWeight(0.2 + i * 0.03));
      engineB.Fill(i + 0.5, RWeight(0.1 + i * 0.05));
   }

   engineA.Add(engineB);

   for (auto index : axis.GetNormalRange()) {
      auto &bin = engineA.GetBinContent(index);
      double weightA = 0.2 + index.GetIndex() * 0.03;
      double weightB = 0.1 + index.GetIndex() * 0.05;
      EXPECT_FLOAT_EQ(bin.fSum, weightA + weightB);
      EXPECT_FLOAT_EQ(bin.fSum2, weightA * weightA + weightB * weightB);
   }
}

TEST(RHistEngine_RBinWithError, Convert)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<RBinWithError> engine({axis});

   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i, RWeight(0.1 + i * 0.03));
   }

   // It is not possible to convert to RBinWithError, but the other way around is fine.
   RHistEngine<float> engineF = engine.Convert<float>();
   RHistEngine<double> engineD = engine.Convert<double>();

   for (auto index : axis.GetNormalRange()) {
      double weight = 0.1 + index.GetIndex() * 0.03;
      EXPECT_FLOAT_EQ(engineF.GetBinContent(index), weight);
      EXPECT_EQ(engineD.GetBinContent(index), weight);
   }
}

TEST(RHistEngine_RBinWithError, Fill)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<RBinWithError> engine({axis});

   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5);
   }

   for (auto index : axis.GetNormalRange()) {
      auto &bin = engine.GetBinContent(index);
      EXPECT_EQ(bin.fSum, 1);
      EXPECT_EQ(bin.fSum2, 1);
   }
}

TEST(RHistEngine_RBinWithError, FillWeight)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<RBinWithError> engine({axis});

   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5, RWeight(0.1 + i * 0.03));
   }

   for (auto index : axis.GetNormalRange()) {
      auto &bin = engine.GetBinContent(index);
      double weight = 0.1 + index.GetIndex() * 0.03;
      EXPECT_FLOAT_EQ(bin.fSum, weight);
      EXPECT_FLOAT_EQ(bin.fSum2, weight * weight);
   }
}

TEST(RHistEngine_RBinWithError, Scale)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHistEngine<RBinWithError> engine({axis});

   for (std::size_t i = 0; i < Bins; i++) {
      engine.Fill(i + 0.5, RWeight(0.1 + i * 0.03));
   }

   static constexpr double Factor = 0.8;
   engine.Scale(Factor);

   for (auto index : axis.GetNormalRange()) {
      auto &bin = engine.GetBinContent(index);
      double weight = Factor * (0.1 + index.GetIndex() * 0.03);
      EXPECT_FLOAT_EQ(bin.fSum, weight);
      EXPECT_FLOAT_EQ(bin.fSum2, weight * weight);
   }
}
