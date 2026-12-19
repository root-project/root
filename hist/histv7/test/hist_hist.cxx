#include "hist_test.hxx"

#include <cstdint>
#include <iterator>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

// Mostly, RHist = RHistEngine + RHistStats which are tested individually. Here we mostly check that the forwarding
// works correctly.

static_assert(std::is_nothrow_move_constructible_v<RHist<int>>);
static_assert(std::is_nothrow_move_assignable_v<RHist<int>>);

TEST(RHist, Constructor)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis regularAxis(Bins, {0, Bins});

   // The most generic constructor takes a vector of axis objects.
   const std::vector<RAxisVariant> axes = {regularAxis, regularAxis};
   RHist<int> hist(axes);
   EXPECT_EQ(hist.GetNDimensions(), 2);
   const auto &engine = hist.GetEngine();
   EXPECT_EQ(engine.GetNDimensions(), 2);
   const auto &stats = hist.GetStats();
   EXPECT_EQ(stats.GetNDimensions(), 2);
   EXPECT_EQ(hist.GetAxes().size(), 2);
   // Both axes include underflow and overflow bins.
   EXPECT_EQ(hist.GetTotalNBins(), (Bins + 2) * (Bins + 2));

   // Test other constructors, including move-assignment.
   hist = RHist<int>(Bins, {0, Bins});
   ASSERT_EQ(hist.GetNDimensions(), 1);
   auto *regular = hist.GetAxes()[0].GetRegularAxis();
   ASSERT_TRUE(regular != nullptr);
   EXPECT_EQ(regular->GetNNormalBins(), Bins);
   EXPECT_EQ(regular->GetLow(), 0);
   EXPECT_EQ(regular->GetHigh(), Bins);
   // std::make_pair will take the types of the arguments, std::size_t in this case.
   hist = RHist<int>(Bins, std::make_pair(0, Bins));
   EXPECT_EQ(hist.GetNDimensions(), 1);

   // Brace-enclosed initializer list
   hist = RHist<int>({regularAxis});
   EXPECT_EQ(hist.GetNDimensions(), 1);
   hist = RHist<int>({regularAxis, regularAxis});
   EXPECT_EQ(hist.GetNDimensions(), 2);

   // Templated constructors
   hist = RHist<int>(regularAxis);
   EXPECT_EQ(hist.GetNDimensions(), 1);
   hist = RHist<int>(regularAxis, regularAxis);
   EXPECT_EQ(hist.GetNDimensions(), 2);
   hist = RHist<int>(regularAxis, regularAxis, regularAxis);
   EXPECT_EQ(hist.GetNDimensions(), 3);
}

TEST(RHist, GetFullMultiDimRange)
{
   static constexpr std::size_t Bins = 20;
   RHist<double> hist(Bins, {0, Bins});

   std::mt19937 gen;
   std::uniform_real_distribution<double> distX(0, Bins);
   std::uniform_real_distribution<double> distW(0.8, 1.2);
   static constexpr std::uint64_t Entries = 1000;
   for (std::uint64_t i = 0; i < Entries; i++) {
      hist.Fill(distX(gen), RWeight(distW(gen)));
   }
   ASSERT_EQ(hist.GetNEntries(), Entries);

   auto range = hist.GetFullMultiDimRange();
   EXPECT_EQ(std::distance(range.begin(), range.end()), Bins + 2);

   double sumW = 0;
   for (auto &&indices : range) {
      sumW += hist.GetBinContent(indices);
   }
   // Numerical differences with EXPECT_DOUBLE_EQ
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW(), sumW);
}

TEST(RHist, SetBinContent)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});

   {
      RHist<int> hist(axis);
      ASSERT_FALSE(hist.GetStats().IsTainted());
      hist.SetBinContent(RBinIndex(1), 42);
      EXPECT_EQ(hist.GetBinContent(RBinIndex(1)), 42);
      EXPECT_TRUE(hist.GetStats().IsTainted());
      EXPECT_THROW(hist.GetNEntries(), std::logic_error);
   }

   {
      RHist<int> hist(axis);
      ASSERT_FALSE(hist.GetStats().IsTainted());
      const std::array<RBinIndex, 1> indices = {2};
      hist.SetBinContent(indices, 42);
      EXPECT_EQ(hist.GetBinContent(indices), 42);
      EXPECT_TRUE(hist.GetStats().IsTainted());
      EXPECT_THROW(hist.GetNEntries(), std::logic_error);
   }

   {
      RHist<int> hist(axis);
      ASSERT_FALSE(hist.GetStats().IsTainted());
      const std::vector<RBinIndex> indices = {2};
      hist.SetBinContent(indices, 42);
      EXPECT_EQ(hist.GetBinContent(indices), 42);
      EXPECT_TRUE(hist.GetStats().IsTainted());
      EXPECT_THROW(hist.GetNEntries(), std::logic_error);
   }
}

TEST(RHist, Add)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> histA({axis});
   RHist<int> histB({axis});

   histA.Fill(8.5);
   histB.Fill(9.5);

   histA.Add(histB);

   EXPECT_EQ(histA.GetNEntries(), 2);
   EXPECT_EQ(histA.GetBinContent(RBinIndex(8)), 1);
   EXPECT_EQ(histA.GetBinContent(RBinIndex(9)), 1);
}

TEST(RHist, AddAtomic)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> histA({axis});
   RHist<int> histB({axis});

   histA.Fill(8.5);
   histB.Fill(9.5);

   histA.AddAtomic(histB);

   EXPECT_EQ(histA.GetNEntries(), 2);
   EXPECT_EQ(histA.GetBinContent(RBinIndex(8)), 1);
   EXPECT_EQ(histA.GetBinContent(RBinIndex(9)), 1);
}

TEST(RHist, StressAddAtomic)
{
   static constexpr std::size_t NThreads = 4;
   static constexpr std::size_t NAddsPerThread = 10000;
   static constexpr std::size_t NAdds = NThreads * NAddsPerThread;

   // Fill a single bin, to maximize contention.
   const RRegularAxis axis(1, {0, 1});
   RHist<int> histA({axis});
   RHist<int> histB({axis});
   histB.Fill(0.5);

   StressInParallel(NThreads, [&] {
      for (std::size_t i = 0; i < NAddsPerThread; i++) {
         histA.AddAtomic(histB);
      }
   });

   EXPECT_EQ(histA.GetNEntries(), NAdds);
   EXPECT_EQ(histA.GetBinContent(0), NAdds);
}

TEST(RHist, AddExceptionSafety)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis regularAxis(Bins, {0, Bins});
   const std::vector<std::string> categories = {"a", "b", "c"};
   const RCategoricalAxis categoricalAxis(categories);

   RHist<int> histA({regularAxis, regularAxis});
   RHist<int> histB({regularAxis, categoricalAxis});

   histA.Fill(1.5, 2.5);
   ASSERT_EQ(histA.GetNEntries(), 1);
   ASSERT_EQ(histA.GetBinContent(RBinIndex(1), RBinIndex(2)), 1);
   histB.Fill(1.5, "b");

   EXPECT_THROW(histA.Add(histB), std::invalid_argument);
   EXPECT_THROW(histA.AddAtomic(histB), std::invalid_argument);

   // Verify exception safety. Only the original entry should be there.
   EXPECT_EQ(histA.GetNEntries(), 1);
   EXPECT_EQ(histA.GetBinContent(RBinIndex(1), RBinIndex(2)), 1);
   EXPECT_EQ(histA.GetStats().GetSumW(), 1);
   EXPECT_EQ(histA.GetStats().GetSumW2(), 1);
   EXPECT_EQ(histA.GetStats().GetDimensionStats(0).fSumWX, 1.5);
   EXPECT_EQ(histA.GetStats().GetDimensionStats(1).fSumWX, 2.5);
}

TEST(RHist, Clear)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> hist({axis});

   hist.Fill(8.5);
   hist.Fill(9.5);

   hist.Clear();

   EXPECT_EQ(hist.GetNEntries(), 0);
   EXPECT_EQ(hist.GetBinContent(RBinIndex(8)), 0);
   EXPECT_EQ(hist.GetBinContent(RBinIndex(9)), 0);
}

TEST(RHist, Clone)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> histA({axis});

   histA.Fill(8.5);

   RHist<int> histB = histA.Clone();
   ASSERT_EQ(histB.GetNDimensions(), 1);
   ASSERT_EQ(histB.GetTotalNBins(), Bins + 2);

   EXPECT_EQ(histB.GetNEntries(), 1);
   EXPECT_EQ(histB.GetBinContent(8), 1);

   // Check that we can continue filling the clone.
   histB.Fill(9.5);

   EXPECT_EQ(histA.GetNEntries(), 1);
   EXPECT_EQ(histB.GetNEntries(), 2);
   EXPECT_EQ(histA.GetBinContent(9), 0);
   EXPECT_EQ(histB.GetBinContent(9), 1);
}

TEST(RHist, Convert)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> histI({axis});

   histI.Fill(8.5);

   RHist<float> histF = histI.Convert<float>();
   ASSERT_EQ(histF.GetNDimensions(), 1);
   ASSERT_EQ(histF.GetTotalNBins(), Bins + 2);

   EXPECT_EQ(histF.GetNEntries(), 1);
   EXPECT_EQ(histF.GetBinContent(8), 1);
}

TEST(RHist, Fill)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<int> hist({axis});

   hist.Fill(8.5);
   hist.Fill(std::make_tuple(9.5));

   EXPECT_EQ(hist.GetBinContent(RBinIndex(8)), 1);
   std::array<RBinIndex, 1> indices = {9};
   EXPECT_EQ(hist.GetBinContent(indices), 1);

   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_FLOAT_EQ(hist.ComputeNEffectiveEntries(), 2);
   EXPECT_FLOAT_EQ(hist.ComputeMean(), 9);
   EXPECT_FLOAT_EQ(hist.ComputeStdDev(), 0.5);
}

TEST(RHist, FillWeight)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<float> hist({axis});

   hist.Fill(8.5, RWeight(0.8));
   hist.Fill(std::make_tuple(9.5), RWeight(0.9));

   EXPECT_FLOAT_EQ(hist.GetBinContent(RBinIndex(8)), 0.8);
   std::array<RBinIndex, 1> indices = {9};
   EXPECT_FLOAT_EQ(hist.GetBinContent(indices), 0.9);

   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW(), 1.7);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW2(), 1.45);
   // Cross-checked with TH1
   EXPECT_FLOAT_EQ(hist.ComputeNEffectiveEntries(), 1.9931034);
   EXPECT_FLOAT_EQ(hist.ComputeMean(), 9.0294118);
   EXPECT_FLOAT_EQ(hist.ComputeStdDev(), 0.49913420);
}

TEST(RHist, FillCategorical)
{
   const std::vector<std::string> categories = {"a", "b", "c"};
   const RCategoricalAxis axis(categories);
   RHist<int> hist({axis});

   hist.Fill("b");
   hist.Fill(std::make_tuple("c"));

   EXPECT_EQ(hist.GetBinContent(RBinIndex(1)), 1);
   std::array<RBinIndex, 1> indices = {2};
   EXPECT_EQ(hist.GetBinContent(indices), 1);

   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_FLOAT_EQ(hist.ComputeNEffectiveEntries(), 2);
}

TEST(RHist, FillCategoricalWeight)
{
   const std::vector<std::string> categories = {"a", "b", "c"};
   const RCategoricalAxis axis(categories);
   RHist<float> hist({axis});

   hist.Fill("b", RWeight(0.8));
   hist.Fill(std::make_tuple("c"), RWeight(0.9));

   EXPECT_FLOAT_EQ(hist.GetBinContent(RBinIndex(1)), 0.8);
   std::array<RBinIndex, 1> indices = {2};
   EXPECT_FLOAT_EQ(hist.GetBinContent(indices), 0.9);

   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW(), 1.7);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW2(), 1.45);
   // Cross-checked with TH1
   EXPECT_FLOAT_EQ(hist.ComputeNEffectiveEntries(), 1.9931034);
}

TEST(RHist, FillExceptionSafety)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<float> hist({axis, axis});

   hist.Fill(1.5, 2.5);
   ASSERT_EQ(hist.GetNEntries(), 1);
   ASSERT_EQ(hist.GetBinContent(RBinIndex(1), RBinIndex(2)), 1);

   EXPECT_THROW(hist.Fill(1.5, "b"), std::invalid_argument);
   EXPECT_THROW(hist.Fill(std::make_tuple(1.5, "b")), std::invalid_argument);
   EXPECT_THROW(hist.Fill(1.5, "b", RWeight(1)), std::invalid_argument);
   EXPECT_THROW(hist.Fill(std::make_tuple(1.5, "b"), RWeight(1)), std::invalid_argument);

   // Verify exception safety. Only the first entry should be there.
   EXPECT_EQ(hist.GetNEntries(), 1);
   EXPECT_EQ(hist.GetBinContent(RBinIndex(1), RBinIndex(2)), 1);
   EXPECT_EQ(hist.GetStats().GetSumW(), 1);
   EXPECT_EQ(hist.GetStats().GetSumW2(), 1);
   EXPECT_EQ(hist.GetStats().GetDimensionStats(0).fSumWX, 1.5);
   EXPECT_EQ(hist.GetStats().GetDimensionStats(1).fSumWX, 2.5);
}

TEST(RHist, FillForward)
{
   static constexpr std::size_t Bins = 20;
   RHist<float> hist(Bins, {0, Bins});

   std::tuple<CopyArgument> args(1.5);
   hist.Fill(args);
   hist.Fill(args, RWeight(0.5));
   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_EQ(hist.GetBinContent(1), 1.5);

   ASSERT_FALSE(CopyArgument::HasBeenCopied());

   CopyArgument arg(2.5);
   hist.Fill(arg);
   hist.Fill(arg, RWeight(0.5));
   EXPECT_EQ(hist.GetNEntries(), 4);
   EXPECT_EQ(hist.GetBinContent(2), 1.5);

   ASSERT_FALSE(CopyArgument::HasBeenCopied());
}

TEST(RHist, Scale)
{
   static constexpr std::size_t Bins = 20;
   const RRegularAxis axis(Bins, {0, Bins});
   RHist<float> hist({axis});

   hist.Fill(8.5, RWeight(0.8));
   hist.Fill(9.5, RWeight(0.9));

   static constexpr double Factor = 0.8;
   hist.Scale(Factor);

   EXPECT_FLOAT_EQ(hist.GetBinContent(8), Factor * 0.8);
   EXPECT_FLOAT_EQ(hist.GetBinContent(9), Factor * 0.9);

   EXPECT_EQ(hist.GetNEntries(), 2);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW(), Factor * 1.7);
   EXPECT_FLOAT_EQ(hist.GetStats().GetSumW2(), Factor * Factor * 1.45);
   // Cross-checked with TH1 - unchanged compared to FillWeight because the factor cancels out.
   EXPECT_FLOAT_EQ(hist.ComputeNEffectiveEntries(), 1.9931034);
   EXPECT_FLOAT_EQ(hist.ComputeMean(), 9.0294118);
   EXPECT_FLOAT_EQ(hist.ComputeStdDev(), 0.49913420);
}

TEST(RHist, GetPtr)
{
   static constexpr std::size_t Bins = 20;
   RHist<int> hist(Bins, {0, Bins});

   auto *ptr = ROOT::Experimental::Internal::GetPtr(hist, false);
   ASSERT_TRUE(ptr != nullptr);
   EXPECT_EQ(*ptr, 0);
   EXPECT_FALSE(hist.GetStats().IsTainted());

   ptr = ROOT::Experimental::Internal::GetPtr(hist, true);
   // By modifying the bin contents, the statistics are tainted.
   EXPECT_TRUE(hist.GetStats().IsTainted());
   EXPECT_THROW(hist.GetNEntries(), std::logic_error);
}
