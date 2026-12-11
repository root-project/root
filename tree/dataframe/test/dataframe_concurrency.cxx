#include <ROOT/RConfig.hxx>
#include <ROOT/RDataFrame.hxx>
#include <ROOT/RDF/HistoModels.hxx>
#include <ROOT/RDF/RInterface.hxx>
#include <ROOT/TThreadExecutor.hxx>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#ifndef R__B64
static const auto NUM_THREADS = 8u;
#else
static const auto NUM_THREADS = 0u;
#endif

template <typename T>
void expect_vec_eq(const std::vector<T> &v1, const std::vector<T> &v2)
{
   ASSERT_EQ(v1.size(), v2.size()) << "Vectors 'v1' and 'v2' are of unequal length";
   for (decltype(v1.size()) i{}; i < v1.size(); ++i) {
      EXPECT_EQ(v1[i], v2[i]) << "Vectors 'v1' and 'v2' differ at index " << i;
   }
}

#ifdef R__USE_IMT
TEST(RDFConcurrency, NestedParallelismBetweenDefineCalls)
{
   ROOT::EnableImplicitMT(NUM_THREADS);

   // this Define will return unique values from 0 to nEntries - 1 (over all threads)
   const auto nEntries = 100000u;
   std::atomic_int i(0);
   auto df = ROOT::RDataFrame(nEntries).Define("i", [&] { return i++; });

   // this lambda will be used to introduce nested parallelism via a dummy Filter
   auto manysleeps = [&] {
      ROOT::TThreadExecutor(NUM_THREADS).Foreach(
         [] { std::this_thread::sleep_for(std::chrono::milliseconds(std::rand() / RAND_MAX * 200)); }, 8);
      return true;
   };

   // first Take triggers the computation of i, then the Filter executes, then Take accesses the cached value of i
   // hopefully it won't have changed in the meanwhile!
   auto res1 = df.Take<int>("i");
   auto res2 = df.Filter(manysleeps).Take<int>("i");

   // check both Takes return vectors with all numbers from 0 to nEntries - 1
   auto checkAllNumbersAreThere = [](std::vector<int> &vec) {
      std::sort(vec.begin(), vec.end());
      const int s = vec.size();
      for (auto j = 0; j < s; ++j)
         EXPECT_EQ(vec[j], j);
   };

   checkAllNumbersAreThere(*res1);
   checkAllNumbersAreThere(*res2);

   ROOT::DisableImplicitMT();
}

// ROOT-10346:
// [DF] Warn on mismatch between slot pool size and effective number of slots
TEST(RDFSimpleTests, ThrowOnPoolSizeMismatch)
{
   const unsigned int nslots = std::min(3u, std::thread::hardware_concurrency());

   // pool created after RDF
   if (nslots > 1) {
      ROOT::RDataFrame df(1);
      ROOT::EnableImplicitMT(nslots);
      try {
         df.Count().GetValue();
      } catch (const std::runtime_error &e) {
         const auto expected_msg = "RLoopManager::Run: when the RDataFrame was constructed the number of slots required "
                                   "was 1, but when starting the event loop it was " + std::to_string(nslots) + ". Maybe EnableImplicitMT() was "
                                   "called after the RDataFrame was constructed?";
         EXPECT_STREQ(e.what(), expected_msg.c_str());
      }
      ROOT::DisableImplicitMT();
   }

   // pool deleted after RDF creation
   if (nslots > 1) {
      ROOT::EnableImplicitMT(nslots);
      ROOT::RDataFrame df(1);
      ROOT::DisableImplicitMT();
      try {
         df.Count().GetValue();
      } catch (const std::runtime_error &e) {
         const auto expected_msg = "RLoopManager::Run: when the RDataFrame was constructed the number of slots required "
                                   "was " + std::to_string(nslots) + ", but when starting the event loop it was 1. Maybe DisableImplicitMT() was "
                                   "called after the RDataFrame was constructed?";
         EXPECT_STREQ(e.what(), expected_msg.c_str());
      }
   }
}


void SimpleParallelRDFs()
{
   // Run the RDF construction and the event loop in parallel
   auto func = [] {
      std::this_thread::sleep_for(std::chrono::milliseconds(std::rand() / RAND_MAX * 200));
      ROOT::RDataFrame df(10);
      return df.Define("x", [](ULong64_t ievt) { return ievt; }, {"rdfentry_"}).Mean<ULong64_t>("x").GetValue();
   };

   ROOT::TThreadExecutor pool(NUM_THREADS);
   auto res = pool.Map(func, NUM_THREADS);

   const auto ref = func();

   for(auto& r : res) {
      EXPECT_EQ(r, ref);
   }
}

TEST(RDFConcurrency, SimpleParallelRDFsEnableThreadSafety)
{
   ROOT::EnableThreadSafety();
   SimpleParallelRDFs();
}

TEST(RDFConcurrency, SimpleParallelRDFsEnableImplicitMT)
{
   ROOT::EnableImplicitMT(NUM_THREADS);
   SimpleParallelRDFs();
   ROOT::DisableImplicitMT();
}

void SimpleParallelRDFLoops()
{
   // Run only the event loops in parallel
   auto create_df = [] {
         std::this_thread::sleep_for(std::chrono::milliseconds(std::rand() / RAND_MAX * 200));
         ROOT::RDataFrame df(10);
         return df.Define("x", [](ULong64_t ievt) {return ievt;}, {"rdfentry_"}).Mean<ULong64_t>("x");
      };

   std::vector<ROOT::RDF::RResultPtr<double>> vals(64);
   for (auto i = 0u; i < vals.size(); i++)
       vals[i] = create_df();

   ROOT::TThreadExecutor pool(NUM_THREADS);
   auto func = [](ROOT::RDF::RResultPtr<double> rptr){ return rptr.GetValue(); };
   auto res = pool.Map(func, vals);

   auto ref = func(create_df());

   for(auto& r : res) {
      EXPECT_EQ(r, ref);
   }
}

TEST(RDFConcurrency, SimpleParallelRDFLoopsEnableThreadSafety)
{
   ROOT::EnableThreadSafety();
   SimpleParallelRDFLoops();
}

TEST(RDFConcurrency, SimpleParallelRDFLoopsEnableImplicitMT)
{
   ROOT::EnableImplicitMT(NUM_THREADS);
   SimpleParallelRDFLoops();
   ROOT::DisableImplicitMT();
}

void ParallelRDFSnapshots()
{
   // Run the RDF construction and the event loop in parallel
   const auto nevts = 100u;
   auto func = [&](int i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(std::rand() / RAND_MAX * 200));
      ROOT::RDataFrame df(nevts);
      df.Define("x", [](ULong64_t ievt) { return int(ievt); }, {"rdfentry_"})
         .Snapshot("tree", "dataframe_parallel_snapshots_" + std::to_string(i) + ".root", {"x"});
   };

   ROOT::TThreadExecutor pool(NUM_THREADS);
   std::vector<int> vals = {0, 1, 2, 3, 4, 5, 6, 7};
   pool.Foreach(func, vals);

   // Because a parallel snapshot does not preserve ordering of the events, we can just test
   // an aggregate such as the sum of all values.
   auto sum_ref = 0u;
   for (auto i = 0u; i < nevts; i++) sum_ref += i;
   for(auto& v : vals) {
      ROOT::RDataFrame df("tree", "dataframe_parallel_snapshots_" + std::to_string(v) + ".root");
      auto col = df.Take<int>("x");
      int sum_col = 0;
      for (auto i = 0u; i < nevts; i++)
         sum_col += col->at(i);
      EXPECT_EQ(sum_col, sum_ref);
   }
}

TEST(RDFConcurrency, ParallelRDFSnapshotsEnableThreadSafety)
{
   ROOT::EnableThreadSafety();
   ParallelRDFSnapshots();
}

TEST(RDFConcurrency, ParallelRDFSnapshotsEnableImplicitMT)
{
   ROOT::EnableImplicitMT(NUM_THREADS);
   ParallelRDFSnapshots();
   ROOT::DisableImplicitMT();
}

void ParallelRDFCaches()
{
   // Run the RDF construction and the event loop in parallel
   // and use an intermediate cache in the computation graph
   const auto nevts = 100u;
   auto func = [&] {
         std::this_thread::sleep_for(std::chrono::milliseconds(std::rand() / RAND_MAX * 200));
         ROOT::RDataFrame df(nevts);
         auto cache = df.Define("x", [](ULong64_t ievt) {return (int)ievt;}, {"rdfentry_"}).Cache<int>({"x"});
         return cache.Sum<int>("x").GetValue();
      };

   ROOT::TThreadExecutor pool(NUM_THREADS);
   auto res = pool.Map(func, 8);

   auto sum_ref = 0u;
   for (auto i = 0u; i < nevts; i++) sum_ref += i;
   for (auto i = 0u; i < res.size(); i++) {
      EXPECT_EQ(res[i], sum_ref);
   }
}

TEST(RDFConcurrency, ParallelRDFCachesEnableThreadSafety)
{
   ROOT::EnableThreadSafety();
   ParallelRDFCaches();
}

TEST(RDFConcurrency, ParallelRDFCachesEnableImplicitMT)
{
   ROOT::EnableImplicitMT(NUM_THREADS);
   ParallelRDFCaches();
   ROOT::DisableImplicitMT();
}

TEST(RDFConcurrency, HistoNSparseDInMT)
{
   const int ncores = NUM_THREADS;
   const int nbins_per_axis = 10;
   const int nevents = 100000;

   ROOT::EnableImplicitMT(ncores);

   ROOT::RDataFrame df{nevents};

   auto col1 = df.Define("x0", [=](ULong64_t e) { return double(e % nbins_per_axis); }, {"rdfentry_"});
   auto col2 = col1.Define("x1", [=](ULong64_t e) { return double(e % nbins_per_axis); }, {"rdfentry_"});
   auto col3 = col2.Define("x2", [=](ULong64_t e) { return double(e % nbins_per_axis); }, {"rdfentry_"});
   auto col4 = col3.Define("x3", [=](ULong64_t e) { return double(e % nbins_per_axis); }, {"rdfentry_"});

   int nbins[4] = {nbins_per_axis, nbins_per_axis, nbins_per_axis, nbins_per_axis};
   double xmin[4] = {0., 0., 0., 0.};
   double xmax[4] = {nbins_per_axis, nbins_per_axis, nbins_per_axis, nbins_per_axis};
   auto hist = col4.HistoNSparseD<double, double, double, double>({"name", "title", 4, nbins, xmin, xmax},
                                                                  {"x0", "x1", "x2", "x3"});

   EXPECT_EQ(hist->GetEntries(), nevents);

   for (int i = 1; i <= nbins_per_axis; ++i) {
      std::vector<int> idx = {i, i, i, i};
      EXPECT_EQ(hist->GetBinContent(idx.data()), nevents / nbins_per_axis);
   }

   ROOT::DisableImplicitMT();
}

#endif

// Check that multiple RDF can JIT at the same time without interfering
// with each other
TEST(RDFConcurrency, JITWithManyThreads)
{
   ROOT::EnableThreadSafety();

   std::vector<int> expected(25);
   std::iota(expected.begin(), expected.end(), 0);

   std::vector<int> results(25);
   auto do_work = [&results](int slot) {
      const int begin{slot * 5};
      const int end{begin + 5};
      for (int i = begin; i < end; i++) {
         results[i] = ROOT::RDataFrame{1}.Define("x", std::to_string(i)).Sum<int>("x").GetValue();
      }
   };

   std::vector<std::thread> threads;
   threads.reserve(5);
   for (int slot = 0; slot < 5; slot++)
      threads.emplace_back(do_work, slot);

   for (auto &&t : threads)
      t.join();

   expect_vec_eq(results, expected);
}

TEST(RDFConcurrency, JITManyThreadsAndExceptions)
{
   // Tests multiple concurrrent threads running RDataFrame computations with
   // JITting involved. The threads are synchronized to ensure the JIT compilations
   // are interleaved multiple times. Some of the threads will also throw exceptions
   // to test that they do not interfere with other valid RDataFrame graphs.
   ROOT::EnableThreadSafety();

   std::condition_variable cv_1;
   std::condition_variable cv_2;
   std::condition_variable cv_3;
   std::mutex m_1;
   std::mutex m_2;
   std::mutex m_3;
   bool ready_1{false};
   bool ready_2{false};
   bool ready_3{false};

   int res_work_2{};
   int res_work_3{};

   auto work_1 = [&]() {
      try {
         ROOT::RDataFrame df{1};
         auto df1 = df.Define("work_1_x", "return 42;")
                       .Redefine("work_1_x",
                                 [](int x) {
                                    throw std::runtime_error("Error in RDF!");
                                    return x;
                                 },
                                 {"work_1_x"});
         df1.Sum<int>("work_1_x").GetValue();
      } catch (const std::runtime_error &e) {
         EXPECT_STREQ(e.what(), "Error in RDF!");
      }
      {
         std::lock_guard lk_1{m_1};
         ready_1 = true;
      }
      cv_1.notify_all();
   };

   auto work_2 = [&]() {
      ROOT::RDataFrame df{1};
      // work_2 starts only when work_1 is done
      {
         std::unique_lock lk_1(m_1);
         cv_1.wait(lk_1, [&ready_1] { return ready_1; });
      }
      auto df1 = df.Define("work_2_x", "42");
      // work_2 proceeds only when work_3 is done
      {
         std::unique_lock lk_3{m_3};
         cv_3.wait(lk_3, [&ready_3] { return ready_3; });
      }
      auto df2 = df1.Define("work_2_y", "58");
      auto df3 = df2.Define("work_2_z", "work_2_x + work_2_y");
      res_work_2 = df3.Sum<int>("work_2_z").GetValue();
      {
         std::lock_guard lk_2{m_2};
         ready_2 = true;
      }
      cv_2.notify_all();
   };

   auto work_3 = [&]() {
      try {
         ROOT::RDataFrame df{1};
         auto df1 = df.Define("x", "rndm");
      } catch (...) {
      }
      {
         std::lock_guard lk_3{m_3};
         ready_3 = true;
      }

      cv_3.notify_all();
   };

   auto work_sync = [&]() {
      // work_sync starts immediately
      ROOT::RDataFrame df{1};
      auto df1 = df.Define("work_sync_x", "11");

      // work_sync proceeds only when work_1 is done
      {
         std::unique_lock lk_1(m_1);
         cv_1.wait(lk_1, [&ready_1] { return ready_1; });
      }
      auto df2 = df1.Define("work_sync_y", "work_sync_x * 2");

      // work_sync proceeds only when work_2 is done
      {
         std::unique_lock lk_2(m_2);
         cv_2.wait(lk_2, [&ready_2] { return ready_2; });
      }
      auto df3 = df2.Define("work_sync_z", "work_sync_y + work_sync_x");

      // work_sync finishes only when work_3 is done
      {
         std::unique_lock lk_3(m_3);
         cv_3.wait(lk_3, [&ready_3] { return ready_3; });
      }
      auto df4 = df3.Define("work_sync_fin", "work_sync_x + work_sync_y + work_sync_z");
      res_work_3 = df4.Sum<int>("work_sync_fin").GetValue();
   };

   std::array<std::thread, 4> threads{std::thread{work_1}, std::thread{work_2}, std::thread{work_3},
                                      std::thread{work_sync}};
   for (auto &&t : threads)
      t.join();

   EXPECT_EQ(res_work_2, 100);
   EXPECT_EQ(res_work_3, 66);
}

namespace {
// Make all threads reach a common point before they start doing the actual work,
// to maximize the probability of colliding concurrent RDF JIT registrations.
struct SynchronizedStart {
   std::mutex fMutex;
   std::condition_variable fCv;
   const int fNumThreads;
   int fReady{0};

   explicit SynchronizedStart(int nThreads) : fNumThreads(nThreads) {}

   void Wait()
   {
      std::unique_lock<std::mutex> lk(fMutex);
      if (++fReady >= fNumThreads) {
         fCv.notify_all();
      } else {
         fCv.wait(lk, [&] { return fReady >= fNumThreads; });
      }
   }
};

// Run `work(threadId)` on nThreads threads that are all released from a common start barrier
// and joined before returning.
template <typename F>
void RunConcurrently(int nThreads, F work)
{
   SynchronizedStart start{nThreads};
   std::vector<std::thread> threads;
   for (int t = 0; t < nThreads; ++t)
      threads.emplace_back([&start, t, &work] {
         start.Wait();
         work(t);
      });
   for (auto &&th : threads)
      th.join();
}

using HistResult = ROOT::RDF::RResultPtr<TH1D>;

// Book one small graph with a jitted Define and Filter on `df` and return its Histo1D.
// `nameExprFor(t, g)` returns the {column name, expression} pair of graph g of thread t.
// The RDF JIT helper collapses definitions with identical bodies in a single one.
// By making the expressions dependent or not on the thread id, the caller controls
// whether concurrent threads register identical or distinct function bodies.
template <typename NameExprFunc>
HistResult BookJittedGraph(ROOT::RDataFrame &df, int t, int g, NameExprFunc nameExprFor)
{
   const auto [xname, xexpr] = nameExprFor(t, g);
   return df.Define(xname, xexpr)
      .Filter(xname + " > 5", "cut_" + std::to_string(t) + "_" + std::to_string(g))
      .Histo1D(ROOT::RDF::TH1DModel(("h_" + std::to_string(t) + "_" + std::to_string(g)).c_str(), "h", 20, 0, 200),
               xname);
}

// Book nGraphs graphs for "thread" t. The RDataFrames are stored in the caller-owned `dfs`
// rather than going out of scope in the worker: the test is about *graph construction*
// races, and the graphs must unambiguously be kept alive by the test (not by shared
// references held by the booked results) until all checks are done.
template <typename NameExprFunc>
std::vector<HistResult> BookJittedGraphs(std::vector<std::unique_ptr<ROOT::RDataFrame>> &dfs, ULong64_t nEntries, int t,
                                         int nGraphs, NameExprFunc nameExprFor)
{
   std::vector<HistResult> booked;
   booked.reserve(nGraphs);
   for (int g = 0; g < nGraphs; ++g) {
      dfs.push_back(std::make_unique<ROOT::RDataFrame>(nEntries));
      booked.push_back(BookJittedGraph(*dfs.back(), t, g, nameExprFor));
   }
   return booked;
}
} // namespace

// Build many independent RDataFrame graphs with JIT-compiled Define/Filter expressions
// concurrently from several std::threads, all using the *identical* expression strings:
// all threads register the same JIT helper function body, and the bookkeeping in
// RLoopManager::RegisterJitHelperCall must deduplicate them atomically (a read-lock
// check followed by a separate write-lock insert used to let several threads believe
// they were the first to register the body, producing duplicate jit function
// declarations and helper ids pointing to nothing, i.e. JIT "redefinition" errors or
// lost helper calls).
TEST(RDFConcurrency, ConcurrentGraphConstructionIdenticalJitBodies)
{
   ROOT::EnableThreadSafety();

   constexpr int nThreads = 8;
   constexpr int nGraphs = 16;
   const ULong64_t nEntries = 100;
   // Each graph uses an expression that is *identical across threads* but *distinct per
   // graph*: for every graph index, all threads try to register the same (new) JIT helper
   // function body at the same time (the bodies include the column names, which is why the
   // column names also depend on the graph index), and any duplicate registration must be
   // detected and deduplicated atomically.
   const auto nameExprFor = [](int /* t */, int g) {
      return std::make_pair("x" + std::to_string(g),
                            std::string("rdfentry_ * ") + std::to_string(1.0 + 0.001 * g) + " + " + std::to_string(g));
   };

   // The RDataFrames created by the threads are kept alive in `dfs` until the end of the test
   std::vector<std::vector<std::unique_ptr<ROOT::RDataFrame>>> dfs(nThreads);
   std::vector<std::vector<HistResult>> booked(nThreads);

   // Book the graphs concurrently from the threads; only trigger the event loops once all
   // graphs have been built (so that any corruption of the global JIT bookkeeping done at
   // booking time, e.g. duplicate helper declarations, surfaces reliably).
   RunConcurrently(nThreads, [&](int t) {
      dfs[t].reserve(nGraphs);
      booked[t] = BookJittedGraphs(dfs[t], nEntries, t, nGraphs, nameExprFor);
   });

   // all graphs with the same index process the same entries through the same expressions
   std::vector<double> ref(nGraphs);
   for (int g = 0; g < nGraphs; ++g)
      ref[g] = booked[0][g]->Integral();
   for (int t = 0; t < nThreads; ++t)
      for (int g = 0; g < nGraphs; ++g)
         EXPECT_DOUBLE_EQ(booked[t][g]->Integral(), ref[g]);
}

// Same as above, but every graph uses its own distinct JIT expression strings: the id
// assignment for the JIT helpers and the global buffers with the code to jit in
// RLoopManager must stay consistent between the concurrent registrations/jits.
TEST(RDFConcurrency, ConcurrentGraphConstructionDistinctJitBodies)
{
   ROOT::EnableThreadSafety();

   constexpr int nThreads = 8;
   constexpr int nGraphs = 8;
   const ULong64_t nEntries = 100;

   const auto nameExprFor = [](int t, int g) {
      // distinct valid expression for each (t, g)
      return std::make_pair("x_" + std::to_string(t) + "_" + std::to_string(g),
                            std::string("rdfentry_ * ") + std::to_string(1.0 + 0.001 * (t * nGraphs + g)) + " + " +
                               std::to_string(t * nGraphs + g));
   };

   // The RDataFrames created by the threads are kept alive in `dfs` until the end of the test
   std::vector<std::vector<std::unique_ptr<ROOT::RDataFrame>>> dfs(nThreads);
   std::vector<std::vector<HistResult>> booked(nThreads);

   RunConcurrently(nThreads, [&](int t) {
      dfs[t].reserve(nGraphs);
      booked[t] = BookJittedGraphs(dfs[t], nEntries, t, nGraphs, nameExprFor);
   });

   // Serial reference.
   std::vector<std::unique_ptr<ROOT::RDataFrame>> refDfs;
   std::vector<double> refIntegrals;
   for (int t = 0; t < nThreads; ++t) {
      for (auto &h : BookJittedGraphs(refDfs, nEntries, t, nGraphs, nameExprFor))
         refIntegrals.push_back(h->Integral());
   }

   // Comparison
   for (int t = 0; t < nThreads; ++t)
      for (int g = 0; g < nGraphs; ++g)
         EXPECT_DOUBLE_EQ(booked[t][g]->Integral(), refIntegrals[t * nGraphs + g]);
}
