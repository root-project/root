// Test for the thread-safety of TListOfTypes::FindType / THashTable lookups
// (see the fix for the races between concurrent lookups and the registration
// of new types: the slot used to be computed as `hash % fSize` outside of the
// collection lock, racing with Rehash(), and the double-check against already
// registered types used to be skipped when the spelling matched, allowing
// duplicate entries).
//
// Several threads synchronously look up the same type names - standard types
// known to ROOT ("Float_t") and not-yet-registered typedefs (whose first lookup
// registers them, possibly rehashing the type table) - and they must all end up
// with the very same TDataType object.

#include <gtest/gtest.h>

#include <TDataType.h>
#include <TInterpreter.h>
#include <TROOT.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace {

// Minimal reusable spin barrier (std::barrier is C++20-only, we are C++17).
class SpinBarrier {
   std::atomic<int> fCount{0};
   std::atomic<int> fGeneration{0};
   const int fTarget;

public:
   explicit SpinBarrier(int target) : fTarget(target) {}
   void Wait()
   {
      const int gen = fGeneration.load(std::memory_order_acquire);
      if (fCount.fetch_add(1, std::memory_order_acq_rel) + 1 == fTarget) {
         fCount.store(0, std::memory_order_relaxed);
         fGeneration.fetch_add(1, std::memory_order_release);
      } else {
         while (fGeneration.load(std::memory_order_acquire) == gen)
            std::this_thread::yield();
      }
   }
};

} // unnamed namespace

TEST(TListOfTypes, SynchronousLookupSameObject)
{
   ROOT::EnableThreadSafety();

   constexpr int nthreads = 8;
   constexpr int nrounds = 1000;

   // Each round all threads synchronously look up the same couple of names:
   //  - "Float_t", a standard type known to ROOT;
   //  - a fresh typedef, whose *first* lookup registers it in
   //    gROOT->GetListOfTypes() (and can trigger a rehash of the THashTable),
   //    so that the lookup also races with the insertion path.
   static int sRun = 0; // keep the names unique across gtest repetitions
   const int run = sRun++;
   const std::vector<std::string> freshNames = [&run] {
      std::vector<std::string> names;
      names.reserve(nrounds);
      std::string decl;
      for (int r = 0; r < nrounds; ++r) {
         names.push_back("mt_lookup_alias_" + std::to_string(run) + "_" + std::to_string(r));
         decl += "typedef float " + names.back() + ";";
      }
      EXPECT_TRUE(gInterpreter->Declare(decl.c_str()));
      return names;
   }();

   // results[(t * nrounds + r) * 2 + k]: object found by thread t in round r
   // (k = 0: fresh typedef, k = 1: "Float_t")
   std::vector<TObject *> results(nthreads * nrounds * 2, nullptr);
   SpinBarrier barrier(nthreads);
   std::vector<std::thread> threads;
   threads.reserve(nthreads);
   for (int t = 0; t < nthreads; ++t) {
      threads.emplace_back([&results, &barrier, &freshNames, t] {
         for (int r = 0; r < nrounds; ++r) {
            barrier.Wait(); // all threads look up the same names at the same time
            TObject *fresh = gROOT->GetType(freshNames[r].c_str());
            TObject *stdType = gROOT->GetType("Float_t");
            barrier.Wait(); // ... and compare only once everybody is done
            results[(t * nrounds + r) * 2 + 0] = fresh;
            results[(t * nrounds + r) * 2 + 1] = stdType;
         }
      });
   }
   for (auto &thread : threads)
      thread.join();

   for (int r = 0; r < nrounds; ++r) {
      for (int k = 0; k < 2; ++k) {
         const std::string name = k == 0 ? freshNames[r] : std::string("Float_t");
         TObject *first = results[(0 * nrounds + r) * 2 + k];
         ASSERT_NE(first, nullptr) << "type '" << name << "' not found";
         for (int t = 1; t < nthreads; ++t) {
            TObject *got = results[(t * nrounds + r) * 2 + k];
            ASSERT_EQ(got, first) << "thread " << t << " got " << got << " for type '" << name
                                  << "' instead of the object found by thread 0 (" << first << ")";
         }
      }
   }
}
