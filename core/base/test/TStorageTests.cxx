#include "gtest/gtest.h"

#include "TStorage.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

TEST(TStorage, MaxBlockSizeConcurrentUpdate)
{
   // Never lower fgMaxBlockSize below its current value so this test remains
   // safe even if the test binary is linked with libNew.
   const size_t initialMax = TStorage::GetMaxBlockSize();
   const size_t base = std::max<size_t>(initialMax, static_cast<size_t>(1) << 20);

   // TStorage::EnterStat is only thread-safe while memory statistics gathering
   // (EnableStatistics() / Root.MemStat) is disabled, in which case it returns
   // immediately after the atomic UpdateMaxBlockSize() call.
   std::atomic<bool> stop{false};
   std::vector<std::thread> workers;
   for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
         size_t s = 64 + static_cast<size_t>(t) * 16;
         while (!stop.load(std::memory_order_relaxed)) {
            TStorage::EnterStat(s, nullptr);
            s = (s >= 4096) ? 64 : (s + 17);
         }
      });
   }

   size_t size = base;
   for (int i = 0; i < 10000; ++i) {
      size += 4096;
      TStorage::EnterStat(size, nullptr);
      EXPECT_GE(TStorage::GetMaxBlockSize(), size);
   }

   stop.store(true, std::memory_order_relaxed);
   for (auto &w : workers)
      w.join();

   EXPECT_GE(TStorage::GetMaxBlockSize(), size);

   // Smaller values must not lower the recorded maximum.
   const size_t peak = TStorage::GetMaxBlockSize();
   TStorage::UpdateMaxBlockSize(64);
   EXPECT_EQ(TStorage::GetMaxBlockSize(), peak);
}
