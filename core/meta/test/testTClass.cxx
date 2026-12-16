#include "TClass.h"
#include "TError.h"
#include "THashTable.h"
#include "TInterpreter.h"
#include "TROOT.h"
#include "TStreamerElement.h"
#include "TStreamerInfo.h"
#include "TVirtualArray.h"
#include "TVirtualMutex.h"
#include "ROOT/TestSupport.hxx"
#include "Math/GenVector/LorentzVector.h"
#include "Math/GenVector/PtEtaPhiM4D.h"
#include "Math/GenVector/PtEtaPhiE4D.h"

#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace {
std::string gMissingOffsetError;

void CaptureMissingOffsetError(int level, Bool_t abort, const char *location, const char *msg)
{
   if (level == kError && msg && std::string(msg).find("reserved as kMissing") != std::string::npos) {
      gMissingOffsetError = msg;
      return;
   }
   DefaultErrorHandler(level, abort, location, msg);
}

std::string gCompileError;

void CaptureCompileError(int level, Bool_t abort, const char *location, const char *msg)
{
   if (level == kError && location && std::string(location).find("Compile") != std::string::npos) {
      gCompileError = msg;
      return;
   }
   // The uncompiled copy used by the test has no alignment information.
   if (level == kError && location && std::string(location).find("ComputeSize") != std::string::npos)
      return;
   DefaultErrorHandler(level, abort, location, msg);
}
} // namespace

TEST(TClass, CachedLayoutDoesNotTakeInterpreterLock)
{
   ROOT::EnableThreadSafety();
   ASSERT_TRUE(gInterpreter->Declare("struct TClassAlignmentLockTest { alignas(128) char value; };"));

   auto checkWithoutInterpreterLock = [](TClass *cl, Long64_t expectedSize, size_t expectedAlignment) {
      ASSERT_EQ(cl->Size(), expectedSize);
      ASSERT_EQ(cl->GetClassAlignment(), expectedAlignment);

      std::atomic<bool> lockHeld{false};
      std::atomic<bool> releaseLock{false};
      std::thread lockThread([&] {
         gInterpreterMutex->Lock();
         lockHeld.store(true, std::memory_order_release);
         while (!releaseLock.load(std::memory_order_acquire))
            std::this_thread::yield();
         gInterpreterMutex->UnLock();
      });
      while (!lockHeld.load(std::memory_order_acquire))
         std::this_thread::yield();

      std::mutex completionMutex;
      std::condition_variable completionCondition;
      bool completed = false;
      Long64_t size = 0;
      size_t alignment = 0;
      std::thread queryThread([&] {
         size = cl->Size();
         alignment = cl->GetClassAlignment();
         {
            std::lock_guard<std::mutex> lock(completionMutex);
            completed = true;
         }
         completionCondition.notify_one();
      });

      std::unique_lock<std::mutex> lock(completionMutex);
      const bool returnedWithoutInterpreterLock =
         completionCondition.wait_for(lock, std::chrono::seconds(1), [&] { return completed; });
      lock.unlock();
      releaseLock.store(true, std::memory_order_release);
      lockThread.join();
      queryThread.join();

      EXPECT_TRUE(returnedWithoutInterpreterLock);
      EXPECT_EQ(size, expectedSize);
      EXPECT_EQ(alignment, expectedAlignment);
   };

   auto interpreted = TClass::GetClass("TClassAlignmentLockTest");
   ASSERT_NE(interpreted, nullptr);
   checkWithoutInterpreterLock(interpreted, 128, 128u);

   TClass emulated("TClassEmulatedLayoutLockTest", 1, TClass::kEmulated, true);
   ASSERT_NE(nullptr, emulated.GetStreamerInfo());
   ASSERT_EQ(emulated.GetState(), TClass::kEmulated);
   auto emulatedSize = emulated.Size();
   auto emulatedAlignment = emulated.GetClassAlignment();
   ASSERT_GE(emulatedSize, 0);
   ASSERT_GT(emulatedAlignment, 0u);
   checkWithoutInterpreterLock(&emulated, emulatedSize, emulatedAlignment);
}

TEST(TClass, StreamerInfoReportsMissingOffsetCollision)
{
   constexpr auto className = "TStreamerInfoMissingOffsetTest";
   const auto paddingSize = TStreamerInfo::kMissing - sizeof(int);
   const auto declaration =
      "struct TStreamerInfoMissingOffsetTest { int start; char padding[" + std::to_string(paddingSize) + "]; "
      "unsigned char fTooMany[200000]; int end; };";
   ASSERT_TRUE(gInterpreter->Declare(declaration.c_str()));

   auto *cl = TClass::GetClass(className);
   ASSERT_NE(cl, nullptr);

   gMissingOffsetError.clear();
   auto previousErrorHandler = SetErrorHandler(CaptureMissingOffsetError);
   auto *info = cl->GetStreamerInfo();
   SetErrorHandler(previousErrorHandler);

   ASSERT_NE(info, nullptr);
   EXPECT_NE(gMissingOffsetError.find("fTooMany"), std::string::npos);
   EXPECT_NE(gMissingOffsetError.find("99999"), std::string::npos);
}

TEST(TClass, StreamerInfoCompileSkipsElementWithMissingOffset)
{
   ASSERT_TRUE(gInterpreter->Declare("struct TStreamerInfoCompileMissingOffsetTest { int a; int b; int c; };"));
   auto *cl = TClass::GetClass("TStreamerInfoCompileMissingOffsetTest");
   ASSERT_NE(cl, nullptr);
   auto *current = static_cast<TStreamerInfo *>(cl->GetStreamerInfo());
   ASSERT_NE(current, nullptr);

   // Make an uncompiled copy whose 'b' has the offset kMissing but a valid in-memory type.
   std::unique_ptr<TStreamerInfo> info(static_cast<TStreamerInfo *>(current->Clone()));
   info->SetClass(cl);
   ASSERT_EQ(info->GetNelement(), 3);
   for (Int_t i = 0; i < info->GetNelement(); ++i) {
      info->GetElement(i)->SetOffset(current->GetElement(i)->GetOffset());
      info->GetElement(i)->SetNewType(current->GetElement(i)->GetNewType());
   }
   info->GetElement(1)->SetOffset(TStreamerInfo::kMissing);

   gCompileError.clear();
   auto previousErrorHandler = SetErrorHandler(CaptureCompileError);
   info->Compile();
   SetErrorHandler(previousErrorHandler);

   EXPECT_NE(gCompileError.find("kMissing"), std::string::npos) << gCompileError;
   bool found = false;
   for (Int_t i = 0; i < info->GetNdata(); ++i) {
      if (info->GetElem(i) == info->GetElement(1)) {
         found = true;
         EXPECT_EQ(info->GetType(i), TStreamerInfo::kSkip + TStreamerInfo::kInt);
      }
   }
   EXPECT_TRUE(found);
}

TEST(TClass, DictCheck)
{
   gInterpreter->ProcessLine(".L stlDictCheck.h+");
   auto c = TClass::GetClass("B");

   THashTable classesWithoutDictionary;
   c->GetMissingDictionaries(classesWithoutDictionary, /*recursive*/ true);

   std::string errMsg("Missing dictionary for ");

   for (auto item : classesWithoutDictionary) {
      auto const cl = static_cast<TClass*>(item);
      errMsg += cl->GetName();
      errMsg += ", ";
   }

   EXPECT_STREQ(errMsg.c_str(), "Missing dictionary for C, ") << errMsg;
}

TEST(TClass, TypeNameDouble32)
{
   TClass *clLV32 = TClass::GetClass("ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<Double32_t> >");
   ASSERT_NE(clLV32, nullptr);
   EXPECT_EQ(strstr(clLV32->GetName(), "double"), nullptr);

   TClass *clTypeID32 = TClass::GetClass(typeid(ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<double> >));
   EXPECT_EQ(clLV32, clTypeID32) << "Only LV<Double32_t> should have been registered; typeid lookup should find it.";

   TClass *clLVd = TClass::GetClass("ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<double> >");
   ASSERT_NE(clLVd, nullptr);
   EXPECT_EQ(strstr(clLVd->GetName(), "Double32_t"), nullptr);
   EXPECT_NE(clLVd, clLV32);

   TClass *clTypeIDd = TClass::GetClass(typeid(ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<double> >));
   EXPECT_EQ(clLVd, clTypeIDd) << "LV<double> should have priority; typeid lookup should find it.";
}


TEST(TClass, TypeNameDouble)
{
   TClass *clLVd = TClass::GetClass("ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiE4D<double> >");
   ASSERT_NE(clLVd, nullptr);
   EXPECT_NE(strstr(clLVd->GetName(), "double"), nullptr);

   TClass *clTypeIDd = TClass::GetClass(typeid(ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiE4D<double> >));
   EXPECT_EQ(clLVd, clTypeIDd) << "Only LV<Double32_t> should have been registered; typeid lookup should find it.";

   TClass *clLV32 = TClass::GetClass("ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiE4D<Double32_t> >");
   ASSERT_NE(clLV32, nullptr);
   EXPECT_NE(strstr(clLV32->GetName(), "Double32_t"), nullptr);
   EXPECT_NE(clLV32, clLVd);

   // <double> should not be overwritten by <Double32_t>.
   TClass *clTypeID32 = TClass::GetClass(typeid(ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiE4D<double> >));
   EXPECT_EQ(clLVd, clTypeID32) << "LV<double> should have priority; typeid lookup should find it.";
}

// https://github.com/root-project/root/issues/18643
TEST(TClass, BuildRealData)
{
   TClass::GetClass("TClass")->BuildRealData();
}

// https://github.com/root-project/root/issues/18654
TEST(TClass, ConsistentSTLLookup)
{
   // The lookup via normalised shortened name yielded a different class
   // than lookup via typeid. This lead to crashes in cppyy.
   auto first = TClass::GetClass("unordered_map<string,char>", true, true);
   std::unordered_map<std::string, char> map;
   auto second = first->GetActualClass(&map);
   EXPECT_EQ(first, second);
}

TEST(TClass, CollectionSizeof)
{
   // https://its.cern.ch/jira/browse/ROOT-9889
   EXPECT_EQ(sizeof(std::deque<short>), TClass::GetClass("std::deque<short>")->GetClassSize());
   EXPECT_EQ(sizeof(std::deque<unsigned short>), TClass::GetClass("std::deque<unsigned short>")->GetClassSize());
   EXPECT_EQ(sizeof(std::deque<int>), TClass::GetClass("std::deque<int>")->GetClassSize());
   EXPECT_EQ(sizeof(std::deque<unsigned int>), TClass::GetClass("std::deque<unsigned int>")->GetClassSize());
   EXPECT_EQ(sizeof(std::deque<long>), TClass::GetClass("std::deque<long>")->GetClassSize());
   EXPECT_EQ(sizeof(std::deque<unsigned long>), TClass::GetClass("std::deque<unsigned long>")->GetClassSize());
}

TEST(TClass, InterpreterSizeAbove32Bits)
{
   if (sizeof(void *) < 8)
      GTEST_SKIP() << "Requires a 64-bit platform";

   ASSERT_TRUE(gInterpreter->Declare("struct TClassSizeAbove2GB { char fData[0xC0000000ll]; };"
                                     "struct TClassSizeAbove4GB { char fData[0x100000008ll]; };"));

   auto c2 = TClass::GetClass("TClassSizeAbove2GB");
   ASSERT_NE(c2, nullptr);
   EXPECT_EQ(c2->Size(), 0xC0000000ll);

   auto c4 = TClass::GetClass("TClassSizeAbove4GB");
   ASSERT_NE(c4, nullptr);
   EXPECT_EQ(c4->Size(), 0x100000008ll);
}

TEST(TVirtualArray, SetSizeRejectsTooLarge)
{
   TVirtualArray arr(nullptr, 1);
   const auto tooLarge = static_cast<ULong64_t>(std::numeric_limits<Long64_t>::max()) + 1;
   ROOT_EXPECT_ERROR_PARTIAL(arr.SetSize(tooLarge), "TVirtualArray", "exceeds the maximum supported size");
   EXPECT_EQ(arr.fSize, 1u);
   EXPECT_EQ(arr.fCapacity, 1u);

   arr.SetSize(3);
   EXPECT_EQ(arr.fSize, 3u);
}

TEST(TClass, ReSubstTemplateArg)
{
   // #18811
   gInterpreter->Declare("template <typename T> struct S {};"
                         "template <typename T1, typename T2> struct Two { using value_type = S<T2>; };"
                         "template <typename T> struct One { Two<int, int>::value_type *t; };");

   auto c = TClass::GetClass("One<std::string>");
   c->BuildRealData();
}

// This is a test case for an issue that arises when template names are not desugared
// (specifically when default template arguments are involved).
// In this case, __pool will not be fully qualified (it will be missing the
// `test__gnu_cxx` prefix). We need to desugar it before fully qualifying the template names.
TEST(TClass, TemplateTemplate)
{
   gInterpreter->ProcessLine(R"(
      namespace test__gnu_cxx {
         // This can be any template type, given we change the template parameters
         // for __common_pool_policy
         template<typename T>
         class __pool {};

         template<template<typename> class _PoolTp>
         struct __common_pool_policy {};
         template<typename _Poolp = __common_pool_policy<__pool> >
         class __mt_alloc {};
      }

      namespace double32t_test__gnu_cxx {
         template<typename T>
         class __pool {};

         template<template<typename> class _PoolTp, typename T>
         struct __common_pool_policy {};
         template<typename _Poolp = __common_pool_policy<__pool, Double32_t> >
         class __mt_alloc {};
      }

      namespace test_LHCb {
         template <typename ALLOC = test__gnu_cxx::__mt_alloc<>>
         struct FastAllocVector {};

         template <typename ALLOC = double32t_test__gnu_cxx::__mt_alloc<>>
         struct FastAllocVectorDouble32 {};
      }
   )");

   TClass *fastAllocVecClass = TClass::GetClass("test_LHCb::FastAllocVector<>");
   ASSERT_NE(fastAllocVecClass, nullptr);
   EXPECT_NE(strstr(fastAllocVecClass->GetName(), "test__gnu_cxx::__pool"), nullptr);
   // EXPECT_EQ(strcmp(fastAllocVecClass->GetName(),
   //                  "test_LHCb::FastAllocVector<test__gnu_cxx::__mt_alloc<test__gnu_cxx::__common_"
   //                  "pool_policy<test__gnu_cxx::__pool> > >"),
   //           0);

   TClass *fastAllocVecD32Class = TClass::GetClass("test_LHCb::FastAllocVectorDouble32<>");
   ASSERT_NE(fastAllocVecD32Class, nullptr);
   EXPECT_NE(strstr(fastAllocVecD32Class->GetName(), "double32t_test__gnu_cxx::__pool"), nullptr);
   // EXPECT_EQ(strcmp(fastAllocVecD32Class->GetName(),
   //                  "test_LHCb::FastAllocVectorDouble32<double32t_test__gnu_cxx::__mt_alloc<double32t_test_"
   //                  "_gnu_cxx::__common_pool_policy<double32t_test__gnu_cxx::__pool,Double32_t> > >"),
   //           0);
}

// ROOT-10728
TEST(TClass, CanSplitWithBaseWithCustomStreamer)
{
   gInterpreter->Declare("class CanSplitWithBaseWithCustomStreamer : public TH1D {\n"
                         "int a = 0;\n"
                         "ClassDef(CanSplitWithBaseWithCustomStreamer, 1)};");

   auto c = TClass::GetClass("CanSplitWithBaseWithCustomStreamer");
   EXPECT_FALSE(c->CanSplit());
}
