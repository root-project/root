#include <RooDataSet.h>
#include <RooLinkedList.h>
#include <RooRealVar.h>

#include <TObjString.h>

#include <gtest/gtest.h>

#include <iostream>
#include <sstream>

// Covers https://github.com/root-project/root/issues/20904
TEST(RooLinkedList, InitializeHashTableForNonEmptyLinkedList)
{
   const int max_n = 100;

   for (int n = 1; n < max_n; ++n) {

      RooLinkedList dataList;

      for (int i = 0; i < n; ++i) {
         auto d = new RooDataSet{"dataset_" + std::to_string(i), "", {}};

         if (dataList.size() > 50 && dataList.getHashTableSize() == 0) {
            dataList.setHashTableSize(200);
         }
         dataList.Add(d);
      }

      auto found = dataList.FindObject("dataset_0");

      ASSERT_TRUE(found) << "dataset retrieval failed with " << n << " datasets";

      dataList.Delete();
   }
}

// Basic operations, with and without hash table. With more than 9 RooAbsArgs,
// the lookup by name goes through the RooNameReg name pointers.
TEST(RooLinkedList, Basics)
{
   for (int hashThresh : {0, 2}) {
      std::vector<std::unique_ptr<RooRealVar>> vars;
      RooLinkedList list{hashThresh};
      for (int i = 0; i < 12; ++i) {
         vars.emplace_back(std::make_unique<RooRealVar>(("x" + std::to_string(i)).c_str(), "", 0.));
         list.Add(vars.back().get());
      }
      EXPECT_EQ(list.getHashTableSize() > 0, hashThresh > 0);

      EXPECT_EQ(list.GetSize(), 12);
      EXPECT_EQ(list.First(), vars[0].get());
      EXPECT_EQ(list.At(3), vars[3].get());
      EXPECT_EQ(list.At(12), nullptr);
      EXPECT_EQ(list.find("x5"), vars[5].get());
      EXPECT_EQ(list.FindObject("x11"), vars[11].get());
      EXPECT_EQ(list.find("y"), nullptr);
      EXPECT_EQ(list.FindObject(vars[2].get()), vars[2].get());
      EXPECT_EQ(list.IndexOf("x7"), 7);
      EXPECT_EQ(list.IndexOf(vars[8].get()), 8);

      EXPECT_TRUE(list.Remove(vars[0].get()));
      EXPECT_FALSE(list.Remove(vars[0].get()));
      EXPECT_EQ(list.GetSize(), 11);
      EXPECT_EQ(list.At(0), vars[1].get());
      EXPECT_EQ(list.find("x0"), nullptr);

      RooRealVar y{"y", "", 0.};
      EXPECT_TRUE(list.Replace(vars[4].get(), &y));
      EXPECT_EQ(list.find("y"), &y);
      EXPECT_EQ(list.find("x4"), nullptr);
      EXPECT_EQ(list.IndexOf(&y), 3);

      vars[5]->SetName("z5");
      EXPECT_EQ(list.find("z5"), vars[5].get());

      RooLinkedList copy{list};
      EXPECT_EQ(copy.GetSize(), 11);
      EXPECT_EQ(copy.At(3), &y);
      EXPECT_EQ(copy.find("x9"), vars[9].get());
   }
}

// Iteration in both directions, also while elements are appended, and sorting.
TEST(RooLinkedList, IterateAndSort)
{
   TObjString a{"a"};
   TObjString b{"b"};
   TObjString c{"c"};
   TObjString d{"d"};
   RooLinkedList list;
   for (TObjString *s : {&b, &c, &a})
      list.Add(s);

   auto contents = [](auto begin, auto end) {
      std::string out;
      for (auto it = begin; it != end; ++it)
         out += static_cast<TObjString *>(*it)->GetString();
      return out;
   };

   EXPECT_EQ(contents(list.rbegin(), list.rend()), "acb");

   std::string visited;
   for (TObject *obj : list) {
      visited += static_cast<TObjString *>(obj)->GetString();
      if (obj == &a)
         list.Add(&d);
   }
   EXPECT_EQ(visited, "bcad");

   std::unique_ptr<TIterator> iter{list.MakeIterator(false)};
   EXPECT_EQ(iter->Next(), &d);
   EXPECT_EQ(iter->Next(), &a);
   iter->Reset();
   EXPECT_EQ(iter->Next(), &d);

   list.Sort();
   EXPECT_EQ(contents(list.begin(), list.end()), "abcd");
   list.Sort(false);
   EXPECT_EQ(contents(list.begin(), list.end()), "dcba");
}

// Next() continues with the right element when elements are removed while iterating.
TEST(RooLinkedList, RemoveWhileIterating)
{
   TObjString a{"a"};
   TObjString b{"b"};
   TObjString c{"c"};
   TObjString d{"d"};
   auto fill = [&](RooLinkedList &list) {
      for (TObjString *s : {&a, &b, &c, &d})
         list.Add(s);
   };

   // Remove the element that was just returned
   for (bool forward : {true, false}) {
      RooLinkedList list;
      fill(list);
      std::unique_ptr<TIterator> iter{list.MakeIterator(forward)};
      std::string visited;
      while (TObject *obj = iter->Next()) {
         visited += static_cast<TObjString *>(obj)->GetString();
         list.Remove(obj);
      }
      EXPECT_EQ(visited, forward ? "abcd" : "dcba");
      EXPECT_TRUE(list.empty());
   }

   // Remove the next element, then an earlier one
   RooLinkedList list;
   fill(list);
   std::unique_ptr<TIterator> iter{list.MakeIterator()};
   EXPECT_EQ(iter->Next(), &a);
   list.Remove(&b);
   EXPECT_EQ(iter->Next(), &c);
   list.Remove(&a);
   EXPECT_EQ(iter->Next(), &d);
   EXPECT_EQ(iter->Next(), nullptr);
}
