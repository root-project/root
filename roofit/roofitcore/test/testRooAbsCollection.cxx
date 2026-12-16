// Tests for the RooAbsCollection and derived classes
// Authors: Stephan Hageboeck, CERN  05/2020
#include <RooArgList.h>
#include <RooArgSet.h>
#include <RooCategory.h>
#include <RooConstVar.h>
#include <RooHelpers.h>
#include <RooLinearVar.h>
#include <RooNumber.h>
#include <RooRealVar.h>

#include <gtest/gtest.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

/// ROOT-10845 IsOnHeap() always returned false.
TEST(RooArgSet, IsOnHeap) {
  auto setp = new RooArgSet();
  EXPECT_TRUE(setp->IsOnHeap());

  RooArgSet setStack;
  EXPECT_FALSE(setStack.IsOnHeap());
}

TEST(RooArgSet_List, VariadicTemplateConstructor) {
  RooRealVar x("x", "x", 0.);
  RooRealVar y("y", "y", 0.);
  RooRealVar z("z", "z", 0.);

  RooArgSet theSet(x, "Hallo");
  EXPECT_EQ(theSet.size(), 1);
  EXPECT_STREQ(theSet.GetName(), "Hallo");

  RooArgSet theSet2(x, y, "Hallo2");
  EXPECT_EQ(theSet2.size(), 2);
  EXPECT_STREQ(theSet2.GetName(), "Hallo2");

  RooArgSet theSet3(x, y, z, "Hallo3");
  EXPECT_EQ(theSet3.size(), 3);
  EXPECT_STREQ(theSet3.GetName(), "Hallo3");


  RooArgList theList(x, "Hallo");
  EXPECT_EQ(theList.size(), 1);
  EXPECT_STREQ(theList.GetName(), "Hallo");

  RooArgList theList2(x, y, "Hallo2");
  EXPECT_EQ(theList2.size(), 2);
  EXPECT_STREQ(theList2.GetName(), "Hallo2");

  RooArgList theList3(x, y, z, "Hallo3");
  EXPECT_EQ(theList3.size(), 3);
  EXPECT_STREQ(theList3.GetName(), "Hallo3");

}

TEST(RooArgSet, SubscriptOperator) {
  RooRealVar x("x", "x", 0.);
  RooRealVar y("y", "y", 0.);
  RooArgSet theSet(x, y);

  EXPECT_EQ(theSet[0], &x);
  EXPECT_EQ(theSet[1], &y);

  const RooAbsArg& xRef = theSet["x"];
  const RooAbsArg& yRef = theSet["y"];
  EXPECT_EQ(&xRef, static_cast<RooAbsArg*>(&x));
  EXPECT_EQ(&yRef, static_cast<RooAbsArg*>(&y));

  // Silence error to come next:
  RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::InputArguments);
  EXPECT_THROW(theSet[nullptr], std::invalid_argument);
}

TEST(RooArgSet, FromVector) {
  std::vector<RooRealVar> vars;
  vars.emplace_back("x", "x", 0.);
  vars.emplace_back("y", "y", 0.);

  RooArgSet theSet(vars.begin(), vars.end(), "Hallo");
  EXPECT_EQ(theSet.size(), 2);
  EXPECT_STREQ(theSet.GetName(), "Hallo");
}

TEST(RooArgSet, InsertAndDeduplicate) {
  RooArgList list;
  RooArgList list2;
  for (unsigned int i = 0; i < 4; ++i) {
    char name[] = {char('a'+i), '\0'};
    list.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
  }
  for (unsigned int i = 0; i < 5; ++i) {
    char name[] = {char('a'+i), '\0'};
    list2.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
    name[0] = char('a'+ 4 - i);
    list2.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
  }

  // Silence deduplication error messages
  RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::InputArguments);

  RooArgSet set{list};
  EXPECT_EQ(set.size(), list.size());

  RooArgSet set2{list2};
  EXPECT_EQ(set2.size(), list2.size()/2);

  RooArgSet set3{list};
  set3.add(list2);
  EXPECT_EQ(set3.size(), set.size() + 1);
  EXPECT_EQ(set3[set3.size()-1], & list2[1]);

  RooArgSet set4{list, list2};
  EXPECT_EQ(set4.size(), set.size() + 1);
}

TEST(RooArgSet, HashAssistedFind) {
  RooArgList list;
  RooArgList list2;
  for (unsigned int i = 0; i < 4; ++i) {
    char name[] = {char('a'+i), '\0'};
    list.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
  }
  for (unsigned int i = 0; i < 5; ++i) {
    char name[] = {char('a'+i), '\0'};
    list2.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
    name[0] = char('a'+ 4 - i);
    list2.addOwned(std::make_unique<RooRealVar>(name, name, 0.));
  }

  // Silence deduplication error messages
  RooHelpers::HijackMessageStream hijack(RooFit::ERROR, RooFit::InputArguments);

  RooArgSet set{list};
  set.useHashMapForFind(true);
  EXPECT_FALSE(set.add(RooRealVar("a", "a", 0)));
  EXPECT_EQ(set.size(), list.size());

  set.add(list2);
  EXPECT_EQ(set.size(), 5);

  // Renaming would invalidate the old hash map. Test that it gets regenerated correctly:
  list[0].SetName("a'");
  EXPECT_EQ(set.find("a"), nullptr);
  EXPECT_EQ(set.find("a'"), & list[0]);
}

// Previously in: roottest/root/roofitstats/read_scientific_notation.py
TEST(RooArgSet, TextFileIO)
{
   const double xVal = 1000000;
   const double xMin = 10000;
   const double xMax = 1000000;

   std::stringstream ss;
   {
      RooRealVar x{"x", "x", xVal, xMin, xMax};
      RooArgSet aset{x};

      aset.writeToStream(ss, false);
   }

   std::istringstream iss{ss.str()};

   RooRealVar x{"x", "x", 10, 1, 100};
   RooArgSet aset{x};
   aset.readFromStream(iss, false, nullptr, nullptr);

   // Test that both value and range have been updated correctly:
   EXPECT_EQ(x.getVal(), xVal);
   EXPECT_EQ(x.getMin(), xMin);
   EXPECT_EQ(x.getMax(), xMax);
}

// printLatex() dropped the last elements if their number was not a multiple
// of the number of columns.
TEST(RooArgSet, PrintLatexIncompleteLastRow)
{
   RooRealVar par0{"par0", "par0", 0.};
   RooRealVar par1{"par1", "par1", 1.};
   RooRealVar par2{"par2", "par2", 2.};
   RooRealVar par3{"par3", "par3", 3.};
   RooRealVar par4{"par4", "par4", 4.};
   RooArgSet set{par0, par1, par2, par3, par4};

   std::stringstream ss;
   set.printLatex(ss, 2);
   const std::string latex = ss.str();

   for (auto *arg : set) {
      EXPECT_NE(latex.find(arg->GetName()), std::string::npos) << arg->GetName() << " is missing in:\n" << latex;
   }
}

TEST(RooAbsCollection, GetAndSetRealValues)
{
   RooRealVar x{"x", "x", 1.0, -10., 10.};
   RooRealVar y{"y", "y", 2.0, -10., 10.};
   RooConstVar c{"c", "c", 3.0};
   RooArgList list{x, y};

   std::vector<double> values(2);
   list.getRealValues(values);
   EXPECT_EQ(values, (std::vector<double>{1.0, 2.0}));

   list.setRealValues(std::vector<double>{3.0, 4.0});
   EXPECT_EQ(x.getVal(), 3.0);
   EXPECT_EQ(y.getVal(), 4.0);

   std::vector<double> tooFew(1);
   EXPECT_THROW(list.getRealValues(tooFew), std::invalid_argument);
   EXPECT_THROW(list.setRealValues(tooFew), std::invalid_argument);

   // Getting works for any RooAbsReal, setting only for RooAbsRealLValues
   RooArgList listWithConst{x, c};
   listWithConst.getRealValues(values);
   EXPECT_EQ(values, (std::vector<double>{3.0, 3.0}));
   EXPECT_THROW(listWithConst.setRealValues(std::vector<double>{5.0, 6.0}), std::invalid_argument);
   EXPECT_EQ(x.getVal(), 3.0);

   RooCategory cat{"cat", "cat", {{"a", 0}, {"b", 1}}};
   EXPECT_THROW(RooArgList(x, cat).getRealValues(values), std::invalid_argument);

   // Other lvalues than RooRealVar can be set too: lin = 2 * x + 3
   RooConstVar slope{"slope", "slope", 2.0};
   RooLinearVar lin{"lin", "lin", x, slope, c};
   RooArgList{lin}.setRealValues(std::vector<double>{7.0});
   EXPECT_EQ(x.getVal(), 2.0);

   RooArgList empty;
   std::vector<double> noValues;
   EXPECT_NO_THROW(empty.getRealValues(noValues));
   EXPECT_NO_THROW(empty.setRealValues(noValues));
   EXPECT_THROW(empty.setRealValues(values), std::invalid_argument);
}

// If one value can't be set, all elements must get their previous values back.
TEST(RooAbsCollection, SetRealValuesOutOfRange)
{
   RooRealVar x{"x", "x", 1.0, -10., 10.};
   RooRealVar y{"y", "y", 2.0, -10., 10.};
   RooArgSet set{x, y};

   EXPECT_THROW(set.setRealValues(std::vector<double>{5.0, 20.0}), std::invalid_argument);
   EXPECT_EQ(x.getVal(), 1.0);
   EXPECT_EQ(y.getVal(), 2.0);

   // Also an element that is in the list twice
   RooArgList twice;
   twice.add(x);
   twice.add(x);
   EXPECT_THROW(twice.setRealValues(std::vector<double>{5.0, 20.0}), std::invalid_argument);
   EXPECT_EQ(x.getVal(), 1.0);

   // An element that was out of range before can't be restored, but the
   // others are. assign() doesn't check the range.
   RooRealVar z{"z", "z", 0.5, 0.0, 1.0};
   RooRealVar zOutOfRange{"z", "z", 3.0, 0.0, 10.0};
   RooArgSet{z}.assign(RooArgSet{zOutOfRange});
   ASSERT_EQ(z.getVal(), 3.0);
   EXPECT_THROW(RooArgList(z, x, y).setRealValues(std::vector<double>{0.5, 5.0, 20.0}), std::invalid_argument);
   EXPECT_EQ(z.getVal(), 0.5);
   EXPECT_EQ(x.getVal(), 1.0);
   EXPECT_EQ(y.getVal(), 2.0);
}

TEST(RooAbsCollection, GetRanges)
{
   RooRealVar x{"x", "x", 1.0, -10., 10.};
   x.setRange("narrow", -1., 1.);
   RooRealVar y{"y", "y", 2.0, -RooNumber::infinity(), RooNumber::infinity()};
   RooArgList list{x, y};

   std::vector<double> lower(2);
   std::vector<double> upper(2);
   list.getRanges(lower, upper);
   EXPECT_EQ(lower, (std::vector<double>{-10., -RooNumber::infinity()}));
   EXPECT_EQ(upper, (std::vector<double>{10., RooNumber::infinity()}));

   std::vector<double> lowerX(1);
   std::vector<double> upperX(1);
   RooArgList{x}.getRanges(lowerX, upperX, "narrow");
   EXPECT_EQ(lowerX[0], -1.);
   EXPECT_EQ(upperX[0], 1.);

   // An element without a range of that name reports its default range
   list.getRanges(lower, upper, "narrow");
   EXPECT_EQ(lower, (std::vector<double>{-1., -RooNumber::infinity()}));
   EXPECT_EQ(upper, (std::vector<double>{1., RooNumber::infinity()}));

   EXPECT_THROW(list.getRanges(lowerX, upper), std::invalid_argument);
   EXPECT_THROW(list.getRanges(lower, upperX), std::invalid_argument);
   std::vector<double> noValues;
   EXPECT_NO_THROW(RooArgList{}.getRanges(noValues, noValues));
   RooConstVar c{"c", "c", 3.0};
   EXPECT_THROW(RooArgList(x, c).getRanges(lower, upper), std::invalid_argument);
}
