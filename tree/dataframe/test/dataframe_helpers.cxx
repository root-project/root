#include "ROOT/TestSupport.hxx"
#include <ROOT/RDataFrame.hxx>
#include <ROOT/RDFHelpers.hxx>
#include <ROOT/RVec.hxx>
#include <ROOT/RDFHelpers.hxx>
#include <ROOT/RResultHandle.hxx>
#include <TSystem.h>
#include <RConfigure.h>

#include <algorithm>
#include <deque>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include <TFile.h>
#include <TTree.h>

using namespace ROOT;
using namespace ROOT::RDF;
using namespace ROOT::VecOps;

struct TrueFunctor {
   bool operator()() const { return true; }
};

bool trueFunction()
{
   return true;
}

TEST(RDFHelpers, Not)
{
   // Not(lambda)
   auto l = []() { return true; };
   EXPECT_EQ(Not(l)(), !l());
   // Not(functor)
   TrueFunctor t;
   auto falseFunctor = Not(t);
   EXPECT_EQ(falseFunctor(), false);
   EXPECT_EQ(Not(TrueFunctor())(), false);
   // Not(freeFunction)
   EXPECT_EQ(Not(trueFunction)(), false);

   // Not+RDF
   EXPECT_EQ(1u, *RDataFrame(1).Filter(Not(Not(l))).Count());
}

TEST(RDFHelpers, PassAsVec)
{
   auto One = [] { return 1; };
   auto df = RDataFrame(1).Define("one", One).Define("_1", One);

   auto TwoOnes = [](const std::vector<int> &v) { return v.size() == 2 && v[0] == 1 && v[1] == 1; };
   EXPECT_EQ(1u, *df.Filter(PassAsVec<2, int>(TwoOnes), {"one", "_1"}).Count());
   auto TwoOnesRVec = [](const RVec<int> &v) { return v.size() == 2 && All(v == 1); };
   EXPECT_EQ(1u, *df.Filter(PassAsVec<2, int>(TwoOnesRVec), {"one", "_1"}).Count());
   auto TwoOnesDeque = [](const std::deque<int> &v) { return v.size() == 2 && v[0] == 1 && v[1] == 1; };
   EXPECT_EQ(1u, *df.Filter(PassAsVec<2, int>(TwoOnesDeque), {"one", "_1"}).Count());
}

// this tests https://github.com/root-project/root/issues/8276
TEST(RDFHelpers, ReturnPassAsVec)
{
   auto returnPassAsVecLambda = [] {
      double f = 42;
      auto fn = [f](std::vector<int>) { return f; };
      return PassAsVec<1, int>(fn);
   };
   auto fn = returnPassAsVecLambda();
   EXPECT_EQ(fn(0), 42.);
}

class SaveGraphTestHelper {
private:
   RDataFrame rd1;

   bool hasLoopRun = false;

   RResultPtr<double> branch1_1;
   RResultPtr<unsigned long long> branch1_2;
   RResultPtr<double> branch2_1;
   RResultPtr<unsigned long long> branch2_2;

public:
   SaveGraphTestHelper() : rd1(8)
   {
      auto root = rd1.Define("Root_def1", []() { return 1; })
                     .Filter([](int b1) { return b1 < 2; }, {"Root_def1"})
                     .Define("Root_def2", []() { return 1; });

      auto branch1 = root.Define("Branch_1_def", []() { return 1; }); // hanging
      auto branch2 = root.Define("Branch_2_def", []() { return 1; }); // hanging

      branch1_1 = branch1.Filter([](int b1) { return b1 < 2; }, {"Branch_1_def"})
                     .Define("Branch_1_1_def", []() { return 1; })
                     .Filter("1 == Branch_1_1_def % 2")
                     .Mean("Branch_1_1_def"); // complete

      branch1_2 = branch1.Define("Branch_1_2_def", []() { return 1; })
                     .Filter([](int b1) { return b1 < 2; }, {"Branch_1_2_def"})
                     .Count(); // complete

      branch2_1 = branch2.Filter([](int b1) { return b1 < 2; }, {"Branch_2_def"})
                     .Define("Branch_2_1_def", []() { return 1; })
                     .Define("Branch_2_2_def", []() { return 1; })
                     .Filter("1 == Branch_2_1_def % 2")
                     .Max("Branch_2_1_def");

      branch2_2 = branch2.Count();
   }

   void RunLoop()
   {
      hasLoopRun = true;
      *branch2_2;
   }

   std::string GetRepresentationFromRoot() { return SaveGraph(rd1); }

   std::string GetRealRepresentationFromRoot()
   {
      return std::string("digraph {\n\t7 [label=\"Count") + (hasLoopRun ? "\\n(already run)" : "") +
             "\", style=\"filled\", fillcolor=\"" + (hasLoopRun ? "#e6e5e6" : "#e47c7e") +
             "\", shape=\"box\"];\n"
             "\t3 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t4 [label=\"Define\\nBranch_1_2_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t5 [label=\"Define\\nBranch_1_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t6 [label=\"Define\\nRoot_def2\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t1 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t2 [label=\"Define\\nRoot_def1\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t0 [label=\"Empty source\\nEntries: 8\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n"
             "\t8 [label=\"Count" +
             (hasLoopRun ? "\\n(already run)" : "") + "\", style=\"filled\", fillcolor=\"" +
             (hasLoopRun ? "#e6e5e6" : "#e47c7e") +
             "\", shape=\"box\"];\n"
             "\t9 [label=\"Define\\nBranch_2_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t13 [label=\"Mean" +
             (hasLoopRun ? "\\n(already run)" : "") + "\", style=\"filled\", fillcolor=\"" +
             (hasLoopRun ? "#e6e5e6" : "#e47c7e") +
             "\", shape=\"box\"];\n"
             "\t11 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t12 [label=\"Define\\nBranch_1_1_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t10 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t18 [label=\"Max" +
             (hasLoopRun ? "\\n(already run)" : "") + "\", style=\"filled\", fillcolor=\"" +
             (hasLoopRun ? "#e6e5e6" : "#e47c7e") +
             "\", shape=\"box\"];\n"
             "\t15 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t16 [label=\"Define\\nBranch_2_2_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t17 [label=\"Define\\nBranch_2_1_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t14 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t3 -> 7;\n"
             "\t4 -> 3;\n"
             "\t5 -> 4;\n"
             "\t6 -> 5;\n"
             "\t1 -> 6;\n"
             "\t2 -> 1;\n"
             "\t0 -> 2;\n"
             "\t9 -> 8;\n"
             "\t6 -> 9;\n"
             "\t11 -> 13;\n"
             "\t12 -> 11;\n"
             "\t10 -> 12;\n"
             "\t5 -> 10;\n"
             "\t15 -> 18;\n"
             "\t16 -> 15;\n"
             "\t17 -> 16;\n"
             "\t14 -> 17;\n"
             "\t9 -> 14;\n}";
   }

   std::string GetRepresentationFromAction() { return SaveGraph(branch1_1); }

   std::string GetRealRepresentationFromAction()
   {
      return std::string("digraph {\n\t8 [label=\"Mean") + (hasLoopRun ? "\\n(already run)" : "") +
             "\", style=\"filled\", fillcolor=\"" + (hasLoopRun ? "#e6e5e6" : "#e47c7e") +
             "\", shape=\"box\"];\n"
             "\t6 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", "
             "shape=\"hexagon\"];\n"
             "\t7 [label=\"Define\\nBranch_1_1_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t3 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t4 [label=\"Define\\nBranch_1_def\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t5 [label=\"Define\\nRoot_def2\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t1 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
             "\t2 [label=\"Define\\nRoot_def1\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
             "\t0 [label=\"Empty source\\nEntries: 8\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n"
             "\t6 -> 8;\n"
             "\t7 -> 6;\n"
             "\t3 -> 7;\n"
             "\t4 -> 3;\n"
             "\t5 -> 4;\n"
             "\t1 -> 5;\n"
             "\t2 -> 1;\n"
             "\t0 -> 2;\n}";
   }
};

TEST(RDFHelpers, SaveGraphFromRoot)
{
   SaveGraphTestHelper helper;
   EXPECT_EQ(helper.GetRepresentationFromRoot(), helper.GetRealRepresentationFromRoot());
}

TEST(RDFHelpers, SaveGraphFromAction)
{
   SaveGraphTestHelper helper;
   EXPECT_EQ(helper.GetRepresentationFromAction(), helper.GetRealRepresentationFromAction());
}

TEST(RDFHelpers, SaveGraphMultipleTimes)
{
   SaveGraphTestHelper helper;
   EXPECT_EQ(helper.GetRepresentationFromRoot(), helper.GetRealRepresentationFromRoot());
   EXPECT_EQ(helper.GetRepresentationFromAction(), helper.GetRealRepresentationFromAction());
   EXPECT_EQ(helper.GetRepresentationFromRoot(), helper.GetRealRepresentationFromRoot());
   EXPECT_EQ(helper.GetRepresentationFromAction(), helper.GetRealRepresentationFromAction());
}

TEST(RDFHelpers, SaveGraphAfterEventLoop)
{
   SaveGraphTestHelper helper;
   helper.RunLoop();
   EXPECT_EQ(helper.GetRepresentationFromRoot(), helper.GetRealRepresentationFromRoot());
   EXPECT_EQ(helper.GetRepresentationFromAction(), helper.GetRealRepresentationFromAction());
}

TEST(RDFHelpers, SaveGraphHistograms)
{
   ROOT::RDataFrame df(10);
   int x = 0;
   auto d1 = df.Define("x", [&x]() { return x++; })
                .Filter([](int n) { return n >= 2; }, {"x"}, "MyFilt")
                .Range(3)
                .Filter([](int n) { return n >= 2; }, {"x"}, "");
   auto h0 = d1.Histo1D<int>({"h1", "h1", 10, 0, 10}, "x");
   auto d2 = df.Define("v0",
                       []() {
                          std::vector<float> v({1, 2, 3});
                          return v;
                       })
                .Define("v1",
                        []() {
                           std::vector<float> v({4, 5, 6});
                           return v;
                        })
                .Define("v2",
                        []() {
                           std::vector<float> v({7, 8, 9});
                           return v;
                        })
                .Define("w", []() { return 3; });
   auto h1 = d2.Histo1D<std::vector<float>, int>("v0", "w");
   auto h2 = d2.Histo2D<std::vector<float>, std::vector<float>, int>({"A", "B", 16, 0, 16, 16, 0, 16}, "v0", "v1", "w");
   auto h3 = d2.Histo3D<std::vector<float>, std::vector<float>, std::vector<float>, int>(
      {"C", "D", 16, 0, 16, 16, 0, 16, 16, 0, 16}, "v0", "v1", "v2", "w");

   auto strOut = SaveGraph(df);

   static const std::string expectedGraph(
      "digraph {\n"
      "\t5 [label=\"TH1D\\nh1\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t4 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
      "\t3 [label=\"Range\", style=\"filled\", fillcolor=\"#9574b4\", shape=\"diamond\"];\n"
      "\t1 [label=\"MyFilt\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
      "\t2 [label=\"Define\\nx\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t0 [label=\"Empty source\\nEntries: 10\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n"
      "\t6 [label=\"TH1D\\nv0_weighted_w\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t7 [label=\"Define\\nw\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t8 [label=\"Define\\nv2\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t9 [label=\"Define\\nv1\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t10 [label=\"Define\\nv0\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t11 [label=\"TH2D\\nA\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t12 [label=\"TH3D\\nC\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t4 -> 5;\n"
      "\t3 -> 4;\n"
      "\t1 -> 3;\n"
      "\t2 -> 1;\n"
      "\t0 -> 2;\n"
      "\t7 -> 6;\n"
      "\t8 -> 7;\n"
      "\t9 -> 8;\n"
      "\t10 -> 9;\n"
      "\t0 -> 10;\n"
      "\t7 -> 11;\n"
      "\t7 -> 12;\n}");

   EXPECT_EQ(expectedGraph, strOut);
}

struct Jet {
   double a, b;
};

struct CustomFiller {

   TH2D h{"", "", 10, 0, 10, 10, 0, 10};

   void Fill(const Jet &j) { h.Fill(j.a, j.b); }

   void Merge(const std::vector<CustomFiller *> &)
   {
      // unused, single-thread test
   }
};

TEST(RDFHelpers, CustomObjects)
{
   auto df = ROOT::RDataFrame(10);
   auto res = df.Define("Jet", [] { return Jet{1., 2.}; }).Fill<Jet>(CustomFiller{}, {"Jet"});

   int x = 0;
   auto d1 = df.Define("x", [&x]() { return x++; })
                .Filter([](int n) { return n >= 2; }, {"x"}, "MyFilt")
                .Range(3)
                .Filter([](int n) { return n >= 2; }, {"x"}, "");
   auto h0 = d1.Histo1D<int>({"h1", "h1", 10, 0, 10}, "x");

   auto d2 = df.Define("v0", []() { return 1; }).Define("w", []() { return 2; });
   auto h1 = d2.Histo1D<int, int>("v0", "w");

   auto strOut = SaveGraph(df);

   static const std::string expectedGraph(
      "digraph {\n"
      "\t1 [label=\"Fill custom object\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t2 [label=\"Define\\nJet\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t0 [label=\"Empty source\\nEntries: 10\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n"
      "\t7 [label=\"TH1D\\nh1\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t6 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
      "\t5 [label=\"Range\", style=\"filled\", fillcolor=\"#9574b4\", shape=\"diamond\"];\n"
      "\t3 [label=\"MyFilt\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n"
      "\t4 [label=\"Define\\nx\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t8 [label=\"TH1D\\nv0_weighted_w\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n"
      "\t9 [label=\"Define\\nw\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t10 [label=\"Define\\nv0\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n"
      "\t2 -> 1;\n"
      "\t0 -> 2;\n"
      "\t6 -> 7;\n"
      "\t5 -> 6;\n"
      "\t3 -> 5;\n"
      "\t4 -> 3;\n"
      "\t0 -> 4;\n"
      "\t9 -> 8;\n"
      "\t10 -> 9;\n"
      "\t0 -> 10;\n"
      "}");

   EXPECT_EQ(expectedGraph, strOut);
}

TEST(RDFHelpers, SaveGraphRootFromTree)
{
   TFile f("savegraphrootfromtree.root", "recreate");
   TTree t("t", "t");
   int a;
   t.Branch("a", &a);
   a = 42; // The answer to life the universe and everything
   t.Fill();
   t.Write();
   f.Close();

   static const std::string expectedGraph("digraph {\n\t1 [label=\"Count\", style=\"filled\", fillcolor=\"#e47c7e\", "
                                          "shape=\"box\"];\n\t0 [label=\"TTreeDS\", "
                                          "style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n\t0 -> 1;\n}");

   ROOT::RDataFrame df("t", "savegraphrootfromtree.root");
   auto c = df.Count();

   auto strOut = SaveGraph(c);

   EXPECT_EQ(expectedGraph, strOut);
}

TEST(RDFHelpers, SaveGraphToFile)
{
   TFile f("savegraphtofile.root", "recreate");
   TTree t("t", "t");
   int a;
   t.Branch("a", &a);
   a = 42; // The answer to life the universe and everything
   t.Fill();
   t.Write();
   f.Close();

   static const std::string expectedGraph("digraph {\n\t1 [label=\"Count\", style=\"filled\", fillcolor=\"#e47c7e\", "
                                          "shape=\"box\"];\n\t0 [label=\"TTreeDS\", "
                                          "style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n\t0 -> 1;\n}");

   ROOT::RDataFrame df("t", "savegraphtofile.root");
   auto c = df.Count();

   const auto outFileName = "savegraphout.root";
   SaveGraph(c, outFileName);

   std::ifstream outFile(outFileName);
   std::stringstream outString;
   outString << outFile.rdbuf();
   EXPECT_EQ(expectedGraph, outString.str());

   gSystem->Unlink(outFileName);
}

// ROOT-9977
TEST(RDFHelpers, SaveGraphNoActions)
{
   auto df = ROOT::RDataFrame(1);
   auto df2 = df.Filter([] { return true; });
   const auto res = ROOT::RDF::SaveGraph(df);
   const std::string expected =
      "digraph {\n\t1 [label=\"Filter\", style=\"filled\", fillcolor=\"#0f9d58\", shape=\"hexagon\"];\n\t0 "
      "[label=\"Empty source\\nEntries: 1\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n"
      "\t0 -> 1;\n}";
   EXPECT_EQ(res, expected);
}

TEST(RDFHelpers, SaveGraphSharedDefines)
{
   auto One = [] { return 1; };
   ROOT::RDataFrame df(1);
   auto df2 = df.Define("shared", One);
   auto c1 = df2.Define("one", One).Count();
   auto c2 = df2.Define("two", One).Count();
   std::string graph = ROOT::RDF::SaveGraph(df);
   const std::string expected =
      "digraph {\n\t1 [label=\"Count\", style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n\t2 "
      "[label=\"Define\\none\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n\t3 "
      "[label=\"Define\\nshared\", style=\"filled\", fillcolor=\"#4285f4\", shape=\"ellipse\"];\n\t0 [label=\"Empty "
      "source\\nEntries: 1\", style=\"filled\", fillcolor=\"#f4b400\", shape=\"ellipse\"];\n\t4 [label=\"Count\", "
      "style=\"filled\", fillcolor=\"#e47c7e\", shape=\"box\"];\n\t5 [label=\"Define\\ntwo\", style=\"filled\", "
      "fillcolor=\"#4285f4\", shape=\"ellipse\"];\n\t2 -> 1;\n\t3 -> 2;\n\t0 -> 3;\n\t5 -> 4;\n\t3 -> 5;\n}";
   EXPECT_EQ(graph, expected);
}

TEST(RDFHelpers, GraphContainers)
{
   const std::vector<double> xx = {-0.22, 0.05, 0.25, 0.35, 0.5, 0.61, 0.7, 0.85, 0.89, 0.95};
   const std::vector<double> yy = {1., 2.9, 5.6, 7.4, 9, 9.6, 8.7, 6.3, 4.5, 1};

   auto df = RDataFrame(1).Define("xx", [&] { return xx; }).Define("yy", [&] { return yy; });

   auto gr1 = df.Graph<std::vector<double>, std::vector<double>>("xx", "yy");

   for (size_t i = 0; i < xx.size(); ++i) {
      EXPECT_DOUBLE_EQ(gr1->GetX()[i], xx[i]);
      EXPECT_DOUBLE_EQ(gr1->GetY()[i], yy[i]);
   }
}

TEST(RDFHelpers, GraphScalars)
{
   auto df =
      RDataFrame(2).DefineSlotEntry("x", [](unsigned int, ULong64_t x) { return x; }).Define("y", [] { return .5; });

   auto gr1 = df.Graph<ULong64_t, double>("x", "y");

   for (size_t i = 0; i < 2; ++i) {
      EXPECT_EQ(gr1->GetX()[i], i);
      EXPECT_DOUBLE_EQ(gr1->GetY()[i], .5);
   }
}

TEST(RDFHelpers, GraphRunTimeErrors)
{
   const std::vector<double> xx = {-0.22}; // smaller size
   const std::vector<double> yy = {1., 2.9};

   auto GetRDF = [&] {return RDataFrame(1)
         .Define("yy", [&] { return yy; })
         .Define("xx", [&] { return xx; })
         .Define("x", [] { return .5; });
   };

   auto gr1 = GetRDF().Graph<std::vector<double>, std::vector<double>>("xx", "yy"); // still no error since lazy action
   EXPECT_THROW(gr1.GetValue(), std::runtime_error);

   auto gr2 = GetRDF().Graph<double, std::vector<double>>("x", "yy"); // still no error since lazy action
   EXPECT_THROW(gr2.GetValue(), std::runtime_error);
}

TEST(RDFHelpers, GraphAsymmErrorsContainers)
{
   using Ds = std::vector<double>;
   const Ds xx = {-0.22, 0.05, 0.25, 0.35, 0.5, 0.61, 0.7, 0.85, 0.89, 0.95};
   const Ds yy = {1., 2.9, 5.6, 7.4, 9, 9.6, 8.7, 6.3, 4.5, 1};
   const Ds exl = {.05, .1, .07, .07, .04, .05, .06, .07, .08, .05};
   const Ds exh = {.02, .08, .05, .05, .03, .03, .04, .05, .06, .03};
   const Ds eyl = {.8, .7, .6, .5, .4, .4, .5, .6, .7, .8};
   const Ds eyh = {.6, .5, .4, .3, .2, .2, .3, .4, .5, .6};

   auto df = RDataFrame(1)
                .Define("xx", [&] { return xx; })
                .Define("yy", [&] { return yy; })
                .Define("exl", [&] { return exl; })
                .Define("exh", [&] { return exh; })
                .Define("eyl", [&] { return eyl; })
                .Define("eyh", [&] { return eyh; });

   auto gr1 = df.GraphAsymmErrors<Ds, Ds, Ds, Ds, Ds, Ds>("xx", "yy", "exl", "exh", "eyl", "eyh");

   for (size_t i = 0; i < xx.size(); ++i) {
      EXPECT_DOUBLE_EQ(gr1->GetX()[i], xx[i]);
      EXPECT_DOUBLE_EQ(gr1->GetY()[i], yy[i]);
      EXPECT_DOUBLE_EQ(gr1->GetEXlow()[i], exl[i]);
      EXPECT_DOUBLE_EQ(gr1->GetEXhigh()[i], exh[i]);
      EXPECT_DOUBLE_EQ(gr1->GetEYlow()[i], eyl[i]);
      EXPECT_DOUBLE_EQ(gr1->GetEYhigh()[i], eyh[i]);
   }
}

TEST(RDFHelpers, GraphAsymmErrorsScalars)
{
   auto df = RDataFrame(3)
                .DefineSlotEntry("x", [](unsigned int, ULong64_t e) { return e + 1.2; })
                .DefineSlotEntry("y", [](unsigned int, ULong64_t e) { return e + 3.4; })
                .DefineSlotEntry("exl", [](unsigned int, ULong64_t e) { return e + .5; })
                .DefineSlotEntry("exh", [](unsigned int, ULong64_t e) { return e + .2; })
                .DefineSlotEntry("eyl", [](unsigned int, ULong64_t e) { return e + .8; })
                .DefineSlotEntry("eyh", [](unsigned int, ULong64_t e) { return e + .3; });

   auto gr1 = df.GraphAsymmErrors<double, double, double, double, double, double>("x", "y", "exl", "exh", "eyl", "eyh");

   for (size_t i = 0; i < 3; ++i) {
      EXPECT_DOUBLE_EQ(gr1->GetX()[i], i + 1.2);
      EXPECT_DOUBLE_EQ(gr1->GetY()[i], i + 3.4);
      EXPECT_DOUBLE_EQ(gr1->GetEXlow()[i], i + .5);
      EXPECT_DOUBLE_EQ(gr1->GetEXhigh()[i], i + .2);
      EXPECT_DOUBLE_EQ(gr1->GetEYlow()[i], i + .8);
      EXPECT_DOUBLE_EQ(gr1->GetEYhigh()[i], i + .3);
   }
}

TEST(RDFHelpers, GraphAsymmErrorsJitted)
{
   auto df = RDataFrame(3)
                .DefineSlotEntry("x", [](unsigned int, ULong64_t e) { return e + 1.2; })
                .DefineSlotEntry("y", [](unsigned int, ULong64_t e) { return e + 3.4; })
                .DefineSlotEntry("exl", [](unsigned int, ULong64_t e) { return e + .5; })
                .DefineSlotEntry("exh", [](unsigned int, ULong64_t e) { return e + .2; })
                .DefineSlotEntry("eyl", [](unsigned int, ULong64_t e) { return e + .8; })
                .DefineSlotEntry("eyh", [](unsigned int, ULong64_t e) { return e + .3; });

   auto gr1 = df.GraphAsymmErrors("x", "y", "exl", "exh", "eyl", "eyh");

   for (size_t i = 0; i < 3; ++i) {
      EXPECT_DOUBLE_EQ(gr1->GetX()[i], i + 1.2);
      EXPECT_DOUBLE_EQ(gr1->GetY()[i], i + 3.4);
      EXPECT_DOUBLE_EQ(gr1->GetEXlow()[i], i + .5);
      EXPECT_DOUBLE_EQ(gr1->GetEXhigh()[i], i + .2);
      EXPECT_DOUBLE_EQ(gr1->GetEYlow()[i], i + .8);
      EXPECT_DOUBLE_EQ(gr1->GetEYhigh()[i], i + .3);
   }
}

TEST(RDFHelpers, GraphAsymmErrorsRunTimeErrors)
{
   using Ds = std::vector<double>;
   const Ds xx = {-0.22}; // smaller size
   const Ds yy = {1., 2.9};
   const Ds exl = {.05, .1};
   const Ds exh = {.02, .08};
   const Ds eyl = {.8, .7};
   const Ds eyh = {.6, .5};

   auto GetRDF = [&] {
      return RDataFrame(1)
         .Define("xx", [&] { return xx; })
         .Define("yy", [&] { return yy; })
         .Define("exl", [&] { return exl; })
         .Define("exh", [&] { return exh; })
         .Define("eyl", [&] { return eyl; })
         .Define("eyh", [&] { return eyh; })
         .Define("x", [] { return 3.14; }); // scalar
   };

   // still no error since lazy action
   auto gr1 = GetRDF().GraphAsymmErrors<Ds, Ds, Ds, Ds, Ds, Ds>("xx", "yy", "exl", "exh", "eyl", "eyh");
   EXPECT_THROW(gr1.GetValue(), std::runtime_error);

   // still no error since lazy action
   auto gr2 = GetRDF().GraphAsymmErrors<Ds, Ds, Ds, Ds, Ds, Ds>("x", "yy", "exl", "exh", "eyl", "eyh");
   EXPECT_THROW(gr2.GetValue(), std::runtime_error);
}

TEST(RunGraphs, RunGraphs)
{
#ifdef R__USE_IMT
   ROOT::EnableImplicitMT();
#endif // R__USE_IMT

   ROOT::RDataFrame df1(3);
   auto df1a = df1.Define("x", [](ULong64_t x) { return (float)x; }, {"rdfentry_"});
   auto r1 = df1a.Sum<float>("x");
   auto r2 = df1a.Count();

   ROOT::RDataFrame df2(3);
   auto df2a = df2.Define("x", [](ULong64_t x) { return 2.f * x; }, {"rdfentry_"});
   auto r3 = df2a.Sum<float>("x");
   auto r4 = df2a.Count();

   std::vector<RResultHandle> v = {r1, r2, r3, r4};
   ROOT::RDF::RunGraphs(v);

   EXPECT_EQ(df1.GetNRuns(), 1u);
   EXPECT_EQ(df2.GetNRuns(), 1u);

   for (auto &h : v)
      EXPECT_TRUE(h.IsReady());
   EXPECT_EQ(r1.GetValue(), 3.f);
   EXPECT_EQ(r2.GetValue(), 3u);
   EXPECT_EQ(r3.GetValue(), 6.f);
   EXPECT_EQ(r4.GetValue(), 3u);
}

TEST(RunGraphs, RunGraphsWithJitting)
{
#ifdef R__USE_IMT
   ROOT::EnableImplicitMT();
#endif // R__USE_IMT

   ROOT::RDataFrame df1(3);
   auto r1 = df1.Sum("rdfentry_");
   auto r2 = df1.Count();

   ROOT::RDataFrame df2(3);
   auto df2a = df2.Define("x", "2.f * rdfentry_");
   auto r3 = df2a.Sum("x");
   auto r4 = df2a.Count();

   std::vector<RResultHandle> v = {r1, r2, r3, r4};
   ROOT::RDF::RunGraphs(v);

   EXPECT_EQ(df1.GetNRuns(), 1u);
   EXPECT_EQ(df2.GetNRuns(), 1u);

   for (auto &h : v)
      EXPECT_TRUE(h.IsReady());
   EXPECT_EQ(r1.GetValue(), 3.f);
   EXPECT_EQ(r2.GetValue(), 3u);
   EXPECT_EQ(r3.GetValue(), 6.f);
   EXPECT_EQ(r4.GetValue(), 3u);
}

TEST(RunGraphs, RunGraphsWithDisabledIMT)
{
#ifdef R__USE_IMT
   ROOT::DisableImplicitMT();
#endif // R__USE_IMT

   ROOT::RDataFrame df1(3);
   auto r1 = df1.Count();

   ROOT::RDataFrame df2(3);
   auto r2 = df2.Count();

   EXPECT_FALSE(r1.IsReady());
   EXPECT_FALSE(r2.IsReady());

   ROOT::RDF::RunGraphs({r1, r2});

   EXPECT_TRUE(r1.IsReady());
   EXPECT_TRUE(r2.IsReady());
   EXPECT_EQ(*r1, 3u);
   EXPECT_EQ(*r2, 3u);
}

TEST(RunGraphs, EmptyListOfHandles)
{
#ifdef R__USE_IMT
   ROOT::EnableImplicitMT();
#endif // R__USE_IMT

   ROOT_EXPECT_WARNING(ROOT::RDF::RunGraphs({}), "RunGraphs", "Got an empty list of handles, now quitting.");
}

TEST(RunGraphs, AlreadyRun)
{
#ifdef R__USE_IMT
   ROOT::EnableImplicitMT();
#endif // R__USE_IMT

   ROOT::RDataFrame df1(3);
   auto r1 = df1.Count();
   auto r2 = df1.Sum<ULong64_t>("rdfentry_");
   r1.GetValue();
   ROOT::RDataFrame df2(3);
   auto r3 = df2.Count();
   auto r4 = df2.Sum<ULong64_t>("rdfentry_");

   ROOT_EXPECT_WARNING(ROOT::RDF::RunGraphs({r1, r2, r3, r4}), "RunGraphs",
                       "Got 4 handles from which 2 link to results which are already ready.");
}

// Ensure that slot number in RunGraphs are unique across all graphs.
TEST(RunGraphs, UniqueSlotNumbersInDefines)
{
#ifdef R__USE_IMT
   ROOT::EnableImplicitMT();
#endif // R__USE_IMT
   std::set<unsigned int> assignedSlots;
   std::mutex mutex;
   auto slotTask = [&](unsigned int slot, ULong64_t x) {
      {
         std::scoped_lock lock{mutex};
         EXPECT_TRUE(assignedSlots.insert(slot).second) << slot;
      }
      {
         std::scoped_lock lock{mutex};
         EXPECT_EQ(assignedSlots.erase(slot), 1) << slot;
      }
      return x;
   };

   constexpr unsigned int N = 100;

   ROOT::RDataFrame df1(N);
   auto df1a = df1.DefineSlot("x", slotTask, {"rdfentry_"});
   auto r1 = df1a.Count();

   ROOT::RDataFrame df2(N);
   auto df2a = df2.DefineSlot("x", slotTask, {"rdfentry_"});
   auto r3 = df2a.Max<ULong64_t>("x");
   auto r4 = df2a.Count();

   ROOT::RDataFrame df3(N);
   auto df3a = df3.DefineSlot("x", slotTask, {"rdfentry_"});
   auto r5 = df3a.Count();

   std::vector<RResultHandle> v = {r1, r3, r4, r5};
   ROOT::RDF::RunGraphs(v);
   EXPECT_TRUE(assignedSlots.empty());

   EXPECT_EQ(df1.GetNRuns(), 1u);
   EXPECT_EQ(df2.GetNRuns(), 1u);
   EXPECT_EQ(df3.GetNRuns(), 1u);

   for (auto &h : v)
      EXPECT_TRUE(h.IsReady());
   EXPECT_EQ(r1.GetValue(), N);
   EXPECT_EQ(r3.GetValue(), 99);
   EXPECT_EQ(r4.GetValue(), N);
   EXPECT_EQ(r5.GetValue(), N);

#ifdef R__USE_IMT
   ROOT::DisableImplicitMT();
#endif // R__USE_IMT
}

int ret42 () {return 42;}
int ret1 () {return 1;}

TEST(RDFHelpers, ProgressHelper_Existence_ST)
{
   // Redirect cout.
   std::streambuf *oldCoutStreamBuf = std::cout.rdbuf();
   std::ostringstream strCout;
   std::cout.rdbuf(strCout.rdbuf());
   auto treename{"tree"};
   auto filename_1{"ProgressHelper_Existence_ST_1.root"};
   auto filename_2{"ProgressHelper_Existence_ST_2.root"};
   auto d_write_1 = ROOT::RDataFrame(10000).Define("x", ret42).Snapshot(treename, filename_1, {"x"});
   auto d_write_2 = ROOT::RDataFrame(10000).Define("y", ret1).Snapshot(treename, filename_2, {"y"});
   ROOT::RDF::RNode d = ROOT::RDataFrame(treename, {filename_1, filename_2});
   ROOT::RDF::Experimental::AddProgressBar(d);
   d.Count().GetValue();
   // Restore old cout.
   std::cout.rdbuf(oldCoutStreamBuf);

   EXPECT_FALSE(strCout.str().empty());
}

// A test for #10484
class SimpleActionHelper : public ROOT::Detail::RDF::RActionImpl<SimpleActionHelper> {
public:
   using Result_t = int;

private:
   std::shared_ptr<Result_t> fValue;
   int &fTestVal;

public:
   static constexpr int fgRefVal = 42;
   SimpleActionHelper(int &testVal) : fValue(new int), fTestVal(testVal) {}
   SimpleActionHelper(SimpleActionHelper &&) = default;
   SimpleActionHelper(const SimpleActionHelper &) = delete;
   std::shared_ptr<int> GetResultPtr() const { return fValue; }
   void Initialize() {}
   void InitTask(TTreeReader *, unsigned int) {}
   template <typename... ColumnTypes>
   void Exec(unsigned int, ColumnTypes...)
   {
   }
   void Finalize() { fTestVal = SimpleActionHelper::fgRefVal; }
   std::string GetActionName() { return "SimpleAction"; }
};

TEST(RDFHelpers, Cleanup_After_Exception)
{
   auto exceptionThrower = [](ULong64_t ievt) {
      if (ievt == 4) {
         throw std::invalid_argument("Time to throw.");
      }
      return int(0);
   };

   int testVal = 123;
   SimpleActionHelper helper(testVal);
   auto rdf = ROOT::RDataFrame(8).Define("dummy", exceptionThrower, {"rdfentry_"});
   auto valRes = rdf.Book<int>(std::move(helper), {"dummy"});
   EXPECT_THROW(valRes.GetValue(), std::invalid_argument)
      << "An exception should have been thrown during the event loop.";
   EXPECT_EQ(SimpleActionHelper::fgRefVal, testVal)
      << "The Finalize method should have changed the value of testVal during the post-exception cleanup." << std::endl;
}

struct SimpleExecLoopAction : public ROOT::Internal::RDF::ExecLoopTrait<SimpleExecLoopAction> {
   std::vector<double> fValues;

   template <typename... ColumnTypes>
   void ExecSingle(unsigned int, const ColumnTypes &...columnValues)
   {
      fValues.emplace_back(columnValues...);
   }
};

TEST(RDFHelpers, ExecLoopTrait)
{
   SimpleExecLoopAction execLoop;

   execLoop.Exec(/*slot=*/0, 42.0);
   ASSERT_EQ(execLoop.fValues.size(), 1);
   EXPECT_EQ(execLoop.fValues.front(), 42.0);
   execLoop.fValues.clear();

   // One-dimensional containers are processed in order.
   std::vector<double> v = {43.0};
   execLoop.Exec(/*slot=*/0, v);
   EXPECT_EQ(execLoop.fValues.size(), 1);
   EXPECT_EQ(execLoop.fValues, v);
   execLoop.fValues.clear();

   v = {44.0, 45.0};
   execLoop.Exec(/*slot=*/0, v);
   EXPECT_EQ(execLoop.fValues.size(), 2);
   EXPECT_EQ(execLoop.fValues, v);
   execLoop.fValues.clear();

   v = {};
   execLoop.Exec(/*slot=*/0, v);
   EXPECT_TRUE(execLoop.fValues.empty());
   execLoop.fValues.clear();

   // Multi-dimensional containers are traversed recursively.
   std::vector<std::vector<double>> v2 = {{1.0}, {}, {2.0, 3.0}, {4.0}};
   execLoop.Exec(/*slot=*/0, v2);
   EXPECT_EQ(execLoop.fValues.size(), 4);
   v = {1.0, 2.0, 3.0, 4.0};
   EXPECT_EQ(execLoop.fValues, v);
   execLoop.fValues.clear();

   std::vector<std::vector<std::vector<double>>> v3 = {{{1.0}, {2.0}}, {}, {{3.0, 4.0}}, {{5.0}}};
   execLoop.Exec(/*slot=*/0, v3);
   EXPECT_EQ(execLoop.fValues.size(), 5);
   v = {1.0, 2.0, 3.0, 4.0, 5.0};
   EXPECT_EQ(execLoop.fValues, v);
   execLoop.fValues.clear();
}

struct ExecLoopActionTwo : public ROOT::Internal::RDF::ExecLoopTrait<ExecLoopActionTwo> {
   std::vector<std::pair<double, double>> fValues;

   template <typename... ColumnTypes>
   void ExecSingle(unsigned int, const ColumnTypes &...columnValues)
   {
      fValues.emplace_back(columnValues...);
   }
};

TEST(RDFHelpers, ExecLoopTraitTwo)
{
   ExecLoopActionTwo execLoop;

   execLoop.Exec(/*slot=*/0, 42.0, 43.0);
   ASSERT_EQ(execLoop.fValues.size(), 1);
   EXPECT_EQ(execLoop.fValues.front(), std::make_pair(42.0, 43.0));
   execLoop.fValues.clear();

   // Two containers are traversed in sync.
   std::vector<double> v1 = {1.0, 2.0};
   std::vector<double> v2 = {3.0, 4.0};
   execLoop.Exec(/*slot=*/0, v1, v2);
   ASSERT_EQ(execLoop.fValues.size(), 2);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(1.0, 3.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(2.0, 4.0));
   execLoop.fValues.clear();

   // A scalar is broadcasted to match the containers.
   execLoop.Exec(/*slot=*/0, v1, 42.0);
   ASSERT_EQ(execLoop.fValues.size(), 2);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(1.0, 42.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(2.0, 42.0));
   execLoop.fValues.clear();

   execLoop.Exec(/*slot=*/0, 42.0, v2);
   ASSERT_EQ(execLoop.fValues.size(), 2);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(42.0, 3.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(42.0, 4.0));
   execLoop.fValues.clear();

   // Two nested containers are traversed in sync.
   std::vector<std::vector<double>> v3 = {{1.0, 2.0}, {3.0}};
   std::vector<std::vector<double>> v4 = {{4.0, 5.0}, {6.0}};
   execLoop.Exec(/*slot=*/0, v3, v4);
   ASSERT_EQ(execLoop.fValues.size(), 3);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(1.0, 4.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(2.0, 5.0));
   EXPECT_EQ(execLoop.fValues.at(2), std::make_pair(3.0, 6.0));
   execLoop.fValues.clear();

   // Broadcasting works recursively in multiple dimensions.
   execLoop.Exec(/*slot=*/0, v3, 42.0);
   ASSERT_EQ(execLoop.fValues.size(), 3);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(1.0, 42.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(2.0, 42.0));
   EXPECT_EQ(execLoop.fValues.at(2), std::make_pair(3.0, 42.0));
   execLoop.fValues.clear();

   execLoop.Exec(/*slot=*/0, v1, v3);
   ASSERT_EQ(execLoop.fValues.size(), 3);
   EXPECT_EQ(execLoop.fValues.at(0), std::make_pair(1.0, 1.0));
   EXPECT_EQ(execLoop.fValues.at(1), std::make_pair(1.0, 2.0));
   EXPECT_EQ(execLoop.fValues.at(2), std::make_pair(2.0, 3.0));
   execLoop.fValues.clear();
}

TEST(RDFHelpers, ExecLoopTraitInvalid)
{
   ExecLoopActionTwo execLoop;

   // The number of elements has to match for all columns.
   std::vector<double> v0;
   std::vector<double> v1 = {1.0};
   std::vector<double> v2 = {2.0, 3.0};
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v0, v1), std::runtime_error);
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v0, v2), std::runtime_error);
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v2, v1), std::runtime_error);

   // For multiple dimensions, the number of elements has to match recursively.
   std::vector<std::vector<double>> v4 = {{1.0}, {2.0}};
   std::vector<std::vector<double>> v5 = {{3.0, 4.0}};
   std::vector<std::vector<double>> v6 = {{3.0, 4.0}, {}};
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v4, v5), std::runtime_error);
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v4, v6), std::runtime_error);
   EXPECT_THROW(execLoop.Exec(/*slot=*/0, v6, v5), std::runtime_error);
}

TEST(RDFHelpers, ProgressBarRestorePrecision)
{
   // Regression test for https://github.com/root-project/root/issues/21165
   std::vector<double> values{13922869, 13599, 277, 40003186, 68.5966, 999.008, 40107.1};
   // To ensure that all values above are printed with full precision
   std::cout << std::setprecision(8);

   struct StreamRAII{
      std::streambuf* fOldStreamBuf;
      std::ostringstream fStrBuf;
      StreamRAII() : fOldStreamBuf(std::cout.rdbuf()) {
         std::cout.rdbuf(fStrBuf.rdbuf());
      }
      ~StreamRAII() {
         std::cout.rdbuf(fOldStreamBuf);
      }
   };

   {
      StreamRAII raii;
      for (auto v : values)
         std::cout << v << ", ";
      EXPECT_EQ(raii.fStrBuf.str(), "13922869, 13599, 277, 40003186, 68.5966, 999.008, 40107.1, ");
   }

   {
      // Just to run with the progress bar activated
      StreamRAII raii;
      ROOT::RDF::RNode d = ROOT::RDataFrame(1);
      ROOT::RDF::Experimental::AddProgressBar(d);
      d.Count().GetValue();
   }

   {
      // Values after running with the progress bar should be printed the same way as before
      StreamRAII raii;
      for (auto v : values)
         std::cout << v << ", ";
      EXPECT_EQ(raii.fStrBuf.str(), "13922869, 13599, 277, 40003186, 68.5966, 999.008, 40107.1, ");
   }
}

// Regression test for the final statistics line of the RDF progress bar. The events/s figure was
// computed by dividing the event count by a duration that had already been truncated to whole
// seconds, so an event loop shorter than one second divided by zero and printed `inf evt/s`.
TEST(RDFHelpers, ProgressBarFinalRateIsFinite)
{
   std::streambuf *oldCoutStreamBuf = std::cout.rdbuf();
   std::ostringstream strCout;
   std::cout.rdbuf(strCout.rdbuf());
   {
      ROOT::TestSupport::FileRaii raii{"fh_rate.root"};
      auto d_write = ROOT::RDataFrame(100).Define("x", ret42).Snapshot("tree", raii.GetPath(), {"x"});
      ROOT::RDF::RNode d = ROOT::RDataFrame("tree", raii.GetPath());
      ROOT::RDF::Experimental::AddProgressBar(d);
      d.Count().GetValue();
   }
   std::cout.rdbuf(oldCoutStreamBuf);

   const std::string out = strCout.str();
   ASSERT_NE(out.find("evt/s"), std::string::npos) << "no final statistics line was printed";
   EXPECT_EQ(out.find("inf"), std::string::npos) << "the events/s figure is not finite: " << out;
   EXPECT_EQ(out.find("nan"), std::string::npos) << "the events/s figure is not a number: " << out;
}

// Regression test for #15323: RDF Progress bar final stats report actual
// processed events even when Range is applied
TEST(RDFHelpers, ProgressBarFinalEventsWithRange)
{
   std::streambuf *oldCoutStreamBuf = std::cout.rdbuf();
   std::ostringstream strCout;
   std::cout.rdbuf(strCout.rdbuf());
   {
      ROOT::TestSupport::FileRaii raii{"fh_range.root"};
      auto d_write = ROOT::RDataFrame(100).Define("x", ret42).Snapshot("tree", raii.GetPath(), {"x"});
      ROOT::RDF::RNode d = ROOT::RDataFrame("tree", raii.GetPath());
      auto d_range = d.Range(20);
      ROOT::RDF::Experimental::AddProgressBar(d_range);
      d_range.Count().GetValue();
   }
   std::cout.rdbuf(oldCoutStreamBuf);

   const std::string out = strCout.str();
   EXPECT_NE(out.find("processed events: 20"), std::string::npos)
      << "the final statistics line should report 20 events: " << out;
   EXPECT_EQ(out.find("processed events: 100"), std::string::npos)
      << "the final statistics line should not report 100 events: " << out;
}

// The code below is a unit test for a function called `ProgressHelper_Existence_MT` in the `RDFHelpers` class.

#ifdef R__USE_IMT

TEST(RDFHelpers, ProgressHelper_Existence_MT)
{
   // Redirect cout.
   ROOT::EnableImplicitMT();
   std::streambuf *oldCoutStreamBuf = std::cout.rdbuf();
   std::ostringstream strCout;
   std::cout.rdbuf(strCout.rdbuf());
   auto treename{"tree"};
   auto filename_1{"ProgressHelper_Existence_MT_1.root"};
   auto filename_2{"ProgressHelper_Existence_MT_2.root"};
   auto d_write_1 = ROOT::RDataFrame(10000).Define("x", ret42).Snapshot(treename, filename_1, {"x"});
   auto d_write_2 = ROOT::RDataFrame(10000).Define("y", ret1).Snapshot(treename, filename_2, {"y"});
   ROOT::RDF::RNode d = ROOT::RDataFrame(treename, {filename_1, filename_2});
   ROOT::RDF::Experimental::AddProgressBar(d);
   d.Count().GetValue();
   // Restore old cout.
   std::cout.rdbuf(oldCoutStreamBuf);

   EXPECT_FALSE(strCout.str().empty());
}

TEST(RDFHelpers, ProgressHelper_existence_singleTTreeInput)
{
   // Redirect cout.
   ROOT::EnableImplicitMT();
   std::streambuf *oldCoutStreamBuf = std::cout.rdbuf();
   std::ostringstream strCout;
   std::cout.rdbuf(strCout.rdbuf());
   auto treename{"tree"};
   auto filename_1{"ProgressHelper_existence_singleTTreeInput_1.root"};
   auto d_write_1 = ROOT::RDataFrame(10000).Define("x", ret42).Snapshot(treename, filename_1, {"x"});
   ROOT::RDF::RNode d = ROOT::RDataFrame(treename, {filename_1});
   ROOT::RDF::Experimental::AddProgressBar(d);
   d.Count().GetValue();
   // Restore old cout.
   std::cout.rdbuf(oldCoutStreamBuf);

   EXPECT_FALSE(strCout.str().empty());
}

TEST(RDFHelpers, Histo3DThreadSafe)
{
   constexpr unsigned int N = 100;
   // target mean value generated by the x sequence below:
   constexpr double xMean = ((N - 1) / 2.) / N * 0.5;
   constexpr double yMean = xMean + 0.1;
   constexpr double zMean = xMean + 0.2;
   auto addDefines = [=](auto rdf) {
      return rdf.Define("x", [=](ULong64_t x) { return ((double)x) / N * 0.5; }, {"rdfentry_"})
         .Define("y", [](double x) { return x + .1; }, {"x"})
         .Define("z", [](double x) { return x + .2; }, {"x"})
         .Define("w", []() { return 0.1; });
   };

   ROOT::RDataFrame rdf1(N);
   auto d1 = addDefines(rdf1);
   auto h1 = d1.Histo3D(::TH3D("h1", "h1", 10, 0, 1, 5, 0, 1, 2, 0, 1), "x", "y", "z");
   auto h1w = d1.Histo3D(::TH3D("h1w", "h1w", 10, 0, 1, 5, 0, 1, 2, 0, 1), "x", "y", "z", "w");

   // Trigger event loop before going MT:
   h1->GetEntries();

   ROOT::EnableImplicitMT(16);
   for (unsigned int threadsPerTH3 : {1, 8, 16}) {
      ROOT::RDF::Experimental::ThreadsPerTH3(threadsPerTH3);

      ROOT::RDataFrame rdf2(N);
      auto d2 = addDefines(rdf2);
      auto h2 = d2.Histo3D(::TH3D("h1", "h1", 10, 0, 1, 5, 0, 1, 2, 0, 1), "x", "y", "z");
      auto h2w = d2.Histo3D(::TH3D("h1w", "h1w", 10, 0, 1, 5, 0, 1, 2, 0, 1), "x", "y", "z", "w");

      for (auto h : {h1, h2}) {
         EXPECT_EQ(h->GetEntries(), N);
         EXPECT_DOUBLE_EQ(h->GetSumOfWeights(), N) << "ThreadsPerTH3: " << threadsPerTH3;
         EXPECT_NEAR(h->GetMean(1), xMean, 1.E-14);
         EXPECT_NEAR(h->GetMean(2), yMean, 1.E-14);
         EXPECT_NEAR(h->GetMean(3), zMean, 1.E-14);
      }

      for (auto h : {h1w, h2w}) {
         EXPECT_EQ(h->GetEntries(), N);
         EXPECT_NEAR(h->GetSumOfWeights(), N * 0.1, 1.E-14);
         EXPECT_NEAR(h->GetMean(1), xMean, 1.E-14);
         EXPECT_NEAR(h->GetMean(2), yMean, 1.E-14);
         EXPECT_NEAR(h->GetMean(3), zMean, 1.E-14);
      }

      for (auto axis : {1, 2, 3, 11, 12, 13}) {
         EXPECT_NEAR(h1->GetMean(axis), h2->GetMean(axis), h1->GetMean() * 1.E-14);
         EXPECT_NEAR(h1w->GetMean(axis), h2w->GetMean(axis), h1w->GetMean() * 1.E-14);
      }

      const auto nbin = (h1->GetNbinsX() + 2) * (h1->GetNbinsY() + 2) + (h1->GetNbinsZ() + 2);
      for (int i = 0; i < nbin; ++i) {
         EXPECT_NEAR(h1->GetBinContent(i), h2->GetBinContent(i), fabs(h1->GetBinContent(i)) * 1.E-13);
         EXPECT_NEAR(h1w->GetBinContent(i), h2w->GetBinContent(i), fabs(h1w->GetBinContent(i)) * 1.E-13);
      }
   }
}
#endif // R__USE_IMT
