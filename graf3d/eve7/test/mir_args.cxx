// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// The arguments of a MIR: REveManager::ExecuteMIR() reads them as literals and
// passes them by value. The MIRs here have the shapes that the REve client and
// FireworksWeb send; the rejected ones are what a client must not get through.

#include "gtest/gtest.h"

#include <ROOT/REveManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REvePointSet.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/REveCamera.hxx>
#include <ROOT/REveText.hxx>
#include <ROOT/REveSelection.hxx>
#include <ROOT/REveRGBAPalette.hxx>
#include <ROOT/REveCaloData.hxx>
#include <ROOT/REveTableInfo.hxx>
#include <ROOT/REveUtil.hxx>
#include <ROOT/REveBox.hxx>
#include <ROOT/REveBoxSet.hxx>
#include <ROOT/RLogger.hxx>

#include "TColor.h"
#include "TH2F.h"

#include <memory>
#include <string>

namespace REX = ROOT::Experimental;

namespace {

/// Reaches the protected REveManager::ExecuteMIR(), which the MIR thread calls
/// for each MIR a client sends.
struct MIRCaller : REX::REveManager {
   static void Execute(const std::string &mir, REX::REveElement *el, const std::string &cls)
   {
      auto m = std::make_shared<MIR>(mir, el->GetElementId(), cls, 0u);
      void (REX::REveManager::*exec)(std::shared_ptr<MIR>) = &MIRCaller::ExecuteMIR;
      (REX::gEve->*exec)(m);
   }
};

/// Executes `mir` on `el`, returns whether it was rejected, ie whether
/// ExecuteMIR() logged an error.
bool Rejected(const std::string &mir, REX::REveElement *el, std::string cls = "")
{
   ROOT::RLogScopedDiagCount diags(REX::REveLog());
   MIRCaller::Execute(mir, el, cls.empty() ? el->IsA()->GetName() : cls);
   return diags.HasErrorOccurred();
}

class MIRArgs : public ::testing::Test {
protected:
   REX::REveManager *fEve{nullptr};
   REX::REveScene *fScene{nullptr};

   void SetUp() override
   {
      fEve = REX::REveManager::Create();
      fScene = fEve->GetEventScene();
   }

   void TearDown() override { fScene->DestroyElements(); }

   template <class T>
   T *Add(T *el)
   {
      fScene->AddElement(el);
      return el;
   }
};

} // namespace

// The argument forms that the REve client and FireworksWeb send: integers,
// unsigned ids, negative numbers, decimals with exponents, booleans, enums,
// strings with escapes to const char* and std::string, default arguments,
// (UChar_t) and TColor::GetColor().
TEST_F(MIRArgs, ClientShapes)
{
   auto ps = Add(new REX::REvePointSet("points"));
   for (int i = 0; i < 4; ++i)
      ps->SetNextPoint(i, i, i);

   EXPECT_FALSE(Rejected("SetMainColor(3)", ps));
   EXPECT_EQ(ps->GetMainColor(), 3);
   EXPECT_FALSE(Rejected("SetRnrSelf( false )", ps));
   EXPECT_FALSE(ps->GetRnrSelf());
   EXPECT_FALSE(Rejected("SetRnrSelf(true)", ps));
   EXPECT_TRUE(ps->GetRnrSelf());
   EXPECT_FALSE(Rejected("SetMainColorRGB((UChar_t)255, (UChar_t)0, (UChar_t)0)", ps));
   EXPECT_EQ(ps->GetMainColor(), TColor::GetColor(255, 0, 0));
   EXPECT_FALSE(Rejected("SetMainTransparency(40)", ps));
   EXPECT_EQ(ps->GetMainTransparency(), 40);
   // Parentheses, a comma and escapes inside a string.
   EXPECT_FALSE(Rejected(R"(SetName("a (b), \"c\" \\ d"))", ps));
   EXPECT_EQ(ps->GetName(), "a (b), \"c\" \\ d");

   auto viewer = fEve->GetDefaultViewer();
   EXPECT_FALSE(Rejected("SetCameraType(4)", viewer)); // an enum
   EXPECT_EQ(viewer->GetCamera()->GetType(), 4);
   EXPECT_TRUE(Rejected("SetCameraType(1.5)", viewer)); // a fraction to an enum
   EXPECT_FALSE(Rejected("SetAxesType(2)", viewer));
   EXPECT_EQ(viewer->GetAxesType(), 2);
   EXPECT_FALSE(Rejected("SetAxesType(false)", viewer)); // FireworksWeb sends a bool
   EXPECT_EQ(viewer->GetAxesType(), 0);
   EXPECT_FALSE(Rejected("SetBlackBackground(true)", viewer));
   EXPECT_TRUE(viewer->GetBlackBackground());
   EXPECT_FALSE(Rejected("SetLightScale(0.7500)", viewer));
   EXPECT_FLOAT_EQ(viewer->GetLightScale(), 0.75f);
   EXPECT_FALSE(Rejected("SetLightScale(1.25e+0)", viewer));
   EXPECT_FLOAT_EQ(viewer->GetLightScale(), 1.25f);

   auto text = Add(new REX::REveText("text"));
   EXPECT_FALSE(Rejected(R"(SetText( "line 1\nsays \"hi\"" ))", text)); // a const std::string&
   EXPECT_EQ(text->GetText(), "line 1\nsays \"hi\"");
   EXPECT_FALSE(Rejected("SetFontSize(0.05)", text));
   EXPECT_FLOAT_EQ(text->GetFontSize(), 0.05f);
   EXPECT_FALSE(Rejected("SetPosX(-.25)", text));
   // A number with an exponent whose value is an integer, to an integer.
   EXPECT_FALSE(Rejected("SetMainTransparency(4e1)", ps));
   EXPECT_EQ(ps->GetMainTransparency(), 40);

   auto pal = Add(new REX::REveRGBAPalette(0, 100));
   EXPECT_FALSE(Rejected("SetUnderColorRGBA((UChar_t)10, (UChar_t)20, (UChar_t)30)", pal)); // the default alpha
   EXPECT_EQ(pal->GetUnderRGBA()[0], 10);
   EXPECT_EQ(pal->GetUnderRGBA()[2], 30);
   EXPECT_EQ(pal->GetUnderRGBA()[3], 255);
   EXPECT_FALSE(Rejected("SetUnderflowAction(2)", pal));
   EXPECT_EQ(pal->GetUnderflowAction(), 2);

   auto calo = Add(new REX::REveCaloDataHist());
   calo->AddHistogram(new TH2F("mir_args_h", "", 10, -1, 1, 10, -1, 1));
   EXPECT_FALSE(Rejected("SetSliceColor(0, TColor::GetColor(0, 255, 0))", calo));
   EXPECT_EQ(calo->GetSliceColor(0), TColor::GetColor(0, 255, 0));
   EXPECT_FALSE(Rejected("SetSliceThreshold( 0, 1.5 )", calo));
   EXPECT_FLOAT_EQ(calo->GetSliceThreshold(0), 1.5f);

   auto tvi = Add(new REX::REveTableViewInfo("tvi"));
   EXPECT_FALSE(Rejected("SetDisplayedCollection(4000000000)", tvi)); // above INT_MAX
   EXPECT_EQ(tvi->GetDisplayedCollection(), 4000000000u);

   // A const char* with a list of indices, then the default fourth argument.
   auto sel = fEve->GetSelection();
   EXPECT_FALSE(Rejected("NewElementPickedStr(" + std::to_string(ps->GetElementId()) + ", false, true, \"1,3\")", sel));
   EXPECT_TRUE(sel->HasNiece(ps));
   EXPECT_FALSE(Rejected("NewElementPickedStr(0, false, false)", sel));
   EXPECT_FALSE(sel->HasNiece(ps));
}

// A MIR whose arguments are not literals is rejected and has no effect.
TEST_F(MIRArgs, RejectsExpressions)
{
   auto ps = Add(new REX::REvePointSet("points"));
   ps->SetMainColor(5);

   const std::string bad[] = {
      // A free identifier.
      "SetMainColor(kRed)",
      // Function calls, including TColor::GetColor() in a form it is not accepted in.
      "SetMainColor(TColor::GetColor(\"#ff0000\"))",
      "SetSliceColor(0, TColor::GetColor(300, 0, 0))",
      // Casts, also (UChar_t) on anything but an integer from 0 to 255.
      "SetMainColor((int)2)",
      "SetMainColor(static_cast<short>(2))",
      "SetMainColorRGB((UChar_t)256, (UChar_t)0, (UChar_t)0)",
      // Operators.
      "SetMainColor(1+1)",
      "SetMainColor(-(2))",
      // Numbers that are not integers, to an integer parameter.
      "SetMainColor(2.5)",
      "SetMainColor(-0.5)",
      "SetMainColor(1e38)",
      // Numbers in forms the reader does not take, or out of range.
      "SetMainColor(0x10)",
      "SetMainColor(2f)",
      "SetMainColor(99999999999999999999)",
      "SetLightScale(1e999)",
      // The wrong number or type of arguments.
      "SetMainColor(1, 2)",
      "SetMainColor()",
      "SetMainColor(\"2\")",
      "SetName(2)",
      "AddElement(0)",
   };
   for (auto &mir : bad) {
      EXPECT_TRUE(Rejected(mir, ps)) << mir;
      EXPECT_EQ(ps->GetMainColor(), 5) << mir;
   }
}

// A string that is not well formed is rejected.
TEST_F(MIRArgs, StringsStayStrings)
{
   auto ps = Add(new REX::REvePointSet("points"));

   const std::string bad[] = {
      // An escape outside the defined set, a backslash before the closing
      // quote, a control character, and an unterminated string.
      R"(SetName("\x41"))", "SetName(\"\\u0041\")", R"(SetName("a\"))", "SetName(\"a\tb\")", "SetName(\"a)",
   };
   for (auto &mir : bad) {
      EXPECT_TRUE(Rejected(mir, ps)) << mir;
      EXPECT_EQ(ps->GetName(), "points") << mir;
   }
}

// The call string: a name, the arguments in parentheses, then only blanks and
// one optional semicolon.
TEST_F(MIRArgs, CallString)
{
   auto ps = Add(new REX::REvePointSet("points"));
   EXPECT_FALSE(Rejected("SetMainColor(4);", ps));
   EXPECT_EQ(ps->GetMainColor(), 4);
   EXPECT_FALSE(Rejected("SetMainColor( 6 ) ; \n", ps));
   EXPECT_EQ(ps->GetMainColor(), 6);
   // The arguments run to the last ')', also when it is in a string.
   EXPECT_FALSE(Rejected("SetName(\"a (b)\")", ps));
   EXPECT_EQ(ps->GetName(), "a (b)");

   const std::string bad[] = {
      "SetMainColor(5",
      "SetMainColor 5)",
      "SetMainColor (5)",
      " SetMainColor(5)",
      "SetMainColor(5) x",
      "SetMainColor(5);;",
      "SetMainColor(5); SetMainColor(5)",
      "SetName(\"a\") (\"b\"",
   };
   for (auto &mir : bad) {
      EXPECT_TRUE(Rejected(mir, ps)) << mir;
      EXPECT_EQ(ps->GetMainColor(), 6) << mir;
      EXPECT_EQ(ps->GetName(), "a (b)") << mir;
   }
}

// The class of a MIR is the class of the element or one of its bases. It
// picks the method; a virtual method runs the override, and a method of a
// later base is called on that part of the element.
TEST_F(MIRArgs, ClassOfTheMIR)
{
   auto ps = Add(new REX::REvePointSet("points"));
   ps->SetMainColor(5);
   for (const char *cls : {"ROOT::Experimental::REveBox", "NoSuchClass", "std::vector<int>"}) {
      EXPECT_TRUE(Rejected("SetMainColor(2)", ps, cls)) << cls;
   }
   EXPECT_EQ(ps->GetMainColor(), 5);
   EXPECT_EQ(ps->GetName(), "points");

   // A base of a box set.
   auto bs = Add(new REX::REveBoxSet("boxes"));
   EXPECT_FALSE(Rejected("SetAntiFlick(false)", bs, "ROOT::Experimental::REveDigitSet"));
   EXPECT_FALSE(bs->GetAntiFlick());

   // REveShape::SetMainColor() also sets the line colour.
   auto box = Add(new REX::REveBox("box"));
   box->SetFillColor(2);
   box->SetLineColor(2);
   EXPECT_FALSE(Rejected("SetMainColor(3)", box, "ROOT::Experimental::REveElement"));
   EXPECT_EQ(box->GetLineColor(), 3);

   // TAttMarker and REveSecondarySelectable are later bases of REvePointSet.
   EXPECT_FALSE(Rejected("SetMarkerColorAlpha(4, 0.5)", ps, "ROOT::Experimental::REvePointSet"));
   EXPECT_EQ(ps->GetMarkerColor(), TColor::GetColorTransparent(4, 0.5));
   EXPECT_FALSE(Rejected("SetMarkerStyle(3)", ps, "TAttMarker"));
   EXPECT_EQ(ps->GetMarkerStyle(), 3);
   EXPECT_FALSE(Rejected("SetAlwaysSecSelect(true)", ps));
   EXPECT_TRUE(ps->GetAlwaysSecSelect());
   EXPECT_EQ(ps->GetName(), "points");
}

// Only public member functions are called: no static function, no
// non-public one.
TEST_F(MIRArgs, PublicMembersOnly)
{
   auto text = Add(new REX::REveText("text"));
   EXPECT_TRUE(Rejected(R"(AssertSdfFont("a", "b"))", text));
   EXPECT_TRUE(Rejected("BBoxClear()", text));
}

// ExportToInterpreter() takes a C++ identifier and nothing else.
TEST_F(MIRArgs, ExportToInterpreter)
{
   auto ps = Add(new REX::REvePointSet("points"));
   EXPECT_TRUE(Rejected("ExportToInterpreter(\"mir_args points\")", ps));
   EXPECT_FALSE(Rejected("ExportToInterpreter(\"mir_args_points\")", ps));
}

// The check of filter and table expressions, which are compiled as code.
TEST(MIRExpressions, FilterAndTableExpressions)
{
   const char *good[] = {
      "i.Pt() > 4.1 && std::abs(i.Eta()) < 1",
      "i.fPt > 5",
      "i.GetPDG()->Charge() / 3",
      "i.pt() > 1.8 && (abs(i.pdgId()) == 211 || abs(i.pdgId()) == 130 || i.pdgId() == 1)",
      "i.track().isAvailable() ? i.track()->d0() / i.track()->d0Error() : -999.000",
      "(i.trackMomentumAtVtx().R() - i.trackMomentumOut().R()) / i.trackMomentumAtVtx().R()",
      "i.pt()>10 & i.hcalOverEcal()<0.15",
      "TMath::Abs(i.Eta()) < 2.5e0 && (int)i.charge() != 0",
      "i.fX == 1 && i.fY != 2 || i.fX <= 1 && i.fY >= 2",
      "(double)i.fX > 1",
      "(unsigned long)i.fX % 2",
      "(i.fX & 3) != 0",
   };
   for (auto e : good)
      EXPECT_TRUE(REX::REveUtil::VerifyObjectFilterOrTableExpression(e)) << e;

   const char *bad[] = {
      "i.Pt(); int x",
      "[]{ return 1; }()",
      "[]<%return 1;%>()",
      "i.Pt() // comment",
      "i.Pt() /* comment */",
      "'a'",
      "p->Pt()",
      "new int",
      "sizeof(i)",
      "std::abs::x",
      "i.Pt() > 1\n#define X",
      // Writes, pointer casts and addresses.
      "*(double*)4660 = 1",
      "((long(*)(long))4660)(1)",
      "*(long*)((long)&i + 8)",
      "(long)&i",
      "(&i)[1]",
      "(long&)i.fX",
      "double(i.fX)",
      "std::min<double>(i.fX, 1)",
      "i.fX = 1",
      "i.fX += 1",
      "++i.fX",
      "i.fX--",
   };
   for (auto e : bad)
      EXPECT_FALSE(REX::REveUtil::VerifyObjectFilterOrTableExpression(e)) << e;
}
