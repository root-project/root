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
#include <ROOT/REveLogo.hxx>
#include <ROOT/REveClient.hxx>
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
#include <ROOT/REveCalo.hxx>
#include <ROOT/REveDataCollection.hxx>
#include <ROOT/REveDataTable.hxx>
#include <ROOT/REveLine.hxx>
#include <ROOT/REveTrackPropagator.hxx>
#include <ROOT/REveProjectionManager.hxx>
#include <ROOT/REveStraightLineSet.hxx>
#include <ROOT/REveTrackSet.hxx>
#include <ROOT/REveWindowManager.hxx>
#include <ROOT/RLogger.hxx>

#include "TClass.h"
#include "TClassTable.h"
#include "TColor.h"
#include "TH2F.h"
#include "TNamed.h"
#include "TInterpreter.h"
#include "TMethod.h"
#include "TMethodArg.h"
#include "TString.h"

#include <chrono>
#include <future>
#include <memory>
#include <sstream>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace REX = ROOT::Experimental;

namespace {

/// Reaches the protected REveManager::ExecuteMIR(), which the MIR thread calls
/// for each MIR a client sends.
struct MIRCaller : REX::REveManager {
   static void Execute(const std::string &mir, REX::REveElement *el, const std::string &cls)
   {
      Execute(mir, el->GetElementId(), cls);
   }
   static void Execute(const std::string &mir, REX::ElementId_t id, const std::string &cls)
   {
      auto m = std::make_shared<MIR>(mir, id, cls, 0u);
      void (REX::REveManager::*exec)(std::shared_ptr<MIR>) = &MIRCaller::ExecuteMIR;
      (REX::gEve->*exec)(m);
   }
   using REX::REveManager::GetMIRRange;
   using REX::REveManager::IsMIRAutomaticSetter;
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
   {
      ROOT::RLogScopedDiagCount diags(REX::REveLog());
      ps->ExportToInterpreter("mir_args points");
      EXPECT_TRUE(diags.HasErrorOccurred());
   }
   ps->ExportToInterpreter("mir_args_points");
   EXPECT_EQ(gInterpreter->Calc("(Longptr_t)mir_args_points"), (Longptr_t)ps);
}

namespace {

/// Classes with marked methods, declared to the interpreter so that their
/// comments are available as in a dictionary.
const char *kMarkedClasses = R"(
namespace MIRTest {
class Calls : public ROOT::Experimental::REveElement {
public:
   int fCalls{0};
   std::string fText;
   Calls(const std::string &n) : ROOT::Experimental::REveElement(n) {}
   void Act(int n) { fCalls += n; }          // MIR{}
   virtual void Over(int n) { fCalls += n; } // A marked one. MIR{}
   void Hidden(int n) { fCalls += n; }       // MIR{}
   void Typo(int n) { fCalls += n; }         // MIR{cdoe}
   void Expr(const char *s) { fText = s; }   // MIR{ expr }
   void File(const char *s) { fText = s; }   // MIR{file}
   void Plain(int n) { fCalls += n; }
   void SetCount(int n) { fCalls = n; }
   void SetLabel(const std::string &s) { fText = s; }
   void Level(int n) { fCalls = n; }                  // MIR{range=2:100}
   void Frac(double f) { fCalls = (int)(f * 1000); } // MIR{range=0:1}
   void Pair(int a, int b) { fCalls = a + b; }        // MIR{range=0:1}
   void Backwards(int n) { fCalls = n; }              // MIR{range=5:1}
   void Throw(int n) { fCalls = n; throw std::runtime_error("MIRTest"); } // MIR{}
};
class Derived : public Calls {
public:
   Derived(const std::string &n) : Calls(n) {}
   void Over(int n) override { fCalls += 10 * n; }
   void Hidden(long n) { fCalls += 100 * n; }
};
}
// A class in the namespace of REve, which has automatic setters.
namespace ROOT::Experimental::REveMIRTest {
class Setters : public ROOT::Experimental::REveElement {
public:
   int fN{0};
   Setters() : ROOT::Experimental::REveElement("setters") {}
   void SetN(int n) { fN = n; }
   void SetM(int n) { fN = n; } // MIR{refuse}
};
}
)";

/// A new MIRTest::Derived; the number of calls and the text are read back
/// through the interpreter.
struct Marked {
   REX::REveElement *fEl{nullptr};

   Marked()
   {
      static bool declared = gInterpreter->Declare(kMarkedClasses);
      EXPECT_TRUE(declared);
      fEl = (REX::REveElement *)gInterpreter->Calc(
         "(Longptr_t)(ROOT::Experimental::REveElement*)new MIRTest::Derived(\"marked\")");
   }

   std::string Ptr() const
   {
      return "((MIRTest::Calls*)(ROOT::Experimental::REveElement*)" + std::to_string((Longptr_t)fEl) + ")";
   }
   long Calls() const { return gInterpreter->Calc((Ptr() + "->fCalls").c_str()); }
   std::string Text() const { return (const char *)gInterpreter->Calc((Ptr() + "->fText.c_str()").c_str()); }
};

} // namespace

// Which methods a MIR may call: automatic setters, marked methods and
// scene commands.
TEST_F(MIRArgs, CallableMethods)
{
   // An automatic setter.
   auto ps = Add(new REX::REvePointSet("points"));
   EXPECT_FALSE(Rejected("SetMainColor(7)", ps));
   EXPECT_EQ(ps->GetMainColor(), 7);
   // A setter with a string parameter and no marker.
   EXPECT_TRUE(Rejected(R"(SetNameTitle("a", "b"))", ps));
   EXPECT_EQ(ps->GetName(), "points");
   // Unmarked methods that are not setters.
   EXPECT_TRUE(Rejected("ExportToInterpreter(\"mir_args_x\")", ps));
   EXPECT_TRUE(Rejected("Destroy()", ps));
   EXPECT_EQ(ps->GetMother(), fScene);

   Marked m;
   Add(m.fEl);
   const std::string cls = "MIRTest::Derived";
   // A setter of the test class with a string parameter, and one with a
   // number: the class is not a REve class.
   EXPECT_TRUE(Rejected(R"(SetLabel("a"))", m.fEl, cls));
   EXPECT_TRUE(Rejected("SetCount(3)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 0);
   // Marked, and an override that has the marker of its base.
   EXPECT_FALSE(Rejected("Act(2)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 2);
   EXPECT_FALSE(Rejected("Over(1)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 12);
   // Through the base class the override runs.
   EXPECT_FALSE(Rejected("Over(1)", m.fEl, "MIRTest::Calls"));
   EXPECT_EQ(m.Calls(), 22);
   // Refused: a method that hides a marked one with other parameter types, an
   // unmarked method, and a method with an unknown tag.
   EXPECT_TRUE(Rejected("Hidden(1)", m.fEl, cls));
   EXPECT_TRUE(Rejected("Plain(1)", m.fEl, cls));
   EXPECT_TRUE(Rejected("Typo(1)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 22);
   // A setter of TAttMarker, a base of REvePointSet.
   EXPECT_FALSE(Rejected("SetMarkerColorAlpha(4, 0.5)", ps));
   EXPECT_EQ(ps->GetMarkerColor(), TColor::GetColorTransparent(4, 0.5));
   // MIR{range=lo:hi} clamps the argument; on a method that does not take one
   // number, or with lo above hi, the method is refused.
   EXPECT_FALSE(Rejected("Level(1000)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 100);
   EXPECT_FALSE(Rejected("Level(-5)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 2);
   EXPECT_FALSE(Rejected("Level(50)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 50);
   EXPECT_FALSE(Rejected("Frac(5.5)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 1000);
   EXPECT_FALSE(Rejected("Frac(-1e38)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 0);
   EXPECT_FALSE(Rejected("Frac(0.25)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 250);
   EXPECT_TRUE(Rejected("Pair(1, 1)", m.fEl, cls));
   EXPECT_TRUE(Rejected("Backwards(3)", m.fEl, cls));
   EXPECT_EQ(m.Calls(), 250);
   // Without a range, a floating-point argument is clamped to |x| <= 1e10.
   auto text = Add(new REX::REveText("text"));
   EXPECT_FALSE(Rejected("SetPosX(1e38)", text));
   EXPECT_FLOAT_EQ(text->GetPosition().fX, 1e10f);
   EXPECT_FALSE(Rejected("SetPosX(-99999999999)", text));
   EXPECT_FLOAT_EQ(text->GetPosition().fX, -1e10f);
   EXPECT_FALSE(Rejected("SetPosX(-0.25)", text));
   EXPECT_FLOAT_EQ(text->GetPosition().fX, -0.25f);
   // MIR{refuse} refuses an automatic setter.
   auto setters = (REX::REveElement *)gInterpreter->Calc(
      "(Longptr_t)(ROOT::Experimental::REveElement*)new ROOT::Experimental::REveMIRTest::Setters()");
   Add(setters);
   EXPECT_FALSE(Rejected("SetN(3)", setters));
   EXPECT_TRUE(Rejected("SetM(4)", setters));
   EXPECT_EQ(gInterpreter->Calc(("((ROOT::Experimental::REveMIRTest::Setters*)(ROOT::Experimental::REveElement*)" +
                                 std::to_string((Longptr_t)setters) + ")->fN")
                                   .c_str()),
             3);
   // MIR{expr} is called also in public mode; MIR{file} is called except in
   // public mode.
   fEve->SetHttpPublic(true);
   EXPECT_FALSE(Rejected(R"(Expr("i.Pt() > 1"))", m.fEl, cls));
   EXPECT_EQ(m.Text(), "i.Pt() > 1");
   EXPECT_TRUE(Rejected(R"(File("/tmp/x"))", m.fEl, cls));
   EXPECT_EQ(m.Text(), "i.Pt() > 1");
   fEve->SetHttpPublic(false);
   EXPECT_FALSE(Rejected(R"(File("/tmp/x"))", m.fEl, cls));
   EXPECT_EQ(m.Text(), "/tmp/x");

   // A scene command allows its exact call on its element, and nothing else.
   auto parent = Add(new REX::REvePointSet("parent"));
   parent->AddElement(new REX::REvePointSet("child"));
   fEve->GetWorld()->AddCommand("Clear", "sap-icon://delete", parent, "DestroyElements()");
   EXPECT_TRUE(Rejected("DestroyElements( )", parent));
   EXPECT_TRUE(Rejected("DestroyElements()", ps));
   EXPECT_EQ(parent->NumChildren(), 1);
   EXPECT_FALSE(Rejected("DestroyElements()", parent));
   EXPECT_EQ(parent->NumChildren(), 0);
}

namespace {
/// Reads the element of the MIR running on this thread.
struct MirContext : REX::REveElement {
   static REX::REveElement *Alpha() { return GetMirContext(); }
};
} // namespace

// A MIR whose call throws leaves no MIR context behind.
TEST_F(MIRArgs, ThrowingCallClearsTheContext)
{
#ifdef _WIN32
   GTEST_SKIP() << "On Windows an exception does not unwind through the interpreter's call wrapper.";
#endif
   Marked m;
   Add(m.fEl);
   EXPECT_TRUE(Rejected("Throw(7)", m.fEl, "MIRTest::Derived"));
   EXPECT_EQ(m.Calls(), 7);
   EXPECT_EQ(MirContext::Alpha(), nullptr);
}

// Server code hands work to the MIR thread with ScheduleCallAsMIR(). The call
// runs there in a change cycle, after the entries queued before the call, and
// without the checks of a client's MIR: in public mode the call reaches a
// MIR{file} method that is refused to a client's MIR queued before the call. A
// call that throws is logged as a MIR is, and the next entry still runs.
TEST_F(MIRArgs, ScheduledCall)
{
   Marked m;
   Add(m.fEl);
   // A scene accepts changes only while it has a subscriber. This one has a
   // connection id that the web window does not have, so the send reaches
   // nobody.
   auto scene = fEve->SpawnNewScene("scheduled call");
   auto win = fEve->GetWebWindow();
   scene->AddSubscriber(std::make_unique<REX::REveClient>(999999u, win));
   auto ps = new REX::REvePointSet("points");
   scene->AddElement(ps);
   const auto test_thread = std::this_thread::get_id();

   ROOT::RLogScopedDiagCount diags(REX::REveLog());
   std::promise<void> ran;
   long long errors_before = -1;
   bool on_mir_thread = false;
   bool accepting = false;

   fEve->SetHttpPublic(true);
   fEve->ScheduleMIR(R"(File("/tmp/mir"))", m.fEl->GetElementId(), "MIRTest::Derived", 0);
   fEve->ScheduleCallAsMIR([] { throw std::runtime_error("ScheduledCall"); });
   fEve->ScheduleCallAsMIR([&] {
      errors_before = diags.GetAccumulatedErrors();
      on_mir_thread = std::this_thread::get_id() != test_thread;
      accepting = scene->IsAcceptingChanges();
      ps->SetMainColor(5);
      gInterpreter->ProcessLine((m.Ptr() + "->File(\"/tmp/call\");").c_str());
      ran.set_value();
   });
   ASSERT_EQ(ran.get_future().wait_for(std::chrono::seconds(60)), std::future_status::ready);
   // BeginChange() waits until the MIR thread has ended its change cycle.
   fEve->BeginChange();
   fEve->EndChange();
   fEve->SetHttpPublic(false);

   EXPECT_TRUE(on_mir_thread);
   EXPECT_TRUE(accepting);
   // The client's MIR was refused and the throwing call was logged.
   EXPECT_EQ(errors_before, 2);
   EXPECT_EQ(m.Text(), "/tmp/call");
   EXPECT_EQ(ps->GetMainColor(), 5);

   scene->RemoveSubscriber(999999u);
   scene->DestroyElements();
}

// The calls that the client of the window manager sends, EveWindowManager.js
// and EveWindowLayout.js, are MIR-callable and act. In public mode
// REveWindowManager refuses the layout edits and the layout stays as it was,
// while the program's own edits go through.
TEST_F(MIRArgs, WindowManagerClientCalls)
{
   auto wm = fEve->GetWindowManager();
   auto viewers = fEve->GetViewers();
   auto va = fEve->SpawnNewViewer("MIR WM A"), vb = fEve->SpawnNewViewer("MIR WM B");
   // A view creator cannot be removed: this one replaces that of the test
   // REveWindowManager.NewView, which expects its name alone.
   wm->AddViewCreator("WM test", [] { return REX::gEve->SpawnNewViewer("MIR WM new"); });
   auto layout = wm->NewLayout("MIR client");
   auto s0 = layout->NewSlot(), s1 = layout->NewSlot(), s2 = layout->NewSlot();
   const std::string slot_cls = "ROOT::Experimental::REveWindowSlot";
   const std::string wm_cls = "ROOT::Experimental::REveWindowManager";
   auto id = [](REX::REveElement *el) { return std::to_string(el->GetElementId()); };
   auto ids = [](REX::REveWindowPack *p) {
      std::vector<REX::ElementId_t> v;
      for (auto c : p->RefChildren())
         v.push_back(c->GetElementId());
      return v;
   };

   EXPECT_FALSE(Rejected("SetViewerById(" + id(va) + ")", s0, slot_cls));
   EXPECT_EQ(s0->GetViewer(), va);
   EXPECT_FALSE(Rejected("SetWeight(0.33333)", s0, slot_cls));
   EXPECT_FLOAT_EQ(s0->GetWeight(), 0.33333f);
   EXPECT_FALSE(Rejected("SwapContentWith(" + id(s1) + ")", s0, slot_cls));
   EXPECT_EQ(s1->GetViewer(), va);
   EXPECT_FALSE(Rejected("Dock(" + id(vb) + ", false, true)", s1, slot_cls));
   EXPECT_EQ(layout->GetSlot(1)->GetViewer(), vb);
   EXPECT_FALSE(Rejected(R"(NewView("WM test"))", s0, slot_cls));
   ASSERT_NE(s0->GetViewer(), nullptr);
   EXPECT_EQ(s0->GetViewer()->GetName(), "MIR WM new");
   EXPECT_FALSE(Rejected("RemoveSlot(" + id(s2) + ")", wm, wm_cls));
   EXPECT_EQ(layout->NumChildren(), 3);
   EXPECT_FALSE(Rejected("DuplicateLayout(" + id(layout) + R"(, "MIR copy"))", wm, wm_cls));
   auto copy = wm->GetLayout("MIR copy");
   ASSERT_NE(copy, nullptr);
   EXPECT_FALSE(Rejected("RemoveLayout(" + id(copy) + ")", wm, wm_cls));
   EXPECT_EQ(wm->GetLayout("MIR copy"), nullptr);
   EXPECT_FALSE(Rejected("ConnectClient()", va, "ROOT::Experimental::REveViewer"));
   EXPECT_FALSE(Rejected("DisconnectClient()", va, "ROOT::Experimental::REveViewer"));

   // A weight from a MIR is clamped into the range of SetWeight().
   EXPECT_FALSE(Rejected("SetWeight(1e9)", s0, slot_cls));
   EXPECT_FLOAT_EQ(s0->GetWeight(), 1e4f);
   EXPECT_FALSE(Rejected("SetWeight(1e-9)", s0, slot_cls));
   EXPECT_FLOAT_EQ(s0->GetWeight(), 1e-4f);

   fEve->SetHttpPublic(true);
   auto slots = ids(layout);
   auto viewer0 = s0->GetViewer();
   for (const std::string &mir : {"SetViewerById(" + id(va) + ")", std::string("SetWeight(3)"),
                                  "SwapContentWith(" + id(layout->GetSlot(1)) + ")",
                                  "Dock(" + id(va) + ", true, false)", std::string(R"(NewView("WM test"))")})
      MIRCaller::Execute(mir, s0, slot_cls);
   MIRCaller::Execute("RemoveSlot(" + id(s0) + ")", wm, wm_cls);
   MIRCaller::Execute("DuplicateLayout(" + id(layout) + R"(, "MIR copy"))", wm, wm_cls);
   MIRCaller::Execute("RemoveLayout(" + id(layout) + ")", wm, wm_cls);
   EXPECT_EQ(ids(layout), slots);
   EXPECT_EQ(s0->GetViewer(), viewer0);
   EXPECT_FLOAT_EQ(s0->GetWeight(), 1e-4f);
   EXPECT_EQ(wm->GetLayout("MIR copy"), nullptr);
   EXPECT_EQ(wm->GetLayout("MIR client"), layout);
   // The program's own edits.
   s0->SetViewer(va);
   EXPECT_EQ(s0->GetViewer(), va);
   fEve->SetHttpPublic(false);

   layout->Destroy();
   for (auto v : {va, vb, viewer0})
      if (v->GetMother() == viewers)
         v->Destroy();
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
      // TObject members that are const but print or draw.
      "i.GetPDG()->Print()",
      "i.DrawClone()",
   };
   for (auto e : bad)
      EXPECT_FALSE(REX::REveUtil::VerifyObjectFilterOrTableExpression(e)) << e;
}

namespace {

/// The automatic setters of the REve element classes, and the methods with a
/// MIR range, with the range. One added here needs review: a setter that takes
/// an index must check it, and one whose argument bounds a loop, a size or a
/// divisor needs a range.
const char *kAutomaticSetters[] = {
   "REveBox::SetVertex(Int_t, Float_t, Float_t, Float_t)",
   "REveBoxProjected::SetDebugCornerPoints(Bool_t)",
   "REveBoxSet::SetDrawConeCap(Bool_t)",
   "REveBoxSet::SetInstanceShape(ROOT::Experimental::REveBoxSet::EInstanceShape_e)",
   "REveCalo2D::SetScaleAbs(Bool_t)",
   "REveCalo3D::SetFrameTransparency(Char_t)",
   "REveCalo3D::SetFrameWidth(Float_t)",
   "REveCalo3D::SetRnrBarrelFrame(Bool_t)",
   "REveCalo3D::SetRnrEndCapFrame(Bool_t)",
   "REveCalo3D::SetRnrFrame(Bool_t, Bool_t)",
   "REveCaloData::SetEps(Float_t)",
   "REveCaloData::SetSliceColor(Int_t, Color_t)",
   "REveCaloData::SetSliceThreshold(Int_t, Float_t)",
   "REveCaloData::SetSliceTransparency(Int_t, Char_t)",
   "REveCaloData::SetWrapTwoPi(Bool_t)",
   "REveCaloLego::SetAutoRebin(Bool_t)",
   "REveCaloLego::SetBoxMode(ROOT::Experimental::REveCaloLego::EBoxMode_e)",
   "REveCaloLego::SetCellPixelFontSize(Int_t)",
   "REveCaloLego::SetDrawHPlane(Bool_t)",
   "REveCaloLego::SetDrawNumberCellPixels(Int_t)",
   "REveCaloLego::SetFixedHeightValIn2DMode(float)",
   "REveCaloLego::SetFontColor(Color_t)",
   "REveCaloLego::SetGridColor(Color_t)",
   "REveCaloLego::SetHPlaneVal(Float_t)",
   "REveCaloLego::SetHasFixedHeightIn2DMode(bool)",
   "REveCaloLego::SetNZSteps(Int_t)",
   "REveCaloLego::SetNormalizeRebin(Bool_t)",
   "REveCaloLego::SetPixelsPerBin(Int_t)",
   "REveCaloLego::SetPlaneColor(Color_t)",
   "REveCaloLego::SetPlaneTransparency(Char_t)",
   "REveCaloLego::SetProjection(ROOT::Experimental::REveCaloLego::EProjection_e)",
   "REveCaloViz::SetAutoRange(Bool_t)",
   "REveCaloViz::SetBackwardEndCapPos(Float_t)",
   "REveCaloViz::SetBarrelRadius(Float_t)",
   "REveCaloViz::SetDataSliceColor(Int_t, Color_t)",
   "REveCaloViz::SetDataSliceThreshold(Int_t, Float_t)",
   "REveCaloViz::SetEndCapPos(Float_t)",
   "REveCaloViz::SetEta(Float_t, Float_t)",
   "REveCaloViz::SetForwardEndCapPos(Float_t)",
   "REveCaloViz::SetMaxTowerH(Float_t) range=0:10000",
   "REveCaloViz::SetMaxValAbs(Float_t) range=0.001:1e+09",
   "REveCaloViz::SetPhi(Float_t)",
   "REveCaloViz::SetPhiRng(Float_t)",
   "REveCaloViz::SetPhiWithRng(Float_t, Float_t)",
   "REveCaloViz::SetPlotEt(Bool_t)",
   "REveCaloViz::SetScaleAbs(Bool_t)",
   "REveCaloViz::SetValueIsColor(Bool_t)",
   "REveCamera::SetOrthoZoom(float)",
   "REveCompound::SetMainColor(Color_t)",
   "REveCompound::SetMainTransparency(Char_t)",
   "REveCompoundProjected::SetMainColor(Color_t)",
   "REveDataCollection::SetLayer(int)",
   "REveDataCollection::SetMainColor(Color_t)",
   "REveDataColumn::SetPrecision(Int_t) range=0:15",
   "REveDataItemList::SetItemColorRGB(Int_t, UChar_t, UChar_t, UChar_t)",
   "REveDataItemList::SetItemVisible(Int_t, Bool_t)",
   "REveDigitSet::SetAntiFlick(Bool_t)",
   "REveDigitSet::SetDetIdsAsSecondaryIndices(Bool_t)",
   "REveDigitSet::SetDisableLighting(Bool_t)",
   "REveDigitSet::SetHighlightFrame(Bool_t)",
   "REveDigitSet::SetHistoButtons(Bool_t)",
   "REveDigitSet::SetMainColor(Color_t)",
   "REveDigitSet::SetRenderMode(ROOT::Experimental::REveDigitSet::ERenderMode_e)",
   "REveDigitSet::SetSelectViaFrame(Bool_t)",
   "REveElement::SetMainAlpha(Float_t)",
   "REveElement::SetMainColor(Color_t)",
   "REveElement::SetMainColorPixel(Pixel_t)",
   "REveElement::SetMainColorRGB(UChar_t, UChar_t, UChar_t)",
   "REveElement::SetMainTransparency(Char_t)",
   "REveElement::SetPickable(Bool_t)",
   "REveElement::SetPickableRecursively(Bool_t)",
   "REveEllipsoid::SetPhiStep(float) range=0.001:1",
   "REveGeoOverlapTable::SetCrossSize(float)",
   "REveGeoOverlapTable::SetMarkerSize(float)",
   "REveGeoOverlapTable::SetPrecision(double)",
   "REveGeoShape::SetNSegments(Int_t) range=0:1000",
   "REveJetCone::SetCylinder(Float_t, Float_t)",
   "REveJetCone::SetNDiv(Int_t) range=4:720",
   "REveJetCone::SetRadius(Float_t)",
   "REveLine::SetLineColor(Color_t)",
   "REveLine::SetLineStyle(Style_t)",
   "REveLine::SetLineWidth(Width_t)",
   "REveLine::SetMarkerColor(Color_t)",
   "REveLine::SetRnrLine(Bool_t)",
   "REveLine::SetRnrPoints(Bool_t)",
   "REveLine::SetSmooth(Bool_t)",
   "REveLogo::SetOpacity(Float_t)",
   "REveLogo::SetPosition(Float_t, Float_t)",
   "REveLogo::SetResizable(Bool_t)",
   "REveLogo::SetSize(Float_t)",
   "REveLogo::SetSource(ROOT::Experimental::REveLogo::EImageSource_e)",
   "REveLogo::SetUnits(ROOT::Experimental::REveLogo::EUnits)",
   "REvePointSet::SetMarkerColor(Color_t)",
   "REvePointSet::SetMarkerSize(Size_t)",
   "REvePointSet::SetMarkerStyle(Style_t)",
   "REvePointSetArray::SetMarkerColor(Color_t)",
   "REvePointSetArray::SetMarkerSize(Size_t)",
   "REvePointSetArray::SetMarkerStyle(Style_t)",
   "REvePointSetArray::SetRange(Double_t, Double_t)",
   "REveProjected::SetDepth(Float_t)",
   "REveProjectionAxis::SetAxesMode(ROOT::Experimental::REveProjectionAxis::EAxesMode_e)",
   "REveProjectionAxis::SetDrawCenter(Bool_t)",
   "REveProjectionAxis::SetDrawOrigin(Bool_t)",
   "REveProjectionAxis::SetLabMode(ROOT::Experimental::REveProjectionAxis::ELabMode_e)",
   "REveProjectionAxis::SetNdivisions(Int_t) range=0:9999",
   "REveProjectionAxis::SetRangeFactor(Float_t) range=1:10",
   "REveProjectionAxis::SetUseFgColor(Bool_t)",
   "REveProjectionManager::SetCenter(Float_t, Float_t, Float_t)",
   "REveProjectionManager::SetCurrentDepth(Float_t)",
   "REveProjectionManager::SetImportEmpty(Bool_t)",
   "REveProjectionManager::SetProjection(ROOT::Experimental::REveProjection::EPType_e)",
   "REveRGBAPalette::SetDefaultColor(Color_t)",
   "REveRGBAPalette::SetDefaultColorPixel(Pixel_t)",
   "REveRGBAPalette::SetDefaultColorRGBA(UChar_t, UChar_t, UChar_t, UChar_t)",
   "REveRGBAPalette::SetFixColorRange(Bool_t)",
   "REveRGBAPalette::SetInterpolate(Bool_t)",
   "REveRGBAPalette::SetLimits(Int_t, Int_t)",
   "REveRGBAPalette::SetLimitsScaleMinMax(Int_t, Int_t)",
   "REveRGBAPalette::SetMax(Int_t)",
   "REveRGBAPalette::SetMin(Int_t)",
   "REveRGBAPalette::SetMinMax(Int_t, Int_t)",
   "REveRGBAPalette::SetOverColor(Color_t)",
   "REveRGBAPalette::SetOverColorPixel(Pixel_t)",
   "REveRGBAPalette::SetOverColorRGBA(UChar_t, UChar_t, UChar_t, UChar_t)",
   "REveRGBAPalette::SetOverflowAction(Int_t)",
   "REveRGBAPalette::SetShowDefValue(Bool_t)",
   "REveRGBAPalette::SetUIDoubleRep(Bool_t, Double_t, Double_t)",
   "REveRGBAPalette::SetUnderColor(Color_t)",
   "REveRGBAPalette::SetUnderColorPixel(Pixel_t)",
   "REveRGBAPalette::SetUnderColorRGBA(UChar_t, UChar_t, UChar_t, UChar_t)",
   "REveRGBAPalette::SetUnderflowAction(Int_t)",
   "REveSMorph::SetCx(Float_t) range=-2:2",
   "REveSMorph::SetEquiSurf(Bool_t)",
   "REveSMorph::SetPLevel(Int_t) range=3:100",
   "REveSMorph::SetPhiMean(Float_t) range=0:1",
   "REveSMorph::SetPhiRange(Float_t) range=0:1",
   "REveSMorph::SetRadius(Float_t)",
   "REveSMorph::SetRz(Float_t) range=-2:2",
   "REveSMorph::SetTLevel(Int_t) range=2:100",
   "REveSMorph::SetTexX0(Float_t) range=-2:2",
   "REveSMorph::SetTexXC(Float_t) range=-8:8",
   "REveSMorph::SetTexY0(Float_t) range=-2:2",
   "REveSMorph::SetTexYC(Float_t) range=-8:8",
   "REveSMorph::SetTexYOff(Float_t) range=-1:1",
   "REveSMorph::SetThetaMax(Float_t) range=0:1",
   "REveSMorph::SetThetaMin(Float_t) range=0:1",
   "REveSMorph::SetTx(Float_t) range=-2:2",
   "REveScene::SetIsOverlay(bool)",
   "REveSecondarySelectable::SetAlwaysSecSelect(Bool_t)",
   "REveSelection::SetHiddenEdgeColorRGB(UChar_t, UChar_t, UChar_t)",
   "REveSelection::SetVisibleEdgeColorRGB(UChar_t, UChar_t, UChar_t)",
   "REveShape::SetDrawFrame(Bool_t)",
   "REveShape::SetFillAlpha(UChar_t)",
   "REveShape::SetFillColor(Color_t)",
   "REveShape::SetHighlightFrame(Bool_t)",
   "REveShape::SetLineAlpha(UChar_t)",
   "REveShape::SetLineColor(Color_t)",
   "REveShape::SetLineWidth(Float_t)",
   "REveShape::SetMainColor(Color_t)",
   "REveShape::SetMiniFrame(Bool_t)",
   "REveStraightLineSet::SetDepthTest(Bool_t)",
   "REveStraightLineSet::SetLine(int, Float_t, Float_t, Float_t, Float_t, Float_t, Float_t)",
   "REveStraightLineSet::SetLineColor(Color_t)",
   "REveStraightLineSet::SetRnrLines(Bool_t)",
   "REveStraightLineSet::SetRnrMarkers(Bool_t)",
   "REveTableViewInfo::SetDisplayedCollection(ROOT::Experimental::ElementId_t)",
   "REveText::SetExtraBorder(float)",
   "REveText::SetFontHinting(Float_t)",
   "REveText::SetFontSize(float)",
   "REveText::SetFontWeight(Float_t)",
   "REveText::SetMode(Int_t)",
   "REveText::SetPosX(float)",
   "REveText::SetPosY(float)",
   "REveText::SetResizable(Bool_t)",
   "REveText::SetTextAlign(Int_t, Int_t)",
   "REveText::SetTextColor(Color_t)",
   "REveTrack::SetDpDs(Double_t)",
   "REveTrack::SetLabel(Int_t)",
   "REveTrackList::SetLineColor(Color_t)",
   "REveTrackList::SetLineStyle(Style_t)",
   "REveTrackList::SetLineWidth(Width_t)",
   "REveTrackList::SetMainColor(Color_t)",
   "REveTrackList::SetMarkerColor(Color_t)",
   "REveTrackList::SetMarkerSize(Size_t)",
   "REveTrackList::SetMarkerStyle(Style_t)",
   "REveTrackList::SetRecurse(Bool_t)",
   "REveTrackList::SetRnrLine(Bool_t)",
   "REveTrackList::SetRnrPoints(Bool_t)",
   "REveTrackListProjected::SetDepth(Float_t)",
   "REveTrackPropagator::SetDelta(Double_t) range=0.0001:10",
   "REveTrackPropagator::SetEditPathMarks(Bool_t)",
   "REveTrackPropagator::SetFitCluster2Ds(Bool_t)",
   "REveTrackPropagator::SetFitDaughters(Bool_t)",
   "REveTrackPropagator::SetFitDecay(Bool_t)",
   "REveTrackPropagator::SetFitLineSegments(Bool_t)",
   "REveTrackPropagator::SetFitReferences(Bool_t)",
   "REveTrackPropagator::SetMagField(Double_t, Double_t, Double_t)",
   "REveTrackPropagator::SetMaxAng(Double_t) range=0.1:90",
   "REveTrackPropagator::SetMaxOrbs(Double_t) range=0.01:100",
   "REveTrackPropagator::SetMaxR(Double_t)",
   "REveTrackPropagator::SetMaxStep(Double_t) range=0.01:1000",
   "REveTrackPropagator::SetMaxZ(Double_t)",
   "REveTrackPropagator::SetProjTrackBreaking(UChar_t)",
   "REveTrackPropagator::SetRnrCluster2Ds(Bool_t)",
   "REveTrackPropagator::SetRnrDaughters(Bool_t)",
   "REveTrackPropagator::SetRnrDecay(Bool_t)",
   "REveTrackPropagator::SetRnrFV(Bool_t)",
   "REveTrackPropagator::SetRnrPTBMarkers(Bool_t)",
   "REveTrackPropagator::SetRnrReferences(Bool_t)",
   "REveTrackPropagator::SetStepper(ROOT::Experimental::REveTrackPropagator::EStepper_e)",
   "REveTrackSet::SetLineWidth(Float_t)",
   "REveTrackSet::SetMainColor(Color_t)",
   "REveTrackSet::SetSamples(Int_t) range=1:64",
   "REveTrackSet::SetScreenWidth(Bool_t)",
   "REveTrackSet::SetStrokeColor(int, Color_t)",
   "REveTrackSet::SetStrokeColorRGBA(int, UChar_t, UChar_t, UChar_t, UChar_t)",
   "REveTrackSet::SetStrokeVisible(int, bool)",
   "REveViewer::SetAxesAtten(Float_t) range=0:4",
   "REveViewer::SetAxesBBox(Float_t, Float_t, Float_t, Float_t, Float_t, Float_t)",
   "REveViewer::SetAxesColor(Color_t)",
   "REveViewer::SetAxesFontSize(Float_t) range=0.004:0.05",
   "REveViewer::SetAxesType(int)",
   "REveViewer::SetAxesUpAxis(int)",
   "REveViewer::SetBlackBackground(bool)",
   "REveViewer::SetCameraByElementId(ROOT::Experimental::ElementId_t)",
   "REveViewer::SetCameraCenter(ROOT::Experimental::REveViewer::ECameraCenter)",
   "REveViewer::SetCameraType(ROOT::Experimental::REveCamera::ECameraType)",
   "REveViewer::SetExtrapolateMotion(bool)",
   "REveViewer::SetLightScale(Float_t)",
   "REveViewer::SetRenderMaxHz(Float_t) range=0:120",
   "REveViewer::SetToneMapKnee(Float_t)",
   "REveViewer::SetToneMapMode(Int_t)",
   "REveViewer::SetTooltipAlpha(Float_t) range=0:1",
   "REveViewer::SetTooltipFontSize(Float_t) range=0.004:0.05",
   "REveViewerList::SetColorBrightness(Float_t)",
   "REveViewerList::SetShowTooltip(Bool_t)",
   "REveWindowPack::NewSlot(float) range=0.0001:10000",
   "REveWindowPack::SetVertical(bool)",
   "REveWindowSlot::SetViewerById(unsigned int)",
   "REveWindowSlot::SetWeight(float) range=0.0001:10000",
   "TAttLine::SetLineColorAlpha(Color_t, Float_t)",
   "TAttLine::SetLineStyle(Style_t)",
   "TAttLine::SetLineWidth(Width_t)",
   "TAttMarker::SetMarkerColor(Color_t)",
   "TAttMarker::SetMarkerColorAlpha(Color_t, Float_t)",
   "TAttMarker::SetMarkerSize(Size_t)",
   "TAttMarker::SetMarkerStyle(Style_t)",
};

/// "Class::Method(types)" of `meth`, without the namespace of REve.
std::string Signature(TMethod &meth)
{
   std::string s = std::string(meth.GetClass()->GetName()) + "::" + meth.GetName() + "(";
   bool first = true;
   for (auto *ma : TRangeDynCast<TMethodArg>(meth.GetListOfMethodArgs())) {
      s += (first ? "" : ", ") + std::string(ma->GetFullTypeName());
      first = false;
   }
   s += ")";
   const std::string ns = "ROOT::Experimental::";
   return s.rfind(ns, 0) == 0 ? s.substr(ns.size()) : s;
}

} // namespace

// The automatic setters and the methods with a MIR range that ExecuteMIR()
// finds by name in every REve element class are the ones listed in
// kAutomaticSetters.
TEST(MIRSetters, AutomaticSetters)
{
   REX::REveManager::Create();
   TClass *elem_cls = TClass::GetClass<REX::REveElement>();
   std::set<std::string> found;
   // Loading a class can add to the class table, which TClassTable::Next()
   // cannot follow, so the names are taken from the table first.
   std::vector<std::string> classes;
   TClassTable::Init();
   while (const char *name = TClassTable::Next())
      if (std::string_view(name).rfind("ROOT::Experimental::REve", 0) == 0)
         classes.emplace_back(name);
   for (auto &name : classes) {
      TClass *cls = TClass::GetClass(name.c_str());
      if (!cls || !cls->InheritsFrom(elem_cls))
         continue;
      std::set<std::string> names;
      for (auto *m : TRangeDynCast<TMethod>(cls->GetListOfAllPublicMethods()))
         names.insert(m->GetName());
      for (auto &n : names) {
         TMethod *m = cls->GetMethodAllAny(n.c_str());
         double lo = 0, hi = 0;
         if (m && MIRCaller::IsMIRAutomaticSetter(*m))
            found.insert(Signature(*m));
         else if (m && MIRCaller::GetMIRRange(*m, lo, hi))
            found.insert(Signature(*m) + " range=" + TString::Format("%g:%g", lo, hi).Data());
      }
   }
   std::set<std::string> listed(std::begin(kAutomaticSetters), std::end(kAutomaticSetters));
   for (auto &s : found)
      EXPECT_TRUE(listed.count(s)) << "not listed: \"" << s << "\",";
   for (auto &s : listed)
      EXPECT_TRUE(found.count(s)) << "listed, not found: \"" << s << "\",";
}

// The manager is not a MIR target: element id 0 is refused.
TEST_F(MIRArgs, ManagerIsNoTarget)
{
   auto ps = Add(new REX::REvePointSet("points"));
   fEve->SetHttpPublic(true);
   for (const std::string &mir :
        {std::string("SetHttpPublic(false)"), "BrowseElement(" + std::to_string(ps->GetElementId()) + ")"}) {
      ROOT::RLogScopedDiagCount diags(REX::REveLog());
      MIRCaller::Execute(mir, REX::ElementId_t(0), "ROOT::Experimental::REveManager");
      EXPECT_TRUE(diags.HasErrorOccurred()) << mir;
   }
   EXPECT_TRUE(fEve->GetHttpPublic());
   fEve->SetHttpPublic(false);
}

// The automatic setters that take an index or a type check it, and a palette
// keeps its colour array bounded.
TEST_F(MIRArgs, IndexOutOfRange)
{
   auto box = Add(new REX::REveBox("box"));
   EXPECT_TRUE(Rejected("SetVertex(8, 1, 2, 3)", box));
   EXPECT_TRUE(Rejected("SetVertex(-1, 1, 2, 3)", box));
   EXPECT_FALSE(Rejected("SetVertex(7, 1, 2, 3)", box));
   EXPECT_FLOAT_EQ(box->GetVertex(7)[2], 3);

   auto calo = Add(new REX::REveCaloDataHist());
   calo->AddHistogram(new TH2F("mir_args_range_h", "", 10, -1, 1, 10, -1, 1));
   EXPECT_TRUE(Rejected("SetSliceColor(1, 2)", calo));
   EXPECT_TRUE(Rejected("SetSliceThreshold(-1, 1.5)", calo));
   EXPECT_TRUE(Rejected("SetSliceTransparency(1, 50)", calo));
   auto calo3d = Add(new REX::REveCalo3D(calo));
   EXPECT_TRUE(Rejected("SetDataSliceColor(1, 2)", calo3d));
   EXPECT_FALSE(Rejected("SetDataSliceColor(0, 2)", calo3d));
   EXPECT_EQ(calo->GetSliceColor(0), 2);

   auto coll = Add(new REX::REveDataCollection("coll"));
   coll->SetItemClass(TNamed::Class());
   static TNamed item("item", "");
   coll->AddItem(&item, "item", "");
   auto items = coll->GetItemList();
   EXPECT_TRUE(Rejected("SetItemVisible(1, false)", items));
   EXPECT_TRUE(Rejected("SetItemColorRGB(-1, 1, 2, 3)", items));
   EXPECT_FALSE(Rejected("SetItemVisible(0, false)", items));

   auto bs = Add(new REX::REveBoxSet("boxes"));
   bs->Reset(REX::REveBoxSet::kBT_Vertices, kFALSE, 16);
   Float_t verts[24] = {};
   bs->AddVertices(verts);
   EXPECT_TRUE(Rejected("SetCurrentDigit(0)", bs)); // MIR{refuse}, checked for C++ callers
   {
      ROOT::RLogScopedDiagCount diags(REX::REveLog());
      bs->SetCurrentDigit(1);
      EXPECT_TRUE(diags.HasErrorOccurred());
   }

   auto ls = Add(new REX::REveStraightLineSet("lines"));
   ls->AddLine(0, 0, 0, 1, 1, 1);
   EXPECT_TRUE(Rejected("SetLine(1, 0, 0, 0, 2, 2, 2)", ls));
   EXPECT_FALSE(Rejected("SetLine(0, 0, 0, 0, 2, 2, 2)", ls));

   auto ts = Add(new REX::REveTrackSet("tracks"));
   EXPECT_TRUE(Rejected("SetStrokeColor(0, 2)", ts));
   EXPECT_TRUE(Rejected("SetStrokeColorRGBA(0, 1, 2, 3, 4)", ts));
   EXPECT_TRUE(Rejected("SetStrokeVisible(0, false)", ts));

   auto pm = Add(new REX::REveProjectionManager(REX::REveProjection::kPT_RPhi));
   for (const char *mir : {"SetProjection(0)", "SetProjection(8)", "SetProjection(-1)", "SetProjection(1000000)"})
      EXPECT_TRUE(Rejected(mir, pm)) << mir;
   EXPECT_EQ(pm->GetProjection()->GetType(), REX::REveProjection::kPT_RPhi);

   auto viewer = fEve->GetDefaultViewer();
   EXPECT_TRUE(Rejected("SetCameraType(99)", viewer));
   EXPECT_NE(viewer->GetCamera(), nullptr);

   auto logo = Add(new REX::REveLogo("logo.png"));
   EXPECT_TRUE(Rejected("SetUnits(2)", logo));
   EXPECT_EQ(logo->GetUnits(), REX::REveLogo::kViewport);
   EXPECT_FALSE(Rejected("SetUnits(1)", logo));
   EXPECT_EQ(logo->GetUnits(), REX::REveLogo::kPixels);

   // The colour array of a palette stays bounded, and a value outside the
   // fixed colour range gets the colour at the nearer end.
   auto pal = Add(new REX::REveRGBAPalette(0, 100));
   EXPECT_FALSE(Rejected("SetFixColorRange(true)", pal));
   EXPECT_FALSE(Rejected("SetMinMax(-1000, 1000)", pal));
   const UChar_t *c = pal->ColorFromValue(-500);
   EXPECT_EQ(c, pal->ColorFromValue(0));
   EXPECT_FALSE(Rejected("SetFixColorRange(false)", pal));
   EXPECT_FALSE(Rejected("SetMinMax(-2147483648, 2147483647)", pal));
   EXPECT_NE(pal->ColorFromValue(0), nullptr);
   EXPECT_FALSE(Rejected("SetMinMax(10, 5)", pal));
   EXPECT_NE(pal->ColorFromValue(7), nullptr);
}

// An invalid column expression adds no column; the column is not leaked.
TEST(REveSetterFixes, AddNewColumnInvalid)
{
   REX::REveManager::Create();
   auto coll = new REX::REveDataCollection("coll");
   coll->SetItemClass(TNamed::Class());
   auto table = new REX::REveDataTable("table");
   table->SetCollection(coll);
   REX::gEve->GetEventScene()->AddElement(coll);
   REX::gEve->GetEventScene()->AddElement(table);
   table->AddNewColumn("i.GetUniqueID()", "id");
   EXPECT_EQ(table->NumChildren(), 1);
   ROOT::RLogScopedDiagCount diags(REX::REveLog());
   table->AddNewColumn("i.NoSuchMethod()", "bad");
   EXPECT_EQ(table->NumChildren(), 1);
   REX::gEve->GetEventScene()->DestroyElements();
}

namespace {
/// Reaches the field of the propagator.
struct Propagator : REX::REveTrackPropagator {
   REX::REveMagField *Field() const { return fMagFieldObj; }
};
} // namespace

// SetMagField() gives an owned constant field the new value instead of a new
// field object.
TEST(REveSetterFixes, SetMagFieldReuses)
{
   Propagator prop;
   prop.SetMagField(0, 0, 2);
   REX::REveMagField *field = prop.Field();
   prop.SetMagField(0, 0, 3);
   EXPECT_EQ(prop.Field(), field);
   EXPECT_DOUBLE_EQ(prop.GetMagField(0, 0, 0).fZ, 3);
}

namespace {
/// Reaches the protected DoubleToInt().
struct Palette : REX::REveRGBAPalette {
   using REX::REveRGBAPalette::DoubleToInt;
   using REX::REveRGBAPalette::REveRGBAPalette;
};
} // namespace

// SetUIDoubleRep() refuses a factor of 0, by which DoubleToInt() would divide.
TEST(REveSetterFixes, SetUIDoubleRepFactor)
{
   Palette pal(0, 100);
   ROOT::RLogScopedDiagCount diags(REX::REveLog());
   pal.SetUIDoubleRep(true, 0, 1);
   EXPECT_TRUE(diags.HasErrorOccurred());
   EXPECT_EQ(pal.DoubleToInt(7), 7);
   pal.SetUIDoubleRep(true, 2, 1);
   EXPECT_EQ(pal.DoubleToInt(7), 3);
}

// The code WriteVizParams() writes runs, with a name that has quotes,
// backslashes and a line break.
TEST(REveSetterFixes, VizParamsRun)
{
   REX::REveManager::Create();
   auto line = new REX::REveLine("a \"quoted\" \\ name\n", "title");
   line->SetMainTransparency(30);
   std::ostringstream out;
   line->WriteVizParams(out, "x");
   std::string code = "[]{ auto *x = new ROOT::Experimental::REveLine(); " + out.str() + " return (Longptr_t)x; }()";
   auto copy = (REX::REveLine *)gInterpreter->Calc(code.c_str());
   ASSERT_NE(copy, nullptr) << out.str();
   EXPECT_EQ(copy->GetName(), line->GetName());
   EXPECT_EQ(copy->GetTitle(), "title");
   EXPECT_EQ(copy->GetMainTransparency(), 30);
}
