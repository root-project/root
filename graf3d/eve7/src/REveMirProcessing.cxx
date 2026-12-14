// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// Method invocation requests (MIRs)
//
// A client calls a method of an element by sending the element's id, its class
// and a call string, "Method(arg, ...)". REveManager::ExecuteMIR() reads the
// call string, decides whether the method may be called, and calls it.
//
// The class of a MIR must be the class of the element or one of its bases.
// The method is looked up in that class and called on the subobject of the
// class that declares the method; a virtual method runs the override. The
// manager is not a MIR target; element id 0 is refused.
//
// Arguments are read as literals and passed as typed values, never as text to
// the interpreter: integers, floating-point numbers, true and false, and
// double-quoted strings with the escapes \" \\ \n \t \r \b \f, plus (UChar_t)n
// and TColor::GetColor(r, g, b), which the GED sends. A number goes only to a
// fundamental or enum parameter, a string only to const char*, std::string,
// TString or std::string_view. A number written with a fraction or an exponent
// goes to an integer or enum parameter only when its value is an integer. A
// call that does not fit is logged and not made.
//
// A floating-point argument of a method without MIR{range=lo:hi} is clamped to
// |x| <= 1e10. REve's arithmetic then stays finite, so that no infinity
// reaches the JSON or the render data.
//
// A public non-static method may be called when one of these holds:
// - It is an automatic setter: named Set and an upper-case letter, returning
//   void, with at least one parameter, all of them fundamental or enum types,
//   and declared by a REve class, TAttLine or TAttMarker. A setter that takes
//   an index checks it.
// - Its declaration has a trailing comment with MIR{...}, or the method of the
//   same name and parameter types in a base class has one:
//     MIR{}      a plain call;
//     MIR{expr}  an argument is a filter, column or tooltip expression;
//     MIR{file}  an argument is a path, a URL or a class name; refused when the
//                manager is in public mode (REveManager::SetHttpPublic()).
//     MIR{refuse}       never called, also when it is an automatic setter;
//     MIR{range=lo:hi}  a method with one number parameter; the argument is
//                       clamped into [lo, hi] before the call. C++ callers are
//                       not clamped.
//   A marker with an unknown or malformed tag refuses the call. A range on a
//   method that does not take exactly one number is logged as an error at the
//   first call, and the method is refused.
// - The element and the call string match a command added with
//   REveScene::AddCommand().
// The decision for each method and the types of its parameters are kept in a
// map keyed by its TMethod; commands and public mode are checked on every call.
//
// Server code queues a call with REveManager::ScheduleCallAsMIR(). The call
// runs on the MIR thread in a change cycle, without a call string and without
// the checks above, since only code in the server process can queue one. The
// call runs without the interpreter lock.
//
// Marking a method:
// - An automatic setter needs no marker.
// - A method with a string parameter needs one. The string can reach a sink
//   after it is stored: the interpreter, a file name, HTML in the browser.
//   The marker states that every such sink handles the string.
// - Strings shown in the browser are escaped where they are shown (nlohmann
//   JSON, UI5 controls, RenderCore's ZText), so a stored string stays plain
//   data.
// - A string that is compiled: MIR{expr}. The method checks the string with
//   REveUtil::VerifyObjectFilterOrTableExpression() and compiles the string
//   with the item bound as const.
// - A string that names a file or a URL to read, or a class: MIR{file}.
// - Not marked: methods that pass a string to the interpreter, write files at
//   a given path, or destroy elements.
// - A public setter that only C++ may call: MIR{refuse}.
// - A setter whose argument bounds a loop, a size, a divisor or a depth:
//   MIR{range=lo:hi}, with the limits of the GED's slider where it has one.

#include <ROOT/REveManager.hxx>
#include <ROOT/REveElement.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/RLogger.hxx>

#include "TBaseClass.h"
#include "TClass.h"
#include "TColor.h"
#include "TEnum.h"
#include "TInterpreter.h"
#include "TMethod.h"
#include "TMethodArg.h"
#include "TMethodCall.h"
#include "TString.h"
#include "TVirtualMutex.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace ROOT::Experimental;
namespace REX = ROOT::Experimental;

namespace {

////////////////////////////////////////////////////////////////////////////////
/// What a parameter of a method takes from a MIR, found from its type.

struct MirParam {
   enum EKind {
      kNone,      ///< takes no argument of a MIR
      kArray,     ///< an array, which is not passed
      kNumber,    ///< a number or a boolean, to a fundamental or an enum type
      kCharPtr,   ///< a string, to const char*
      kStdString, ///< a string, to std::string by value or by reference
      kTString,   ///< a string, to TString by value or by reference
      kStringView ///< a string, to std::string_view by value or by reference
   };
   EKind fKind{kNone};
   bool fReal{false}; ///< kNumber to a floating-point type
   std::string fType; ///< the normalized type name, for messages
};

/// The class types that take a string argument, by value or by const
/// reference, as they appear in normalized type names.
const std::map<std::string, MirParam::EKind> gStringTypes{{"string", MirParam::kStdString},
                                                          {"std::string", MirParam::kStdString},
                                                          {"TString", MirParam::kTString},
                                                          {"string_view", MirParam::kStringView},
                                                          {"std::string_view", MirParam::kStringView}};

////////////////////////////////////////////////////////////////////////////////
/// The type of a parameter without const, references, pointers and blanks,
/// for comparison with the string types. `n_ptr` returns the pointer levels.

std::string BareTypeName(const std::string &type, int &n_ptr)
{
   std::string s;
   n_ptr = 0;
   size_t i = 0;
   while (i < type.size()) {
      if (type.compare(i, 5, "const") == 0 &&
          (i + 5 == type.size() || !(std::isalnum((unsigned char)type[i + 5]) || type[i + 5] == '_')) &&
          (i == 0 || !(std::isalnum((unsigned char)type[i - 1]) || type[i - 1] == '_'))) {
         i += 5;
         continue;
      }
      char c = type[i++];
      if (c == '*')
         ++n_ptr;
      else if (c != '&' && c != ' ')
         s += c;
   }
   return s;
}

////////////////////////////////////////////////////////////////////////////////
/// What the parameter `ma` takes from a MIR.

MirParam ReadParam(TMethodArg *ma)
{
   MirParam p;
   if (!ma)
      return p;
   const long prop = ma->Property();
   p.fType = ma->GetTypeNormalizedName();
   int n_ptr = 0;
   const std::string bare = BareTypeName(p.fType, n_ptr);
   const bool is_ref = prop & kIsReference;
   auto st = gStringTypes.find(bare);
   if (prop & kIsArray)
      p.fKind = MirParam::kArray;
   else if (n_ptr == 1 && !is_ref && bare == "char")
      p.fKind = MirParam::kCharPtr;
   else if (n_ptr == 0 && st != gStringTypes.end())
      p.fKind = st->second;
   else if (n_ptr == 0 && !is_ref && ((prop & kIsFundamental) || TEnum::GetEnum(bare.c_str())))
      p.fKind = MirParam::kNumber;
   p.fReal = p.fKind == MirParam::kNumber && (bare == "float" || bare == "double" || bare == "longdouble");
   return p;
}

/// The marker in the trailing comment of a method that a MIR may call: MIR{}
/// or MIR{tag, ...}.
const std::regex gMIRMarkerRe("MIR\\{([^}]*)\\}", std::regex::optimize);

/// The name of an automatic setter: Set followed by an upper-case letter.
const std::regex gSetterNameRe("^Set[A-Z]", std::regex::optimize);

/// The tags of a marker. expr: an argument is a filter, column or tooltip
/// expression, which the method checks with
/// REveUtil::VerifyObjectFilterOrTableExpression(). file: an argument names a
/// file or a URL to read, or a class; refused in public mode.
/// refuse: never called. range=lo:hi is read by ReadRange().
const std::set<std::string> gMIRTags{"expr", "file", "refuse"};

////////////////////////////////////////////////////////////////////////////////
/// What MIRs may do with a method, and what its parameters take, found from
/// its declaration once for the life of the process.

struct MirSpecs {
   enum EOutcome {
      kAllowed,  ///< an automatic setter or a marked method
      kUnmarked, ///< only the exact call of a scene command
      kRefused   ///< not a public member function, MIR{refuse}, or a bad tag
   };
   enum ETier {
      kNone,
      kAutomatic, ///< an automatic setter
      kMarked     ///< MIR{...}
   };
   EOutcome fOutcome{kUnmarked};
   ETier fTier{kNone};
   std::set<std::string> fTags; ///< the tags of the marker
   std::string fWhy;            ///< for kRefused
   std::vector<MirParam> fParams;
   int fNargsMin{0};    ///< the number of parameters without a default
   bool fRanged{false}; ///< MIR{range=lo:hi}: the argument is clamped
   double fLo{0}, fHi{0};
};

/// The specs of the methods MIRs have tried, guarded by gInterpreterMutex.
std::unordered_map<TMethod *, MirSpecs> gMirSpecs;

////////////////////////////////////////////////////////////////////////////////
/// Whether `meth` is a public member function of the object: not static, and
/// not a constructor, destructor, conversion or operator.

bool IsPublicMember(TFunction &meth)
{
   if (!(meth.Property() & kIsPublic) || (meth.Property() & kIsStatic))
      return false;
   return !(meth.ExtraProperty() & (kIsConstructor | kIsDestructor | kIsConversion | kIsOperator));
}

////////////////////////////////////////////////////////////////////////////////
/// Whether `meth` is an automatic setter: Set followed by an upper-case
/// letter, returning void, with one or more parameters, each of a fundamental
/// or an enum type by value.

bool IsAutomaticSetter(TFunction &meth)
{
   if (!std::regex_search(meth.GetName(), gSetterNameRe) || meth.GetReturnTypeNormalizedName() != "void" ||
       meth.GetNargs() == 0)
      return false;
   for (auto *ma : TRangeDynCast<TMethodArg>(meth.GetListOfMethodArgs())) {
      if (!ma || (ma->Property() & (kIsPointer | kIsReference | kIsArray)))
         return false;
      if (!(ma->Property() & kIsFundamental) && !TEnum::GetEnum(ma->GetTypeNormalizedName().c_str()))
         return false;
   }
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Reads the marker in `comment` into `tags`. Returns false when there is none.

bool ReadMarker(const char *comment, std::set<std::string> &tags)
{
   std::cmatch m;
   if (!comment || !std::regex_search(comment, m, gMIRMarkerRe))
      return false;
   std::stringstream in(m.str(1));
   std::string tag;
   while (std::getline(in, tag, ',')) {
      auto b = tag.find_first_not_of(" \t");
      if (b != std::string::npos)
         tags.insert(tag.substr(b, tag.find_last_not_of(" \t") + 1 - b));
   }
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Whether the parameters of `meth` have the types in `params`.

bool HasParams(TMethod &meth, const std::vector<MirParam> &params)
{
   if (meth.GetNargs() != (int)params.size())
      return false;
   size_t i = 0;
   for (auto *ma : TRangeDynCast<TMethodArg>(meth.GetListOfMethodArgs()))
      if (!ma || i == params.size() || ma->GetTypeNormalizedName() != params[i++].fType)
         return false;
   return i == params.size();
}

////////////////////////////////////////////////////////////////////////////////
/// Reads the marker of the first method with this name and these parameter
/// types, depth-first over the bases of `cls`.

bool ReadBaseMarker(TClass *cls, const char *name, const std::vector<MirParam> &params, std::set<std::string> &tags)
{
   for (auto *base : TRangeDynCast<TBaseClass>(cls->GetListOfBases())) {
      TClass *bcls = base ? base->GetClassPointer() : nullptr;
      if (!bcls)
         continue;
      // GetListOfMethodOverloads(name) on a class that does not declare name adds a null function in ROOT core.
      for (auto *bm : TRangeDynCast<TMethod>(bcls->GetListOfMethods()))
         if (bm && std::strcmp(bm->GetName(), name) == 0 && HasParams(*bm, params) &&
             ReadMarker(bm->GetCommentString(), tags))
            return true;
      if (ReadBaseMarker(bcls, name, params, tags))
         return true;
   }
   return false;
}

////////////////////////////////////////////////////////////////////////////////
/// Whether automatic setters declared by `cls` are callable: those of the REve
/// classes and of the attribute classes TAttLine and TAttMarker.

bool DeclaresAutomaticSetters(TClass *cls)
{
   if (!cls)
      return false;
   std::string_view name = cls->GetName();
   return name.rfind("ROOT::Experimental::REve", 0) == 0 || name == "TAttLine" || name == "TAttMarker";
}

////////////////////////////////////////////////////////////////////////////////
/// Reads "lo:hi" of the tag range=lo:hi. Returns false when it is malformed.

bool ReadRange(const std::string &text, double &lo, double &hi)
{
   auto read = [](const std::string &t, double &v) {
      std::istringstream is(t);
      is.imbue(std::locale::classic());
      is >> v;
      return !is.fail() && is.eof() && std::isfinite(v);
   };
   auto colon = text.find(':');
   return colon != std::string::npos && read(text.substr(0, colon), lo) && read(text.substr(colon + 1), hi) && lo <= hi;
}

////////////////////////////////////////////////////////////////////////////////
/// The specs of `meth`. A method that is not a public non-static member
/// function is refused. A marker in the comment of `meth`, or, when there is
/// none, in the comment of the method of a base class with the same name and
/// parameter types, decides; an override need not repeat the comment. Without
/// a marker an automatic setter of a REve class, TAttLine or TAttMarker is
/// callable, and any other method only as the exact call of a scene command.

MirSpecs MakeMirSpecs(TMethod &meth)
{
   MirSpecs sp;
   if (!IsPublicMember(meth)) {
      sp.fOutcome = MirSpecs::kRefused;
      sp.fWhy = "is not a public non-static member function";
      return sp;
   }
   for (auto *ma : TRangeDynCast<TMethodArg>(meth.GetListOfMethodArgs()))
      sp.fParams.push_back(ReadParam(ma));
   sp.fNargsMin = meth.GetNargs() - meth.GetNargsOpt();
   bool marked = ReadMarker(meth.GetCommentString(), sp.fTags);
   if (!marked && meth.GetClass())
      marked = ReadBaseMarker(meth.GetClass(), meth.GetName(), sp.fParams, sp.fTags);
   if (marked) {
      sp.fTier = MirSpecs::kMarked;
      sp.fOutcome = MirSpecs::kAllowed;
      for (auto &tag : sp.fTags) {
         if (tag.rfind("range=", 0) == 0) {
            if (!ReadRange(tag.substr(6), sp.fLo, sp.fHi)) {
               sp.fWhy = "has the malformed MIR tag '" + tag + "'";
            } else if (sp.fParams.size() != 1 || sp.fParams[0].fKind != MirParam::kNumber) {
               sp.fWhy = "has a MIR range but does not take exactly one number";
            } else {
               sp.fRanged = true;
               continue;
            }
            R__LOG_ERROR(REveLog()) << meth.GetClass()->GetName() << "::" << meth.GetName() << " " << sp.fWhy << ".";
         } else if (tag == "refuse") {
            sp.fWhy = "is marked MIR{refuse}";
         } else if (!gMIRTags.count(tag)) {
            sp.fWhy = "has the unknown MIR tag '" + tag + "'";
         } else {
            continue;
         }
         sp.fOutcome = MirSpecs::kRefused;
         sp.fRanged = false;
         break;
      }
   } else if (DeclaresAutomaticSetters(meth.GetClass()) && IsAutomaticSetter(meth)) {
      sp.fTier = MirSpecs::kAutomatic;
      sp.fOutcome = MirSpecs::kAllowed;
   }
   return sp;
}

/// The specs of `meth`, made at its first use. Call with gInterpreterMutex held.
const MirSpecs &GetMirSpecs(TMethod &meth)
{
   auto it = gMirSpecs.find(&meth);
   if (it == gMirSpecs.end())
      it = gMirSpecs.emplace(&meth, MakeMirSpecs(meth)).first;
   return it->second;
}

////////////////////////////////////////////////////////////////////////////////
/// The class named `name`: `cls` or one of its bases, else nullptr. Only the
/// names are compared, so that a client's text does not reach TClass::GetClass().

TClass *FindClassInTree(TClass *cls, const std::string &name)
{
   if (name == cls->GetName())
      return cls;
   for (auto *base : TRangeDynCast<TBaseClass>(cls->GetListOfBases()))
      if (TClass *bcls = base ? base->GetClassPointer() : nullptr)
         if (TClass *found = FindClassInTree(bcls, name))
            return found;
   return nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Whether a scene has a command with this element and exactly this call.

bool IsSceneCommand(REveManager &mgr, ElementId_t id, const std::string &call)
{
   if (mgr.GetWorld() && mgr.GetWorld()->HasCommand(id, call))
      return true;
   if (mgr.GetScenes())
      for (auto *el : mgr.GetScenes()->RefChildren())
         if (auto *scene = dynamic_cast<REveScene *>(el); scene && scene->HasCommand(id, call))
            return true;
   return false;
}

////////////////////////////////////////////////////////////////////////////////
/// Splits a MIR, "Method(args)" with optional blanks and a trailing semicolon,
/// into the method name and the argument string. The name is a C++ identifier.
/// The argument string is the text up to the last ')', without leading blanks.
/// A line break in the argument string may be followed only by blanks, and ends
/// the string. Returns false when `mir` has another form.

bool SplitMIR(const std::string &mir, std::string &name, std::string &args)
{
   auto is_space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
   auto is_alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };

   size_t n = 0;
   while (n < mir.size() && (is_alpha(mir[n]) || (n > 0 && mir[n] >= '0' && mir[n] <= '9')))
      ++n;
   if (n == 0 || n == mir.size() || mir[n] != '(')
      return false;

   size_t end = mir.rfind(')');
   size_t i = end + 1;
   while (i < mir.size() && is_space(mir[i]))
      ++i;
   if (i < mir.size() && mir[i] == ';')
      ++i;
   while (i < mir.size() && is_space(mir[i]))
      ++i;
   if (i != mir.size())
      return false;

   size_t beg = n + 1;
   while (beg < end && is_space(mir[beg]))
      ++beg;
   size_t br = mir.find_first_of("\n\r", beg);
   if (br < end) {
      for (size_t k = br; k < end; ++k)
         if (!is_space(mir[k]))
            return false;
      end = br;
   }
   name.assign(mir, 0, n);
   args.assign(mir, beg, end - beg);
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// One argument of a MIR, read from the client's text as a literal.

struct MIRArg {
   enum EKind {
      kInteger,
      kUnsigned,
      kReal,
      kBool,
      kString
   };

   EKind fKind{kInteger};
   Long64_t fInteger{0};   ///< kInteger, and kBool as 0 or 1
   ULong64_t fUnsigned{0}; ///< kUnsigned, an integer above the range of Long64_t
   Double_t fReal{0};      ///< kReal
   std::string fString;    ///< kString, with the escapes resolved
};

////////////////////////////////////////////////////////////////////////////////
/// Reads the argument list of a MIR, the text between the parentheses of
/// "Method(args)", as a comma-separated list of literals:
///
/// - integers, decimal, with an optional sign;
/// - floating-point numbers, with an optional sign, decimals and exponent;
/// - strings in double quotes, with the escapes \" \\ \n \t \r \b \f;
/// - true and false.
///
/// Two more forms that the REve client sends are read into integers here, so
/// that no text of the client reaches the interpreter: `(UChar_t)n` and
/// `TColor::GetColor(r, g, b)`, with n, r, g and b integers from 0 to 255.
/// Anything else is an error.

class MIRArgReader {
   const std::string fText;
   size_t fPos{0};
   std::string fError;

   static bool IsIdentChar(char c) { return std::isalnum((unsigned char)c) || c == '_'; }

   bool AtEnd() const { return fPos >= fText.size(); }
   char Peek() const { return AtEnd() ? '\0' : fText[fPos]; }

   void SkipSpace()
   {
      while (!AtEnd() && (fText[fPos] == ' ' || fText[fPos] == '\t' || fText[fPos] == '\n' || fText[fPos] == '\r'))
         ++fPos;
   }

   bool Fail(const std::string &why)
   {
      if (fError.empty())
         fError = why + " at offset " + std::to_string(fPos);
      return false;
   }

   bool Accept(std::string_view s)
   {
      if (fText.compare(fPos, s.size(), s) != 0)
         return false;
      fPos += s.size();
      return true;
   }

   /// Accepts word `w` only when it is not the start of a longer identifier.
   bool AcceptWord(std::string_view w)
   {
      if (fText.compare(fPos, w.size(), w) != 0)
         return false;
      if (fPos + w.size() < fText.size() && IsIdentChar(fText[fPos + w.size()]))
         return false;
      fPos += w.size();
      return true;
   }

   bool ReadNumber(MIRArg &a)
   {
      size_t beg = fPos;
      if (Peek() == '+' || Peek() == '-')
         ++fPos;
      int n_digits = 0;
      bool is_real = false;
      while (std::isdigit((unsigned char)Peek())) {
         ++fPos;
         ++n_digits;
      }
      if (Peek() == '.') {
         is_real = true;
         ++fPos;
         while (std::isdigit((unsigned char)Peek())) {
            ++fPos;
            ++n_digits;
         }
      }
      if (n_digits == 0)
         return Fail("expected a number");
      if (Peek() == 'e' || Peek() == 'E') {
         is_real = true;
         ++fPos;
         if (Peek() == '+' || Peek() == '-')
            ++fPos;
         int n_exp = 0;
         while (std::isdigit((unsigned char)Peek())) {
            ++fPos;
            ++n_exp;
         }
         if (n_exp == 0)
            return Fail("malformed exponent");
      }
      if (IsIdentChar(Peek()) || Peek() == '.')
         return Fail("malformed number");

      std::string tok = fText.substr(beg, fPos - beg);
      if (is_real) {
         std::istringstream is(tok);
         is.imbue(std::locale::classic());
         double d = 0;
         is >> d;
         if (is.fail() || !std::isfinite(d))
            return Fail("number out of range");
         a.fKind = MIRArg::kReal;
         a.fReal = d;
         return true;
      }

      bool negative = tok[0] == '-';
      const char *b = tok.data() + ((tok[0] == '-' || tok[0] == '+') ? 1 : 0);
      const char *e = tok.data() + tok.size();
      ULong64_t u = 0;
      auto res = std::from_chars(b, e, u);
      if (res.ec != std::errc() || res.ptr != e)
         return Fail("integer out of range");
      if (negative) {
         // The magnitude of the lowest Long64_t is one above the highest.
         if (u > (ULong64_t)std::numeric_limits<Long64_t>::max() + 1)
            return Fail("integer out of range");
         a.fKind = MIRArg::kInteger;
         a.fInteger = (u == (ULong64_t)std::numeric_limits<Long64_t>::max() + 1) ? std::numeric_limits<Long64_t>::min()
                                                                                 : -(Long64_t)u;
      } else if (u <= (ULong64_t)std::numeric_limits<Long64_t>::max()) {
         a.fKind = MIRArg::kInteger;
         a.fInteger = (Long64_t)u;
      } else {
         a.fKind = MIRArg::kUnsigned;
         a.fUnsigned = u;
      }
      return true;
   }

   bool ReadString(MIRArg &a)
   {
      ++fPos; // the opening quote
      a.fKind = MIRArg::kString;
      while (true) {
         if (AtEnd())
            return Fail("unterminated string");
         char c = fText[fPos++];
         if (c == '"')
            return true;
         if (c == '\\') {
            if (AtEnd())
               return Fail("unterminated string");
            char e = fText[fPos++];
            switch (e) {
            case '"': a.fString += '"'; break;
            case '\\': a.fString += '\\'; break;
            case 'n': a.fString += '\n'; break;
            case 't': a.fString += '\t'; break;
            case 'r': a.fString += '\r'; break;
            case 'b': a.fString += '\b'; break;
            case 'f': a.fString += '\f'; break;
            default: --fPos; return Fail("unsupported escape in string");
            }
         } else if ((unsigned char)c < 0x20 || c == 0x7f) {
            --fPos;
            return Fail("control character in string");
         } else {
            a.fString += c;
         }
      }
   }

   /// An integer literal from `lo` to `hi`, for the legacy forms.
   bool ReadIntegerIn(Long64_t lo, Long64_t hi, Long64_t &v)
   {
      SkipSpace();
      MIRArg a;
      if (!ReadNumber(a))
         return false;
      if (a.fKind != MIRArg::kInteger || a.fInteger < lo || a.fInteger > hi)
         return Fail("expected an integer from " + std::to_string(lo) + " to " + std::to_string(hi));
      v = a.fInteger;
      return true;
   }

   bool ReadArg(MIRArg &a)
   {
      SkipSpace();
      char c = Peek();
      if (c == '"')
         return ReadString(a);
      if (Accept("(UChar_t)")) {
         a.fKind = MIRArg::kInteger;
         return ReadIntegerIn(0, 255, a.fInteger);
      }
      if (Accept("TColor::GetColor(")) {
         Long64_t rgb[3];
         for (int i = 0; i < 3; ++i) {
            if (!ReadIntegerIn(0, 255, rgb[i]))
               return false;
            SkipSpace();
            if (!Accept(i < 2 ? "," : ")"))
               return Fail(i < 2 ? "expected ','" : "expected ')'");
         }
         a.fKind = MIRArg::kInteger;
         a.fInteger = TColor::GetColor((Int_t)rgb[0], (Int_t)rgb[1], (Int_t)rgb[2]);
         return true;
      }
      if (AcceptWord("true")) {
         a.fKind = MIRArg::kBool;
         a.fInteger = 1;
         return true;
      }
      if (AcceptWord("false")) {
         a.fKind = MIRArg::kBool;
         a.fInteger = 0;
         return true;
      }
      if (std::isdigit((unsigned char)c) || c == '+' || c == '-' || c == '.')
         return ReadNumber(a);
      return Fail("unsupported argument");
   }

public:
   explicit MIRArgReader(std::string text) : fText(std::move(text)) {}

   const std::string &GetError() const { return fError; }

   bool Read(std::vector<MIRArg> &args)
   {
      SkipSpace();
      if (AtEnd())
         return true;
      while (true) {
         args.emplace_back();
         if (!ReadArg(args.back()))
            return false;
         SkipSpace();
         if (AtEnd())
            return true;
         if (!Accept(","))
            return Fail("expected ',' or the end of the arguments");
      }
   }
};

////////////////////////////////////////////////////////////////////////////////
/// The objects that the string arguments of a MIR point to. They must stay in
/// place until the method returns; a deque does not move its elements as it
/// grows.

struct MIRArgStore {
   std::deque<std::string> fStrings;
   std::deque<TString> fTStrings;
   std::deque<std::string_view> fViews;
};

/// The magnitude to which a floating-point argument without a MIR range is
/// clamped, see the rules above.
constexpr double kMaxReal = 1e10;

////////////////////////////////////////////////////////////////////////////////
/// Clamps the number `a` into [lo, hi]. An integer stays an integer.

void ClampArg(MIRArg &a, double lo, double hi)
{
   if (a.fKind == MIRArg::kReal) {
      a.fReal = std::clamp(a.fReal, lo, hi);
      return;
   }
   double v = (a.fKind == MIRArg::kUnsigned) ? (double)a.fUnsigned : (double)a.fInteger;
   if (v < lo) {
      a.fKind = MIRArg::kInteger;
      a.fInteger = (Long64_t)std::ceil(lo);
   } else if (v > hi) {
      a.fKind = MIRArg::kInteger;
      a.fInteger = (Long64_t)std::floor(hi);
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Sets the arguments of `mc` from `args`, by value, with the parameters of the
/// method in `specs`. A string is passed as a pointer to a copy held in
/// `store`, to a parameter of type const char*, std::string, TString or
/// std::string_view, by value or by const reference. A number or a boolean is
/// passed to a parameter of a fundamental or an enum type, which the call
/// converts. Returns an empty string on success, else the reason of the
/// failure; then `mc` must not be executed.

std::string SetMIRArgs(TMethodCall &mc, const MirSpecs &specs, const std::vector<MIRArg> &args, MIRArgStore &store)
{
   int n_max = specs.fParams.size();
   int n_min = specs.fNargsMin;
   if ((int)args.size() < n_min || (int)args.size() > n_max)
      return "takes " +
             (n_min == n_max ? std::to_string(n_max) : std::to_string(n_min) + " to " + std::to_string(n_max)) +
             (n_max == 1 ? " argument" : " arguments") + ", got " + std::to_string(args.size());

   mc.ResetParam();

   for (size_t i = 0; i < args.size(); ++i) {
      const MIRArg &a = args[i];
      const MirParam &p = specs.fParams[i];
      auto where = [&] { return "argument " + std::to_string(i + 1) + " of type '" + p.fType + "'"; };

      if (p.fKind == MirParam::kArray)
         return where() + " cannot be passed";

      if (a.fKind == MIRArg::kString) {
         if (p.fKind == MirParam::kCharPtr) {
            store.fStrings.push_back(a.fString);
            mc.SetParam((Long64_t)(Longptr_t)store.fStrings.back().c_str());
         } else if (p.fKind == MirParam::kStdString) {
            store.fStrings.push_back(a.fString);
            mc.SetParam((Long64_t)(Longptr_t)&store.fStrings.back());
         } else if (p.fKind == MirParam::kTString) {
            store.fTStrings.emplace_back(a.fString.c_str(), (Ssiz_t)a.fString.size());
            mc.SetParam((Long64_t)(Longptr_t)&store.fTStrings.back());
         } else if (p.fKind == MirParam::kStringView) {
            store.fStrings.push_back(a.fString);
            store.fViews.emplace_back(store.fStrings.back());
            mc.SetParam((Long64_t)(Longptr_t)&store.fViews.back());
         } else {
            return where() + " cannot take a string";
         }
         continue;
      }

      // A number or a boolean goes by value to a fundamental type or an enum.
      // The call converts the value to a fundamental type. An enum parameter
      // reads the low bytes of the 64-bit value, which is correct only on a
      // little-endian machine.
      if (p.fKind != MirParam::kNumber)
         return where() + " cannot take a number";

      // A floating-point literal goes to an integer or enum parameter only when
      // its value is an integer: the call would convert it, which is undefined
      // out of range.
      MIRArg num = a;
      if (num.fKind == MIRArg::kReal && !p.fReal) {
         double whole = 0;
         if (std::modf(num.fReal, &whole) != 0 || std::abs(whole) > 9e18)
            return where() + " cannot take a number that is not an integer";
         num.fKind = MIRArg::kInteger;
         num.fInteger = (Long64_t)whole;
      }
      if (specs.fRanged)
         ClampArg(num, specs.fLo, specs.fHi);
      else if (p.fReal)
         ClampArg(num, -kMaxReal, kMaxReal);
      switch (num.fKind) {
      case MIRArg::kInteger:
      case MIRArg::kBool: mc.SetParam((Long64_t)num.fInteger); break;
      case MIRArg::kUnsigned: mc.SetParam((ULong64_t)num.fUnsigned); break;
      case MIRArg::kReal: mc.SetParam((Double_t)num.fReal); break;
      case MIRArg::kString: break;
      }
   }
   return "";
}

} // namespace

//
//____________________________________________________________________
/// Execute a MIR: call a method of the element that the rules at the top of
/// this file admit, with the arguments read as literals by MIRArgReader and
/// passed by value, not as text to the interpreter. A method that compiles an
/// expression, such as SetFilterExpr(), checks the expression itself. A MIR
/// that is refused, cannot be read, or whose arguments do not match the
/// parameters of the method is logged and not executed. A call queued by
/// ScheduleCallAsMIR() is made without these checks and without the
/// interpreter lock.

void REveManager::ExecuteMIR(std::shared_ptr<MIR> mir)
{
   static const REveException eh(""); // Empty -- all errors go to R__LOG

   // The guard clears the MIR context also when the call throws, so the
   // context never outlives the MIR.
   struct MirContextGuard {
      MirContextGuard(REveElement *e) { REveElement::SetMirContext(e); }
      ~MirContextGuard() { REveElement::ClearMirContext(); }
   };

   // if (gDebug > 0)
   if (mir->fCall)
      ::Info("REveManager::ExecuteCommand", "MIR call scheduled by the server");
   else
      ::Info("REveManager::ExecuteCommand", "MIR cmd %.200s", mir->fMir.c_str());

   std::string tag =
      mir->fCall ? std::string("a call scheduled by the server") : mir->fClass.substr(0, 200) + "::<to-be-determined>";

   try {
      // A call from server code skips the checks below.
      if (mir->fCall) {
         MirContextGuard context_guard(nullptr);
         mir->fCall();
         return;
      }

      REveElement *el = FindElementById(mir->fElementId);
      if (!el)
         throw eh + "Element with id " + mir->fElementId + " not found";

      std::string name, arg_text;
      if (!SplitMIR(mir->fMir, name, arg_text))
         throw eh + "Command string parse error: '" + mir->fMir.substr(0, 200) + "'.";

      static const TClass *elem_cls = TClass::GetClass<REX::REveElement>();
      TClass *own_cls = el->IsA();
      TClass *call_cls = FindClassInTree(own_cls, mir->fClass);
      if (!call_cls)
         throw eh + "MIR rejected, element " + mir->fElementId + " is not a '" + mir->fClass.substr(0, 200) + "'.";
      void *own_obj = own_cls->DynamicCast(elem_cls, el, false);

      // The client's method name is cut in the log; the map key keeps it whole.
      const std::string key = mir->fClass + "::" + name;
      tag = mir->fClass + "::" + name.substr(0, 200);

      std::vector<MIRArg> args;
      MIRArgReader reader(arg_text);
      if (!reader.Read(args))
         throw eh + "MIR rejected, cannot read the arguments of '" + mir->fMir.substr(0, 200) +
            "': " + reader.GetError() + ".";

      R__LOCKGUARD_CLING(gInterpreterMutex);

      auto mmi = fMethCallMap.find(key);
      if (mmi == fMethCallMap.end()) {
         TMethod *meth = call_cls->GetMethodAllAny(name.c_str());
         if (!meth)
            throw eh + "Can not find TMethod matching '" + name.substr(0, 200) + "'.";
         mmi = fMethCallMap.emplace(key, std::make_pair(std::make_shared<TMethodCall>(meth), meth)).first;
      }
      TMethodCall *mc = mmi->second.first.get();
      TMethod *meth = mmi->second.second;

      // For a base after the first, the cast moves the pointer.
      TClass *decl_cls = meth->GetClass();
      void *obj = (own_obj && decl_cls) ? own_cls->DynamicCast(decl_cls, own_obj, true) : nullptr;
      if (!obj)
         throw eh + "MIR rejected, cannot cast element " + mir->fElementId + " for " + tag + ".";

      const MirSpecs &specs = GetMirSpecs(*meth);
      if (specs.fOutcome == MirSpecs::kRefused)
         throw eh + "MIR rejected, " + tag + " " + specs.fWhy + ".";
      if (specs.fOutcome == MirSpecs::kUnmarked && !IsSceneCommand(*this, mir->fElementId, mir->fMir))
         throw eh + "MIR rejected, " + tag + " is not MIR-callable.";
      if (fHttpPublic && specs.fTags.count("file"))
         throw eh + "MIR rejected, " + tag + " takes a file and is not called in public mode.";

      MirContextGuard context_guard(el);

      MIRArgStore store;
      std::string err = SetMIRArgs(*mc, specs, args, store);
      if (!err.empty())
         throw eh + "MIR rejected, " + err + ".";
      mc->Execute(obj);

      if (REveElement::stlMirError) {
         R__LOG_ERROR(REveLog()) << eh << "error executing " << tag << ":" << REveElement::stlMirErrorString
                                 << " (code " << REveElement::stlMirError << ").";
      }
   } catch (std::exception &e) {
      R__LOG_ERROR(REveLog()) << "caught exception executing " << tag << ": " << e.what();
   } catch (...) {
      R__LOG_ERROR(REveLog()) << "caught unknown execption.";
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Whether a MIR may call `meth` as an automatic setter, for the test of the
/// list of automatic setters.

bool REveManager::IsMIRAutomaticSetter(TMethod &meth)
{
   R__LOCKGUARD_CLING(gInterpreterMutex);
   const MirSpecs &specs = GetMirSpecs(meth);
   return specs.fTier == MirSpecs::kAutomatic && specs.fOutcome == MirSpecs::kAllowed;
}

////////////////////////////////////////////////////////////////////////////////
/// Whether a MIR may call `meth` with a range marker, and the range, for the
/// tests of the setters.

bool REveManager::GetMIRRange(TMethod &meth, double &lo, double &hi)
{
   R__LOCKGUARD_CLING(gInterpreterMutex);
   const MirSpecs &specs = GetMirSpecs(meth);
   lo = specs.fLo;
   hi = specs.fHi;
   return specs.fRanged && specs.fOutcome == MirSpecs::kAllowed;
}
