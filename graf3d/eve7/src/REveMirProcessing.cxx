// @(#)root/eve7:$Id$

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

// REveManager::ExecuteMIR(): a method invocation request from a client is read
// and checked here, then called with its arguments passed as typed values.
//
// The class of a MIR must be the class of the element or one of its bases.
// The method is looked up in that class and called on the subobject of the
// class that declares the method; a virtual method runs the override.

#include <ROOT/REveManager.hxx>
#include <ROOT/REveElement.hxx>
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

#include <cctype>
#include <charconv>
#include <cmath>
#include <deque>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace ROOT::Experimental;
namespace REX = ROOT::Experimental;

namespace {

/// The class types that take a string argument, by value or by const
/// reference, as they appear in normalized type names.
enum class EStringType {
   kStdString,
   kTString,
   kStringView
};

const std::map<std::string, EStringType> gStringTypes{{"string", EStringType::kStdString},
                                                      {"std::string", EStringType::kStdString},
                                                      {"TString", EStringType::kTString},
                                                      {"string_view", EStringType::kStringView},
                                                      {"std::string_view", EStringType::kStringView}};

////////////////////////////////////////////////////////////////////////////////
/// Whether a MIR may call `meth`: a public member function of the object,
/// not static, and not a constructor, destructor, conversion or operator.

bool IsMIRCallable(const TFunction &meth)
{
   if (!(meth.Property() & kIsPublic) || (meth.Property() & kIsStatic))
      return false;
   return !(meth.ExtraProperty() & (kIsConstructor | kIsDestructor | kIsConversion | kIsOperator));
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
/// Sets the arguments of `mc` from `args`, by value, with the type of each
/// parameter of the method. A string is passed as a pointer to a copy held in
/// `store`, to a parameter of type const char*, std::string, TString or
/// std::string_view, by value or by const reference. A number or a boolean is
/// passed to a parameter of a fundamental or an enum type, which the call
/// converts. Returns an empty string on success, else the reason of the
/// failure; then `mc` must not be executed.

std::string SetMIRArgs(TMethodCall &mc, const std::vector<MIRArg> &args, MIRArgStore &store)
{
   TFunction *meth = mc.GetMethod();
   if (!meth)
      return "no method";

   int n_max = meth->GetNargs();
   int n_min = n_max - meth->GetNargsOpt();
   if ((int)args.size() < n_min || (int)args.size() > n_max)
      return "takes " +
             (n_min == n_max ? std::to_string(n_max) : std::to_string(n_min) + " to " + std::to_string(n_max)) +
             (n_max == 1 ? " argument" : " arguments") + ", got " + std::to_string(args.size());

   mc.ResetParam();

   size_t i = 0;
   for (auto *ma : TRangeDynCast<TMethodArg>(meth->GetListOfMethodArgs())) {
      if (i == args.size())
         break;
      const MIRArg &a = args[i++];
      const long prop = ma->Property();
      const std::string type = ma->GetTypeNormalizedName();
      int n_ptr = 0;
      const std::string bare = BareTypeName(type, n_ptr);
      const bool is_ref = prop & kIsReference;
      auto where = [&] { return "argument " + std::to_string(i) + " of type '" + type + "'"; };

      if (prop & kIsArray)
         return where() + " cannot be passed";

      if (a.fKind == MIRArg::kString) {
         auto st = gStringTypes.find(bare);
         if (n_ptr == 1 && !is_ref && bare == "char") {
            store.fStrings.push_back(a.fString);
            mc.SetParam((Long64_t)(Longptr_t)store.fStrings.back().c_str());
         } else if (n_ptr != 0 || st == gStringTypes.end()) {
            return where() + " cannot take a string";
         } else if (st->second == EStringType::kStdString) {
            store.fStrings.push_back(a.fString);
            mc.SetParam((Long64_t)(Longptr_t)&store.fStrings.back());
         } else if (st->second == EStringType::kTString) {
            store.fTStrings.emplace_back(a.fString.c_str(), (Ssiz_t)a.fString.size());
            mc.SetParam((Long64_t)(Longptr_t)&store.fTStrings.back());
         } else {
            store.fStrings.push_back(a.fString);
            store.fViews.emplace_back(store.fStrings.back());
            mc.SetParam((Long64_t)(Longptr_t)&store.fViews.back());
         }
         continue;
      }

      // A number or a boolean goes by value to a fundamental type or an enum.
      // The call converts the value to a fundamental type. An enum parameter
      // reads the low bytes of the 64-bit value, which is correct only on a
      // little-endian machine.
      if (n_ptr != 0 || is_ref)
         return where() + " cannot take a number";
      if (!(prop & kIsFundamental) && !TEnum::GetEnum(bare.c_str()))
         return where() + " cannot take a number";

      // A floating-point literal goes to an integer or enum parameter only when
      // its value is an integer: the call would convert it, which is undefined
      // out of range.
      MIRArg num = a;
      const bool is_real = bare == "float" || bare == "double" || bare == "longdouble";
      if (num.fKind == MIRArg::kReal && !is_real) {
         double whole = 0;
         if (std::modf(num.fReal, &whole) != 0 || std::abs(whole) > 9e18)
            return where() + " cannot take a number that is not an integer";
         num.fKind = MIRArg::kInteger;
         num.fInteger = (Long64_t)whole;
      }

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
/// Execute a MIR: call a public member function of the element, with the
/// arguments read as literals by MIRArgReader and passed by value, not as text
/// to the interpreter. A method that compiles an expression, such as
/// SetFilterExpr(), checks the expression itself. A MIR that cannot be read, or
/// whose arguments do not match the parameters of the method, is logged and
/// not executed.

void REveManager::ExecuteMIR(std::shared_ptr<MIR> mir)
{
   static const REveException eh(""); // Empty -- all errors go to R__LOG

   // if (gDebug > 0)
   ::Info("REveManager::ExecuteCommand", "MIR cmd %.200s", mir->fMir.c_str());

   std::string tag = mir->fClass.substr(0, 200) + "::<to-be-determined>";

   try {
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

      std::shared_ptr<TMethodCall> mc;
      auto mmi = fMethCallMap.find(key);
      if (mmi != fMethCallMap.end()) {
         mc = mmi->second;
      } else {
         const TMethod *meth = call_cls->GetMethodAllAny(name.c_str());
         if (!meth)
            throw eh + "Can not find TMethod matching '" + name.substr(0, 200) + "'.";
         if (!IsMIRCallable(*meth))
            throw eh + "MIR rejected, '" + name + "' is not a public non-static member function.";
         mc = std::make_shared<TMethodCall>(meth);
         fMethCallMap.insert(std::make_pair(key, mc));
      }

      // For a base after the first, the cast moves the pointer.
      auto *meth = dynamic_cast<TMethod *>(mc->GetMethod());
      TClass *decl_cls = meth ? meth->GetClass() : nullptr;
      void *obj = (own_obj && decl_cls) ? own_cls->DynamicCast(decl_cls, own_obj, true) : nullptr;
      if (!obj)
         throw eh + "MIR rejected, cannot cast element " + mir->fElementId + " for " + tag + ".";

      REveElement::SetMirContext(el);

      {
         R__LOCKGUARD_CLING(gInterpreterMutex);

         MIRArgStore store;
         std::string err = SetMIRArgs(*mc, args, store);
         if (!err.empty()) {
            REveElement::ClearMirContext();
            throw eh + "MIR rejected, " + err + ".";
         }
         mc->Execute(obj);
      }

      if (REveElement::stlMirError) {
         R__LOG_ERROR(REveLog()) << eh << "error executing " << tag << ":" << REveElement::stlMirErrorString
                                 << " (code " << REveElement::stlMirError << ").";
      }
      REveElement::ClearMirContext();
   } catch (std::exception &e) {
      R__LOG_ERROR(REveLog()) << "caught exception executing " << tag << ": " << e.what();
   } catch (...) {
      R__LOG_ERROR(REveLog()) << "caught unknown execption.";
   }
}
