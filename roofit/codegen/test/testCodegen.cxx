// Tests for the C++ code that the RooFit codegen backend generates.
// Author: Jonas Rembser, CERN 2026

#include <RooFit/CodegenContext.h>

#include <RooAddition.h>
#include <RooArgList.h>
#include <RooArgSet.h>
#include <RooBinning.h>
#include <RooChebychev.h>
#include <RooConstVar.h>
#include <RooConstraintSum.h>
#include <RooDataHist.h>
#include <RooGaussian.h>
#include <RooGlobalFunc.h>
#include <RooHistFunc.h>
#include <RooLognormal.h>
#include <RooRealVar.h>
#include <RooStats/HistFactory/ParamHistFunc.h>

#include <TInterpreter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <locale>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ROOT knows the class name, but Cling has no declaration for this test-only type.
class CodegenUnknownGaussian : public RooGaussian {
public:
   using RooGaussian::RooGaussian;
   ClassDefInlineOverride(CodegenUnknownGaussian, 0)
};

namespace {

void checkMissingDispatcher(RooAbsReal &arg, const char *dispatcher)
{
   // A failed lookup must not leave a null function in the dispatch cache.
   RooFit::Experimental::CodegenContext ctx;
   for (int attempt = 0; attempt < 2; ++attempt) {
      try {
         ctx.buildFunction(arg);
         FAIL() << "Expected dispatch to fail for " << dispatcher;
      } catch (const std::runtime_error &error) {
         const std::string message = error.what();
         EXPECT_NE(message.find(dispatcher), std::string::npos) << message;
         EXPECT_NE(message.find("CodegenUnknownGaussian"), std::string::npos) << message;
         EXPECT_TRUE(ctx.collectedFunctions().empty());
         EXPECT_TRUE(ctx.collectedCode().empty());
      }
   }
}

TEST(RooFitCodegen, MissingValueDispatcher)
{
   RooRealVar x{"x", "x", -5., 5.};
   CodegenUnknownGaussian pdf{"pdf", "pdf", x, 0., 1.};
   checkMissingDispatcher(pdf, "codegenImpl");
}

TEST(RooFitCodegen, MissingIntegralDispatcher)
{
   RooRealVar x{"x", "x", -5., 5.};
   CodegenUnknownGaussian pdf{"pdf", "pdf", x, 0., 1.};
   std::unique_ptr<RooAbsReal> integral{pdf.createIntegral(x)};
   checkMissingDispatcher(*integral, "codegenIntegralImpl");
}

TEST(RooFitCodegen, MissingNestedDispatcher)
{
   RooRealVar x{"x", "x", -5., 5.};
   CodegenUnknownGaussian pdf{"pdf", "pdf", x, 0., 1.};
   RooAddition sum{"sum", "sum", RooArgList{pdf, x}};
   checkMissingDispatcher(sum, "codegenImpl");
}

TEST(RooFitCodegen, MissingLogDispatcher)
{
   RooRealVar x{"x", "x", -5., 5.};
   CodegenUnknownGaussian pdf{"pdf", "pdf", x, 0., 1.};
   RooConstraintSum sum{"sum", "sum", RooArgSet{pdf}, {}};
   checkMissingDispatcher(sum, "codegenLogImpl");
}

/// Formats decimal points as ',' like a German locale does. Such a locale is
/// not installed on every test machine, so it is built from a custom facet
/// instead of requested by name. The resulting locale is unnamed, so making it
/// global does not also switch the C locale that std::strtod() uses.
struct CommaPunct : std::numpunct<char> {
   char do_decimal_point() const override { return ','; }
};

/// Generate the code for `arg` with `loc` as the global locale, restoring the
/// previous global locale even if code generation throws.
std::string codeUnderLocale(RooAbsArg &arg, std::locale const &loc)
{
   const std::locale old = std::locale::global(loc);
   std::string code;
   try {
      RooFit::Experimental::CodegenContext ctx;
      ctx.buildFunction(arg);
      code = ctx.collectedCode();
   } catch (...) {
      std::locale::global(old);
      throw;
   }
   std::locale::global(old);
   return code;
}

/// Erase the global counter from the generated function name, which differs
/// between two code generations of the same model.
std::string normalized(std::string const &code)
{
   return std::regex_replace(code, std::regex{"roo_codegen_[0-9]+"}, "roo_codegen_N");
}

/// Generate the code for `arg` as a standalone function of `params`, compile
/// it with the interpreter like RooFuncWrapper does, and return a pointer to
/// it. The signature is the one that CodegenContext::buildFunction() emits.
using CodegenFunc = double (*)(double *params, double const *obs, double const *xlArr);

CodegenFunc compileFunction(RooAbsArg &arg, RooArgList const &params, std::string *code = nullptr,
                            std::vector<double> *xlArr = nullptr)
{
   RooFit::Experimental::CodegenContext ctx;
   for (std::size_t i = 0; i < params.size(); ++i) {
      ctx.addResult(&params[i], "params[" + std::to_string(i) + "]");
   }
   const std::string funcName = ctx.buildFunction(arg);
   if (code) {
      *code = ctx.collectedCode();
   }
   if (xlArr) {
      *xlArr = ctx.xlArr();
   }
   gInterpreter->Declare("#include <RooFit/CodegenImpl.h>\n");
   if (!gInterpreter->Declare(ctx.collectedCode().c_str())) {
      ADD_FAILURE() << "generated code does not compile:\n" << ctx.collectedCode();
      return nullptr;
   }
   return reinterpret_cast<CodegenFunc>(gInterpreter->ProcessLine((funcName + ";").c_str()));
}

/// How a plain stream formats 0.5 under `loc`, to verify that the facet is
/// actually in effect (otherwise the tests below would pass vacuously).
std::string formatWithStream(double val, std::locale const &loc)
{
   const std::locale old = std::locale::global(loc);
   std::stringstream ss;
   ss << val;
   std::locale::global(old);
   return ss.str();
}

} // namespace

// The generated code is C++ source, so its number formatting must not follow
// the global locale: under a comma-decimal locale the literals came out as
// "0,5", which does not compile, and inside a function call argument list the
// comma even turns one argument into two.
TEST(RooFitCodegen, ValueLiteralsAreLocaleIndependent)
{
   const std::locale comma{std::locale::classic(), new CommaPunct};
   ASSERT_EQ(formatWithStream(0.5, comma), "0,5");

   RooRealVar x{"x", "x", 0.5, -10, 10};
   RooRealVar mean{"mean", "mean", 1.25};
   RooConstVar sigma{"sigma", "sigma", 0.75};
   RooGaussian gauss{"gauss", "gauss", x, mean, sigma};
   x.setConstant(true);
   mean.setConstant(true);

   const std::string code = codeUnderLocale(gauss, comma);

   EXPECT_EQ(normalized(code), normalized(codeUnderLocale(gauss, std::locale::classic())));
   for (const char *literal : {"0.5", "1.25", "0.75"}) {
      EXPECT_NE(code.find(literal), std::string::npos) << literal << " missing from:\n" << code;
   }
   for (const char *corrupted : {"0,5", "1,25", "0,75"}) {
      EXPECT_EQ(code.find(corrupted), std::string::npos) << corrupted << " emitted in:\n" << code;
   }
}

// Same for the doubles that the codegen implementations pass to the generated
// function calls directly (here the observable range of RooChebychev), which
// are formatted by CodegenContext::buildArg() and not by codegen's
// doubleToString().
TEST(RooFitCodegen, CallArgumentsAreLocaleIndependent)
{
   const std::locale comma{std::locale::classic(), new CommaPunct};

   RooRealVar x{"x", "x", 0.125, -0.5, 2.25};
   RooRealVar a1{"a1", "a1", 0.375};
   RooChebychev cheby{"cheby", "cheby", x, a1};

   const std::string code = codeUnderLocale(cheby, comma);

   EXPECT_EQ(normalized(code), normalized(codeUnderLocale(cheby, std::locale::classic())));
   for (const char *literal : {"-0.5", "2.25", "0.375"}) {
      EXPECT_NE(code.find(literal), std::string::npos) << literal << " missing from:\n" << code;
   }
   for (const char *corrupted : {"0,5", "2,25", "0,375"}) {
      EXPECT_EQ(code.find(corrupted), std::string::npos) << corrupted << " emitted in:\n" << code;
   }
}

// The code generated for a RooLognormal with the standard parametrization
// called a RooFit::Detail::MathFuncs function that does not exist, so it did
// not compile. Check both parametrizations against the reference evaluation.
TEST(RooFitCodegen, LognormalParametrizations)
{
   RooRealVar x{"x", "x", 1.5, 0.1, 10.0};
   RooRealVar m0{"m0", "m0", 0.7, 0.1, 2.3};
   RooRealVar k{"k", "k", 0.7, 0.1, 0.95};
   RooArgList params{x, m0, k};

   for (bool useStandardParametrization : {false, true}) {
      RooLognormal pdf{"pdf", "pdf", x, m0, k, useStandardParametrization};
      CodegenFunc func = compileFunction(pdf, params);
      ASSERT_NE(func, nullptr) << "useStandardParametrization = " << useStandardParametrization;

      double paramVals[] = {x.getVal(), m0.getVal(), k.getVal()};
      EXPECT_DOUBLE_EQ(func(paramVals, nullptr, nullptr), pdf.getVal())
         << "useStandardParametrization = " << useStandardParametrization;
   }
}

// The bin index in the generated code has to follow the order in which the
// RooDataHist stores its bins, also with more than one variable. The parameters
// of a ParamHistFunc are stored in the opposite order.
TEST(RooFitCodegen, MultiDimensionalHistogram)
{
   for (bool uniform : {true, false}) {
      RooRealVar x{"x", "x", 0., 3.};
      RooRealVar y{"y", "y", 0., 4.};
      RooRealVar z{"z", "z", 0., 2.};
      x.setBins(3);
      y.setBins(4);
      z.setBins(2);
      if (!uniform) {
         const double edges[] = {0., 0.5, 1., 2., 4.};
         y.setBinning(RooBinning{4, edges});
      }
      RooArgList params{x, y, z};
      RooDataHist hist{"hist", "hist", RooArgSet{x, y, z}};
      for (int i = 0; i < hist.numEntries(); ++i) {
         hist.set(i, i + 1., 0.);
      }
      RooHistFunc histFunc{"histFunc", "histFunc", RooArgSet{x, y, z}, hist};
      RooArgList binParams;
      for (int i = 0; i < hist.numEntries(); ++i) {
         binParams.add(RooFit::RooConst(i));
      }
      ParamHistFunc paramHistFunc{"paramHistFunc", "paramHistFunc", params, binParams};

      for (RooAbsReal *arg : {static_cast<RooAbsReal *>(&histFunc), static_cast<RooAbsReal *>(&paramHistFunc)}) {
         std::vector<double> xlArr;
         CodegenFunc func = compileFunction(*arg, params, nullptr, &xlArr);
         ASSERT_NE(func, nullptr) << arg->GetName() << ", uniform = " << uniform;

         for (int i = 0; i < hist.numEntries(); ++i) {
            params.assign(*hist.get(i));
            double paramVals[] = {x.getVal(), y.getVal(), z.getVal()};
            EXPECT_DOUBLE_EQ(func(paramVals, nullptr, xlArr.data()), arg->getVal())
               << arg->GetName() << ", bin " << i << ", uniform = " << uniform;
         }
      }
   }
}

// The compiler and Clad recurse for every operator of an expression. This
// overflows the stack if the sum of several thousand constraint terms is
// generated as a single expression, so each statement must stay small.
TEST(RooFitCodegen, ManyConstraints)
{
   constexpr int nConstraints = 1000;
   RooRealVar theta{"theta", "theta", 0.3, -5.0, 5.0};
   RooArgSet globs;
   RooArgSet constraints;
   double ref = 0.0;
   for (int i = 0; i < nConstraints; ++i) {
      const std::string idx = std::to_string(i);
      auto glob = std::make_unique<RooRealVar>(("glob" + idx).c_str(), "", 0.001 * i);
      constraints.addOwned(
         std::make_unique<RooGaussian>(("constraint" + idx).c_str(), "", *glob, theta, RooFit::RooConst(1.0)));
      ref += 0.5 * (glob->getVal() - theta.getVal()) * (glob->getVal() - theta.getVal());
      globs.addOwned(std::move(glob));
   }
   RooConstraintSum sum{"sum", "sum", constraints, {}};

   std::string code;
   CodegenFunc func = compileFunction(sum, theta, &code);
   ASSERT_NE(func, nullptr);
   double paramVals[] = {theta.getVal()};
   EXPECT_NEAR(func(paramVals, nullptr, nullptr), ref, 1e-12 * ref);

   std::stringstream statements{code};
   std::ptrdiff_t maxOperators = 0;
   const auto isOperator = [](char c) { return c == '+' || c == '-'; };
   for (std::string statement; std::getline(statements, statement, ';');) {
      maxOperators = std::max(maxOperators, std::count_if(statement.begin(), statement.end(), isOperator));
   }
   EXPECT_LT(maxOperators, 10);
}
