/** \class RooJeffreysPrior
\ingroup Roofit

Implementation of Jeffrey's prior. This class estimates the fisher information matrix by generating
a binned Asimov dataset from the supplied PDFs, fitting it, retrieving the covariance matrix and inverting
it. It returns the square root of the determinant of this matrix.
Numerical integration is used to normalise. Since each integration step requires fits to be run,
evaluating complicated PDFs may take long.

Check the tutorial rs302_JeffreysPriorDemo.C for a demonstration with a simple PDF.
**/

#include "RooJeffreysPrior.h"

#include "RooAbsPdf.h"
#include "RooErrorHandler.h"
#include "RooArgSet.h"
#include "RooMsgService.h"
#include "RooFitResult.h"
#include "TMatrixDSym.h"
#include "RooDataHist.h"
#include "RooNumIntConfig.h"
#include "RooRealVar.h"
#include "RooHelpers.h"
#include "RooFitImplHelpers.h"
#include "RooFit/Detail/NormalizationHelpers.h"
#include "RooFit/Detail/RooNormalizedPdf.h"


using namespace RooFit;

////////////////////////////////////////////////////////////////////////////////
/// Construct a new JeffreysPrior.
/// \param[in] name     Name of this object.
/// \param[in] title    Title (for plotting)
/// \param[in] nominal  The PDF to base Jeffrey's prior on.
/// \param[in] paramSet Parameters of the PDF.
/// \param[in] obsSet   Observables of the PDF.

RooJeffreysPrior::RooJeffreysPrior(const char* name, const char* title,
              RooAbsPdf& nominal,
              const RooArgList& paramSet,
              const RooArgList& obsSet) :
  RooAbsPdf(name, title),
  _nominal("nominal","nominal",this, nominal, false, false),
  _obsSet("!obsSet","Observables",this, false, false),
  _paramSet("!paramSet","Parameters",this),
  _cacheMgr(this, 1, true, false)
{
  _obsSet.addTyped<RooAbsReal>(obsSet);
  _paramSet.addTyped<RooAbsReal>(paramSet);

  // use a different integrator by default.
  if(paramSet.size()==1)
    this->specialIntegratorConfig(true)->method1D().setLabel("RooAdaptiveGaussKronrodIntegrator1D")  ;
}

////////////////////////////////////////////////////////////////////////////////
/// Copy constructor

RooJeffreysPrior::RooJeffreysPrior(const RooJeffreysPrior& other, const char* name) :
  RooAbsPdf(other, name),
  _nominal("!nominal",this,other._nominal),
  _obsSet("!obsSet",this,other._obsSet),
  _paramSet("!paramSet",this,other._paramSet),
  _cacheMgr(this, 1, true, false)
{

}

////////////////////////////////////////////////////////////////////////////////
/// The nominal pdf is the model of which the Fisher information is computed,
/// so it must not be compiled for the normalization set of the prior like a
/// regular server. The compiled prior uses a private copy of the model
/// instead.

std::unique_ptr<RooAbsArg>
RooJeffreysPrior::compileForNormSet(RooArgSet const &normSet, RooFit::Detail::CompileContext &ctx) const
{
   std::unique_ptr<RooJeffreysPrior> priorClone{static_cast<RooJeffreysPrior *>(Clone())};
   ctx.markAsCompiled(*priorClone);

   // Compile the servers except for the nominal pdf, which is replaced by a
   // copy. The copy must not be marked as compiled either, because the
   // prior fits clones of it, which would then not be compiled correctly.
   RooArgSet noObservables;
   std::unique_ptr<RooAbsPdf> nominalClone = RooHelpers::cloneTreeWithSameParameters(*_nominal, &noObservables);
   priorClone->redirectServers(RooArgSet{*nominalClone});
   std::vector<RooAbsArg *> servers(priorClone->servers().begin(), priorClone->servers().end());
   for (RooAbsArg *server : servers) {
      if (server != nominalClone.get()) {
         ctx.compileServer(*server, *priorClone, normSet);
      }
   }
   priorClone->addOwnedComponents(std::move(nominalClone));

   if (normSet.empty()) {
      return priorClone;
   }

   auto newArg = std::make_unique<RooFit::Detail::RooNormalizedPdf>(*priorClone, normSet);
   for (RooAbsArg *server : newArg->servers()) {
      ctx.markAsCompiled(*server);
   }
   newArg->addOwnedComponents(std::move(priorClone));
   return newArg;
}

////////////////////////////////////////////////////////////////////////////////
/// Calculate and return current value of self

double RooJeffreysPrior::evaluate() const
{
  RooHelpers::LocalChangeMsgLevel msgLvlRAII(RooFit::WARNING);


  CacheElem* cacheElm = static_cast<CacheElem*>(_cacheMgr.getObj(nullptr));
  if (!cacheElm) {
    //Internally, we have to enlarge the range of fit parameters to make
    //fits converge even if we are close to the limit of a parameter. Therefore, we clone the pdf and its
    //observables here. If something happens to the external PDF, the cache is wiped,
    //and we start to clone again.
    auto& pdf = _nominal.arg();
    RooAbsPdf* clonePdf = static_cast<RooAbsPdf*>(pdf.cloneTree());
    std::unique_ptr<RooArgSet> vars{clonePdf->getParameters(_obsSet)};
    cacheElm = new CacheElem;
    for (auto* var : static_range_cast<RooRealVar*>(*vars)) {
      auto range = var->getRange();
      double span = range.second - range.first;
      var->setRange(range.first - 0.1*span, range.second + 0.1 * span);
      cacheElm->_startValues.emplace_back(var, var->getVal(), var->getError());
    }

    cacheElm->_pdf.reset(clonePdf);
    cacheElm->_pdfVariables = std::move(vars);

    _cacheMgr.setObj(nullptr, cacheElm);
  }

  auto& cachedPdf = *cacheElm->_pdf;
  auto& pdfVars = *cacheElm->_pdfVariables;
  // Start each fit from the same point, so that the result doesn't depend on earlier
  // evaluations. The minimizer takes its initial step sizes from the errors.
  // clang-format off
  for (auto &[var, val, err] : cacheElm->_startValues) {
    var->setVal(val);
    var->setError(err);
  }
  // clang-format on
  pdfVars.assign(_paramSet);

  std::unique_ptr<RooDataHist> data( cachedPdf.generateBinned(_obsSet,ExpectedData()) );
  std::unique_ptr<RooFitResult> res( cachedPdf.fitTo(*data, Save(),PrintLevel(-1),Minos(false),SumW2Error(false)) );
  TMatrixDSym cov = res->covarianceMatrix();
  cov.Invert();

  return sqrt(cov.Determinant());
}

