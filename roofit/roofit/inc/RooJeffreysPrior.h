/*****************************************************************************
 * Project: RooStats
 * Package: RooStats
 *    File: $Id$
 * author: Kyle Cranmer
 *****************************************************************************/
#ifndef JEFFREYSPRIOR
#define JEFFREYSPRIOR

#include "RooAbsPdf.h"
#include "RooRealProxy.h"
#include "RooListProxy.h"

#include <tuple>
#include <vector>

class RooRealVar;
class RooArgList ;

class RooJeffreysPrior : public RooAbsPdf {
public:

  RooJeffreysPrior() : _cacheMgr(this, 1, true, false) {}
  RooJeffreysPrior(const char *name, const char *title, RooAbsPdf& nominal, const RooArgList& paramSet, const RooArgList& obsSet) ;

  RooJeffreysPrior(const RooJeffreysPrior& other, const char *name = nullptr);
  TObject* clone(const char* newname=nullptr) const override { return new RooJeffreysPrior(*this, newname); }

  const RooArgList& lowList() const { return _obsSet ; }
  const RooArgList& paramList() const { return _paramSet ; }

  std::unique_ptr<RooAbsArg>
  compileForNormSet(RooArgSet const &normSet, RooFit::Detail::CompileContext &ctx) const override;

protected:

  RooTemplateProxy<RooAbsPdf> _nominal;    // Proxy to the PDF for this prior.
  RooListProxy _obsSet ;   // Observables of the PDF.
  RooListProxy _paramSet ; // Parameters of the PDF.

  double evaluate() const override;

private:
  struct CacheElem : public RooAbsCacheElement {
  public:
      // Payload
      std::unique_ptr<RooAbsPdf> _pdf;
      std::unique_ptr<RooArgSet> _pdfVariables;
      std::vector<std::tuple<RooRealVar *, double, double>> _startValues; ///< Value and error to start each fit from
  };
  mutable RooObjCacheManager _cacheMgr; ///<!

  ClassDefOverride(RooJeffreysPrior,2) // Sum of RooAbsReal objects
};

#endif
