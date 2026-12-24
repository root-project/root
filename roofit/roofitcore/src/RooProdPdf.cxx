/*****************************************************************************
 * Project: RooFit                                                           *
 * Package: RooFitCore                                                       *
 * @(#)root/roofitcore:$Id$
 * Authors:                                                                  *
 *   WV, Wouter Verkerke, UC Santa Barbara, verkerke@slac.stanford.edu       *
 *   DK, David Kirkby,    UC Irvine,         dkirkby@uci.edu                 *
 *                                                                           *
 * Copyright (c) 2000-2005, Regents of the University of California          *
 *                          and Stanford University. All rights reserved.    *
 *                                                                           *
 * Redistribution and use in source and binary forms,                        *
 * with or without modification, are permitted according to the terms        *
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)             *
 *****************************************************************************/

/**
\file RooProdPdf.cxx
\class RooProdPdf
\ingroup Roofitcore

Efficient implementation of a product of PDFs of the form
\f[ \prod_{i=1}^{N} \mathrm{PDF}_i (x, \ldots) \f]

PDFs may share observables. If that is the case any irreducible subset
of PDFs that share observables will be normalised with explicit numeric
integration as any built-in normalisation will no longer be valid.

Alternatively, products using conditional PDFs can be defined, *e.g.*

\f[ F(x|y) \cdot G(y), \f]

meaning a PDF \f$ F(x) \f$ **given** \f$ y \f$ and a PDF \f$ G(y) \f$.
In this construction, \f$ F \f$ is only
normalised w.r.t \f$ x\f$, and \f$ G \f$ is normalised w.r.t \f$ y \f$. The product in this construction
is properly normalised.

If exactly one of the component PDFs supports extended likelihood fits, the
product will also be usable in extended mode, returning the number of expected
events from the extendable component PDF. The extendable component does not
have to appear in any specific place in the list.
**/

#include "RooProdPdf.h"
#include "RooBatchCompute.h"
#include "RooProdGenContext.h"
#include "RooGenProdProj.h"
#include "RooProduct.h"
#include "RooNameReg.h"
#include "RooMsgService.h"
#include "RooRealVar.h"
#include "RooGlobalFunc.h"
#include "RooConstVar.h"
#include "RooWorkspace.h"
#include "RooRealIntegral.h"
#include "RooFitImplHelpers.h"
#include "RooFit/Detail/RooNormalizedPdf.h"
#include "RooExtendPdf.h"
#include "RooAddPdf.h"
#include "RooRatio.h"
#include "RooAbsBinning.h"
#include "RooCategory.h"
#include "RooFormulaVar.h"

#include <ROOT/StringUtils.hxx>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

using std::endl, std::string, std::vector, std::list, std::ostream, std::map, std::ostringstream;



////////////////////////////////////////////////////////////////////////////////
/// Default constructor

RooProdPdf::RooProdPdf() :
  _cacheMgr(this,10)
{
  // Default constructor
}


////////////////////////////////////////////////////////////////////////////////
/// Constructor with 2 PDFs (most frequent use case).
///
/// The optional cutOff parameter can be used as a speed optimization if
/// one or more of the PDF have sizable regions with very small values,
/// which would pull the entire product of PDFs to zero in those regions.
///
/// After each PDF multiplication, the running product is compared with
/// the cutOff parameter. If the running product is smaller than the
/// cutOff value, the product series is terminated and remaining PDFs
/// are not evaluated.
///
/// There is no magic value of the cutOff, the user should experiment
/// to find the appropriate balance between speed and precision.
/// If a cutoff is specified, the PDFs most likely to be small should
/// be put first in the product. The default cutOff value is zero.
///

RooProdPdf::RooProdPdf(const char *name, const char *title,
             RooAbsPdf& pdf1, RooAbsPdf& pdf2, double cutOff) :
  RooAbsPdf(name,title),
  _cacheMgr(this,10),
  _cutOff(cutOff),
  _pdfList("!pdfs","List of PDFs",this)
{
  _pdfList.add(pdf1) ;
  _pdfNSetList.emplace_back(std::make_unique<RooArgSet>("nset")) ;
  if (pdf1.canBeExtended()) {
    _extendedIndex = _pdfList.index(&pdf1) ;
  }

  _pdfList.add(pdf2) ;
  _pdfNSetList.emplace_back(std::make_unique<RooArgSet>("nset")) ;

  if (pdf2.canBeExtended()) {
    if (_extendedIndex>=0) {
      // Protect against multiple extended terms
      coutW(InputArguments) << "RooProdPdf::RooProdPdf(" << GetName()
             << ") multiple components with extended terms detected,"
             << " product will not be extendable." << std::endl ;
      _extendedIndex=-1 ;
    } else {
      _extendedIndex=_pdfList.index(&pdf2) ;
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
/// Constructor from a list of PDFs.
///
/// The optional cutOff parameter can be used as a speed optimization if
/// one or more of the PDF have sizable regions with very small values,
/// which would pull the entire product of PDFs to zero in those regions.
///
/// After each PDF multiplication, the running product is compared with
/// the cutOff parameter. If the running product is smaller than the
/// cutOff value, the product series is terminated and remaining PDFs
/// are not evaluated.
///
/// There is no magic value of the cutOff, the user should experiment
/// to find the appropriate balance between speed and precision.
/// If a cutoff is specified, the PDFs most likely to be small should
/// be put first in the product. The default cutOff value is zero.

RooProdPdf::RooProdPdf(const char* name, const char* title, const RooArgList& inPdfList, double cutOff) :
  RooAbsPdf(name,title),
  _cacheMgr(this,10),
  _cutOff(cutOff),
  _pdfList("!pdfs","List of PDFs",this)
{
  addPdfs(inPdfList);
}



////////////////////////////////////////////////////////////////////////////////
/// Constructor from named argument list.
/// \param[in] name Name used by RooFit
/// \param[in] title Title used for plotting
/// \param[in] fullPdfSet Set of "regular" PDFs that are normalised over all their observables
/// \param[in] arg1,arg2,arg3,arg4,arg5,arg6,arg7,arg8 Optional arguments according to table below.
///
/// <table>
/// <tr><th> Argument                 <th> Description
/// <tr><td> `Conditional(pdfSet,depSet,depsAreCond=false)` <td> Add PDF to product with condition that it
/// only be normalized over specified observables. Any remaining observables will be conditional observables.
/// (Setting `depsAreCond` to true inverts this, so the observables in depSet will be the conditional observables.)
/// </table>
///
/// For example, given a PDF \f$ F(x,y) \f$ and \f$ G(y) \f$,
///
/// `RooProdPdf("P", "P", G, Conditional(F,x))` will construct a 2-dimensional PDF as follows:
/// \f[
///     P(x,y) = \frac{G(y)}{\int_y G(y)} \cdot \frac{F(x,y)}{\int_x F(x,y)},
/// \f]
///
/// which is a well normalised and properly defined PDF, but different from
/// \f[
///     P'(x,y) = \frac{F(x,y) \cdot G(y)}{\int_x\int_y F(x,y) \cdot G(y)}.
/// \f]
///
/// In the former case, the \f$ y \f$ distribution of \f$ P \f$ is identical to that of \f$ G \f$, while
/// \f$ F \f$ only is used to determine the correlation between \f$ X \f$ and \f$ Y \f$. In the latter
/// case, the \f$ Y \f$ distribution is defined by the product of \f$ F \f$ and \f$ G \f$.
///
/// This \f$ P(x,y) \f$ construction is analogous to generating events from \f$ F(x,y) \f$ with
/// a prototype dataset sampled from \f$ G(y) \f$.

RooProdPdf::RooProdPdf(const char* name, const char* title, const RooArgSet& fullPdfSet,
             const RooCmdArg& arg1, const RooCmdArg& arg2,
             const RooCmdArg& arg3, const RooCmdArg& arg4,
             const RooCmdArg& arg5, const RooCmdArg& arg6,
             const RooCmdArg& arg7, const RooCmdArg& arg8) :
  RooAbsPdf(name,title),
  _cacheMgr(this,10),
  _pdfList("!pdfs","List of PDFs",this)
{
  RooLinkedList l ;
  l.Add((TObject*)&arg1) ;  l.Add((TObject*)&arg2) ;
  l.Add((TObject*)&arg3) ;  l.Add((TObject*)&arg4) ;
  l.Add((TObject*)&arg5) ;  l.Add((TObject*)&arg6) ;
  l.Add((TObject*)&arg7) ;  l.Add((TObject*)&arg8) ;

  initializeFromCmdArgList(fullPdfSet,l) ;
}



////////////////////////////////////////////////////////////////////////////////
/// Constructor from named argument list

RooProdPdf::RooProdPdf(const char* name, const char* title,
             const RooCmdArg& arg1, const RooCmdArg& arg2,
             const RooCmdArg& arg3, const RooCmdArg& arg4,
             const RooCmdArg& arg5, const RooCmdArg& arg6,
             const RooCmdArg& arg7, const RooCmdArg& arg8) :
  RooAbsPdf(name,title),
  _cacheMgr(this,10),
  _pdfList("!pdfList","List of PDFs",this)
{
  RooLinkedList l ;
  l.Add((TObject*)&arg1) ;  l.Add((TObject*)&arg2) ;
  l.Add((TObject*)&arg3) ;  l.Add((TObject*)&arg4) ;
  l.Add((TObject*)&arg5) ;  l.Add((TObject*)&arg6) ;
  l.Add((TObject*)&arg7) ;  l.Add((TObject*)&arg8) ;

  initializeFromCmdArgList(RooArgSet(),l) ;
}



////////////////////////////////////////////////////////////////////////////////
/// Internal constructor from list of named arguments

RooProdPdf::RooProdPdf(const char* name, const char* title, const RooArgSet& fullPdfSet, const RooLinkedList& cmdArgList) :
  RooAbsPdf(name,title),
  _cacheMgr(this,10),
  _pdfList("!pdfs","List of PDFs",this)
{
  initializeFromCmdArgList(fullPdfSet, cmdArgList) ;
}



////////////////////////////////////////////////////////////////////////////////
/// Copy constructor

RooProdPdf::RooProdPdf(const RooProdPdf& other, const char* name) :
  RooAbsPdf(other,name),
  _cacheMgr(other._cacheMgr,this),
  _genCode(other._genCode),
  _cutOff(other._cutOff),
  _pdfList("!pdfs",this,other._pdfList),
  _extendedIndex(other._extendedIndex),
  _useDefaultGen(other._useDefaultGen),
  _refRangeName(other._refRangeName),
  _selfNorm(other._selfNorm),
  _defNormSet(other._defNormSet)
{
  // Clone contents of normalizarion set list
  for(auto const& nset : other._pdfNSetList) {
    _pdfNSetList.emplace_back(std::make_unique<RooArgSet>(nset->GetName()));
    nset->snapshot(*_pdfNSetList.back());
  }
}



////////////////////////////////////////////////////////////////////////////////
/// Initialize RooProdPdf configuration from given list of RooCmdArg configuration arguments
/// and set of 'regular' p.d.f.s in product

void RooProdPdf::initializeFromCmdArgList(const RooArgSet& fullPdfSet, const RooLinkedList& l)
{
  Int_t numExtended(0) ;

  // Process set of full PDFS
  for(auto const* pdf : static_range_cast<RooAbsPdf*>(fullPdfSet)) {
    _pdfList.add(*pdf) ;
    _pdfNSetList.emplace_back(std::make_unique<RooArgSet>("nset")) ;

    if (pdf->canBeExtended()) {
      _extendedIndex = _pdfList.index(pdf) ;
      numExtended++ ;
    }

  }

  // Process list of conditional PDFs
  for(auto * carg : static_range_cast<RooCmdArg*>(l)) {

    if (0 == strcmp(carg->GetName(), "Conditional")) {

      Int_t argType = carg->getInt(0) ;
      auto pdfSet = static_cast<RooArgSet const*>(carg->getSet(0));
      auto normSet = static_cast<RooArgSet const*>(carg->getSet(1));

      for(auto * thePdf : static_range_cast<RooAbsPdf*>(*pdfSet)) {
        _pdfList.add(*thePdf) ;

        _pdfNSetList.emplace_back(std::make_unique<RooArgSet>(0 == argType ? "nset" : "cset"));
        normSet->snapshot(*_pdfNSetList.back());
        // Each declaration owns one server reference, independent of
        // whether another (removable) factor also supplies this column.
        if (argType != 0)
           for (auto *axis : *normSet)
              addServer(*axis);

        if (thePdf->canBeExtended()) {
          _extendedIndex = _pdfList.index(thePdf) ;
          numExtended++ ;
        }

      }

    } else if (0 != strlen(carg->GetName())) {
      coutW(InputArguments) << "Unknown arg: " << carg->GetName() << std::endl ;
    }
  }

  // Protect against multiple extended terms
  if (numExtended>1) {
    coutW(InputArguments) << "RooProdPdf::RooProdPdf(" << GetName()
           << ") WARNING: multiple components with extended terms detected,"
           << " product will not be extendable." << std::endl ;
    _extendedIndex = -1 ;
  }


}



////////////////////////////////////////////////////////////////////////////////
/// Destructor

RooProdPdf::~RooProdPdf()
{
}

void RooProdPdf::invalidateProductCache()
{
   // Neither range is in the cache key. Keep scenario codes held by live
   // integrals, but force their values to be recomputed.
   _cacheMgr.sterilize();
   setValueDirty();
   // RooRealIntegral tracks the integrand's parameters directly, not the
   // integrand's value. A range change does not change any parameter.
   for (auto *client : clients())
      if (auto *integral = dynamic_cast<RooRealIntegral *>(client)) {
         integral->setShapeDirty();
         integral->setValueDirty();
      }
}

void RooProdPdf::setNormRange(const char *rangeName)
{
   if (_normRange != (rangeName ? rangeName : ""))
      invalidateProductCache();
   RooAbsPdf::setNormRange(rangeName);
}

RooProdPdf::CacheElem* RooProdPdf::getCacheElem(RooArgSet const* nset) const {
  int code ;
  auto cache = static_cast<CacheElem*>(_cacheMgr.getObj(nset, nullptr, &code)) ;
  if (cache && cache->rangeChanged()) {
     _cacheMgr.sterilize();
     cache = nullptr;
  }

  // If cache doesn't have our configuration, recalculate here
  if (!cache) {
    code = getPartIntList(nset, nullptr) ;
    cache = static_cast<CacheElem*>(_cacheMgr.getObj(nset, nullptr, &code)) ;
  }
  return cache;
}


////////////////////////////////////////////////////////////////////////////////
/// Calculate current value of object

double RooProdPdf::evaluate() const
{
  return calculate(*getCacheElem(_normSet)) ;
}



////////////////////////////////////////////////////////////////////////////////
/// Calculate running product of pdfs terms, using the supplied
/// normalization set in 'normSetList' for each component

double RooProdPdf::calculate(const RooProdPdf::CacheElem& cache, bool /*verbose*/) const
{
  if (cache._isRearranged) {
    if (dologD(Eval)) {
      cxcoutD(Eval) << "RooProdPdf::calculate(" << GetName() << ") rearranged product calculation"
                    << " calculate: num = " << cache._rearrangedNum->GetName() << " = " << cache._rearrangedNum->getVal() << std::endl ;
//       cache._rearrangedNum->printComponentTree("",0,5) ;
      cxcoutD(Eval) << "calculate: den = " << cache._rearrangedDen->GetName() << " = " << cache._rearrangedDen->getVal() << std::endl ;
//       cache._rearrangedDen->printComponentTree("",0,5) ;
    }

    if (cache._logMass)
       return std::exp(cache._rearrangedNum->getVal() - cache._rearrangedDen->getVal());
    return cache._rearrangedNum->getVal() / cache._rearrangedDen->getVal();
  } else {

    double value = 1.0;
    assert(cache._normList.size() == cache._partList.size());
    for (std::size_t i = 0; i < cache._partList.size(); ++i) {
      const auto& partInt = static_cast<const RooAbsReal&>(cache._partList[i]);
      const auto normSet = cache._normList[i].get();

      const double piVal = partInt.getVal(!normSet->empty() ? normSet : nullptr);
      value *= piVal ;
      if (value <= _cutOff) break;
    }

    return value ;
  }
}

namespace {

template<class T>
void eraseNullptrs(std::vector<T*>& v) {
  v.erase(std::remove_if(v.begin(), v.end(), [](T* x){ return x == nullptr; } ), v.end());
}

void removeCommon(std::vector<RooAbsArg*> &v, std::span<RooAbsArg * const> other) {

  for (auto const& arg : other) {
    auto namePtrMatch = [&arg](const RooAbsArg* elm) {
      return elm != nullptr && elm->namePtr() == arg->namePtr();
    };

    auto found = std::find_if(v.begin(), v.end(), namePtrMatch);
    if(found != v.end()) {
      *found = nullptr;
    }
  }
  eraseNullptrs(v);
}

void addCommon(std::vector<RooAbsArg*> &v, std::vector<RooAbsArg*> const& o1, std::vector<RooAbsArg*> const& o2) {

  for (auto const& arg : o1) {
    auto namePtrMatch = [&arg](const RooAbsArg* elm) {
      return elm->namePtr() == arg->namePtr();
    };

    if(std::find_if(o2.begin(), o2.end(), namePtrMatch) != o2.end()) {
      v.push_back(arg);
    }
  }
}
}


////////////////////////////////////////////////////////////////////////////////
/// Factorize product in irreducible terms for given choice of integration/normalization

void RooProdPdf::factorizeProduct(const RooArgSet& normSet, const RooArgSet& intSet, Factorized &factorized) const
{
   struct Component {
      std::unique_ptr<RooArgSet> pdfs = std::make_unique<RooArgSet>("term");
      std::unique_ptr<RooArgSet> norm = std::make_unique<RooArgSet>("termNormDeps");
      std::unique_ptr<RooArgSet> integ = std::make_unique<RooArgSet>("termIntDeps");
      RooArgSet all;
      RooArgSet intNoNorm;
   };
   std::list<Component> components;

   std::vector<RooAbsArg *> pdfIntNoNormDeps;
   std::vector<RooAbsArg *> pdfIntSet;
   std::vector<RooAbsArg *> pdfNSet;
   std::vector<RooAbsArg *> pdfCSet;
   std::vector<RooAbsArg *> pdfNormDeps; // Dependents to be normalized for the PDF
   std::vector<RooAbsArg *> pdfAllDeps;  // All dependents of this PDF

   // Loop over the PDFs
   for (std::size_t iPdf = 0; iPdf < _pdfList.size(); ++iPdf) {
      RooAbsPdf &pdf = static_cast<RooAbsPdf &>(_pdfList[iPdf]);
      RooArgSet &pdfNSetOrig = *_pdfNSetList[iPdf];

      pdfNSet.clear();
      pdfCSet.clear();

      // Make iterator over tree leaf node list to get the observables.
      // This code is borrowed from RooAbsPdf::getObservables().
      // RooAbsArg::treeNodeServer list is relatively expensive, so we only do it
      // once and use it in a lambda function.
      RooArgSet pdfLeafList("leafNodeServerList");
      pdf.treeNodeServerList(&pdfLeafList, nullptr, false, true, true);
      auto getObservablesOfCurrentPdf = [&pdfLeafList](std::vector<RooAbsArg *> &out, const RooArgSet &dataList) {
         for (const auto arg : pdfLeafList) {
            if (arg->dependsOnValue(dataList) && arg->isLValue()) {
               out.push_back(arg);
            }
         }
      };

      // Reduce pdfNSet to actual dependents
      if (0 == strcmp("cset", pdfNSetOrig.GetName())) {
         getObservablesOfCurrentPdf(pdfNSet, normSet);
         removeCommon(pdfNSet, pdfNSetOrig.get());
         pdfCSet = pdfNSetOrig.get();
      } else {
         // Interpret at NSet
         getObservablesOfCurrentPdf(pdfNSet, pdfNSetOrig);
      }

      pdfNormDeps.clear();
      pdfAllDeps.clear();

      // Make list of all dependents of this PDF
      getObservablesOfCurrentPdf(pdfAllDeps, normSet);

      // Make list of normalization dependents for this PDF;
      if (!pdfNSet.empty()) {
         // PDF is conditional
         addCommon(pdfNormDeps, pdfAllDeps, pdfNSet);
      } else {
         // PDF is regular
         pdfNormDeps = pdfAllDeps;
      }

      // Nesting a conditional product must not supply a missing marginal.
      // Only coordinates modeled by at least one inner term are integrated.
      auto *nested = dynamic_cast<RooProdPdf const *>(&pdf);
      if (auto *fixed = dynamic_cast<RooFit::Detail::RooFixedProdPdf const *>(&pdf))
         nested = &fixed->product();
      if (nested && !pdfNormDeps.empty()) {
         RooArgSet candidates;
         candidates.add(pdfNormDeps.begin(), pdfNormDeps.end(), true);
         Factorized child;
         nested->factorizeProduct(candidates, {}, child);
         pdfNormDeps.clear();
         for (int i = 0; i < child.terms.GetSize(); ++i)
            for (auto *axis : *child.termNormDeps(i))
               pdfNormDeps.push_back(axis);
      }

      pdfIntSet.clear();
      getObservablesOfCurrentPdf(pdfIntSet, intSet);

      // WVE if we have no norm deps, conditional observables should be taken out of pdfIntSet
      if (pdfNormDeps.empty() && !pdfCSet.empty()) {
         removeCommon(pdfIntSet, pdfCSet);
      }

      pdfIntNoNormDeps.clear();
      pdfIntNoNormDeps = pdfIntSet;
      removeCommon(pdfIntNoNormDeps, pdfNormDeps);

      if (!normSet.empty() && pdfAllDeps.empty() && pdfIntSet.empty())
         continue;

      // Components are disjoint before each insertion. A PDF bridging two
      // components joins them; adding it to both would count it twice.
      auto target = components.end();
      for (auto it = components.begin(); it != components.end();) {
         if (!it->norm->overlaps(pdfNormDeps.begin(), pdfNormDeps.end())) {
            ++it;
         } else if (target == components.end()) {
            target = it++;
         } else {
            target->pdfs->add(*it->pdfs);
            target->norm->add(*it->norm);
            target->integ->add(*it->integ, true);
            target->all.add(it->all, true);
            target->intNoNorm.add(it->intNoNorm, true);
            it = components.erase(it);
         }
      }
      if (target == components.end())
         target = components.emplace(components.end());
      target->pdfs->add(pdf);
      target->norm->add(pdfNormDeps.begin(), pdfNormDeps.end(), true);
      target->integ->add(pdfIntSet.begin(), pdfIntSet.end(), true);
      target->all.add(pdfAllDeps.begin(), pdfAllDeps.end(), true);
      target->intNoNorm.add(pdfIntNoNormDeps.begin(), pdfIntNoNormDeps.end(), true);
   }

   for (auto &component : components) {
      // Only observables not normalized by any member are imported.
      component.all.remove(*component.norm, true, true);
      auto *imports = new RooArgSet;
      component.all.snapshot(*imports);
      factorized.imps.Add(imports);

      RooArgSet cross;
      component.intNoNorm.selectCommon(*component.norm, cross);
      auto *crossDeps = new RooArgSet;
      cross.snapshot(*crossDeps);
      factorized.cross.Add(crossDeps);
      factorized.terms.Add(component.pdfs.release());
      factorized.norms.Add(component.norm.release());
      factorized.ints.Add(component.integ.release());
   }
}




////////////////////////////////////////////////////////////////////////////////
/// Return list of (partial) integrals of product terms for integration
/// of p.d.f over observables iset while normalization over observables nset.
/// Also return list of normalization sets to be used to evaluate
/// each component in the list correctly.

Int_t RooProdPdf::getPartIntList(const RooArgSet* nset, const RooArgSet* iset, const char* isetRangeName) const
{
  // Check if this configuration was created before
  Int_t sterileIdx(-1);

  if (static_cast<CacheElem*>(_cacheMgr.getObj(nset,iset,&sterileIdx,isetRangeName))) {
    return _cacheMgr.lastIndex();
  }

  std::unique_ptr<CacheElem> cache = createCacheElem(nset, iset, isetRangeName);

  // The self-normalized product's unit norm has shape links to the
  // observables and value links only to external limits.
  if (_norm && !iset && (normRange() || refRange()) && nset && !nset->empty()) {
     RooArgSet previous;
     for (auto *arg : _norm->servers())
        if (arg->valueClients().containsByPointer(_norm))
           previous.add(*arg);
     for (auto *arg : previous)
        _norm->removeServer(*arg);
     for (auto *arg : RooHelpers::normalizationParameters(*this, *nset, nullptr, *_norm))
        _norm->addServer(*arg);
  }

  // Store the partial integral list and return the assigned code
  return _cacheMgr.setObj(nset, iset, cache.release(), RooNameReg::ptr(isetRangeName));
}

namespace {
// A selection on an intermediate product (or its factors) is not another
// independent cut. Keep reference ranges and share the original parameters,
// but evaluate the product selection only once, at the root of the tree.
template <class F>
void visitFactors(RooAbsPdf const &parent, F const &visit)
{
   auto descend = [&](RooAbsPdf &pdf) {
      visit(pdf);
      visitFactors(pdf, visit);
   };
   if (auto *product = dynamic_cast<RooProdPdf const *>(&parent)) {
      for (auto *pdf : static_range_cast<RooAbsPdf *>(product->pdfList()))
         descend(*pdf);
   } else if (auto *sum = dynamic_cast<RooAddPdf const *>(&parent)) {
      for (auto *pdf : static_range_cast<RooAbsPdf *>(sum->pdfList()))
         descend(*pdf);
   } else if (auto *extended = dynamic_cast<RooExtendPdf const *>(&parent)) {
      descend(const_cast<RooAbsPdf &>(extended->pdf()));
   }
}

// A product keeps its own selection. A reference yield must discard even
// the selection on the source itself, but retain its yield reference range.
template <class Pdf>
std::unique_ptr<Pdf> referenceCopy(Pdf const &source, bool clearRoot)
{
   bool hasSelection = clearRoot && source.normRange();
   visitFactors(source, [&](RooAbsPdf const &pdf) { hasSelection |= pdf.normRange() != nullptr; });
   if (!hasSelection)
      return nullptr;

   RooArgSet noLeaves;
   auto copy = RooHelpers::cloneTreeWithSameParameters(source, &noLeaves);
   if (clearRoot)
      copy->setNormRange(nullptr);
   visitFactors(*copy, [](RooAbsPdf &pdf) {
      if (pdf.normRange())
         pdf.setNormRange(nullptr);
   });
   return copy;
}
} // namespace

std::unique_ptr<RooProdPdf::CacheElem> RooProdPdf::createCacheElem(const RooArgSet* nset,
                                                       const RooArgSet* iset,
                                                       const char* isetRangeName) const
{
   if (normRange() && nset && !nset->empty() && !getAttribute("_COMPILED")) {
      if (auto reference = referenceCopy(*this, false)) {
         auto result = reference->createCacheElem(nset, iset, isetRangeName);
         result->_ownedList.addOwned(std::move(reference));
         return result;
      }
   }

  // Create containers for partial integral components to be generated
  auto cache = std::make_unique<CacheElem>();

  // Factorize the product in irreducible terms for this nset
  Factorized factorized;

  // Normalization set used for factorization
  RooArgSet factNset(nset ? (*nset) : _defNormSet);

  // One named range is just a single box. A raw product has no denominator.
  const bool normalized = nset && !nset->empty();

  factorizeProduct(factNset, iset ? (*iset) : RooArgSet(), factorized);

  // Use the same joint kernel for a selection, a fixed conditional
  // reference, and the named reference integral of an extended product.
  if (normalized && (normRange() || _refRangeName || isetRangeName)) {
     // A changed binning can invalidate both the overlap check and the
     // integration order. Only shape changes require a new factorization.
     cache->_rangeShape = std::make_unique<RooProduct>("rangeShape", "", RooArgList{});
     // RooRealIntegral can pass a snapshot of the normalization set. Observe
     // the graph's lvalues, not the copies that identify the cache entry.
     auto observables = RooHelpers::selectionAxes(*this, factNset, isetRangeName, cache->_rangeShape.get());
     for (auto name : {normRange(), isetRangeName}) {
        if (!name || !std::strchr(name, ','))
           continue;
        // Compiled graphs cannot replan when a fit parameter moves.
        // Require disjointness throughout its domain, not just at the start.
        if (!observables.empty() && RooHelpers::checkIfRangesOverlap(observables, ROOT::Split(name, ","), true, nullptr,
                                                                     getAttribute("_COMPILED")))
           throw std::invalid_argument(std::string{GetName()} + ": cannot establish disjoint normalization ranges " +
                                       name);
        for (auto *param : RooHelpers::rangeParameters(observables, name))
           if (!param->valueClients().containsByPointer(cache->_rangeShape.get()))
              cache->_rangeShape->addServer(*param);
     }
     cache->_rangeShape->isValueOrShapeDirtyAndClear();
     rearrangeProduct(*cache, factorized, observables, iset, isetRangeName);
     return cache;
  }

  // Group irreducible terms that need to be (partially) integrated together
  std::list<std::vector<RooArgSet *>> groupedList;
  RooArgSet outerIntDeps;
  groupProductTerms(groupedList, outerIntDeps, factorized);

  for (auto const& group : groupedList) {
    if (1 == group.size()) {
      RooArgSet* term = group[0];

        Int_t termIdx = factorized.terms.IndexOf(term);
        RooArgSet *norm = factorized.termNormDeps(termIdx);
        RooArgSet *integ = factorized.termIntDeps(termIdx);

        // Take list of normalization and integrated dependents from
        // factorization algorithm
        RooArgSet termNSet{*norm};
        RooArgSet termISet{*integ};

        // Add prefab term to partIntList.
        auto func = processProductTerm(nset, iset, isetRangeName, term, termNSet, termISet);
        if (func.x0) {
          cache->_partList.add(*func.x0);
          if (func.isOwned) cache->_ownedList.addOwned(std::unique_ptr<RooAbsArg>{func.x0});

          cache->_normList.emplace_back(std::make_unique<RooArgSet>());
          norm->snapshot(*cache->_normList.back(), false);
        }
      } else {
        RooArgSet compTermSet;
        RooArgSet compTermNorm;
        for (auto const &term : group) {
          Int_t termIdx = factorized.terms.IndexOf(term);
          RooArgSet *norm = factorized.termNormDeps(termIdx);
          RooArgSet *integ = factorized.termIntDeps(termIdx);

          RooArgSet termNSet{*norm};
          RooArgSet termISet{*integ};

          // Remove outer integration dependents from termISet
          termISet.remove(outerIntDeps, true, true);

          auto func = processProductTerm(nset, iset, isetRangeName, term, termNSet, termISet, true);
          if (func.x0) {
             compTermSet.add(*func.x0);
             if (func.isOwned)
                cache->_ownedList.addOwned(std::unique_ptr<RooAbsArg>{func.x0});
             compTermNorm.add(*norm, false);
          }
        }

        // Multiply the partial integrals before integrating over their shared observables.
        const std::string prodname = makeRGPPName("SPECPROD", compTermSet, outerIntDeps, RooArgSet(), isetRangeName);
        auto prodtmp = std::make_unique<RooProduct>(prodname.c_str(), prodname.c_str(), compTermSet);

        const std::string intname = makeRGPPName("SPECINT", compTermSet, outerIntDeps, RooArgSet(), isetRangeName);
        auto inttmp = std::make_unique<RooRealIntegral>(intname.c_str(), intname.c_str(), *prodtmp, outerIntDeps,
                                                        nullptr, nullptr, isetRangeName);
        cache->_partList.add(*inttmp);

        cache->_ownedList.addOwned(std::move(prodtmp));
        cache->_ownedList.addOwned(std::move(inttmp));
        cache->_normList.emplace_back(std::make_unique<RooArgSet>());
        compTermNorm.snapshot(*cache->_normList.back(), false);
    }
  }

  return cache;
}


RooProdPdf::Factorized::~Factorized()
{
   // We own contents of all lists filled by factorizeProduct()
   terms.Delete();
   ints.Delete();
   imps.Delete();
   norms.Delete();
   cross.Delete();
}

namespace {
// At a shared endpoint both boxes are selected. Count coincident
// projections once, but keep distinct slices (e.g. diagonal squares).
bool sameProjection(RooArgSet const &axes, const char *a, const char *b)
{
   for (auto *axis : axes) {
      if (auto *real = dynamic_cast<RooAbsRealLValue *>(axis)) {
         auto const &left = real->getBinning(a);
         auto const &right = real->getBinning(b);
         if (left.lowBoundFunc() != right.lowBoundFunc() || left.highBoundFunc() != right.highBoundFunc() ||
             left.lowBound() != right.lowBound() || left.highBound() != right.highBound())
            return false;
      } else if (auto *cat = dynamic_cast<RooCategory *>(axis)) {
         for (auto const &state : *cat)
            if ((!cat->hasRange(a) || cat->isStateInRange(a, state.second)) !=
                (!cat->hasRange(b) || cat->isStateInRange(b, state.second)))
               return false;
      }
   }
   return true;
}

struct IntegrationBox {
   std::string name;
   std::vector<std::string> windows;
   RooArgSet outer;
   bool partitioned = false;

   const char *range() const { return name.empty() ? nullptr : name.c_str(); }
};
using Region = std::vector<IntegrationBox>;

// Split only partially overlapping projections. For a fixed value of
// the condition a cell is active if ANY of its original windows is active.
// Work on private axes: synthetic integration ranges must not affect data
// selection, user ranges or the shape notifications of the original model.
Region partitionProjections(RooArgSet const &axes, Region const &boxes, std::string const &prefix)
{
   struct Cell {
      std::vector<std::string> windows;
      std::vector<std::pair<double, double>> bounds;
   };
   std::vector<Cell> cells(1);
   for (auto const &box : boxes)
      cells.front().windows.insert(cells.front().windows.end(), box.windows.begin(), box.windows.end());

   for (auto *axis : axes) {
      auto *var = dynamic_cast<RooRealVar *>(axis);
      if (!var)
         throw std::invalid_argument("Partially overlapping conditional projections require real-valued axes");
      std::vector<Cell> next;
      for (auto const &cell : cells) {
         std::vector<double> edges;
         for (auto const &window : cell.windows) {
            auto const &bin = var->getBinning(window.c_str());
            if (bin.isParameterized())
               throw std::invalid_argument("Cannot partition overlapping projections with moving bounds");
            edges.push_back(bin.lowBound());
            edges.push_back(bin.highBound());
         }
         std::sort(edges.begin(), edges.end());
         for (std::size_t i = 1; i < edges.size(); ++i) {
            double lo = edges[i - 1], hi = edges[i];
            if (lo == hi)
               continue;
            Cell part{{}, cell.bounds};
            for (auto const &window : cell.windows)
               if (lo >= var->getMin(window.c_str()) && hi <= var->getMax(window.c_str()))
                  part.windows.push_back(window);
            if (!part.windows.empty()) {
               part.bounds.emplace_back(lo, hi);
               next.push_back(std::move(part));
            }
         }
      }
      cells.swap(next);
   }
   Region result;
   for (auto &cell : cells) {
      auto name = prefix + std::to_string(result.size());
      std::size_t i = 0;
      for (auto *axis : axes) {
         auto [lo, hi] = cell.bounds[i++];
         static_cast<RooRealVar *>(axis)->setRange(name.c_str(), lo, hi, false);
      }
      result.push_back({name, std::move(cell.windows), {}, true});
   }
   return result;
}

std::unique_ptr<RooAbsReal>
sliceMask(std::string const &name, RooArgSet const &conditions, std::vector<std::string> const &windows)
{
   RooArgList inputs;
   auto input = [&](RooAbsArg &arg) {
      inputs.add(arg);
      return "@" + std::to_string(inputs.size() - 1);
   };
   auto selected = [&](const char *range) {
      std::string expr = "1";
      for (auto *arg : conditions) {
         if (!arg->hasRange(range))
            continue;
         auto value = input(*arg);
         if (auto *real = dynamic_cast<RooAbsRealLValue *>(arg)) {
            auto const &bin = real->getBinning(range);
            // Only live limits need graph nodes. In particular, do not
            // share RooConst evaluator tokens across compiled likelihoods.
            auto limit = [&](const char *op, RooAbsReal *bound, double endpoint) {
               if (bound) {
                  expr += " && " + value + op + input(*bound);
               } else if (std::isfinite(endpoint)) {
                  std::ostringstream literal;
                  literal.precision(std::numeric_limits<double>::max_digits10);
                  literal << std::scientific << endpoint;
                  expr += " && " + value + op + literal.str();
               }
            };
            limit(">=", bin.lowBoundFunc(), bin.lowBound());
            limit("<=", bin.highBoundFunc(), bin.highBound());
         } else if (auto *cat = dynamic_cast<RooCategory *>(arg)) {
            expr += " && (0";
            for (auto const &state : *cat)
               if (cat->isStateInRange(range, state.second))
                  expr += " || " + value + "==" + std::to_string(state.second);
            expr += ")";
         }
      }
      return expr;
   };
   std::string expr = "0";
   for (auto const &window : windows)
      expr += " || (" + selected(window.c_str()) + ")";
   return std::make_unique<RooFormulaVar>(name.c_str(), expr.c_str(), inputs);
}

// A joint mass can underflow even if every analytical integral is normal.
// Keep the factors as graph nodes so a change of parameters or conditions
// updates the mass in both scalar and compiled likelihoods.
std::unique_ptr<RooAbsReal>
logProduct(std::string const &name, RooArgList &&factors, RooArgSet const &outer, const char *range)
{
   // Each connected group contributes one log integral. A factor that
   // depends on no outer variable contributes its own log directly.
   std::list<RooArgSet> groups;
   for (auto *axis : outer)
      groups.emplace_back(*axis);
   auto connect = [&](auto depends) {
      auto first = groups.end();
      for (auto it = groups.begin(); it != groups.end();) {
         if (!depends(*it)) {
            ++it;
         } else if (first == groups.end()) {
            first = it++;
         } else {
            first->add(*it);
            it = groups.erase(it);
         }
      }
   };
   // A moving boundary can couple two axes even if no density does.
   for (auto *axis : outer) {
      auto *real = dynamic_cast<RooAbsRealLValue *>(axis);
      if (!real)
         continue;
      auto const &bin = real->getBinning(range);
      if (bin.isParameterized())
         for (auto *bound : {bin.lowBoundFunc(), bin.highBoundFunc()})
            if (bound)
               connect([&](auto const &vars) { return vars.contains(*axis) || bound->dependsOn(vars); });
   }
   RooArgList inputs;
   for (auto *factor : factors) {
      if (outer.empty() || !factor->dependsOn(outer))
         inputs.add(*factor);
      else if (groups.size() > 1)
         connect([&](auto const &vars) { return factor->dependsOn(vars); });
   }
   RooArgList integrals;
   for (auto const &vars : groups) {
      RooArgList terms;
      for (auto *factor : factors)
         if (factor->dependsOn(vars))
            terms.add(*factor);
      auto label = name + "_group" + std::to_string(integrals.size());
      auto product = std::make_unique<RooProduct>(label.c_str(), "", terms);
      std::unique_ptr<RooAbsReal> integral{product->createIntegral(vars, range)};
      integral->addOwnedComponents(std::move(product));
      inputs.add(*integral);
      integrals.addOwned(std::move(integral));
   }
   std::string expr = "0";
   for (std::size_t i = 0; i < inputs.size(); ++i)
      expr += "+log(@" + std::to_string(i) + ")";
   auto result = std::make_unique<RooFormulaVar>(name.c_str(), expr.c_str(), inputs);
   result->addOwnedComponents(std::move(integrals));
   result->addOwnedComponents(std::move(factors));
   return result;
}

std::unique_ptr<RooAbsReal> logSumExp(std::string const &name, RooArgList &&masses)
{
   // Shift by the largest log mass. Guard the all-zero case (-inf).
   auto maxArg = "@" + std::to_string(masses.size());
   std::string maximum = "@0";
   std::string sum = "exp(@0-" + maxArg + ")";
   for (std::size_t i = 1; i < masses.size(); ++i) {
      auto term = "@" + std::to_string(i);
      maximum = "max(" + maximum + "," + term + ")";
      sum += "+exp(" + term + "-" + maxArg + ")";
   }
   masses.addOwned(std::make_unique<RooFormulaVar>((name + "_max").c_str(), maximum.c_str(), masses));
   auto expr = "isinf(" + maxArg + ") ? " + maxArg + " : " + maxArg + "+log(" + sum + ")";
   auto result = std::make_unique<RooFormulaVar>(name.c_str(), expr.c_str(), masses);
   result->addOwnedComponents(std::move(masses));
   return result;
}
} // namespace

/// Integrate each box separately, then sum the box integrals. For example,
/// F(x|y) H(z|y) G(y) requires the product of BOTH conditional probabilities
/// inside the y integral. Never divide by the acceptance of an individual box.
void RooProdPdf::rearrangeProduct(CacheElem &cache, Factorized const &terms, RooArgSet const &selection,
                                  RooArgSet const *iset, const char *range) const
{
   RooArgSet modeled, imported;
   for (int i = 0; i < terms.terms.GetSize(); ++i) {
      if (!terms.termNormDeps(i)->empty()) {
         modeled.add(*terms.termNormDeps(i), true);
         imported.add(*terms.termImpDeps(i), true);
      }
   }
   if (modeled.empty())
      return;

   // Imported observables with no marginal are fixed for each event. A
   // union of boxes must be sliced at their current values before summing.
   RooArgSet conditions{selection};
   conditions.remove(modeled, true, true);

   // Expected-event integrals can be requested with the whole data set.
   // Imported variables without a marginal are conditions, not integration axes.
   RooArgSet integrated;
   if (iset)
      modeled.selectCommon(*iset, integrated);

   // A bound such as x < y imports y even if the PDF itself is independent
   // of y. Integrate x first and leave y in the outer integral.
   auto outerVariables = [&](RooArgSet const &vars, const char *box) {
      RooArgSet outer;
      vars.selectCommon(imported, outer);
      for (auto *arg : vars) {
         auto *real = dynamic_cast<RooAbsRealLValue *>(arg);
         if (!real)
            continue;
         auto const &binning = real->getBinning(box);
         if (binning.isParameterized()) {
            for (auto *bound : {binning.lowBoundFunc(), binning.highBoundFunc()}) {
               for (auto *var : vars)
                  if (bound && bound->dependsOn(*var))
                     outer.add(*var, true);
            }
         }
      }
      return outer;
   };

   // Build both regions before choosing the numerical representation.
   // In particular a triangular yield reference needs an outer integral
   // even when all fit boxes are independent rectangles.
   // For a partial integral of a union the remaining coordinates select
   // the slice too. They must stay live, not become private integration axes.
   RooArgSet sliceAxes{conditions};
   if (range && std::strchr(range, ',')) {
      sliceAxes.add(modeled, true);
      sliceAxes.remove(integrated, true, true);
   }
   auto plan = [&](RooArgSet const &vars, const char *ranges, RooArgSet const &slice) {
      Region result;
      if (!ranges || !*ranges) {
         result.push_back({"", {}, outerVariables(vars, nullptr)});
         return result;
      }
      for (auto const &window : ROOT::Split(ranges, ",", true)) {
         // A slice mask may be factored out only if it is constant
         // throughout the integration. Do not silently integrate a box
         // when the inverse boundary would require clipping it.
         for (auto *axis : slice) {
            auto *real = dynamic_cast<RooAbsRealLValue *>(axis);
            if (!real || !real->hasRange(window.c_str()))
               continue;
            auto const &bin = real->getBinning(window.c_str());
            if (bin.isParameterized())
               for (auto *bound : {bin.lowBoundFunc(), bin.highBoundFunc()})
                  if (bound && bound->dependsOn(vars))
                     throw std::invalid_argument("Conditional range boundary depends on an integration variable");
         }
         if (!slice.empty()) {
            auto match = std::find_if(result.begin(), result.end(), [&](auto const &other) {
               return sameProjection(vars, other.range(), window.c_str());
            });
            if (match != result.end()) {
               match->windows.push_back(window);
               continue;
            }
         }
         result.push_back({window, {window}, outerVariables(vars, window.c_str())});
      }
      return result;
   };
   auto numerator = plan(integrated, range, sliceAxes);
   auto denominator = plan(modeled, normRange(), conditions);
   auto independent = [](Region const &region) {
      return std::all_of(region.begin(), region.end(), [](auto const &box) { return box.outer.empty(); });
   };

   // Only the projection can overlap: the original boxes are disjoint.
   // A conditional slice at a shared endpoint can nevertheless select both.
   Factorized privateNum, privateDen;
   auto partition = [&](Region &region, RooArgSet const &vars, RooArgSet const &slice, Factorized &cellTerms,
                        const char *prefix) {
      if (slice.empty() || vars.empty())
         return;
      // Partition only projections that can overlap in the same
      // conditional slice. Never choose a plan from the first event.
      std::vector<bool> split(region.size());
      for (std::size_t i = 0; i < region.size(); ++i)
         for (std::size_t j = 0; j < i; ++j)
            for (auto const &a : region[i].windows)
               for (auto const &b : region[j].windows)
                  if (RooHelpers::checkIfRangesOverlap(selection, {a, b}, true, &slice, getAttribute("_COMPILED")))
                     split[i] = split[j] = true;
      if (std::none_of(split.begin(), split.end(), [](bool s) { return s; }))
         return;
      auto product = RooHelpers::cloneTreeWithSameParameters(*this, &vars);
      RooArgSet axes, cellAxes;
      product->getObservables(&modeled, axes);
      product->factorizeProduct(axes, {}, cellTerms);
      axes.selectCommon(vars, cellAxes);
      cache._ownedList.addOwned(std::move(product));
      Region overlapping, isolated;
      for (std::size_t i = 0; i < region.size(); ++i)
         (split[i] ? overlapping : isolated).push_back(std::move(region[i]));
      region = partitionProjections(cellAxes, overlapping, prefix);
      for (auto &box : region)
         box.outer = outerVariables(cellAxes, box.range());
      for (auto &box : isolated)
         region.push_back(std::move(box));
   };
   partition(denominator, modeled, conditions, privateDen, "_prodDenCell");
   partition(numerator, integrated, sliceAxes, privateNum, "_prodNumCell");

   // Independent single-box ratios cancel term by term. Otherwise keep
   // both regions in log space, even if only one needs an outer integral.
   const bool factorized = independent(numerator) && independent(denominator);
   const bool multiRange = _normRange.Contains(",") || (range && std::strchr(range, ','));
   const bool yieldIntegral = iset && canBeExtended() && integrated.equals(modeled);
   const bool separate = factorized && !multiRange && !yieldIntegral && conditions.empty();
   cache._logMass = !separate;

   // Resolve nested products once, before building either region. Keep
   // independent factors separate until after taking logs or ratios: a
   // nested density and its integral can both underflow.
   struct Term {
      RooArgSet pdfs;
      RooArgSet norm;
      bool conditional;
   };
   using Plan = std::vector<Term>;
   auto collect = [&](auto &self, Factorized const &source, Plan &out) -> void {
      for (int i = 0; i < source.terms.GetSize(); ++i) {
         auto const &norm = *source.termNormDeps(i);
         if (norm.empty())
            continue;
         auto &term = *static_cast<RooArgSet *>(source.terms.At(i));
         const bool conditional = source.termImpDeps(i)->overlaps(modeled);
         auto *nested = dynamic_cast<RooProdPdf const *>(term.first());
         if (auto *fixed = dynamic_cast<RooFit::Detail::RooFixedProdPdf const *>(term.first()))
            nested = &fixed->product();
         if (!conditional && term.size() == 1 && nested && !nested->refRange() && !nested->_cutOff) {
            // Do not move a joint or conditional normalization across an
            // integration boundary.
            Factorized child;
            nested->factorizeProduct(norm, {}, child);
            bool independentTerms = true;
            for (int j = 0; j < child.terms.GetSize(); ++j)
               independentTerms &=
                  !child.termImpDeps(j)->overlaps(modeled) && static_cast<RooArgSet *>(child.terms.At(j))->size() == 1;
            if (independentTerms) {
               self(self, child, out);
               continue;
            }
         }
         out.push_back({term, norm, conditional});
      }
   };
   Plan original;
   collect(collect, terms, original);

   // Conditional factors retain their reference normalization in every cell.
   auto integral = [&](RooArgSet const &vars, IntegrationBox const &cell, std::string const &name,
                       RooArgSet const &slice, Plan const &partitioned) {
      auto const *box = cell.range();
      auto const &outer = cell.outer;
      RooArgList factors;
      if (box && !slice.empty())
         factors.addOwned(sliceMask(name + "_slice", slice, cell.windows));
      auto const &groups = cell.partitioned ? partitioned : original;
      for (std::size_t i = 0; i < groups.size(); ++i) {
         auto const &[term, norm, conditional] = groups[i];
         RooArgSet inner;
         norm.selectCommon(vars, inner);
         inner.remove(outer, true, true);
         const char *ref = refRange();
         const char *denRange = separate ? normRange() : ref;
         auto *func = static_cast<RooAbsReal *>(term.first());
         std::unique_ptr<RooProduct> product;
         if (term.size() > 1) {
            // A raw product must not discard the normalization set of a
            // mixture: its coefficients refer to normalized components.
            product = std::make_unique<RooProduct>((name + "_term" + std::to_string(i)).c_str(), "", RooArgList{});
            for (auto *arg : term) {
               auto &component = static_cast<RooAbsPdf &>(*arg);
               if (component.selfNormalized() && !component.getAttribute("_COMPILED")) {
                  std::unique_ptr<RooAbsReal> fixed{component.createIntegral(RooArgSet{}, &norm)};
                  product->addTerm(fixed.get());
                  product->addOwnedComponents(std::move(fixed));
               } else {
                  product->addTerm(arg);
               }
            }
            func = product.get();
         }
         // A nested product must integrate jointly normalized factors as a
         // group. Other compiled PDFs already embed their normalization.
         auto *pdf = dynamic_cast<RooAbsPdf *>(func);
         const bool bind = dynamic_cast<RooFit::Detail::RooFixedProdPdf *>(func) ||
                           (pdf && pdf->selfNormalized() && !pdf->getAttribute("_COMPILED"));
         const RooArgSet *nset = bind ? &norm : nullptr;
         // For independent terms the embedded normalization cancels. Keep
         // the raw PDF visible to analytical integration and code generation.
         auto *leaf = dynamic_cast<RooFit::Detail::RooNormalizedPdf *>(func);
         const bool normalize = separate || conditional;
         // Cancel identical integrals before constructing either node.
         if (normalize && inner.equals(norm) && RooNameReg::ptr(box) == RooNameReg::ptr(denRange))
            continue;
         if (leaf)
            func = const_cast<RooAbsPdf *>(&leaf->pdf());
         std::unique_ptr<RooAbsReal> factor;
         if ((!separate && !(leaf && normalize)) || !inner.empty() || bind)
            factor.reset(func->createIntegral(inner, nset, nullptr, box));
         if (normalize) {
            std::unique_ptr<RooAbsReal> denom{func->createIntegral(norm, nset, nullptr, denRange)};
            if (leaf && !factor) {
               // Preserve the leaf's log evaluation even if its density underflows.
               factor = std::make_unique<RooFit::Detail::RooNormalizedPdf>(static_cast<RooAbsPdf &>(*func), norm,
                                                                           std::move(denom));
            } else {
               auto ratio = std::make_unique<RooRatio>((name + "_ratio" + std::to_string(i)).c_str(), "",
                                                       factor ? *factor : *func, *denom);
               if (factor)
                  ratio->addOwnedComponents(std::move(factor));
               ratio->addOwnedComponents(std::move(denom));
               factor = std::move(ratio);
            }
         }
         if (product)
            factor->addOwnedComponents(std::move(product));
         if (separate) {
            cache._partList.add(*factor);
            cache._ownedList.addOwned(std::move(factor));
            cache._normList.emplace_back(std::make_unique<RooArgSet>());
         } else {
            if (!iset && !box)
               cache._partList.add(leaf && !normalize ? *func : *factor);
            factors.addOwned(std::move(factor));
         }
      }

      if (separate)
         return std::unique_ptr<RooAbsReal>{};
      return logProduct(name, std::move(factors), outer, box);
   };

   std::string prefix = GetName();
   // A compiled extended likelihood uses both the event density and its
   // full-domain integral. Distinguish their nodes in the evaluator graph.
   auto numeratorName = prefix + "_numerator";
   if (iset)
      numeratorName += integralNameSuffix(*iset, nullptr, range, true);
   // A named yield reference can itself be a union. Sum the joint boxes,
   // never the Cartesian product of their individual projections.
   auto region = [&](RooArgSet const &vars, Region const &cells, std::string const &name, RooArgSet const &slice,
                     Factorized const &privateTerms) {
      Plan partitioned;
      collect(collect, privateTerms, partitioned);
      if (cells.size() == 1)
         return integral(vars, cells.front(), name, slice, partitioned);
      RooArgList boxes;
      for (auto const &cell : cells)
         boxes.addOwned(integral(vars, cell, name + "_" + cell.name, slice, partitioned));
      return logSumExp(name + "_sum", std::move(boxes));
   };
   cache._rearrangedNum = region(integrated, numerator, numeratorName, sliceAxes, privateNum);
   if (separate)
      return;
   cache._rearrangedDen = region(modeled, denominator, prefix + "_denominator", conditions, privateDen);
   cache._isRearranged = true;
}

////////////////////////////////////////////////////////////////////////////////
/// Group product into terms that can be calculated independently

void RooProdPdf::groupProductTerms(std::list<std::vector<RooArgSet*>>& groupedTerms, RooArgSet& outerIntDeps,
                                   Factorized const &factorized) const
{
  // Start out with each term in its own group
  for(auto * term : static_range_cast<RooArgSet*>(factorized.terms)) {
    groupedTerms.emplace_back();
    groupedTerms.back().emplace_back(term) ;
  }

  // Make list of imported dependents that occur in any term
  RooArgSet allImpDeps ;
  for(auto * impDeps : static_range_cast<RooArgSet*>(factorized.imps)) {
    allImpDeps.add(*impDeps,false) ;
  }

  // Make list of integrated dependents that occur in any term
  RooArgSet allIntDeps ;
  for(auto * intDeps : static_range_cast<RooArgSet*>(factorized.ints)) {
    allIntDeps.add(*intDeps,false) ;
  }

  outerIntDeps.removeAll() ;
  outerIntDeps.add(*std::unique_ptr<RooArgSet>{allIntDeps.selectCommon(allImpDeps)});

  // Now iteratively merge groups that should be (partially) integrated together
  for(RooAbsArg * outerIntDep : outerIntDeps) {

    // Collect groups that feature this dependent
    std::vector<RooArgSet*>* newGroup = nullptr ;

    // Loop over groups
    bool needMerge = false ;
    auto group = groupedTerms.begin();
    auto nGroups = groupedTerms.size();
    for (size_t iGroup = 0; iGroup < nGroups; ++iGroup) {

      // See if any term in this group depends in any ay on outerDepInt
      for (auto const& term2 : *group) {

   Int_t termIdx = factorized.terms.IndexOf(term2) ;
   if (factorized.termNormDeps(termIdx)->contains(*outerIntDep) ||
       factorized.termIntDeps(termIdx)->contains(*outerIntDep) ||
       factorized.termImpDeps(termIdx)->contains(*outerIntDep)) {
     needMerge = true ;
   }

      }

      if (needMerge) {
   // Create composite group if not yet existing
   if (newGroup==nullptr) {
     groupedTerms.emplace_back() ;
     newGroup = &groupedTerms.back() ;
   }

   // Add terms of this group to new term
   for (auto& term2 : *group) {
     newGroup->emplace_back(term2) ;
   }

   // Remove this non-owning group from list
   group = groupedTerms.erase(group);
      } else {
        ++group;
      }
    }

  }
}



////////////////////////////////////////////////////////////////////////////////
/// Calculate integrals of factorized product terms over observables iset while normalized
/// to observables in nset.

RooProdPdf::ProcessProductTermOutput RooProdPdf::processProductTerm(const RooArgSet* nset, const RooArgSet* iset, const char* isetRangeName,
                     const RooArgSet* term,const RooArgSet& termNSet, const RooArgSet& termISet,
                     bool forceWrap) const
{
  ProcessProductTermOutput ret;

  // CASE I: factorizing term: term is integrated over all normalizing observables
  // -----------------------------------------------------------------------------
  if (!termNSet.empty() && termNSet.size() == termISet.size() && isetRangeName == nullptr) {
     // Term factorizes
     return ret;
  }

  // CASE II: Dropped terms: if term is entirely unnormalized, it should be dropped
  // ------------------------------------------------------------------------------
  if (nset && termNSet.empty()) {
    // Drop terms that are not asked to be normalized
    return ret ;
  }

  if (iset && !termISet.empty()) {
    if (term->size()==1) {

      // CASE IIIa: Normalized and partially integrated single PDF term
      //---------------------------------------------------------------

      RooAbsPdf* pdf = static_cast<RooAbsPdf*>(term->first()) ;

      ret.x0 = std::unique_ptr<RooAbsReal>{pdf->createIntegral(termISet, termNSet, isetRangeName)}.release();
      ret.x0->setOperMode(operMode());
      ret.isOwned=true ;

      return ret ;

    } else {

      // CASE IIIb: Normalized and partially integrated composite PDF term
      //---------------------------------------------------------------

      // Use auxiliary class RooGenProdProj to calculate this term
      const std::string name = makeRGPPName("GENPROJ_",*term,termISet,termNSet,isetRangeName) ;
      ret.x0 = new RooGenProdProj(name.c_str(),name.c_str(),*term,termISet,termNSet,isetRangeName) ;

      ret.x0->setOperMode(operMode()) ;

      ret.isOwned=true ;

      return ret ;
    }
  }

  // CASE IVa: Normalized non-integrated composite PDF term
  // -------------------------------------------------------
  if (nset && !nset->empty() && term->size()>1) {
    // Composite term needs normalized integration

    const std::string name = makeRGPPName("GENPROJ_",*term,termISet,termNSet,isetRangeName) ;
    ret.x0 = new RooGenProdProj(name.c_str(), name.c_str(), *term, termISet, termNSet, isetRangeName, normRange());
    ret.x0->setExpensiveObjectCache(expensiveObjectCache()) ;

    ret.x0->setOperMode(operMode()) ;

    ret.isOwned=true ;

    return ret ;
  }

  // CASE IVb: Normalized, non-integrated single PDF term
  // -----------------------------------------------------
  for (auto* pdf : static_range_cast<RooAbsPdf*>(*term)) {

    ret.isOwned = false;
    RooAbsReal *ret0 = pdf;

    if (forceWrap) {
      ret.isOwned = true;
      // Construct representative name of normalization wrapper
      std::string name = pdf->GetName() + ("_NORM[" + RooHelpers::getColonSeparatedNameString(termNSet, ','));
      name += normRange() ? ('|' + std::string{normRange()} + ']') : "]";
      ret0 = new RooRealIntegral(name.c_str(),name.c_str(),*pdf,RooArgSet(),&termNSet);
    }

    ret.x0 = ret0;
    return ret;
  }

  coutE(Eval) << "RooProdPdf::processProductTerm(" << GetName() << ") unidentified term!!!" << std::endl ;
  return ret ;
}




////////////////////////////////////////////////////////////////////////////////
/// Make an appropriate automatic name for a RooGenProdProj object in getPartIntList()

std::string RooProdPdf::makeRGPPName(const char* pfx, const RooArgSet& term, const RooArgSet& iset,
                 const RooArgSet& nset, const char* isetRangeName) const
{
  // Make an appropriate automatic name for a RooGenProdProj object in getPartIntList()

  std::ostringstream os;
  os << pfx;
  os << "[";

  // Encode component names
  bool first(true) ;
  for (auto const* pdf : static_range_cast<RooAbsPdf*>(term)) {
    if (!first) os << "_X_";
    first = false;
    os << pdf->GetName();
  }
  os << "]" << integralNameSuffix(iset,&nset,isetRangeName,true);

  return os.str();
}



////////////////////////////////////////////////////////////////////////////////
/// Force RooRealIntegral to offer all observables for internal integration

bool RooProdPdf::forceAnalyticalInt(const RooAbsArg& /*dep*/) const
{
  return true ;
}



////////////////////////////////////////////////////////////////////////////////
/// Determine which part (if any) of given integral can be performed analytically.
/// If any analytical integration is possible, return integration scenario code.
///
/// RooProdPdf implements two strategies in implementing analytical integrals
///
/// First, PDF components whose entire set of dependents are requested to be integrated
/// can be dropped from the product, as they will integrate out to 1 by construction
///
/// Second, RooProdPdf queries each remaining component PDF for its analytical integration
/// capability of the requested set ('allVars'). It finds the largest common set of variables
/// that can be integrated by all remaining components. If such a set exists, it reconfirms that
/// each component is capable of analytically integrating the common set, and combines the components
/// individual integration codes into a single integration code valid for RooProdPdf.

Int_t RooProdPdf::getAnalyticalIntegralWN(RooArgSet& allVars, RooArgSet& analVars,
                 const RooArgSet* normSet, const char* rangeName) const
{
  if (_forceNumInt) return 0 ;

  // Outside the normalization set the denominator can depend on the
  // integration variable. Leave that outer integration to RooRealIntegral.
  if (normSet && !normSet->empty()) {
     // A conditional observable may occur in normSet without being modeled.
     // Its normalization must remain inside any integral over that observable.
     Factorized terms;
     factorizeProduct(*normSet, {}, terms);
     RooArgSet modeled;
     for (int i = 0; i < terms.terms.GetSize(); ++i)
        modeled.add(*terms.termNormDeps(i), true);
     allVars.selectCommon(modeled, analVars);
     if (analVars.empty())
        return 0;
  } else {
     analVars.add(allVars);
  }
  Int_t code = getPartIntList(normSet, &analVars, rangeName);

  return code+1 ;
}




////////////////////////////////////////////////////////////////////////////////
/// Return analytical integral defined by given scenario code

double RooProdPdf::analyticalIntegralWN(Int_t code, const RooArgSet* normSet, const char* rangeName) const
{
  // No integration scenario
  if (code==0) {
    return getVal(normSet) ;
  }

  return calculate(integralCache(code, normSet, rangeName), true);
}

RooProdPdf::CacheElem const &
RooProdPdf::integralCache(Int_t code, const RooArgSet *normSet, const char *rangeName) const
{
   // Partial integration scenarios
   CacheElem *cache = static_cast<CacheElem *>(_cacheMgr.getObjByIndex(code - 1));
   if (cache && cache->rangeChanged()) {
      _cacheMgr.sterilize();
      cache = nullptr;
   }

   // If cache has been sterilized, revive this slot
   if (cache == nullptr) {
      std::unique_ptr<RooArgSet> vars{getParameters(RooArgSet())};
      RooArgSet nset = _cacheMgr.selectFromSet1(*vars, code - 1);
      RooArgSet iset = _cacheMgr.selectFromSet2(*vars, code - 1);

      // A raw integral has no normalization set. An empty set instead drops every term.
      const RooArgSet *norm = normSet ? &nset : nullptr;
      Int_t code2 = getPartIntList(norm, &iset, rangeName);

      // preceding call to getPartIntList guarantees non-null return
      // coverity[NULL_RETURNS]
      cache = static_cast<CacheElem *>(_cacheMgr.getObj(norm, &iset, &code2, rangeName));
   }

   return *cache;
}

////////////////////////////////////////////////////////////////////////////////
/// If this product contains exactly one extendable p.d.f return the extension abilities of
/// that p.d.f, otherwise return CanNotBeExtended

RooAbsPdf::ExtendMode RooProdPdf::extendMode() const
{
  return (_extendedIndex>=0) ? (static_cast<RooAbsPdf*>(_pdfList.at(_extendedIndex)))->extendMode() : CanNotBeExtended ;
}



////////////////////////////////////////////////////////////////////////////////
RooAbsPdf const &RooProdPdf::extendedFactor() const
{
   if (_extendedIndex < 0)
      throw std::logic_error(std::string("RooProdPdf ") + GetName() + " could not be extended.");

   return static_cast<RooAbsPdf const &>(_pdfList[_extendedIndex]);
}

/// Only the innermost extendable factor defines the yield. The selection
/// of an intermediate product must not be applied a second time.
RooAbsPdf const &RooProdPdf::yieldSource() const
{
   auto const &pdf = extendedFactor();
   if (auto *fixed = dynamic_cast<RooFit::Detail::RooFixedProdPdf const *>(&pdf))
      return fixed->product().yieldSource();
   if (auto *prod = dynamic_cast<RooProdPdf const *>(&pdf))
      return prod->yieldSource();
   return pdf;
}

namespace {
/// Obtain the yield before the product selection. Keep the coefficient or
/// yield reference range, but not a component's own fit range.
struct ReferenceYield {
   ReferenceYield(RooAbsPdf const &source, RooArgSet const &obs) : pdf{&source}
   {
      source.getObservables(&obs, observables);
      owned = referenceCopy(source, true);
      if (owned)
         pdf = owned.get();
      if (auto *sum = dynamic_cast<RooAddPdf const *>(pdf);
          sum && *sum->getCoefRange() && sum->coefList().size() == sum->pdfList().size()) {
         // The coefficients count events in the reference region. Project
         // the joint shape, not the mixture alone, to the fit region.
         range = sum->getCoefRange();
         if (!owned)
            owned.reset(static_cast<RooAddPdf *>(sum->Clone()));
         static_cast<RooAddPdf &>(*owned).fixCoefRange(nullptr);
         pdf = owned.get();
      } else if (auto *ext = dynamic_cast<RooExtendPdf const *>(pdf)) {
         if (!ext->getRangeName()) {
            inFitRange = true;
         } else {
            range = RooNameReg::str(ext->getRangeName());
            auto unscaled =
               std::make_unique<RooExtendPdf>(ext->GetName(), ext->GetTitle(), const_cast<RooAbsPdf &>(ext->pdf()),
                                              const_cast<RooAbsReal &>(ext->getN()));
            if (owned)
               unscaled->addOwnedComponents(std::move(owned));
            owned = std::move(unscaled);
            pdf = owned.get();
         }
      }
   }

   // The extension fixes a count in its reference region, not a
   // full-domain count extrapolated using just the wrapped shape.
   const char *range = nullptr;
   bool inFitRange = false;

   RooAbsPdf const *pdf;
   std::unique_ptr<RooAbsPdf> owned;
   RooArgSet observables;
};
} // namespace

// The analytical integral is reference mass / fit mass. Keep the two
// masses separate: their ratio can overflow even for a finite yield.
double RooProdPdf::logAcceptance(CacheElem const &cache) const
{
   if (!cache._isRearranged)
      return -std::log(calculate(cache));
   double fit = cache._rearrangedDen->getVal();
   double ref = cache._rearrangedNum->getVal();
   return cache._logMass ? fit - ref : std::log(fit) - std::log(ref);
}

// Reuse RooRealIntegral's live parameter and shape links, but consume
// the analytical plan before its masses are divided or exponentiated.
class RooProdPdf::LogAcceptance final : public RooRealIntegral {
public:
   using RooRealIntegral::RooRealIntegral;
   TObject *clone(const char *name = nullptr) const override { return new LogAcceptance(*this, name); }
   LogAcceptance(LogAcceptance const &other, const char *name) : RooRealIntegral(other, name) {}

private:
   RooProdPdf const &product() const
   {
      // Compiling a mixture can redirect its yield integrals to a fixed
      // product. Integral codes belong to the product that issued them.
      auto *fixed = dynamic_cast<RooFit::Detail::RooFixedProdPdf const *>(&integrand());
      return fixed ? fixed->product() : dynamic_cast<RooProdPdf const &>(integrand());
   }
   const char *rangeForDependencies() const override
   {
      auto *sum = dynamic_cast<RooAddPdf const *>(&product().yieldSource());
      return sum && sum->coefList().size() == sum->pdfList().size()
                ? (*sum->getCoefRange() ? sum->getCoefRange() : nullptr)
                : intRange();
   }
   double evaluate() const override
   {
      auto const &pdf = product();
      auto *range = rangeForDependencies();
      if (!mode()) {
         if (RooNameReg::ptr(range) == _rangeName)
            return -std::log(RooRealIntegral::evaluate());
         // A numerical integrator binds its limits at construction.
         // Rebind after fixCoefRange() changes the reference region.
         RooArgSet axes{_intList};
         axes.add(_sumList, true);
         std::unique_ptr<RooAbsReal> current{pdf.createIntegral(axes, funcNormSet(), nullptr, range)};
         return -std::log(current->getVal());
      }
      auto code = pdf.getPartIntList(funcNormSet(), &anaIntVars(), range) + 1;
      return pdf.logAcceptance(pdf.integralCache(code, funcNormSet(), range));
   }
};

double RooProdPdf::expectedEvents(const RooArgSet *nset) const
{
   if (!nset || nset->empty())
      return extendedFactor().expectedEvents(nset);

   // A scalar PDF need not implement createExpectedEventsFunc().
   ReferenceYield source{yieldSource(), *nset};
   double yield = source.pdf->expectedEvents(&source.observables);
   if (!yield || source.inFitRange || (!normRange() && !source.range))
      return yield;
   auto const &cache = integralCache(getPartIntList(nset, nset, source.range) + 1, nset, source.range);
   return std::copysign(std::exp(std::log(std::abs(yield)) + logAcceptance(cache)), yield);
}

std::unique_ptr<RooAbsReal> RooProdPdf::createExpectedEventsFunc(const RooArgSet *nset) const
{
   if (!nset || nset->empty())
      return extendedFactor().createExpectedEventsFunc(nset);

   ReferenceYield source{yieldSource(), *nset};
   auto yield = source.pdf->createExpectedEventsFunc(&source.observables);
   if (!yield)
      throw std::logic_error(std::string{source.pdf->GetName()} + " does not provide an expected-events function");
   if (source.owned)
      yield->addOwnedComponents(std::move(source.owned));
   const bool compiled = getAttribute("_COMPILED");
   if (source.inFitRange || (compiled && !normRange() && !source.range))
      return yield;

   auto name = std::string{GetName()} + "_expectedEvents";
   auto logName = name + "_logAcceptance";
   std::unique_ptr<RooAbsReal> correction;
   if (!compiled) {
      // Keep the link even if the current selection is unrestricted:
      // setNormRange() can change both the geometry and integration order.
      Factorized terms;
      factorizeProduct(*nset, {}, terms);
      RooArgSet modeled;
      for (int i = 0; i < terms.terms.GetSize(); ++i)
         modeled.add(*terms.termNormDeps(i), true);
      auto joint = std::make_unique<LogAcceptance>(logName.c_str(), "", *this, modeled, nset, nullptr, source.range);
      if ((!joint->mode() || !joint->anaIntVars().equals(modeled)) && source.range && std::strchr(source.range, ','))
         throw std::logic_error("A joint yield reference requires analytical range decomposition");
      if (auto *sum = dynamic_cast<RooAddPdf const *>(&yieldSource()))
         joint->addServer(*const_cast<RooAddPdf *>(sum), false, true);
      correction = std::move(joint);
   } else {
      auto cache = createCacheElem(nset, nset, source.range);
      if (!cache->_isRearranged)
         return yield;
      correction = std::make_unique<RooFormulaVar>(logName.c_str(), cache->_logMass ? "@0-@1" : "log(@0)-log(@1)",
                                                   RooArgList{*cache->_rearrangedDen, *cache->_rearrangedNum});
      correction->addOwnedComponents(std::move(cache->_rearrangedDen));
      correction->addOwnedComponents(std::move(cache->_rearrangedNum));
      correction->addOwnedComponents(std::move(cache->_ownedList));
   }
   auto result = std::make_unique<RooFormulaVar>(name.c_str(), "@0==0 ? 0. : (@0<0 ? -1. : 1.)*exp(log(abs(@0))+@1)",
                                                 RooArgList{*yield, *correction});
   result->addOwnedComponents(std::move(yield));
   result->addOwnedComponents(std::move(correction));
   return result;
}

////////////////////////////////////////////////////////////////////////////////
/// Return generator context optimized for generating events from product p.d.f.s

RooAbsGenContext* RooProdPdf::genContext(const RooArgSet &vars, const RooDataSet *prototype,
                const RooArgSet* auxProto, bool verbose) const
{
  if (_useDefaultGen) return RooAbsPdf::genContext(vars,prototype,auxProto,verbose) ;
  return new RooProdGenContext(*this,vars,prototype,auxProto,verbose) ;
}



////////////////////////////////////////////////////////////////////////////////
/// Query internal generation capabilities of component p.d.f.s and aggregate capabilities
/// into master configuration passed to the generator context

Int_t RooProdPdf::getGenerator(const RooArgSet& directVars, RooArgSet &generateVars, bool staticInitOK) const
{
  if (!_useDefaultGen) return 0 ;

  // Find the subset directVars that only depend on a single PDF in the product
  RooArgSet directSafe ;
  for (auto const* arg : directVars) {
    if (isDirectGenSafe(*arg)) directSafe.add(*arg) ;
  }


  // Now find direct integrator for relevant components ;
  std::vector<Int_t> code;
  code.reserve(64);
  for (auto const* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    RooArgSet pdfDirect ;
    Int_t pdfCode = pdf->getGenerator(directSafe,pdfDirect,staticInitOK);
    code.push_back(pdfCode);
    if (pdfCode != 0) {
      generateVars.add(pdfDirect) ;
    }
  }


  if (!generateVars.empty()) {
    auto found = std::find(_genCode.begin(), _genCode.end(), code);
    // If a generator for the codes was already cached, return the index to the
    // corresponding caching index plus one.
    if (found != _genCode.end()) {
       return std::distance(_genCode.begin(), found) + 1;
    }
    _genCode.emplace_back(std::move(code));
    return _genCode.size();
  }
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
/// Forward one-time initialization call to component generation initialization
/// methods.

void RooProdPdf::initGenerator(Int_t code)
{
  if (!_useDefaultGen) return ;

  const std::vector<int>& codeList = _genCode[code-1];
  Int_t i(0) ;
  for (auto* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    if (codeList[i]!=0) {
      pdf->initGenerator(codeList[i]) ;
    }
    i++ ;
  }
}



////////////////////////////////////////////////////////////////////////////////
/// Generate a single event with configuration specified by 'code'
/// Defer internal generation to components as encoded in the _genCode
/// registry for given generator code.

void RooProdPdf::generateEvent(Int_t code)
{
  if (!_useDefaultGen) return ;

  const std::vector<Int_t>& codeList = _genCode[code-1];
  Int_t i(0) ;
  for (auto* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    if (codeList[i]!=0) {
      pdf->generateEvent(codeList[i]) ;
    }
    i++ ;
  }
}



////////////////////////////////////////////////////////////////////////////////
/// Return RooAbsArg components contained in the cache

RooArgList RooProdPdf::CacheElem::containedArgs(Action)
{
  RooArgList ret ;
  ret.add(_partList);
  if (_rearrangedNum) ret.add(*_rearrangedNum) ;
  if (_rearrangedDen) ret.add(*_rearrangedDen) ;
  return ret ;

}



////////////////////////////////////////////////////////////////////////////////
/// Hook function to print cache contents in tree printing of RooProdPdf

void RooProdPdf::CacheElem::printCompactTreeHook(ostream& os, const char* indent, Int_t curElem, Int_t maxElem)
{
   if (curElem==0) {
     os << indent << "RooProdPdf begin partial integral cache" << std::endl ;
   }

   auto indent2 = std::string(indent) +  "[" + std::to_string(curElem) + "]";
   for(auto const& arg : _partList) {
     arg->printCompactTree(os,indent2.c_str()) ;
   }

   if (curElem==maxElem) {
     os << indent << "RooProdPdf end partial integral cache" << std::endl ;
   }
}



////////////////////////////////////////////////////////////////////////////////
/// Forward determination of safety of internal generator code to
/// component p.d.f that would generate the given observable

bool RooProdPdf::isDirectGenSafe(const RooAbsArg& arg) const
{
  // Only override base class behaviour if default generator method is enabled
  if (!_useDefaultGen) return RooAbsPdf::isDirectGenSafe(arg) ;

  // Argument may appear in only one PDF component
  RooAbsPdf* thePdf(nullptr) ;
  for (auto* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {

    if (pdf->dependsOn(arg)) {
      // Found PDF depending on arg

      // If multiple PDFs depend on arg directGen is not safe
      if (thePdf) return false ;

      thePdf = pdf ;
    }
  }
  // Forward call to relevant component PDF
  return thePdf?(thePdf->isDirectGenSafe(arg)):false ;
}



////////////////////////////////////////////////////////////////////////////////
/// Look up user specified normalization set for given input PDF component

RooArgSet *RooProdPdf::findPdfNSet(RooAbsPdf const &pdf) const
{
   Int_t idx = _pdfList.index(&pdf);
   return idx < 0 ? nullptr : _pdfNSetList[idx].get();
}



/// Add some full PDFs to the factors of this RooProdPdf.
void RooProdPdf::addPdfs(RooAbsCollection const& pdfs)
{
   size_t numExtended = (_extendedIndex==-1) ? 0 : 1;

   for(auto arg : pdfs) {
      RooAbsPdf* pdf = dynamic_cast<RooAbsPdf*>(arg);
      if (!pdf) {
         coutW(InputArguments) << "RooProdPdf::addPdfs(" << GetName() << ") list arg "
                               << arg->GetName() << " is not a PDF, ignored" << std::endl ;
         continue;
      }
      if(pdf->canBeExtended()) {
         if (_extendedIndex == -1) {
            _extendedIndex = _pdfList.size();
         } else {
            numExtended++;
         }
      }
      _pdfList.add(*pdf);
      _pdfNSetList.emplace_back(std::make_unique<RooArgSet>("nset"));
   }

   // Protect against multiple extended terms
   if (numExtended>1) {
      coutW(InputArguments) << "RooProdPdf::addPdfs(" << GetName()
                            << ") WARNING: multiple components with extended terms detected,"
                            << " product will not be extendable." << std::endl ;
      _extendedIndex = -1 ;
   }

   // Reset cache
   _cacheMgr.reset() ;

}

/// Remove some PDFs from the factors of this RooProdPdf.
void RooProdPdf::removePdfs(RooAbsCollection const& pdfs)
{
  // Remember what the extended PDF is
  RooAbsArg const* extPdf = _extendedIndex >= 0 ? &_pdfList[_extendedIndex] : nullptr;

  // Actually remove the PDFs and associated nsets
  for(size_t i=0;i < _pdfList.size(); i++) {
     if(pdfs.contains(_pdfList[i])) {
        auto const &set = *_pdfNSetList[i];
        if (std::strcmp(set.GetName(), "cset") == 0)
           for (auto *axis : set)
              if (auto *server = findServer(*axis))
                 removeServer(*server);
        _pdfList.remove(_pdfList[i]);
        _pdfNSetList.erase(_pdfNSetList.begin()+i);
        i--;
     }
  }

  // Since we may have removed PDFs from the list, the index of the extended
  // PDF in the list needs to be updated. The new index might also be -1 if the
  // extended PDF got removed.
  if(extPdf) {
     _extendedIndex = _pdfList.index(*extPdf);
  }

  // Reset cache
  invalidateProductCache();
}


namespace {

std::vector<TNamed const*> sortedNamePtrs(RooAbsCollection const& col)
{
   std::vector<TNamed const*> ptrs;
   ptrs.reserve(col.size());
   for(RooAbsArg* arg : col) {
     ptrs.push_back(arg->namePtr());
   }
   std::sort(ptrs.begin(), ptrs.end());
   return ptrs;
}

bool sortedNamePtrsOverlap(std::vector<TNamed const*> const& ptrsA, std::vector<TNamed const*> const& ptrsB)
{
   auto pA = ptrsA.begin();
   auto pB = ptrsB.begin();
   while (pA != ptrsA.end() && pB != ptrsB.end()) {
      if (*pA < *pB) {
          ++pA;
      } else if (*pB < *pA) {
          ++pB;
      } else {
          return true;
      }
   }
   return false;
}

} // namespace


////////////////////////////////////////////////////////////////////////////////
/// Return all parameter constraint p.d.f.s on parameters listed in constrainedParams.
/// The observables set is required to distinguish unambiguously p.d.f in terms
/// of observables and parameters, which are not constraints, and p.d.fs in terms
/// of parameters only, which can serve as constraints p.d.f.s
/// The pdfParams output parameter communicates to the caller which parameter
/// are used in the pdfs that are not constraints.

std::unique_ptr<RooArgSet>
RooProdPdf::getConstraints(const RooArgSet &observables, RooArgSet const &constrainedParams, RooArgSet &pdfParams) const
{
  auto constraints = std::make_unique<RooArgSet>("constraints");

  // For the optimized implementation of checking if two collections overlap by name.
  auto observablesNamePtrs = sortedNamePtrs(observables);
  auto constrainedParamsNamePtrs = sortedNamePtrs(constrainedParams);

  // Loop over PDF components
  for (std::size_t iPdf = 0; iPdf < _pdfList.size(); ++iPdf) {
    auto * pdf = static_cast<RooAbsPdf*>(&_pdfList[iPdf]);

    RooArgSet tmp;
    pdf->getParameters(nullptr, tmp);

    // A constraint term is a p.d.f that doesn't contribute to the
    // expectedEvents() and does not depend on any of the listed observables
    // but does depends on any of the parameters that should be constrained
    bool isConstraint = false;

    if(static_cast<int>(iPdf) != _extendedIndex) {
      auto tmpNamePtrs = sortedNamePtrs(tmp);
      // Before, there were calls to `pdf->dependsOn()` here, but they were very
      // expensive for large computation graphs! Given that we have to traverse
      // the computation graph with a call to `pdf->getParameters()` anyway, we
      // can just check if the set of all variables operlaps with the observables
      // or constraind parameters.
      //
      // We are using an optimized implementation of overlap checking. Because
      // the overlap is checked by name, we can check overlap of the
      // corresponding name pointers. The optimization can't be in
      // RooAbsCollection itself, because it is crucial that the memory for the
      // non-tmp name pointers is not reallocated for each pdf.
      isConstraint = !sortedNamePtrsOverlap(tmpNamePtrs, observablesNamePtrs) &&
                     sortedNamePtrsOverlap(tmpNamePtrs, constrainedParamsNamePtrs);
    }
    if (isConstraint) {
      constraints->add(*pdf) ;
    } else {
      // We only want to add parameter, not observables. Since a call like
      // `pdf->getParameters(&observables)` would be expensive, we take the set
      // of all variables and remove the ovservables, which is much cheaper. In
      // a call to `pdf->getParameters(&observables)`, the observables are
      // matched by name, so we have to pass the `matchByNameOnly` here.
      tmp.remove(observables, /*silent=*/false, /*matchByNameOnly=*/true);
      pdfParams.add(tmp,true) ;
    }
  }

  return constraints;
}




////////////////////////////////////////////////////////////////////////////////
/// Return all parameter constraint p.d.f.s on parameters listed in constrainedParams.
/// The observables set is required to distinguish unambiguously p.d.f in terms
/// of observables and parameters, which are not constraints, and p.d.fs in terms
/// of parameters only, which can serve as constraints p.d.f.s

RooArgSet* RooProdPdf::getConnectedParameters(const RooArgSet& observables) const
{
  RooArgSet* connectedPars  = new RooArgSet("connectedPars") ;
  for (std::size_t iPdf = 0; iPdf < _pdfList.size(); ++iPdf) {
    auto * pdf = static_cast<RooAbsPdf*>(&_pdfList[iPdf]);
    // Check if term is relevant, either because it provides a propablity
    // density in the observables or because it is used for the expected
    // events.
    if (static_cast<int>(iPdf) == _extendedIndex || pdf->dependsOn(observables)) {
      RooArgSet tmp;
      pdf->getParameters(&observables, tmp);
      connectedPars->add(tmp) ;
    }
  }
  return connectedPars ;
}

////////////////////////////////////////////////////////////////////////////////
/// Interface function used by test statistics to freeze choice of range
/// for interpretation of conditional product terms

void RooProdPdf::selectNormalizationRange(const char* rangeName, bool force)
{
  if (!force && _refRangeName) {
    return ;
  }

  fixRefRange(rangeName) ;
}




////////////////////////////////////////////////////////////////////////////////

void RooProdPdf::fixRefRange(const char* rangeName)
{
   auto *ref = const_cast<TNamed *>(RooNameReg::ptr(rangeName));
   if (_refRangeName != ref) {
      _refRangeName = ref;
      invalidateProductCache();
   }
}



////////////////////////////////////////////////////////////////////////////////
/// Forward the plot sampling hint from the p.d.f. that defines the observable obs

std::list<double>* RooProdPdf::plotSamplingHint(RooAbsRealLValue& obs, double xlo, double xhi) const
{
  for (auto const* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    if (std::list<double>* hint = pdf->plotSamplingHint(obs,xlo,xhi)) {
      return hint ;
    }
  }

  return nullptr;
}



////////////////////////////////////////////////////////////////////////////////
/// If all components that depend on obs are binned that so is the product

bool RooProdPdf::isBinnedDistribution(const RooArgSet& obs) const
{
  for (auto const* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    if (pdf->dependsOn(obs) && !pdf->isBinnedDistribution(obs)) {
      return false ;
    }
  }

  return true  ;
}






////////////////////////////////////////////////////////////////////////////////
/// Forward the plot sampling hint from the p.d.f. that defines the observable obs

std::list<double>* RooProdPdf::binBoundaries(RooAbsRealLValue& obs, double xlo, double xhi) const
{
  for (auto const* pdf : static_range_cast<RooAbsPdf*>(_pdfList)) {
    if (std::list<double>* hint = pdf->binBoundaries(obs,xlo,xhi)) {
      return hint ;
    }
  }

  return nullptr;
}



////////////////////////////////////////////////////////////////////////////////
/// Customized printing of arguments of a RooProdPdf to more intuitively reflect the contents of the
/// product operator construction

void RooProdPdf::printMetaArgs(ostream& os) const
{
  for (std::size_t i=0 ; i<_pdfList.size() ; i++) {
    if (i>0) os << " * " ;
    RooArgSet* ncset = _pdfNSetList[i].get() ;
    os << _pdfList.at(i)->GetName() ;
    if (!ncset->empty()) {
      if (string("nset")==ncset->GetName()) {
   os << *ncset  ;
      } else {
   os << "|" ;
   bool first(true) ;
   for (auto const* arg : *ncset) {
     if (!first) {
       os << "," ;
     } else {
       first = false ;
     }
     os << arg->GetName() ;
   }
      }
    }
  }
  os << " " ;
}



////////////////////////////////////////////////////////////////////////////////
/// Implement support for node removal

bool RooProdPdf::redirectServersHook(const RooAbsCollection& newServerList, bool mustReplaceAll, bool nameChange, bool isRecursive)
{
  if (nameChange && _pdfList.find("REMOVAL_DUMMY")) {

    cxcoutD(LinkStateMgmt) << "RooProdPdf::redirectServersHook(" << GetName() << "): removing REMOVAL_DUMMY" << std::endl ;

    // Remove node from _pdfList proxy and remove corresponding entry from normset list
    RooAbsArg* pdfDel = _pdfList.find("REMOVAL_DUMMY") ;

    _pdfNSetList.erase(_pdfNSetList.begin() + _pdfList.index("REMOVAL_DUMMY")) ;
    _pdfList.remove(*pdfDel) ;

    // Clear caches
    _cacheMgr.reset() ;
  }

  // If the replaced server is an observable that is used in any of the
  // normalization sets for conditional fits, replace the element in the
  // normalization set too.
  for(std::unique_ptr<RooArgSet> const& normSet : _pdfNSetList) {
    for(RooAbsArg * arg : *normSet) {
      if(RooAbsArg * newArg = arg->findNewServer(newServerList, nameChange)) {
        // Since normSet is owning, the original arg is now deleted.
        normSet->replace(arg, std::unique_ptr<RooAbsArg>{newArg->cloneTree()});
      }
    }
  }

  return RooAbsPdf::redirectServersHook(newServerList, mustReplaceAll, nameChange, isRecursive);
}

void RooProdPdf::CacheElem::writeToStream(std::ostream& os) const {
  using namespace RooHelpers;
  os << "_partList\n";
  os << getColonSeparatedNameString(_partList) << "\n";
  os << "_ownedList\n";
  os << getColonSeparatedNameString(_ownedList) << "\n";
  os << "_normList\n";
  for(auto const& set : _normList) {
    os << getColonSeparatedNameString(*set) << "\n";
  }
  os << "_isRearranged" << "\n";
  os << _isRearranged << "\n";
  os << "_rearrangedNum" << "\n";
  if(_rearrangedNum) {
    os << getColonSeparatedNameString(*_rearrangedNum) << "\n";
  } else {
    os << "nullptr" << "\n";
  }
  os << "_rearrangedDen" << "\n";
  if(_rearrangedDen) {
    os << getColonSeparatedNameString(*_rearrangedDen) << "\n";
  } else {
    os << "nullptr" << "\n";
  }
}

std::unique_ptr<RooArgSet> RooProdPdf::fillNormSetForServer(RooArgSet const &normSet, RooAbsArg const &server) const
{
   auto *pdf = dynamic_cast<RooAbsPdf const *>(&server);
   if (normSet.empty() || !pdf)
      return nullptr;
   auto *pdfNset = findPdfNSet(*pdf);
   if (pdfNset && !pdfNset->empty()) {
      std::unique_ptr<RooArgSet> out;
      if (0 == strcmp("cset", pdfNset->GetName())) {
         // If the name of the normalization set is "cset", it doesn't contain the
         // normalization set but the conditional observables that should *not* be
         // normalized over.
         out = std::make_unique<RooArgSet>(normSet);
         RooArgSet common;
         out->selectCommon(*pdfNset, common);
         out->remove(common);
      } else {
         out = std::make_unique<RooArgSet>(*pdfNset);
      }
      // prefix also the arguments in the normSets if they have not already been
      if (auto prefix = getStringAttribute("__prefix__")) {
         for (RooAbsArg *arg : *out) {
            if (!arg->getStringAttribute("__prefix__")) {
               arg->SetName((std::string(prefix) + arg->GetName()).c_str());
               arg->setStringAttribute("__prefix__", prefix);
            }
         }
      }
      return out;
   } else {
      return nullptr;
   }
}

std::unique_ptr<RooAbsArg>
RooProdPdf::compileForNormSet(RooArgSet const &normSet, RooFit::Detail::CompileContext &ctx) const
{
   if (ctx.likelihoodMode()) {
      auto binnedInfo = RooHelpers::getBinnedL(*this);
      if (binnedInfo.binnedPdf && binnedInfo.binnedPdf != this) {
         return binnedInfo.binnedPdf->compileForNormSet(normSet, ctx);
      }
   }

   std::unique_ptr<RooProdPdf> prodPdfClone{static_cast<RooProdPdf *>(Clone())};
   ctx.markAsCompiled(*prodPdfClone);

   // The compiler owns its clones. Clear component selections while it
   // builds them, restoring the shared inputs even if compilation fails.
   struct NormRangeGuard {
      std::vector<std::pair<RooAbsPdf *, std::string>> saved;
      ~NormRangeGuard()
      {
         for (auto const &[pdf, range] : saved)
            pdf->setNormRange(range.c_str());
      }
   } guard;
   if (normRange()) {
      visitFactors(*this, [&](RooAbsPdf &pdf) {
         if (pdf.normRange() && pdf.dependsOn(normSet)) {
            guard.saved.emplace_back(&pdf, pdf.normRange());
            pdf.setNormRange(nullptr);
         }
      });
   }

   // Pdfs with overlapping normalization observables end up in the same term,
   // which a RooGenProdProj normalizes as a whole. Like in the scalar
   // evaluation, it should integrate the unnormalized pdfs. The RooGenProdProj
   // clones its pdfs, and the clone of a RooNormalizedPdf owns a copy of the
   // normalization integral that the RooFit::Evaluator doesn't keep up to
   // date. Also, the integrals of normalized pdfs are smaller, so the absolute
   // tolerance of the numerical integration costs more precision.
   std::unordered_set<std::string> jointlyNormalized;
   if (!normSet.empty()) {
      Factorized factorized;
      prodPdfClone->factorizeProduct(normSet, RooArgSet{}, factorized);
      for (auto *term : static_range_cast<RooArgSet *>(factorized.terms)) {
         if (term->size() > 1) {
            for (RooAbsArg *pdf : *term) {
               jointlyNormalized.insert(pdf->GetName());
            }
         }
      }
   }

   for (const auto server : prodPdfClone->servers()) {
      auto nsetForServer = fillNormSetForServer(normSet, *server);
      RooArgSet const &nset = nsetForServer ? *nsetForServer : normSet;

      RooArgSet depList;
      server->getObservables(&nset, depList);

      ctx.compileServer(*server, *prodPdfClone, depList);
   }

   // Only the unrestricted RooGenProdProj path needs a separate shallow
   // clone: it evaluates raw factors but forwards analytical integrals to
   // the wrapped product, e.g. when nested in another RooProdPdf.
   std::unordered_map<RooAbsArg *, RooAbsArg *> unwrapped;
   for (RooAbsArg *pdf : prodPdfClone->_pdfList) {
      auto *normalized = dynamic_cast<RooFit::Detail::RooNormalizedPdf *>(pdf);
      if (normalized && jointlyNormalized.count(normalized->pdf().GetName())) {
         unwrapped[normalized] = const_cast<RooAbsPdf *>(&normalized->pdf());
      }
   }
   std::unique_ptr<RooProdPdf> cacheProdPdf;
   if (normRange() || _refRangeName) {
      // The box integrals and the event density must use the same raw joint
      // factors. A conditional normalization can depend on another observable.
      if (!unwrapped.empty())
         prodPdfClone->redirectServers(unwrapped);
   } else if (!unwrapped.empty()) {
      cacheProdPdf.reset(static_cast<RooProdPdf *>(prodPdfClone->Clone()));
      cacheProdPdf->redirectServers(unwrapped);
   }

   // The RooFixedProdPdf keeps the normalization set around to create its
   // cache elements and to evaluate the expected number of events. It must
   // refer to the observables in the compiled computation graph, because the
   // original ones can get out of sync with it: RooSimultaneous prefixes the
   // observable names of each channel after compilation, and the stale
   // observables would then not be found anymore by name.
   auto fixedProdPdf = std::make_unique<RooFit::Detail::RooFixedProdPdf>(
      std::move(prodPdfClone), ctx.mapToCompiled(normSet), cacheProdPdf.get());
   // The unrestricted inner product need not evaluate its selection
   // columns, but an enclosing product may still need them to slice its
   // ranges. Preserve these graph edges separately from the factors.
   for (auto *server : fixedProdPdf->product().servers())
      if (server->isLValue() && !fixedProdPdf->dependsOnValue(*server))
         fixedProdPdf->addServer(*server);
   ctx.markAsCompiled(*fixedProdPdf);

   return fixedProdPdf;
}

namespace RooFit::Detail {

/// \param[in] prodPdf The product with the fixed normalization set.
/// \param[in] normSet The normalization set.
/// \param[in] cacheProdPdf If not null, the cache elements that make up the
///            computation graph are created from this product instead of
///            `prodPdf`. It must have the same observables and the same pdfs,
///            but they may be normalized differently.
RooFixedProdPdf::RooFixedProdPdf(std::unique_ptr<RooProdPdf> &&prodPdf, RooArgSet const &normSet,
                                 RooProdPdf const *cacheProdPdf)
   : RooAbsPdf(prodPdf->GetName(), prodPdf->GetTitle()),
     _normSet{normSet},
     _servers("!servers", "List of servers", this),
     _prodPdf{std::move(prodPdf)}
{
   auto cache = (cacheProdPdf ? cacheProdPdf : _prodPdf.get())->createCacheElem(&_normSet, nullptr);

   // We don't want to carry the full cache object around, so we let it go out
   // of scope and transfer the ownership of the args that we actually need.
   cache->_ownedList.releaseOwnership();
   addOwnedComponents(cache->_ownedList);

   if (cache->_isRearranged) {
      // The event numerator has no integration variables. Keep its factors
      // separate so both the evaluator and codegen can sum their logarithms
      // before a small product underflows. The denominator is common to all boxes.
      _servers.add(cache->_partList);
      // The integral can be representable even when its reciprocal overflows.
      _denominator.setArg(*cache->_rearrangedDen);
      _logMass = cache->_logMass;
      addOwnedComponents(std::move(cache->_rearrangedNum));
      addOwnedComponents(std::move(cache->_rearrangedDen));
      return;
   }
   for (RooAbsArg *arg : cache->_partList) {
      _servers.add(*arg);
   }
}

RooFixedProdPdf::RooFixedProdPdf(const RooFixedProdPdf &other, const char *name)
   : RooAbsPdf(other, name),
     _normSet{other._normSet},
     _servers("!servers", this, other._servers),
     _denominator("!denominator", this, other._denominator),
     _logMass(other._logMass),
     _prodPdf{static_cast<RooProdPdf *>(other._prodPdf->Clone())}
{
}

////////////////////////////////////////////////////////////////////////////////
/// Evaluate product of PDFs in batch mode.

void RooFixedProdPdf::doEval(RooFit::EvalContext &ctx) const
{
   std::vector<std::span<const double>> factors;
   factors.reserve(partList()->size() + (denominator() != nullptr));
   if (ctx.outputsLogarithm(this)) {
      // The factors that provide their logarithms go first.
      for (const RooAbsArg *arg : *partList()) {
         if (ctx.outputsLogarithm(arg))
            factors.push_back(ctx.at(arg));
      }
      std::array<double, 3> counts{static_cast<double>(factors.size()), static_cast<double>(partList()->size()),
                                   double(_logMass)};
      for (const RooAbsArg *arg : *partList()) {
         if (!ctx.outputsLogarithm(arg))
            factors.push_back(ctx.at(arg));
      }
      if (auto *den = denominator())
         factors.push_back(ctx.at(den));
      RooBatchCompute::compute(ctx.config(this), RooBatchCompute::LogProdPdf, ctx.output(), factors, counts);
      return;
   }
   for (const RooAbsArg *arg : *partList()) {
      auto span = ctx.at(arg);
      factors.push_back(span);
   }
   std::array<double, 2> special{static_cast<double>(factors.size()), double(_logMass)};
   if (auto *den = denominator())
      factors.push_back(ctx.at(den));
   RooBatchCompute::compute(ctx.config(this), RooBatchCompute::ProdPdf, ctx.output(), factors, special);
}

double RooFixedProdPdf::evaluate() const
{
   // RooRealIntegral also evaluates nested products during construction.
   // Use the product's per-term normalization sets for these scalar calls:
   // a mixture cannot infer its coefficient normalization from getVal().
   return _prodPdf->getVal(&_normSet);
}

} // namespace RooFit::Detail
