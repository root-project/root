#ifndef roofit_roofitcore_RooFit_RooListProxy_h
#define roofit_roofitcore_RooFit_RooListProxy_h

#include <RooArgList.h>
#include <RooCollectionProxy.h>

using RooListProxy = RooCollectionProxy<RooArgList>;
// Instantiated in RooAbsProxy.cxx, so client code doesn't emit its own copy. Not in dictionaries: they
// specialize the ClassDef members, which can't follow this declaration.
#ifndef G__DICTIONARY
extern template class RooCollectionProxy<RooArgList>;
#endif

#endif
