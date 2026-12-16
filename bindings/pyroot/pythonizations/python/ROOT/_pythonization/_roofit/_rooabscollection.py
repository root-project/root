# Authors:
# * Jonas Rembser 05/2021
# * Harshal Shende 06/2021

################################################################################
# Copyright (C) 1995-2020, Rene Brun and Fons Rademakers.                      #
# All rights reserved.                                                         #
#                                                                              #
# For the licensing terms see $ROOTSYS/LICENSE.                                #
# For the list of contributors see $ROOTSYS/README/CREDITS.                    #
################################################################################


from ._utils import _data, _kwargs_to_roocmdargs, _span_helpers, cpp_signature


class RooAbsCollection(object):
    r"""Some member functions of RooAbsCollection that take a RooCmdArg as argument also support keyword arguments.
    So far, this applies to RooAbsCollection::printLatex. For example, the following code is equivalent in PyROOT:
    \code{.py}
    # Directly passing a RooCmdArg:
    params.printLatex(ROOT.RooFit.Sibling(initParams), ROOT.RooFit.Columns(2))

    # With keyword arguments:
    params.printLatex(Sibling=initParams, Columns =2)
    \endcode
    """
    __cpp_name__ = 'RooAbsCollection'

    def addClone(self, arg, silent=False):

        import ROOT

        clonedArg = self._addClone(arg, silent)
        # There are two overloads of RooAbsCollection::addClone():
        #
        #   - RooAbsArg *addClone(const RooAbsArg& var, bool silent=false);
        #   - void addClone(const RooAbsCollection& list, bool silent=false);
        #
        # In the case of the RooAbsArg overload, we need to tell Python that it
        # doesn't own the returned pointer. That's because the function name
        # contains "Clone", which makes cppyy guess that the returned pointer
        # points to a clone owned by the caller. In the case of the
        # RooAbsCollection input, the return value will be `None` and we don't
        # need to change any ownership flags (in fact, calling
        # SetOwnership(None, False) would cause a crash).
        if clonedArg is not None:
            ROOT.SetOwnership(clonedArg, False)

    def addOwned(self, arg, silent=False):

        import ROOT

        self._addOwned(arg, silent)
        ROOT.SetOwnership(arg, False)

    @cpp_signature("void RooAbsCollection::getRealValues(std::span<double> out) const;")
    def getRealValues(self, out=None):
        r"""Returns the values of all elements as a NumPy array, in the order of the collection.
        Optionally, the values are written into a preallocated float64 array `out`.
        \code{.py}
        x0 = params.getRealValues()
        \endcode
        """
        import numpy as np

        if out is None:
            out = np.empty(len(self), dtype=np.float64)
        if isinstance(out, np.ndarray):
            _span_helpers().getRealValues(self, _data(out), out.size)
        else:
            self._getRealValues(out)
        return out

    @cpp_signature("void RooAbsCollection::setRealValues(std::span<const double> values);")
    def setRealValues(self, values):
        r"""Takes any sequence of numbers, for example a NumPy array or a Python list.
        \code{.py}
        params.setRealValues([1.0, 2.0])
        \endcode
        """
        import numpy as np

        values = np.ascontiguousarray(values, dtype=np.float64)
        _span_helpers().setRealValues(self, _data(values), values.size)

    @cpp_signature(
        "void RooAbsCollection::getRanges(std::span<double> lower, std::span<double> upper,"
        "                                 const char *rangeName=nullptr) const;"
    )
    def getRanges(self, rangeName=None):
        r"""Returns the lower and upper limits of all elements as a tuple of two NumPy arrays, in the order of the
        collection. Unbounded limits are infinite, as `scipy.optimize.Bounds` expects them. An element that has no
        range with the name `rangeName` reports its default range.
        \code{.py}
        bounds = scipy.optimize.Bounds(*params.getRanges())
        \endcode
        """
        import numpy as np

        lower = np.empty(len(self), dtype=np.float64)
        upper = np.empty(len(self), dtype=np.float64)
        args = (self, _data(lower), _data(upper), len(self))
        if rangeName is not None:
            args += (rangeName,)
        _span_helpers().getRanges(*args)
        return lower, upper

    @cpp_signature(
        "RooAbsCollection::printLatex(const RooCmdArg& arg1={}, const RooCmdArg& arg2={},"
        "                        const RooCmdArg& arg3={}, const RooCmdArg& arg4={},"
        "                        const RooCmdArg& arg5={}, const RooCmdArg& arg6={},"
        "                        const RooCmdArg& arg7={}, const RooCmdArg& arg8={}) const ;"
    )
    def printLatex(self, *args, **kwargs):
        r"""The RooAbsCollection::printLatex() function is pythonized with the command argument pythonization.
        The keywords must correspond to the CmdArgs of the function.
        """
        # Redefinition of `RooAbsCollection.printLatex` for keyword arguments.
        args, kwargs = _kwargs_to_roocmdargs(*args, **kwargs)
        return self._printLatex(*args, **kwargs)
