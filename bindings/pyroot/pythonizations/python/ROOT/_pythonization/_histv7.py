import enum

from . import pythonization

# Indexing


def _is_RBinIndex(index):
    return hasattr(type(index), "__cpp_name__") and type(index).__cpp_name__ == "ROOT::Experimental::RBinIndex"


def _is_index(index):
    import ROOT

    # TODO: implement support for loc
    return isinstance(index, int) or _is_RBinIndex(index) or index == ROOT.uhi.underflow or index == ROOT.uhi.overflow


def _is_tuple_of_indices(indices):
    return all([_is_index(i) for i in indices])


def _translate_index(i, axis, index):
    """Translate a single Python index into an RBinIndex."""
    import ROOT

    # TODO: implement support for loc

    if isinstance(index, int):
        if index < 0:
            if -index > axis.GetNNormalBins():
                raise IndexError(f"invalid (negative) bin index for axis {i}: {index}")
            index = axis.GetNNormalBins() + index
        return ROOT.Experimental.RBinIndex(index)
    elif _is_RBinIndex(index):
        return index
    elif index == ROOT.uhi.underflow:
        return ROOT.Experimental.RBinIndex.Underflow()
    elif index == ROOT.uhi.overflow:
        return ROOT.Experimental.RBinIndex.Overflow()
    else:
        raise TypeError(f"unsupported index type: {type(index).__name__}")


def _translate_indices(self, indices):
    """Translate a tuple of Python indices into a std::vector<RBinIndex>."""
    if len(indices) != self.GetNDimensions():
        raise IndexError(f"invalid number of indices: expected {self.GetNDimensions()}, but got {len(indices)}")

    import ROOT

    axes = self.GetAxes()
    vec = ROOT.std.vector["ROOT::Experimental::RBinIndex"]()
    for i, index in enumerate(indices):
        binIndex = _translate_index(i, axes[i], index)
        if not axes[i].IsValidIndex(binIndex):
            raise IndexError(f"invalid bin index for axis {i}: {index}")
        vec.push_back(binIndex)
    return vec


def _ensure_tuple(arg):
    """Ensure that the passed Python argument is wrapped in a tuple."""
    return (arg,) if not isinstance(arg, tuple) else arg


def _expand_slices(slices, ndim):
    """Expand user argument into a tuple of Python slices."""
    if isinstance(slices, dict):
        # A dictionary sets the slice operation for a subset of the axes
        expanded = [slice(None)] * ndim
        for axis, value in slices.items():
            if not isinstance(axis, int):
                raise IndexError("keys of dictionary must be integers")
            if axis >= ndim:
                raise IndexError(f"invalid axis key: {axis}")
            expanded[axis] = value
        return tuple(expanded)

    slices = _ensure_tuple(slices)

    if ... not in slices:
        return slices

    if slices.count(...) > 1:
        raise IndexError("more than one ellipsis found")

    pos = slices.index(...)
    return slices[:pos] + (slice(None),) * (ndim - len(slices) + 1) + slices[pos + 1 :]


def _is_operation(op):
    import ROOT

    return isinstance(op, ROOT.uhi.rebin) or op == ROOT.uhi.sum or op == sum


def _translate_operation(op):
    """Translate a single Python "object" representing an operation into an object for RSliceSpec."""
    import ROOT

    if isinstance(op, ROOT.uhi.rebin):
        return ROOT.Experimental.RSliceSpec.ROperationRebin(op.ngroup)
    elif op == ROOT.uhi.sum or op == sum:
        return ROOT.Experimental.RSliceSpec.ROperationSum()
    else:
        raise TypeError(f"unsupported operation type: {type(op).__name__}")


def _translate_slice(self, i, axis, s):
    """Translate a single Python slice into an RSliceSpec."""
    import ROOT

    RSliceSpec = ROOT.Experimental.RSliceSpec

    if _is_index(s):
        index = _translate_index(i, axis, s)
        if not axis.IsValidIndex(index):
            raise IndexError(f"invalid bin index for axis {i}: {s}")
        if not index.IsNormal():
            raise IndexError("normal bin required in slicing")

        # A single value v is like v:v+1:sum
        r = axis.GetNormalRange(index, index + 1)
        return RSliceSpec(r, RSliceSpec.ROperationSum())

    elif _is_operation(s):
        operation = _translate_operation(s)
        return RSliceSpec(operation)

    elif isinstance(s, slice):
        begin = None
        if s.start is not None:
            begin = _translate_index(i, axis, s.start)
            if not begin.IsNormal():
                raise IndexError("normal bin required in slicing")

        end = None
        if s.stop is not None:
            if s.stop == len:
                end = ROOT.Experimental.RBinIndex(axis.GetNNormalBins())
            else:
                end = _translate_index(i, axis, s.stop)
                if not end.IsNormal():
                    raise IndexError("normal bin required in slicing")

        operation = None
        if s.step is not None:
            operation = _translate_operation(s.step)

        if begin is None and end is None:
            if operation is None:
                return RSliceSpec()
            else:
                return RSliceSpec(operation)

        # At least one endpoint is given.
        elif operation is not None and type(operation).__cpp_name__ == "ROOT::Experimental::RSliceSpec::ROperationSum":
            # For sums it makes a difference whether flow bins are included. If only one endpoint is given, we cannot guess.
            if begin is None or end is None:
                raise IndexError("either none or both endpoints required for sum")

            r = axis.GetNormalRange(begin, end)
            return RSliceSpec(r, operation)

        # For other slice operations, it does not make a difference whether the range includes the flow bins.
        elif begin is None:
            begin = ROOT.Experimental.RBinIndex(0)
        elif end is None:
            end = ROOT.Experimental.RBinIndex(axis.GetNNormalBins())

        r = axis.GetNormalRange(begin, end)
        if operation is None:
            return RSliceSpec(r)
        else:
            return RSliceSpec(r, operation)

    else:
        raise TypeError(f"unsupported index type: {type(s).__name__}")


def _translate_slices(self, slices):
    """Translate a tuple of Python slices into a std::vector<RSliceSpec>."""
    slices = _expand_slices(slices, self.GetNDimensions())

    if len(slices) != self.GetNDimensions():
        raise IndexError(f"invalid number of slices: expected {self.GetNDimensions()}, but got {len(slices)}")

    import ROOT

    axes = self.GetAxes()
    vec = ROOT.std.vector["ROOT::Experimental::RSliceSpec"]()
    for i, s in enumerate(slices):
        sliceSpec = _translate_slice(self, i, axes[i], s)
        vec.push_back(sliceSpec)
    return vec


def _getitem(self, index):
    if not isinstance(index, dict):
        indices = _ensure_tuple(index)
        if _is_tuple_of_indices(indices):
            indices = _translate_indices(self, indices)
            return self.GetBinContent(indices)

    # TODO: implement support for summing across all dimensions
    slices = _translate_slices(self, index)
    # Request the non-template overload to propagate C++ exceptions.
    return self.Slice[""](slices)


def _setitem(self, index, value):
    indices = _ensure_tuple(index)
    if not _is_tuple_of_indices(indices):
        raise ValueError("could not convert indices")
    indices = _translate_indices(self, indices)
    self.SetBinContent(indices, value)


# Plotting


class Kind(str, enum.Enum):
    COUNT = "COUNT"
    MEAN = "MEAN"


def _get_ptr(self, writable: bool = False):
    import ROOT

    ptr = ROOT.Experimental.Internal.GetPtr(self, writable)
    shape = (self.GetTotalNBins(),)
    if hasattr(ptr, "reshape"):
        ptr.reshape(shape)
    elif hasattr(ptr, "__reshape__"):
        ptr.__reshape__(shape)
        # TODO: CPPInstance should probably expose this information somehow...
        ptr.__shape__ = shape
    else:
        raise ValueError("unable to reshape pointer")

    return ptr


def _get_shape(self):
    return [axis.GetTotalNBins() for axis in self.GetAxes()]


def _get_slices(self, flow: bool = False):
    slices = [slice(None)] * self.GetNDimensions()

    if not flow:
        for i, axis in enumerate(self.GetAxes()):
            fullRange = axis.GetFullRange()
            start = 1 if fullRange.GetBegin().IsUnderflow() else None
            stop = -1 if fullRange.GetEnd().IsInvalid() else None
            slices[i] = slice(start, stop)

    return tuple(slices)


def _finalize_np_array(self, arr, flow: bool = False):
    # Reshape the array for multidimensional histograms.
    arr = arr.reshape(_get_shape(self), order="C")
    # Slice the array according to the flow argument
    arr = arr[_get_slices(self, flow)]

    return arr


def _RBinWithError_to_array_float64(ptr):
    import numpy as np

    import ROOT

    addr = ROOT.addressof(ptr)
    # Each element has two 64-bit doubles.
    dims = (2 * ptr.__shape__[0],)
    ll = ROOT._cppyy.ll.bind_value("double[]", addr, dims)
    return np.frombuffer(ll, dtype=np.float64)


def _values(self, flow: bool = False, writable: bool = False):
    import numpy as np

    ptr = _get_ptr(self, writable)

    # Prepare a 1-dimensional array from the pointer to bin contents.
    if hasattr(ptr, "typecode"):
        arr = np.frombuffer(ptr, dtype=ptr.typecode)
    elif hasattr(type(ptr), "__cpp_name__"):
        cpp = type(ptr).__cpp_name__
        if cpp == "ROOT::Experimental::RBinWithError":
            arr = _RBinWithError_to_array_float64(ptr)
            # Select fSum, which is the first element of each pair.
            arr = arr[::2]
        else:
            raise ValueError(f"could not convert bin content type: {cpp}")
    else:
        raise ValueError("could not convert bin content type")

    arr = _finalize_np_array(self, arr, flow=flow)
    # FIXME: the user can just overwrite this...
    arr.setflags(write=writable)

    return arr


def _variances(self, flow: bool = False, writable: bool = False):
    import numpy as np

    ptr = _get_ptr(self, writable)

    # Prepare a 1-dimensional array from the pointer to bin contents.
    if hasattr(ptr, "typecode"):
        # If the histogram supports weighted filling, we cannot be sure about the variances.
        if self.SupportsWeightedFilling:
            return None
        arr = np.frombuffer(ptr, dtype=ptr.typecode)
    elif hasattr(type(ptr), "__cpp_name__"):
        cpp = type(ptr).__cpp_name__
        if cpp == "ROOT::Experimental::RBinWithError":
            arr = _RBinWithError_to_array_float64(ptr)
            # Select fSum2, which is the second element of each pair.
            arr = arr[1::2]
        else:
            raise ValueError(f"could not convert bin content type: {cpp}")
    else:
        raise ValueError("could not convert bin content type")

    arr = _finalize_np_array(self, arr, flow=flow)
    # FIXME: the user can just overwrite this...
    arr.setflags(write=writable)

    return arr


def _counts(self, flow: bool = False):
    import numpy as np

    ptr = _get_ptr(self, writable=False)

    if hasattr(ptr, "typecode"):
        # "number of entries in each bin for an unweighted"
        arr = np.frombuffer(ptr, dtype=ptr.typecode)
        arr = _finalize_np_array(self, arr, flow=flow)
        # FIXME: the user can just overwrite this...
        arr.setflags(write=False)
    elif hasattr(type(ptr), "__cpp_name__"):
        cpp = type(ptr).__cpp_name__
        if cpp == "ROOT::Experimental::RBinWithError":
            arr = _RBinWithError_to_array_float64(ptr)
            # Each bin is a pair (fSum, fSum2).
            sum_of_weights = _finalize_np_array(self, arr[::2], flow=flow)
            sum_of_weights_squared = _finalize_np_array(self, arr[1::2], flow=flow)

            arr = np.divide(
                sum_of_weights**2,
                sum_of_weights_squared,
                out=np.zeros_like(sum_of_weights, dtype=np.float64),
                where=sum_of_weights_squared != 0,
            )
        else:
            raise ValueError(f"could not convert bin content type: {cpp}")
    else:
        raise ValueError("could not convert bin content type")

    return arr


def _axes(self):
    return list(self.GetAxes())


@pythonization("RHistEngine<", ns="ROOT::Experimental", is_prefix=True)
def pythonize_engine(klass):
    # Indexing
    klass.__getitem__ = _getitem
    klass.__setitem__ = _setitem

    # Plotting
    klass.kind = Kind.COUNT
    klass.values = _values
    klass.variances = _variances
    klass.counts = _counts
    klass.axes = property(_axes)


@pythonization("RHist<", ns="ROOT::Experimental", is_prefix=True)
def pythonize_hist(klass):
    # Indexing
    klass.__getitem__ = _getitem
    klass.__setitem__ = _setitem

    # Plotting
    klass.kind = Kind.COUNT
    klass.values = _values
    klass.variances = _variances
    klass.counts = _counts
    klass.axes = property(_axes)


# Axes for UHI Plotting


def _axis_getitem(self, index):
    if regular := self.GetRegularAxis():
        return (regular.ComputeLowEdge(index), regular.ComputeHighEdge(index))
    elif variable := self.GetVariableBinAxis():
        edges = variable.GetBinEdges()
        return (edges[index], edges[index + 1])
    elif categorical := self.GetCategoricalAxis():
        return categorical.GetCategories()[index]
    else:
        raise ValueError("unimplemented axis type")


def _axis_len(self):
    return self.GetNNormalBins()


def _axis_iter(self):
    if regular := self.GetRegularAxis():
        for i in range(len(self)):
            yield (regular.ComputeLowEdge(i), regular.ComputeHighEdge(i))
    elif variable := self.GetVariableBinAxis():
        edges = variable.GetBinEdges()
        for i in range(len(self)):
            yield (edges[i], edges[i + 1])
    elif categorical := self.GetCategoricalAxis():
        categories = categorical.GetCategories()
        for i in range(len(self)):
            yield categories[i]
    else:
        raise ValueError("unimplemented axis type")


class AxisTraits:
    def __init__(self, circular: bool = False, discrete: bool = False):
        self.circular = circular
        self.discrete = discrete


def _axis_traits(self):
    if self.GetRegularAxis() or self.GetVariableBinAxis():
        return AxisTraits(circular=False, discrete=False)
    elif self.GetCategoricalAxis():
        return AxisTraits(circular=False, discrete=True)
    else:
        raise ValueError("unimplemented axis type")


@pythonization("RAxisVariant", ns="ROOT::Experimental")
def pythonize_axis(klass):
    klass.__getitem__ = _axis_getitem
    klass.__len__ = _axis_len
    klass.__iter__ = _axis_iter
    klass.traits = property(_axis_traits)
