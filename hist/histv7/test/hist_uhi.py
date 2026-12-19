import platform
import unittest

import numpy as np
import ROOT

RAxisVariant = ROOT.Experimental.RAxisVariant
RBinIndex = ROOT.Experimental.RBinIndex
RCategoricalAxis = ROOT.Experimental.RCategoricalAxis
RHist = ROOT.Experimental.RHist
RHistEngine = ROOT.Experimental.RHistEngine
RRegularAxis = ROOT.Experimental.RRegularAxis
RVariableBinAxis = ROOT.Experimental.RVariableBinAxis
RWeight = ROOT.Experimental.RWeight


class HistEngine_Indexing(unittest.TestCase):
    def test_access(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # Fill and access a normal bin
        engine.Fill(1.5)
        self.assertEqual(engine[1], 1)
        self.assertEqual(engine[RBinIndex(1)], 1)
        self.assertEqual(engine[-19], 1)
        self.assertEqual(engine[-Bins], 0)

        with self.assertRaises(IndexError):
            engine[Bins]

        with self.assertRaises(IndexError):
            engine[-Bins - 1]

        with self.assertRaises(IndexError):
            engine[0, 1]

        # Fill and access the underflow bin
        engine.Fill(-100)
        self.assertEqual(engine[ROOT.uhi.underflow], 1)
        self.assertEqual(engine[RBinIndex.Underflow()], 1)

        # Fill and access the overflow bin
        engine.Fill(100)
        self.assertEqual(engine[ROOT.uhi.overflow], 1)
        self.assertEqual(engine[RBinIndex.Overflow()], 1)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        engine.Fill(1.5, 2.5)
        self.assertEqual(engine[1, 2], 1)
        self.assertEqual(engine[RBinIndex(1), RBinIndex(2)], 1)

        with self.assertRaises(IndexError):
            engine[0]

    def test_slicing(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # Slice without operation
        self.assertEqual(engine[:].GetTotalNBins(), 22)
        self.assertEqual(engine[3:11].GetTotalNBins(), 10)
        self.assertEqual(engine[:11].GetTotalNBins(), 13)
        self.assertEqual(engine[3:].GetTotalNBins(), 19)
        self.assertEqual(engine[0:len].GetTotalNBins(), 22)

        # The implementation requires normal bins
        with self.assertRaises(IndexError):
            engine[ROOT.uhi.underflow :]

        # This doesn't even make sense because the endpoint is exclusive...
        with self.assertRaises(IndexError):
            engine[: ROOT.uhi.overflow]

        # Rebin operation
        self.assertEqual(engine[:: ROOT.uhi.rebin(2)].GetTotalNBins(), 12)
        self.assertEqual(engine[3 : 11 : ROOT.uhi.rebin(2)].GetTotalNBins(), 6)
        # Syntactic sugar without an actual slice
        self.assertEqual(engine[ROOT.uhi.rebin(2)].GetTotalNBins(), 12)

        if not platform.system() == "Windows":
            # TODO: re-enable it on Windows once the exception handling is fixed
            with self.assertRaises(ROOT.std.runtime_error):
                engine[:: ROOT.uhi.rebin(3)]

        with self.assertRaises(IndexError):
            engine[:, :]

        # Test multidimensional slicing
        engine = RHistEngine["int"](axis, axis)
        self.assertEqual(engine[:, :].GetNDimensions(), 2)

        with self.assertRaises(IndexError):
            engine[:]

        # Sum operation
        self.assertEqual(engine[:, :: ROOT.uhi.sum].GetNDimensions(), 1)
        self.assertEqual(engine[:, 3 : 11 : ROOT.uhi.sum].GetNDimensions(), 1)
        self.assertEqual(engine[:, 0 : len : ROOT.uhi.sum].GetNDimensions(), 1)

        # The implementation requires either none or both endpoints
        with self.assertRaises(IndexError):
            engine[:, 0 :: ROOT.uhi.sum]

        with self.assertRaises(IndexError):
            engine[:, : 2 : ROOT.uhi.sum]

        # Summing across all dimensions is not supported (yet)
        if not platform.system() == "Windows":
            # TODO: re-enable it on Windows once the exception handling is fixed
            with self.assertRaises(ROOT.std.invalid_argument):
                engine[:: ROOT.uhi.sum, :: ROOT.uhi.sum]

        # A single value v is like v:v+1:sum
        self.assertEqual(engine[:, 2].GetNDimensions(), 1)

        with self.assertRaises(IndexError):
            engine[:, Bins]

        with self.assertRaises(IndexError):
            engine[:, ROOT.uhi.underflow]

        # Syntactic sugar: builtin sum, and / or without an actual slice
        self.assertEqual(engine[:, ::sum].GetNDimensions(), 1)
        self.assertEqual(engine[:, ROOT.uhi.sum].GetNDimensions(), 1)
        self.assertEqual(engine[:, sum].GetNDimensions(), 1)

    def test_slicing_expand(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis, axis)

        # Ellipsis
        self.assertEqual(engine[...].GetNDimensions(), 2)

        sliced = engine[3:11, ...]
        self.assertEqual(sliced.GetNDimensions(), 2)
        self.assertEqual(sliced.GetAxes()[0].GetNNormalBins(), 8)

        sliced = engine[..., 3:11]
        self.assertEqual(sliced.GetNDimensions(), 2)
        self.assertEqual(sliced.GetAxes()[1].GetNNormalBins(), 8)

        with self.assertRaises(IndexError):
            engine[..., ...]

        # Dictionary
        self.assertEqual(engine[{}].GetNDimensions(), 2)
        self.assertEqual(engine[{0: slice(None)}].GetNDimensions(), 2)
        self.assertEqual(engine[{0: sum}].GetNDimensions(), 1)

        with self.assertRaises(IndexError):
            engine[{0.0: sum}]

        with self.assertRaises(IndexError):
            engine[{2: slice(None)}]

    def test_setting(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # Set a normal bin
        engine[1] = 2
        self.assertEqual(engine.GetBinContent(RBinIndex(1)), 2)
        engine[-1] = 3
        self.assertEqual(engine.GetBinContent(RBinIndex(Bins - 1)), 3)
        engine[-Bins] = 4
        self.assertEqual(engine.GetBinContent(RBinIndex(0)), 4)

        with self.assertRaises(IndexError):
            engine[Bins] = 2

        with self.assertRaises(IndexError):
            engine[-Bins - 1] = 2

        with self.assertRaises(IndexError):
            engine[0, 1] = 2

        # Set the underflow bin
        engine[ROOT.uhi.underflow] = 3
        self.assertEqual(engine.GetBinContent(RBinIndex.Underflow()), 3)

        # Set the overflow bin
        engine[ROOT.uhi.overflow] = 4
        self.assertEqual(engine.GetBinContent(RBinIndex.Overflow()), 4)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        engine[1, 2] = 5
        self.assertEqual(engine.GetBinContent(RBinIndex(1), RBinIndex(2)), 5)

        with self.assertRaises(IndexError):
            engine[0] = 5


class Hist_Indexing(unittest.TestCase):
    def test_access(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        # Fill and access a normal bin
        hist.Fill(1.5)
        self.assertEqual(hist[1], 1)
        self.assertEqual(hist[RBinIndex(1)], 1)
        self.assertEqual(hist[-19], 1)
        self.assertEqual(hist[-Bins], 0)

        with self.assertRaises(IndexError):
            hist[Bins]

        with self.assertRaises(IndexError):
            hist[-Bins - 1]

        with self.assertRaises(IndexError):
            hist[0, 1]

    def test_slicing(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        self.assertEqual(hist[:].GetTotalNBins(), 22)

        with self.assertRaises(IndexError):
            hist[:, :]

    def test_setting(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))
        self.assertFalse(hist.GetStats().IsTainted())

        # Set a normal bin
        hist[1] = 2
        self.assertEqual(hist.GetBinContent(RBinIndex(1)), 2)
        self.assertTrue(hist.GetStats().IsTainted())
        hist[-1] = 3
        self.assertEqual(hist.GetBinContent(RBinIndex(Bins - 1)), 3)
        hist[-Bins] = 4
        self.assertEqual(hist.GetBinContent(RBinIndex(0)), 4)

        with self.assertRaises(IndexError):
            hist[Bins] = 2

        with self.assertRaises(IndexError):
            hist[-Bins - 1] = 2

        with self.assertRaises(IndexError):
            hist[0, 1] = 2


class HistEngine_Plotting(unittest.TestCase):
    def test_kind(self):
        Bins = 20
        engine = RHistEngine["int"](Bins, (0, Bins))
        self.assertEqual(engine.kind, "COUNT")

    def test_values(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        values = engine.values()
        self.assertEqual(values.ndim, 1)
        self.assertEqual(len(values), 20)
        self.assertEqual(values.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        engine.Fill(0.5)
        self.assertEqual(values[0], 1)

        # Test with floating-point bin content type
        engine = RHistEngine["double"](axis)
        values = engine.values()
        self.assertEqual(values.ndim, 1)
        self.assertEqual(len(values), 20)
        self.assertEqual(values.dtype, np.float64)

        engine.Fill(0.5, RWeight(2.0))
        self.assertEqual(values[0], 2.0)

        # Test with special bin content type: should expose fSum
        engine = RHistEngine["ROOT::Experimental::RBinWithError"](axis)
        values = engine.values()
        self.assertEqual(values.ndim, 1)
        self.assertEqual(len(values), 20)
        self.assertEqual(values.dtype, np.float64)

        engine.Fill(0.5, RWeight(2.0))
        self.assertEqual(values[0], 2.0)
        # A possible error could be to have fSum2 behind...
        self.assertEqual(values[1], 0.0)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        values = engine.values()
        self.assertEqual(values.ndim, 2)
        self.assertEqual(values.shape, (20, 20))
        self.assertEqual(values.dtype, np.int32)

    def test_values_flow(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # (Re)test the default flow=False
        values = engine.values(flow=False)
        self.assertEqual(len(values), 20)

        values = engine.values(flow=True)
        self.assertEqual(len(values), 22)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        values = engine.values(flow=True)
        self.assertEqual(values.shape, (22, 22))

        # Test that the argument has no effect if flow bins are disabled
        axis = RRegularAxis(Bins, (0, Bins), enableFlowBins=False)
        engine = RHistEngine["int"](axis)
        values = engine.values(flow=False)
        self.assertEqual(len(values), 20)

        values = engine.values(flow=True)
        self.assertEqual(len(values), 20)

        # Test with other axis types
        bins = [i for i in range(0, Bins + 1)]
        axis = RVariableBinAxis(bins)
        engine = RHistEngine["int"](axis)
        values = engine.values(flow=False)
        self.assertEqual(len(values), 20)

        values = engine.values(flow=True)
        self.assertEqual(len(values), 22)

        categories = ["a", "b", "c"]
        axis = RCategoricalAxis(categories)
        engine = RHistEngine["int"](axis)
        values = engine.values(flow=False)
        self.assertEqual(len(values), 3)

        values = engine.values(flow=True)
        self.assertEqual(len(values), 4)

    def test_values_writable(self):
        Bins = 20
        engine = RHistEngine["int"](Bins, (0, Bins))

        # Test the default values are not writable
        values = engine.values()
        # (NB: "writeable" is an alternative spelling that NumPy uses)
        self.assertFalse(values.flags.writeable)
        with self.assertRaises(ValueError):
            values[...] = 1

        # The user can request a writable array
        values = engine.values(writable=True)
        self.assertTrue(values.flags.writeable)
        values[...] = 1
        # The value is written back to the histogram
        self.assertEqual(engine.GetBinContent(0), 1)

    def test_variances(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # "For an unweighed histogram [...], this should return the same as values"
        variances = engine.variances()
        self.assertEqual(variances.ndim, 1)
        self.assertEqual(len(variances), 20)
        self.assertEqual(variances.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        engine.Fill(0.5)
        self.assertEqual(variances[0], 1)

        # "[...] if the histogram was not filled with weights, and None otherwise"
        engine = RHistEngine["float"](axis)
        self.assertIsNone(engine.variances())

        # "The sum of squared weights for weighted histograms [...]" - should expose fSum2
        engine = RHistEngine["ROOT::Experimental::RBinWithError"](axis)
        variances = engine.variances()
        self.assertEqual(variances.ndim, 1)
        self.assertEqual(len(variances), 20)
        self.assertEqual(variances.dtype, np.float64)

        engine.Fill(0.5, RWeight(2.0))
        self.assertEqual(variances[0], 4.0)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        variances = engine.variances()
        self.assertEqual(variances.ndim, 2)
        self.assertEqual(variances.shape, (20, 20))
        self.assertEqual(variances.dtype, np.int32)

    def test_variances_flow(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # (Re)test the default flow=False
        variances = engine.variances(flow=False)
        self.assertEqual(len(variances), 20)

        variances = engine.variances(flow=True)
        self.assertEqual(len(variances), 22)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        variances = engine.variances(flow=True)
        self.assertEqual(variances.shape, (22, 22))

    def test_variances_writable(self):
        Bins = 20
        engine = RHistEngine["ROOT::Experimental::RBinWithError"](Bins, (0, Bins))

        # Test the default variances are not writable
        variances = engine.variances()
        # (NB: "writeable" is an alternative spelling that NumPy uses)
        self.assertFalse(variances.flags.writeable)
        with self.assertRaises(ValueError):
            variances[...] = 1

        # The user can request a writable array
        variances = engine.variances(writable=True)
        self.assertTrue(variances.flags.writeable)
        variances[...] = 1
        # The variance is written back to the histogram
        c = engine.GetBinContent(0)
        self.assertEqual(c.fSum, 0)
        self.assertEqual(c.fSum2, 1)

    def test_counts(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        counts = engine.counts()
        self.assertEqual(counts.ndim, 1)
        self.assertEqual(len(counts), 20)
        self.assertEqual(counts.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        engine.Fill(0.5)
        self.assertEqual(counts[0], 1)

        # Test with floating-point bin content type
        engine = RHistEngine["double"](axis)
        counts = engine.counts()
        self.assertEqual(counts.ndim, 1)
        self.assertEqual(len(counts), 20)
        self.assertEqual(counts.dtype, np.float64)

        engine.Fill(0.5, RWeight(2.0))
        self.assertEqual(counts[0], 2.0)

        # Test with special bin content type: returns the number of effective entries
        engine = RHistEngine["ROOT::Experimental::RBinWithError"](axis)
        counts = engine.counts()
        self.assertEqual(counts.ndim, 1)
        self.assertEqual(len(counts), 20)
        self.assertEqual(counts.dtype, np.float64)

        engine.Fill(0.5, RWeight(2.0))
        # In this case, the returned array is NOT zero-copy, so it must be recomputed.
        counts = engine.counts()
        self.assertEqual(counts[0], 1.0)
        engine.Fill(0.5)
        counts = engine.counts()
        self.assertEqual(counts[0], 1.8)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        counts = engine.counts()
        self.assertEqual(counts.ndim, 2)
        self.assertEqual(counts.shape, (20, 20))
        self.assertEqual(counts.dtype, np.int32)

    def test_counts_flow(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)

        # (Re)test the default flow=False
        counts = engine.counts(flow=False)
        self.assertEqual(len(counts), 20)

        counts = engine.counts(flow=True)
        self.assertEqual(len(counts), 22)

        # Test with special bin content type
        engine = RHistEngine["ROOT::Experimental::RBinWithError"](axis)
        counts = engine.counts(flow=True)
        self.assertEqual(len(counts), 22)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        counts = engine.counts(flow=True)
        self.assertEqual(counts.shape, (22, 22))

    def test_axes(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        engine = RHistEngine["int"](axis)
        self.assertEqual(len(engine.axes), 1)

        # Test multidimensional histogram
        engine = RHistEngine["int"](axis, axis)
        self.assertEqual(len(engine.axes), 2)


class Hist_Plotting(unittest.TestCase):
    def test_kind(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))
        self.assertEqual(hist.kind, "COUNT")

    def test_values(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        values = hist.values()
        self.assertEqual(values.ndim, 1)
        self.assertEqual(len(values), 20)
        self.assertEqual(values.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        hist.Fill(0.5)
        self.assertEqual(hist.GetNEntries(), 1)
        self.assertEqual(values[0], 1)

    def test_values_writable(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        # Test the default values are not writeable
        values = hist.values()
        # (NB: "writeable" is an alternative spelling that NumPy uses)
        self.assertFalse(values.flags.writeable)
        self.assertFalse(hist.GetStats().IsTainted())
        with self.assertRaises(ValueError):
            values[...] = 1

        # The user can request a writable array
        values = hist.values(writable=True)
        self.assertTrue(values.flags.writeable)
        # The histogram statistics are now tainted
        self.assertTrue(hist.GetStats().IsTainted())
        values[...] = 1
        # The value is written back to the histogram
        self.assertEqual(hist.GetBinContent(0), 1)

    def test_variances(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        variances = hist.variances()
        self.assertEqual(variances.ndim, 1)
        self.assertEqual(len(variances), 20)
        self.assertEqual(variances.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        hist.Fill(0.5)
        self.assertEqual(hist.GetNEntries(), 1)
        self.assertEqual(variances[0], 1)

    def test_variances_writable(self):
        Bins = 20
        hist = RHist["ROOT::Experimental::RBinWithError"](Bins, (0, Bins))

        # Test the default variances are not writeable
        variances = hist.variances()
        # (NB: "writeable" is an alternative spelling that NumPy uses)
        self.assertFalse(variances.flags.writeable)
        self.assertFalse(hist.GetStats().IsTainted())
        with self.assertRaises(ValueError):
            variances[...] = 1

        # The user can request a writable array
        variances = hist.variances(writable=True)
        self.assertTrue(variances.flags.writeable)
        # The histogram statistics are now tainted
        self.assertTrue(hist.GetStats().IsTainted())
        variances[...] = 1
        # The variance is written back to the histogram
        c = hist.GetBinContent(0)
        self.assertEqual(c.fSum, 0)
        self.assertEqual(c.fSum2, 1)

    def test_counts(self):
        Bins = 20
        hist = RHist["int"](Bins, (0, Bins))

        counts = hist.counts()
        self.assertEqual(counts.ndim, 1)
        self.assertEqual(len(counts), 20)
        self.assertEqual(counts.dtype, np.int32)

        # The returned array is zero-copy, so fills are reflected.
        hist.Fill(0.5)
        self.assertEqual(hist.GetNEntries(), 1)
        self.assertEqual(counts[0], 1)

    def test_axes(self):
        Bins = 20
        axis = RRegularAxis(Bins, (0, Bins))
        hist = RHist["int"](axis)
        self.assertEqual(len(hist.axes), 1)

        # Test multidimensional histogram
        hist = RHist["int"](axis, axis)
        self.assertEqual(len(hist.axes), 2)


class Axis(unittest.TestCase):
    def test_RegularAxis(self):
        Bins = 20
        axis = RAxisVariant(RRegularAxis(Bins, (0, Bins)))
        self.assertEqual(axis[0], (0.0, 1.0))
        self.assertEqual(axis[19], (19.0, 20.0))
        self.assertEqual(len(axis), 20)
        bins = [(i, i + 1) for i in range(0, Bins)]
        self.assertEqual(list(axis), bins)
        self.assertFalse(axis.traits.circular)
        self.assertFalse(axis.traits.discrete)

    def test_VariableBinAxis(self):
        Bins = 20
        bins = [i for i in range(0, Bins + 1)]
        axis = RAxisVariant(RVariableBinAxis(bins))
        self.assertEqual(axis[0], (0.0, 1.0))
        self.assertEqual(axis[19], (19.0, 20.0))
        self.assertEqual(len(axis), 20)
        bins = [(i, i + 1) for i in range(0, Bins)]
        self.assertEqual(list(axis), bins)
        self.assertFalse(axis.traits.circular)
        self.assertFalse(axis.traits.discrete)

    def test_CategoricalAxis(self):
        categories = ["a", "b", "c"]
        axis = RAxisVariant(RCategoricalAxis(categories))
        self.assertEqual(axis[0], "a")
        self.assertEqual(axis[2], "c")
        self.assertEqual(len(axis), 3)
        self.assertEqual(list(axis), categories)
        self.assertFalse(axis.traits.circular)
        self.assertTrue(axis.traits.discrete)
