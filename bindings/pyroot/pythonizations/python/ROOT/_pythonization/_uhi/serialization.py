# Author: Silia Taider CERN  10/2025

################################################################################
# Copyright (C) 1995-2025, Rene Brun and Fons Rademakers.                      #
# All rights reserved.                                                         #
#                                                                              #
# For the licensing terms see $ROOTSYS/LICENSE.                                #
# For the list of contributors see $ROOTSYS/README/CREDITS.                    #
################################################################################
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import ROOT

from .plotting import PlottableAxisBase

"""
Implementation of the serialization component of the UHI
"""


def _axis_to_dict(root_axis: ROOT.TAxis, uhi_axis: PlottableAxisBase) -> dict[str, Any]:
    """
    Return a dictionary representation of the given ROOT axis.
    """
    if root_axis.IsVariableBinSize():
        return {
            "type": "variable",
            "edges": [root_axis.GetBinLowEdge(i) for i in range(1, root_axis.GetNbins() + 2)],
            "underflow": uhi_axis.traits.underflow,
            "overflow": uhi_axis.traits.overflow,
            "circular": uhi_axis.traits.circular,
        }

    return {
        "type": "regular",
        "lower": root_axis.GetXmin(),
        "upper": root_axis.GetXmax(),
        "bins": root_axis.GetNbins(),
        "underflow": uhi_axis.traits.underflow,
        "overflow": uhi_axis.traits.overflow,
        "circular": uhi_axis.traits.circular,
    }


def _axis_from_dict(axis_dict: dict[str, Any]) -> list[Any]:
    """
    Return the arguments needed to construct the corresponding ROOT histogram axis.
    For now only supports regular axes.
    """

    axis_type = axis_dict["type"]

    if axis_type == "regular":
        nbins = axis_dict["bins"]
        lower = axis_dict["lower"]
        upper = axis_dict["upper"]
        return [nbins, lower, upper]

    raise ValueError(f"Unsupported axis type for conversion to ROOT: {axis_type}")


def _storage_to_dict(hist: Any) -> dict[str, Any]:
    import numpy as np

    from .plotting import _get_profile_bin_array, _hasWeights

    """
    Logic:
    - If histogram is a profile (TProfile*) --> Kind="MEAN":
        - if profile has the sum of squares of weights (TProfile::Sumw2): type is weighted_mean_storage
        - else: storage type is mean_storage
    - Else (TH1*/TH2*/TH3*) --> Kind="COUNT":
        - if histogram has Sumw2: type is weighted_storage
        - else if histogram is TH*I: type is int_storage
        - else: type is double_storage
    """
    storage_dict = {
        "values": hist.values(flow=True),
    }

    if hist.kind == "MEAN":
        # The storage holds the variance of y, while variances() returns the variance of the mean
        sum_of_weights = _get_profile_bin_array(hist, hist.GetBinEntries, flow=True)
        storage_dict["variances"] = np.nan_to_num(hist.variances(flow=True) * sum_of_weights)

        if hist.GetBinSumw2().fN:
            storage_dict["type"] = "weighted_mean"
            storage_dict["sum_of_weights"] = sum_of_weights
            storage_dict["sum_of_weights_squared"] = _get_profile_bin_array(hist, hist.GetBinSumw2().At, flow=True)
        else:
            storage_dict["type"] = "mean"
            storage_dict["counts"] = hist.counts(flow=True)

    else:  # COUNT
        if _hasWeights(hist):
            storage_dict["type"] = "weighted"
            storage_dict["variances"] = hist.variances(flow=True)
        else:
            if hist.ClassName().endswith("I"):
                storage_dict["type"] = "int"
            else:
                storage_dict["type"] = "double"

    return storage_dict


def _generate_unique_hist_name(prefix="h_uhi", nhex=8) -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex[:nhex]}"


def _get_ctor_args(self, uhi_dict: dict[str, Any]) -> ROOT.TH1:
    # rebuild axes
    axes = uhi_dict["axes"]
    axes_specs = [_axis_from_dict(axis_dict) for axis_dict in axes]

    # check if a name has been provided
    writer_info = uhi_dict.get("writer_info", {})
    root_info = writer_info.get("ROOT", {})
    name = root_info.get("name", None)
    if name is None:
        name = _generate_unique_hist_name()

    # constructor arguments
    ctor_args = [name, name]
    for axis_spec in axes_specs:
        ctor_args.extend(axis_spec)

    return ctor_args


def _set_histogram_storage_from_dict(hist: Any, storage_dict: dict[str, Any]) -> None:
    """
    Set the histogram storage (values and statistics) from the given storage dictionary.
    """
    hist_values = storage_dict["values"]
    hist[...] = hist_values


def _is_uhi_dict(obj: object) -> bool:
    return isinstance(obj, dict) and "uhi_schema" in obj


def _validate_uhi_dict_for_root_ctor(uhi_dict: dict[str, Any]) -> None:
    # Only support uhi_schema version 1 currently
    version = uhi_dict.get("uhi_schema")
    if version != 1:
        raise ValueError(f"Unsupported UHI schema version: {version}")

    # Minimal required keys for our implementation
    if "axes" not in uhi_dict or "storage" not in uhi_dict:
        raise ValueError("Invalid UHI dict: missing required keys 'axes' and 'storage'.")


class SerializationAdapter(ABC):
    """
    The histogram specific operations needed by the serialization.
    Each family of histogram classes implements them in its own adapter,
    and passes an instance of it to _add_serialization_features.
    """

    @abstractmethod
    def use_original_constructor(self, obj: Any) -> bool:
        """
        Return True if obj is to be passed to the original constructor,
        even if it can be converted to a UHI dictionary.
        """

    @abstractmethod
    def writer_info(self, hist: Any) -> dict[str, Any]:
        """
        Return the information on the histogram to store in the writer info.
        """

    @abstractmethod
    def axes_to_dict(self, hist: Any) -> list[dict[str, Any]]:
        """
        Return a dictionary representation of each axis of the histogram.
        """

    @abstractmethod
    def storage_to_dict(self, hist: Any) -> dict[str, Any]:
        """
        Return a dictionary representation of the histogram storage.
        """

    @abstractmethod
    def construct(self, hist: Any, uhi_dict: dict[str, Any]) -> None:
        """
        Call the original constructor of hist with the arguments corresponding to the given UHI dictionary.
        """

    @abstractmethod
    def set_storage(self, hist: Any, storage_dict: dict[str, Any]) -> None:
        """
        Set the histogram storage from the given storage dictionary.
        """


class TH1Adapter(SerializationAdapter):
    def use_original_constructor(self, obj: Any) -> bool:
        return isinstance(obj, ROOT.TH1)

    def writer_info(self, hist: Any) -> dict[str, Any]:
        return {
            "class": hist.ClassName(),
            "name": hist.GetName(),
        }

    def axes_to_dict(self, hist: Any) -> list[dict[str, Any]]:
        from .tags import _get_axis

        return [_axis_to_dict(_get_axis(hist, i), hist.axes[i]) for i in range(hist.GetDimension())]

    def storage_to_dict(self, hist: Any) -> dict[str, Any]:
        return _storage_to_dict(hist)

    def construct(self, hist: Any, uhi_dict: dict[str, Any]) -> None:
        from .indexing import _temporarily_disable_add_directory

        # get constructor arguments
        ctor_args = _get_ctor_args(hist, uhi_dict)

        # call original constructor
        # don't add to the global directory
        with _temporarily_disable_add_directory():
            hist._original_init_(*ctor_args)

    def set_storage(self, hist: Any, storage_dict: dict[str, Any]) -> None:
        _set_histogram_storage_from_dict(hist, storage_dict)


def _to_uhi_(self) -> dict[str, Any]:
    adapter = self._uhi_adapter_

    return {
        "uhi_schema": 1,
        "writer_info": {
            "ROOT": {
                "version": ROOT.__version__,
                **adapter.writer_info(self),
            }
        },
        "axes": adapter.axes_to_dict(self),
        "storage": adapter.storage_to_dict(self),
    }


def _init_from_uhi_dict(self, uhi_dict: dict[str, Any]) -> None:
    _validate_uhi_dict_for_root_ctor(uhi_dict)

    adapter = self._uhi_adapter_

    # call original constructor
    adapter.construct(self, uhi_dict)

    # set storage
    adapter.set_storage(self, uhi_dict["storage"])


def _from_uhi_(cls, uhi_dict: dict[str, Any]) -> Any:
    # validate input
    if not _is_uhi_dict(uhi_dict):
        raise ValueError("Input is not a valid UHI dictionary.")

    # allocate instance
    self = cls.__new__(cls)

    _init_from_uhi_dict(self, uhi_dict)

    return self
