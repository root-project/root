# Author: Silia Taider CERN  12/2026

"""
Correspondence between C++ arithmetic types and NumPy data types as
array interface type strings.
"""

import sys

_cpp_type_kinds = {
    "bool": "b",
    "char": "i",
    "signed char": "i",
    "unsigned char": "u",
    "char16_t": "u",
    "char32_t": "u",
    "short": "i",
    "unsigned short": "u",
    "int": "i",
    "unsigned int": "u",
    "long": "i",
    "unsigned long": "u",
    "long long": "i",
    "unsigned long long": "u",
    "float": "f",
    "double": "f",
    "long double": "f",
}

_cpp_types = {
    "b1": "bool",
    "i1": "std::int8_t",
    "u1": "std::uint8_t",
    "i2": "std::int16_t",
    "u2": "std::uint16_t",
    "i4": "std::int32_t",
    "u4": "std::uint32_t",
    "i8": "std::int64_t",
    "u8": "std::uint64_t",
    "f4": "float",
    "f8": "double",
}

# A TTree stores 64-bit integers as these types
_tree_types = {"i8": "Long64_t", "u8": "ULong64_t"}


def _has_numpy_type(cpp_type):
    return cpp_type in _cpp_type_kinds


def _get_numpy_typestr_from_cpp_type(cpp_type):
    import ROOT

    endianness = "<" if sys.byteorder == "little" else ">"
    return "{}{}{}".format(endianness, _cpp_type_kinds[cpp_type], ROOT._cppyy.sizeof(cpp_type))


def _get_cpp_type_from_numpy_type(dtype):
    if dtype not in _cpp_types:
        raise RuntimeError("Object not convertible: Python object has unknown data-type '" + dtype + "'.")
    return _cpp_types[dtype]


def _get_tree_type_from_numpy_type(dtype):
    if dtype in _tree_types:
        return _tree_types[dtype]
    return _get_cpp_type_from_numpy_type(dtype)
