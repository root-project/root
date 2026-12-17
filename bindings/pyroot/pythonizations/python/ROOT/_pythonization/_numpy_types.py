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


def _has_numpy_type(cpp_type):
    return cpp_type in _cpp_type_kinds


def _get_numpy_typestr_from_cpp_type(cpp_type):
    import ROOT

    endianness = "<" if sys.byteorder == "little" else ">"
    return "{}{}{}".format(endianness, _cpp_type_kinds[cpp_type], ROOT._cppyy.sizeof(cpp_type))
