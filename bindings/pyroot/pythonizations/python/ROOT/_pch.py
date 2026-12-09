################################################################################
# Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.                      #
# All rights reserved.                                                         #
#                                                                              #
# For the licensing terms see $ROOTSYS/LICENSE.                                #
# For the list of contributors see $ROOTSYS/README/CREDITS.                    #
################################################################################

import os
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version

# The ROOT wheels do not contain the precompiled header (PCH) that the
# interpreter loads at startup: it is built here on first use, from the headers
# of this machine, with the same rootcling command as etc/dictpch/makepch.py.


def _build_pch(root_dir, pch):
    etc = os.path.join(root_dir, "etc")
    dictpch = os.path.join(etc, "dictpch")
    with open(os.path.join(dictpch, "allCppflags.txt")) as f:
        cppflags = f.read().split()

    command = [
        os.path.join(root_dir, "bin", "rootcling"),
        "-rootbuild",
        "-generate-pch",
        "-f",
        "allDict.cxx",
        "-noDictSelection",
        "-D__CLING__",
        "-D__STDC_LIMIT_MACROS",
        "-D__STDC_CONSTANT_MACROS",
        "-DROOT_PCH",
        "-I" + root_dir,
        "-I" + os.path.join(root_dir, "include"),
        "-I" + etc,
        "-I" + dictpch,
        "-I" + os.path.join(etc, "cling"),
        *cppflags,
        os.path.join(dictpch, "allHeaders.h"),
        os.path.join(dictpch, "allLinkDefs.h"),
    ]

    print("Building the ROOT precompiled header, this is only done once and takes about a minute...", file=sys.stderr)
    # rootcling writes its output in the current directory. Building next to the
    # destination and renaming keeps other processes from reading a partial file.
    with tempfile.TemporaryDirectory(dir=os.path.dirname(pch)) as tmp:
        result = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
        if result.returncode != 0:
            raise ImportError("Could not build the ROOT precompiled header:\n" + result.stderr)
        os.replace(os.path.join(tmp, "allDict_rdict.pch"), pch)


def _ensure_pch():
    if "ROOT_PCH" in os.environ:
        return

    root_dir = os.path.dirname(__file__)
    etc = os.path.join(root_dir, "etc")
    pch = os.path.join(etc, "allDict.cxx.pch")
    # Only the wheels have the PCH inputs inside the ROOT Python package
    if os.path.exists(pch) or not os.path.exists(os.path.join(etc, "dictpch", "allHeaders.h")):
        return

    if not os.access(etc, os.W_OK):
        # Read-only installation: keep the PCH in the user's cache directory
        try:
            root_version = version("root")
        except PackageNotFoundError:
            root_version = "unknown"
        cache = os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
        pch = os.path.join(cache, "root", root_version, "allDict.cxx.pch")
        os.makedirs(os.path.dirname(pch), exist_ok=True)
        # Also read by the ROOT executables started from this process
        os.environ["ROOT_PCH"] = pch
        if os.path.exists(pch):
            return

    _build_pch(root_dir, pch)


_ensure_pch()
