"""Dynamic C++ bindings generator.

This module provides dynamic bindings to C++ through Cling, the LLVM-based C++
interpreter, allowing interactive mixing of Python and C++. Example:

    >>> import cppjit
    >>> cppjit.cppdef(\"\"\"
    ... class MyClass {
    ... public:
    ...     MyClass(int i) : m_data(i) {}
    ...     int m_data;
    ... };\"\"\")
    True
    >>> from cppjit.gbl import MyClass
    >>> m = MyClass(42)
    >>> cppjit.cppdef(\"\"\"
    ... void say_hello(MyClass* m) {
    ...     std::cout << "Hello, the number is: " << m->m_data << std::endl;
    ... }\"\"\")
    True
    >>> MyClass.say_hello = cppjit.gbl.say_hello
    >>> m.say_hello()
    Hello, the number is: 42
    >>> m.m_data = 13
    >>> m.say_hello()
    Hello, the number is: 13
    >>>

For full documentation, see:
   https://cppyy.readthedocs.io/

"""

__author__ = "Wim Lavrijsen <WLavrijsen@lbl.gov>"

__all__ = [
    "cppdef",  # declare C++ source to Cling
    "cppexec",  # execute a C++ statement
    "macro",  # attempt to evaluate a cpp macro
    "include",  # load and jit a header file
    "c_include",  # load and jit a C header file
    "load_library",  # load a shared library
    "nullptr",  # unique pointer representing NULL
    "sizeof",  # size of a C++ type
    "typeid",  # typeid of a C++ type
    "multi",  # helper for multiple inheritance
    "add_include_path",  # add a path to search for headers
    "add_library_path",  # add a path to search for libraries
    "add_autoload_map",  # explicitly include an autoload map
    "set_debug",  # enable/disable debug output
    "set_cxx_standard",  # select the C++ standard before first use
]

import contextlib
import ctypes
import os
import sys
import sysconfig
import threading
import warnings
from types import ModuleType

try:
    import __pypy__  # noqa: F401

    _ispypy = True
except ImportError:
    _ispypy = False

from . import _typemap
from ._version import __version__ as __version__

# import separately instead of in the above try/except block for easier to
# understand tracebacks
if _ispypy:
    raise ImportError("cppjit requires CPython; PyPy is not supported")
from . import _cpython_cppjit
from ._cpython_cppjit import (
    _begin_capture_stderr,
    _end_capture_stderr,
    _lock_interpreter,
    _unlock_interpreter,
)

# - lazy interpreter ----------------------------------------------------------
# The interpreter starts on first use, so that set_cxx_standard() can run first.
_cxx_std = None
_lock = threading.Lock()
_initialized = False


def set_cxx_standard(std):
    """Select the C++ standard, e.g. 20 or "gnu++20", before first use."""
    global _cxx_std
    if _initialized:
        raise RuntimeError("the C++ interpreter has already started")
    _cxx_std = "-std=" + ("c++%d" % std if isinstance(std, int) else std)


def __getattr__(name):
    if name in _cpython_cppjit.__all__ or name == "py":
        _ensure()
        return globals()[name]
    raise AttributeError("module 'cppjit' has no attribute %r" % name)


class _LazyModule(ModuleType):
    # stands in for cppjit.gbl and cppjit.gbl.std until the first use
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        _ensure()
        return getattr(sys.modules[self.__name__], name)

    def __setattr__(self, name, value):
        _ensure()
        setattr(sys.modules[self.__name__], name, value)


# - allow importing from gbl --------------------------------------------------
gbl = sys.modules["cppjit.gbl"] = _LazyModule("cppjit.gbl")
sys.modules["cppjit.gbl.std"] = _LazyModule("cppjit.gbl.std")


def _standard_pythonizations(pyclass, name):
    # pythonization of tuple; TODO: placed here for convenience, but a custom case
    # for tuples on each platform can be made much more performant ...
    if name.find("tuple<", 0, 6) == 0:
        import cppjit

        pyclass._tuple_len = cppjit.gbl.std.tuple_size(pyclass).value

        def tuple_len(self):
            return self.__class__._tuple_len

        pyclass.__len__ = tuple_len

        def tuple_getitem(self, idx, get=cppjit.gbl.std.get):
            if idx < self.__class__._tuple_len:
                res = get[idx](self)
                try:
                    res.__life_line = self
                except Exception:
                    pass
                return res
            raise IndexError(idx)

        pyclass.__getitem__ = tuple_getitem

    # pythonization of std::basic_string<char>; placed here because it's simpler to write the
    # custom "npos" object (to allow easy result checking of find/rfind) in Python
    elif pyclass.__cpp_name__ in (
        "std::basic_string<char>",
        "std::basic_string<char,std::char_traits<char>,std::allocator<char> >",
        "std::basic_string<char, std::char_traits<char>, std::allocator<char> >",
    ):

        class NPOS(int):
            def __init__(self, npos):
                self.__cpp_npos = npos

            def __eq__(self, other):
                return other == -1 or other == self.__cpp_npos

            def __ne__(self, other):
                return other != -1 and other != self.__cpp_npos

        if hasattr(pyclass.__class__, "npos"):
            del pyclass.__class__.npos  # drop b/c is const data
        pyclass.npos = NPOS(pyclass.npos)

    return True


# std::make_shared/unique create needless templates: rely on Python's introspection
# instead. This also allows Python derived classes to be handled correctly.
class py_make_smartptr(object):
    __slots__ = ["cls", "ptrcls"]

    def __init__(self, cls, ptrcls):
        self.cls = cls
        self.ptrcls = ptrcls

    def __call__(self, *args):
        if len(args) == 1 and type(args[0]) == self.cls:  # noqa: E721
            obj = args[0]
        else:
            obj = self.cls(*args)
        return self.ptrcls[self.cls](obj)  # C++ takes ownership


def _install_smartptr_makers():
    class make_smartptr(object):
        __slots__ = ["ptrcls", "maker"]

        def __init__(self, ptrcls, maker):
            self.ptrcls = ptrcls
            self.maker = maker

        def __call__(self, ptr):
            return py_make_smartptr(type(ptr), self.ptrcls)(ptr)

        def __getitem__(self, cls):
            try:
                if not cls.__module__ == int.__module__:
                    return py_make_smartptr(cls, self.ptrcls)
            except AttributeError:
                pass
            if isinstance(cls, str) and cls not in ("int", "float"):
                return py_make_smartptr(getattr(gbl, cls), self.ptrcls)
            return self.maker[cls]

    gbl.std.make_shared = make_smartptr(gbl.std.shared_ptr, gbl.std.make_shared)
    gbl.std.make_unique = make_smartptr(gbl.std.unique_ptr, gbl.std.make_unique)


# --- interface to Cling ------------------------------------------------------
class _stderr_capture(object):
    def __init__(self):
        self._capture = not gbl.Cpp.IsDebugOutputEnabled()
        self.err = ""

    def __enter__(self):
        if self._capture:
            _begin_capture_stderr()
        return self

    def __exit__(self, tp, val, trace):
        if self._capture:
            self.err = _end_capture_stderr()


@contextlib.contextmanager
def _interpreter_lock():
    """Hold the interpreter lock around Cpp calls made directly from Python.

    Method calls through cpyrt take it themselves; the Cpp.Declare & co.
    calls below are plain functions and would otherwise run unlocked next to
    TCling users on other threads."""
    gbl.Cpp  # the first use of gbl starts the interpreter, which owns the lock
    _lock_interpreter()
    try:
        yield
    finally:
        _unlock_interpreter()


def cppdef(src, verbose=True):
    """Declare C++ source <src> to Cling."""
    with _stderr_capture() as err, _interpreter_lock():
        ok = gbl.gInterpreter.Declare(src)
    if not verbose:
        err.err = ""
    if not ok or err.err:
        if "warning" in err.err.lower() and "error" not in err.err.lower():
            warnings.warn(err.err, SyntaxWarning)
            return True
        raise SyntaxError("Failed to parse the given C++ code%s" % err.err)
    return True


def cppexec(stmt):
    """Execute C++ statement <stmt> in Cling's global scope."""
    if stmt and stmt[-1] != ";":
        stmt += ";"

    # capture stderr, but note that Process could legitimately be writing to
    # std::cerr, in which case the captured output needs to be printed as normal
    with _stderr_capture() as err, _interpreter_lock():
        errcode = ctypes.c_int(0)
        try:
            errcode = gbl.Cpp.Process(stmt)
        except Exception as e:
            sys.stderr.write("%s\n\n" % str(e))
            if not errcode.value:
                errcode.value = 1

    # the return code of Process does not cover errors raised while executing a
    # wrapped expression: with dynamic scopes, a failed lookup compiles fine and
    # fails at runtime, reported through an exception from the JIT that on
    # Windows cannot cross the JITed wrapper frame (so nothing is raised and the
    # return code stays 0); check the captured diagnostics as well, like the
    # reference cppyy implementation does
    if not errcode == 0 or ("input_line" in err.err and "error" in err.err):
        raise SyntaxError("Failed to parse the given C++ code%s" % err.err)
    elif err.err and err.err[1:] != "\n":
        sys.stderr.write(err.err[1:])

    return True


def evaluate(input):
    with _interpreter_lock():
        box = gbl.Cpp.Evaluate(input)
    # Truthy sentinel: skips Box::convertTo's UB-on-K_Unspecified arm.
    if box.getKind() == gbl.Cpp.Box.K_Unspecified:
        return ~0
    return box.convertTo["long"]()


def macro(cppm):
    """Attempt to evalute a C/C++ pre-processor macro as a constant"""

    try:
        macro_val = getattr(getattr(gbl, "__cppjit_macros", None), cppm + "_", None)
        if macro_val is None:
            cppdef("namespace __cppjit_macros { auto %s_ = %s; }" % (cppm, cppm))
        return getattr(getattr(gbl, "__cppjit_macros"), cppm + "_")
    except Exception:
        pass

    raise ValueError("Failed to evaluate macro %s", cppm)


def load_library(name):
    """Explicitly load a shared library."""
    with _stderr_capture() as err:
        gSystem = gbl.gSystem
        if name[:3] != "lib":
            if not gSystem.FindDynamicLibrary(
                gbl.TString(name), True
            ) and gSystem.FindDynamicLibrary(gbl.TString("lib" + name), True):
                name = "lib" + name
        sc = gSystem.Load(name)
    if sc == -1:
        # special case for Windows as of python3.8: use winmode=0, otherwise
        # the default will not consider regular search paths (such as $PATH)
        if 0x3080000 <= sys.hexversion and "win32" in sys.platform and os.path.isabs(name):
            return ctypes.CDLL(name, ctypes.RTLD_GLOBAL, winmode=0)  # raises on error
        raise RuntimeError('Unable to load library "%s"%s' % (name, err.err))

    return True


def include(header):
    """Load (and JIT) header file <header> into Cling."""
    with _stderr_capture() as err, _interpreter_lock():
        ok = gbl.gInterpreter.Declare('#include "%s"' % header)
    if not ok:
        raise ImportError('Failed to load header file "%s"%s' % (header, err.err))
    return True


def c_include(header):
    """Load (and JIT) header file <header> into Cling."""
    with _stderr_capture() as err, _interpreter_lock():
        ok = gbl.gInterpreter.Declare(
            """extern "C" {
                                    #include "%s"
                                    }"""
            % header
        )
    if not ok:
        raise ImportError('Failed to load header file "%s"%s' % (header, err.err))
    return True


def add_include_path(path):
    """Add a path to the include paths available to Cling."""
    if not os.path.isdir(path):
        raise OSError("No such directory: %s" % path)
    with _interpreter_lock():
        gbl.Cpp.AddIncludePath(path)


def add_library_path(path):
    """Add a path to the library search paths available to Cling."""
    if not os.path.isdir(path):
        raise OSError("No such directory: %s" % path)
    gbl.gSystem.AddDynamicPath(path)


def _setup_include_paths():
    # add access to Python C-API headers
    apipath = sysconfig.get_path(
        "include", "posix_prefix" if os.name == "posix" else os.name
    )
    if os.path.exists(apipath):
        add_include_path(apipath)
    elif _ispypy:
        # possibly structured without 'pythonx.y' in path
        apipath = os.path.dirname(apipath)
        if os.path.exists(apipath) and os.path.exists(
            os.path.join(apipath, "Python.h")
        ):
            add_include_path(apipath)

    if os.getenv("CONDA_PREFIX"):
        # MacOS, Linux
        include_path = os.path.join(os.getenv("CONDA_PREFIX"), "include")
        if os.path.exists(include_path):
            add_include_path(include_path)

            # Windows
        include_path = os.path.join(os.getenv("CONDA_PREFIX"), "Library", "include")
        if os.path.exists(include_path):
            add_include_path(include_path)

    # assuming that we are in PREFIX/lib/python/site-packages/cppjit, add PREFIX/include to the search path
    include_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), *(4 * [os.path.pardir] + ["include"]))
    )
    if os.path.exists(include_path):
        add_include_path(include_path)


def add_autoload_map(fname):
    """Add the entries from a autoload (.rootmap) file to Cling."""
    if not os.path.isfile(fname):
        raise OSError("no such file: %s" % fname)
    gbl.cling.runtime.gCling.LoadLibraryMap(fname)


def set_debug(enable=True):
    """Enable/disable debug output."""
    gbl.Cpp.EnableDebugOutput(enable)


def _get_name(tt):
    if isinstance(tt, str):
        return tt
    try:
        ttname = tt.__cpp_name__
    except AttributeError:
        ttname = tt.__name__
    return ttname


_sizes = {}


def sizeof(tt):
    """Returns the storage size (in chars) of C++ type <tt>."""
    if not isinstance(tt, type) and not isinstance(tt, str):
        tt = type(tt)
    try:
        return _sizes[tt]
    except KeyError:
        try:
            sz = ctypes.sizeof(tt)
        except TypeError:
            # Route through evaluate() so the Box-returning Cpp::Evaluate
            # is unboxed in one place (see the shim above). Cpp::SizeOf
            # would be faster but its sibling Cpp::GetNamed does not
            # traverse `Foo::Bar`-style qualified names, so handing it a
            # nested `tt.__cpp_name__` resolves to a null scope and the
            # subsequent SizeOf hangs/aborts. Stick with the legacy
            # interpreter round-trip until we add a qualified-name
            # resolver (or an overload of SizeOf that takes a name).
            sz = evaluate("sizeof(%s)" % (_get_name(tt),))
            # scope = gbl.Cpp.GetNamed(_get_name(tt))
            # sz = gbl.Cpp.SizeOf(scope)
        _sizes[tt] = sz
        return sz


_typeids = {}


def typeid(tt):
    """Returns the C++ runtime type information for type <tt>."""
    if not isinstance(tt, type):
        tt = type(tt)
    try:
        return _typeids[tt]
    except KeyError:
        tidname = "typeid_" + str(len(_typeids))
        cppexec(
            "namespace _cppjit_internal { auto* %s = &typeid(%s); }"
            % (
                tidname,
                _get_name(tt),
            )
        )
        tid = getattr(gbl._cppjit_internal, tidname)
        _typeids[tt] = tid
        return tid


def multi(*bases):  # after six, see also _typemap.py
    """Resolve metaclasses for multiple inheritance."""
    # contruct a "no conflict" meta class; the '_meta' is needed by convention
    nc_meta = type.__new__(
        type, "cppjit_nc_meta", tuple(type(b) for b in bases if type(b) is not type), {}
    )

    class faux_meta(type):
        def __new__(mcs, name, this_bases, d):
            return nc_meta(name, bases, d)

    return type.__new__(faux_meta, "faux_meta", (), {})


def _ensure():
    global _initialized, py, gbl, _backend, load_reflection_info
    global addressof, bind_object, nullptr, default
    if _initialized:
        return
    with _lock:
        if _initialized:
            return
        _cpython_cppjit._load_backend(_cxx_std)
        from ._cpython_cppjit import (
            _backend,
            addressof,
            bind_object,
            default,
            gbl,
            load_reflection_info,
            nullptr,
        )

        sys.modules["cppjit.gbl"] = gbl
        sys.modules["cppjit.gbl.std"] = gbl.std

        # - force creation of std.exception -----------------------------------
        gbl.std.exception

        # - enable auto-loading -----------------------------------------------
        try:
            gbl.cling.runtime.gCling.EnableAutoLoading()
        except:
            pass

        # - external typemap --------------------------------------------------
        _typemap.initialize(_backend)  # also creates (u)int8_t mapper

        try:
            gbl.std.int8_t = gbl.int8_t  # ensures same _integer_ type
            gbl.std.uint8_t = gbl.uint8_t
        except (AttributeError, TypeError):
            pass

        # - pythonization factories -------------------------------------------
        from . import _pythonization as py

        py._set_backend(_backend)

        if not _ispypy:
            py.add_pythonization(_standard_pythonizations, "std")
        # TODO: PyPy still has the old-style pythonizations, which require the
        # full class name (not possible for std::tuple ...)

        _install_smartptr_makers()
        gbl.gInterpreter = gbl.TInterpreter.Instance()
        _setup_include_paths()

        # - workaround (TODO: may not be needed with Clang9) ------------------
        if "win32" in sys.platform:
            # Ill-formed if std::endl<char> was already instantiated; then the
            # instantiation exists and the workaround is unnecessary.
            try:
                cppdef("""template<>
                std::basic_ostream<char, std::char_traits<char>>& __cdecl std::endl<char, std::char_traits<char>>(
                    std::basic_ostream<char, std::char_traits<char>>&);""")
            except SyntaxError:
                pass

        _initialized = True
