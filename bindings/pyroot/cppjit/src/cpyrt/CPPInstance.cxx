// Bindings
#include "cpyrt.h"

using namespace cppjit;
#include "CPPInstance.h"
#include "CPPOverload.h"
#include "CPPScope.h"
#include "Compatibility.h"
#include "MemoryRegulator.h"
#include "ProxyWrappers.h"
#include "PyStrings.h"
#include "TypeManip.h"
#include "Utility.h"
#include "cppjit_interop.h"

#include "cpyrt/DispatchPtr.h"

// Standard
#include <algorithm>
#include <cstdlib>
#include <sstream>

//- data _____________________________________________________________________
namespace cppjit::cpyrt {
extern PyObject* gNullPtrObject;
}

//______________________________________________________________________________
//                          Python-side proxy objects
//                          =========================
//
// C++ objects are represented in Python by CPPInstances, which encapsulate
// them using either a pointer (normal), pointer-to-pointer (kIsReference set),
// or as an owned value (kIsValue set). Objects held as reference are never
// owned, otherwise the object is owned if kIsOwner is set.
//
// In addition to encapsulation, CPPInstance offers rudimentary comparison
// operators (based on pointer value and class comparisons); stubs (with lazy
// lookups) for numeric operators; and a representation that prints the C++
// pointer values, rather than the PyObject* ones as is the default.
//
// Smart pointers have the underlying type as the Python type, but store the
// pointer to the smart pointer. They carry a pointer to the Python-sode smart
// class for dereferencing to get to the actual instance pointer.

//- private helpers ----------------------------------------------------------
namespace {

// Several specific use cases require extra data in a CPPInstance, but can not
// be a new type. E.g. cross-inheritance derived types are by definition added
// a posterio, and caching of datamembers is up to the datamember, not the
// instance type. To not have normal use of CPPInstance take extra memory, this
// extended data can slot in place of fObject for those use cases.

struct ExtendedData {
  ExtendedData()
      : fObject(nullptr), fSmartClass(nullptr), fDispatchPtr(nullptr),
        fArraySize(0) {}
  ~ExtendedData() {
    for (auto& pc : fDatamemberCache)
      Py_XDECREF(pc.second);
    fDatamemberCache.clear();
  }

  // the original object reference it replaces (Note: has to be first data
  // member, see usage in GetObjectRaw(), e.g. for ptr-ptr passing)
  void* fObject;

  // for caching expensive-to-create data member representations
  cpyrt::CI_DatamemberCache_t fDatamemberCache;

  // for smart pointer types
  cpyrt::CPPSmartClass* fSmartClass;

  // for back-referencing from Python-derived instances
  cpyrt::DispatchPtr* fDispatchPtr;

  // for representing T* as a low-level array
  Py_ssize_t fArraySize;
};

} // unnamed namespace

#define EXT_OBJECT(pyobj) ((ExtendedData*)((pyobj)->fObject))->fObject
#define DATA_CACHE(pyobj) ((ExtendedData*)((pyobj)->fObject))->fDatamemberCache
#define SMART_CLS(pyobj) ((ExtendedData*)((pyobj)->fObject))->fSmartClass
#define SMART_TYPE(pyobj) SMART_CLS(pyobj)->fCppType
#define DISPATCHPTR(pyobj) ((ExtendedData*)((pyobj)->fObject))->fDispatchPtr
#define ARRAY_SIZE(pyobj) ((ExtendedData*)((pyobj)->fObject))->fArraySize

inline void cpyrt::CPPInstance::CreateExtension() {
  if (fFlags & kIsExtended)
    return;
  void* obj = fObject;
  fObject = (void*)new ExtendedData{};
  EXT_OBJECT(this) = obj;
  fFlags |= kIsExtended;
}

void* cpyrt::CPPInstance::GetExtendedObject() {
  if (IsSmart()) {
    // We get the raw pointer from the smart pointer each time, in case it has
    // changed or has been freed.
    return interop::CallR(SMART_CLS(this)->fDereferencer, EXT_OBJECT(this), 0,
                          nullptr);
  }
  return EXT_OBJECT(this);
}

//- public methods -----------------------------------------------------------
cpyrt::CPPInstance* cpyrt::CPPInstance::Copy(void* cppinst,
                                             PyTypeObject* target) {
  // create a fresh instance; args and kwds are not used by op_new (see below)
  PyObject* self = (PyObject*)this;
  if (!target)
    target = Py_TYPE(self);
  PyObject* newinst = target->tp_new(target, nullptr, nullptr);

  // set the C++ instance as given
  ((CPPInstance*)newinst)->fObject = cppinst;

  // look for user-provided __cpp_copy__ (not reusing __copy__ b/c of
  // differences in semantics: need to pass in the new instance) ...
  PyObject* cpy = PyObject_GetAttrString(self, "__cpp_copy__");
  if (cpy && PyCallable_Check(cpy)) {
    PyObject* args = PyTuple_New(1);
    Py_INCREF(newinst);
    PyTuple_SET_ITEM(args, 0, newinst);
    PyObject* res = PyObject_CallObject(cpy, args);
    Py_DECREF(args);
    Py_DECREF(cpy);
    if (res) {
      Py_DECREF(res);
      return (CPPInstance*)newinst;
    }

    // error already set, but need to return nullptr
    Py_DECREF(newinst);
    return nullptr;
  } else if (cpy)
    Py_DECREF(cpy);
  else
    PyErr_Clear();

  // ... otherwise, shallow copy any Python-side dictionary items
  PyObject* selfdct = PyObject_GetAttr(self, PyStrings::gDict);
  PyObject* newdct = PyObject_GetAttr(newinst, PyStrings::gDict);
  bool bMergeOk = PyDict_Merge(newdct, selfdct, 1) == 0;
  Py_DECREF(newdct);
  Py_DECREF(selfdct);

  if (!bMergeOk) {
    // presume error already set
    Py_DECREF(newinst);
    return nullptr;
  }

  MemoryRegulator::RegisterPyObject((CPPInstance*)newinst, cppinst);
  return (CPPInstance*)newinst;
}

//----------------------------------------------------------------------------
void cpyrt::CPPInstance::PythonOwns() {
  fFlags |= kIsOwner;
  if ((fFlags & kIsExtended) && DISPATCHPTR(this))
    DISPATCHPTR(this)->PythonOwns();
}

//----------------------------------------------------------------------------
void cpyrt::CPPInstance::CppOwns() {
  fFlags &= ~kIsOwner;
  if ((fFlags & kIsExtended) && DISPATCHPTR(this))
    DISPATCHPTR(this)->CppOwns();
}

//----------------------------------------------------------------------------
void cpyrt::CPPInstance::SetSmart(PyObject* smart_type) {
  CreateExtension();
  Py_INCREF(smart_type);
  SMART_CLS(this) = (CPPSmartClass*)smart_type;
  fFlags |= kIsSmartPtr;
}

//----------------------------------------------------------------------------
interop::TCppScope_t cpyrt::CPPInstance::GetSmartIsA() const {
  if (!IsSmart())
    return interop::TCppScope_t{};
  return SMART_TYPE(this);
}

//----------------------------------------------------------------------------
interop::TCppScope_t cpyrt::CPPInstance::GetSmartUnderlyingType() const {
  // Declared underlying type of the embedded smart pointer ('Base' for a
  // std::unique_ptr<Base>), independent of any downcast of the dereferenced
  // object.
  if (!IsSmart())
    return interop::TCppScope_t{};
  return SMART_CLS(this)->fUnderlyingType;
}

//----------------------------------------------------------------------------
cpyrt::CI_DatamemberCache_t& cpyrt::CPPInstance::GetDatamemberCache() {
  // Return the cache for expensive data objects (and make extended as
  // necessary)
  CreateExtension();
  return DATA_CACHE(this);
}

//----------------------------------------------------------------------------
void cpyrt::CPPInstance::SetDispatchPtr(void* ptr) {
  // Set up the dispatch pointer for memory management
  CreateExtension();
  DISPATCHPTR(this) = (DispatchPtr*)ptr;
}

//----------------------------------------------------------------------------
void cpyrt::op_dealloc_nofree(CPPInstance* pyobj) {
  // Destroy the held C++ object, if owned; does not deallocate the proxy.

  interop::TCppScope_t klass = pyobj->ObjectIsA(false /* check_smart */);
  void*& cppobj = pyobj->GetObjectRaw();

  if (pyobj->fFlags & CPPInstance::kIsRegulated)
    MemoryRegulator::UnregisterPyObject(pyobj,
                                        (PyObject*)Py_TYPE((PyObject*)pyobj));

  if (cppobj && (pyobj->fFlags & CPPInstance::kIsOwner)) {
    if (pyobj->fFlags & CPPInstance::kIsValue) {
      interop::CallDestructor(klass, cppobj);
      interop::Deallocate(klass, cppobj);
    } else if (pyobj->fFlags & CPPInstance::kIsMalloc)
      std::free(cppobj);
    else if (pyobj->fFlags & CPPInstance::kIsNoConstruct) {
      if (pyobj->fFlags & CPPInstance::kIsArrayAlloc)
        ::operator delete[](cppobj);
      else
        ::operator delete(cppobj);
    } else if (pyobj->fFlags & CPPInstance::kIsArrayAlloc)
      interop::Destruct(klass, cppobj, 1);
    // Default case: just kIsOwner set in all of memory-ownership flags
    else
      interop::Destruct(klass, cppobj);
  }
  cppobj = nullptr;

  if (pyobj->IsExtended())
    delete (ExtendedData*)pyobj->fObject;
  pyobj->fFlags = CPPInstance::kNoWrapConv;
}

namespace cppjit::cpyrt {

//----------------------------------------------------------------------------
static int op_traverse(CPPInstance* /*pyobj*/, visitproc /*visit*/,
                       void* /*arg*/) {
  return 0;
}

//= cpyrt object proxy null-ness checking =================================
static int op_nonzero(CPPInstance* self) {
  // Null of the proxy is determined by null-ness of the held C++ object.
  if (!self->GetObject())
    return 0;

  // If the object is valid, then the normal Python behavior is to allow __len__
  // to determine truth. However, that function is defined in typeobject.c and
  // only installed if tp_as_number exists w/o the nb_nonzero/nb_bool slot
  // filled in, so it can not be called directly. Instead, since we're only ever
  // dealing with CPPInstance derived objects, ignore length from sequence or
  // mapping and call the __len__ method, if any, directly.

  PyObject* pylen =
      PyObject_CallMethodObjArgs((PyObject*)self, PyStrings::gLen, NULL);
  if (!pylen) {
    PyErr_Clear();
    return 1; // since it's still a valid object
  }

  int result = PyObject_IsTrue(pylen);
  Py_DECREF(pylen);
  return result;
}

//= cpyrt object explicit destruction =====================================
static PyObject* op_destruct(CPPInstance* self) {
  // User access to force deletion of the object. Needed in case of a true
  // garbage collector (like in PyPy), to allow the user control over when
  // the C++ destructor is called. This method requires that the C++ object
  // is owned (no-op otherwise).
  op_dealloc_nofree(self);
  Py_RETURN_NONE;
}

//= cpyrt object dispatch support =========================================
static PyObject* op_dispatch(PyObject* self, PyObject* args,
                             PyObject* /* kwds */) {
  // User-side __dispatch__ method to allow selection of a specific overloaded
  // method. The actual selection is in the __overload__() method of
  // CPPOverload.
  PyObject *mname = nullptr, *sigarg = nullptr;
  if (!PyArg_ParseTuple(args, const_cast<char*>("O!O!:__dispatch__"),
                        &PyUnicode_Type, &mname, &PyUnicode_Type, &sigarg))
    return nullptr;

  // get the named overload
  PyObject* pymeth = PyObject_GetAttr(self, mname);
  if (!pymeth)
    return nullptr;

  // get the '__overload__' method to allow overload selection
  PyObject* pydisp =
      PyObject_GetAttrString(pymeth, const_cast<char*>("__overload__"));
  if (!pydisp) {
    Py_DECREF(pymeth);
    return nullptr;
  }

  // finally, call dispatch to get the specific overload
  PyObject* oload = PyObject_CallFunctionObjArgs(pydisp, sigarg, nullptr);
  Py_DECREF(pydisp);
  Py_DECREF(pymeth);
  return oload;
}

//= cpyrt smart pointer support ===========================================
static PyObject* op_get_smartptr(CPPInstance* self) {
  if (!self->IsSmart()) {
    // TODO: more likely should raise
    Py_RETURN_NONE;
  }

  return cpyrt::BindCppObjectNoCast(self->GetSmartObject(), SMART_TYPE(self),
                                    CPPInstance::kNoWrapConv);
}

//= pointer-as-array support for legacy C code ===============================
void cpyrt::CPPInstance::CastToArray(Py_ssize_t sz) {
  CreateExtension();
  fFlags |= kIsArray;
  ARRAY_SIZE(this) = sz;
}

Py_ssize_t cpyrt::CPPInstance::ArrayLength() {
  if (!(fFlags & kIsArray))
    return -1;
  return (Py_ssize_t)ARRAY_SIZE(this);
}

static PyObject* op_reshape(CPPInstance* self, PyObject* shape) {
  // Allow the user to fix up the actual (type-strided) size of the buffer.
  if (!PyTuple_Check(shape) || PyTuple_GET_SIZE(shape) != 1) {
    PyErr_SetString(PyExc_TypeError, "tuple object of size 1 expected");
    return nullptr;
  }

  long sz = PyLong_AsLong(PyTuple_GET_ITEM(shape, 0));
  if (sz <= 0) {
    PyErr_SetString(PyExc_ValueError, "array length must be positive");
    return nullptr;
  }

  self->CastToArray(sz);

  Py_RETURN_NONE;
}

static PyObject* op_item(CPPInstance* self, Py_ssize_t idx) {
  // In C, it is common to represent an array of structs as a pointer to the
  // first object in the array. If the caller indexes a pointer to an object
  // that does not define indexing, then highly likely such C-style indexing is
  // the goal. Just like C, this is potentially unsafe, so caveat emptor.

  if (!(self->fFlags & (CPPInstance::kIsReference | CPPInstance::kIsArray))) {
    PyErr_Format(PyExc_TypeError, "%s object does not support indexing",
                 Py_TYPE(self)->tp_name);
    return nullptr;
  }

  if (idx < 0) {
    // this is debatable, and probably should not care, but the use case is
    // pretty circumscribed anyway, so might as well keep the functionality
    // simple
    PyErr_SetString(PyExc_IndexError,
                    "negative indices not supported for array of structs");
    return nullptr;
  }

  if (self->fFlags & CPPInstance::kIsArray) {
    Py_ssize_t maxidx = ARRAY_SIZE(self);
    if (0 <= maxidx && maxidx <= idx) {
      PyErr_SetString(PyExc_IndexError, "index out of range");
      return nullptr;
    }
  }

  unsigned flags = 0;
  size_t sz = sizeof(void*);
  if (self->fFlags & CPPInstance::kIsPtrPtr) {
    flags = CPPInstance::kIsReference;
  } else {
    sz = interop::SizeOf(((CPPClass*)Py_TYPE(self))->fCppType);
  }

  uintptr_t address =
      (uintptr_t)(flags ? self->GetObjectRaw() : self->GetObject());
  void* indexed_obj = (void*)(address + (uintptr_t)(idx * sz));

  return BindCppObjectNoCast(indexed_obj, ((CPPClass*)Py_TYPE(self))->fCppType,
                             flags);
}

//- sequence methods --------------------------------------------------------
static PySequenceMethods op_as_sequence = {
    0,                     // sq_length
    0,                     // sq_concat
    0,                     // sq_repeat
    (ssizeargfunc)op_item, // sq_item
    0,                     // sq_slice
    0,                     // sq_ass_item
    0,                     // sq_ass_slice
    0,                     // sq_contains
    0,                     // sq_inplace_concat
    0,                     // sq_inplace_repeat
};

PyCFunction& CPPInstance::ReduceMethod() {
  static PyCFunction reducer = nullptr;
  return reducer;
}

PyObject* op_reduce(PyObject* self, PyObject* args) {
  auto& reducer = CPPInstance::ReduceMethod();
  if (!reducer) {
    PyErr_SetString(PyExc_NotImplementedError, "");
    return nullptr;
  }
  return reducer(self, args);
}

//----------------------------------------------------------------------------
static PyMethodDef op_methods[] = {
    {"__destruct__", (PyCFunction)op_destruct, METH_NOARGS,
     "call the C++ destructor"},
    {"__dispatch__", (PyCFunction)op_dispatch, METH_VARARGS,
     "dispatch to selected overload"},
    {"__smartptr__", (PyCFunction)op_get_smartptr, METH_NOARGS,
     "get associated smart pointer, if any"},
    {"__reduce__", (PyCFunction)op_reduce, METH_NOARGS,
     "reduce method for serialization"},
    {"__reshape__", (PyCFunction)op_reshape, METH_O,
     "cast pointer to 1D array type"},
    {nullptr, nullptr, 0, nullptr}};

//= cpyrt object proxy construction/destruction ===========================
static CPPInstance* op_new(PyTypeObject* subtype, PyObject*, PyObject*) {
  // Create a new object proxy (holder only).
  CPPInstance* pyobj = (CPPInstance*)subtype->tp_alloc(subtype, 0);
  pyobj->fObject = nullptr;
  pyobj->fFlags = CPPInstance::kNoWrapConv;

  return pyobj;
}

//----------------------------------------------------------------------------
static void op_dealloc(CPPInstance* pyobj) {
  // Remove (Python-side) memory held by the object proxy.
  PyObject_GC_UnTrack((PyObject*)pyobj);
  op_dealloc_nofree(pyobj);
  PyObject_GC_Del((PyObject*)pyobj);
}

//----------------------------------------------------------------------------
static int op_clear(CPPInstance* pyobj) {
  // Garbage collector clear of held python member objects; this is a good time
  // to safely remove this object from the memory regulator.
  if (pyobj->fFlags & CPPInstance::kIsRegulated)
    MemoryRegulator::UnregisterPyObject(pyobj,
                                        (PyObject*)Py_TYPE((PyObject*)pyobj));

  return 0;
}

//----------------------------------------------------------------------------
static inline PyObject* eqneq_binop(CPPClass* klass, PyObject* self,
                                    PyObject* obj, int op) {
  using namespace Utility;

  // special case for C++11 style nullptr
  if (obj == gNullPtrObject) {
    void* rawcpp = ((CPPInstance*)self)->GetObjectRaw();
    switch (op) {
    case Py_EQ:
      if (rawcpp == nullptr)
        Py_RETURN_TRUE;
      Py_RETURN_FALSE;
    case Py_NE:
      if (rawcpp != nullptr)
        Py_RETURN_TRUE;
      Py_RETURN_FALSE;
    default:
      return nullptr; // not implemented
    }
  }

  if (!klass->fOperators)
    klass->fOperators = new PyOperators{};

  bool flipit = false;
  PyObject* binop =
      op == Py_EQ ? klass->fOperators->fEq : klass->fOperators->fNe;
  if (!binop) {
    binop = op == Py_EQ ? klass->fOperators->fNe : klass->fOperators->fEq;
    if (binop)
      flipit = true;
  }
  if (!binop) {
    // an operator== defined on a base class is proxied into the base's dict
    // only and cached on the base at its pythonization; consult the mro before
    // doing a (much more expensive, and possibly failing) lazy lookup: the base
    // class method is what C++ overload resolution would select anyway (e.g.
    // MSVC's STL iterators define operator== on the const_iterator base class
    // only)
    PyObject* mro = ((PyTypeObject*)klass)->tp_mro;
    for (Py_ssize_t i = 1; mro && i < PyTuple_GET_SIZE(mro); ++i) {
      PyObject* base = PyTuple_GET_ITEM(mro, i);
      // static types such as CPPInstance_Type pass CPPScope_Check (their
      // metatype is CPPScope_Type), but are plain PyTypeObjects without the
      // CPPScope layout; only heap types created through the metatype carry
      // fOperators, so reading it from anything else is out of bounds
      if (!CPPScope_Check(base) ||
          !PyType_HasFeature((PyTypeObject*)base, Py_TPFLAGS_HEAPTYPE) ||
          !((CPPClass*)base)->fOperators)
        continue;
      PyOperators* bops = ((CPPClass*)base)->fOperators;
      PyObject* bop = op == Py_EQ ? bops->fEq : bops->fNe;
      if (bop && bop != Py_None) {
        binop = bop;
        break;
      }
      bop = op == Py_EQ ? bops->fNe : bops->fEq;
      if (bop && bop != Py_None) {
        binop = bop;
        flipit = true;
        break;
      }
    }
    if (binop) {
      // cache on this class so the mro walk happens only once; a flipped
      // operator goes into the slot of the op it actually implements, which
      // is what the slot-based flip logic above expects on the next call
      Py_INCREF(binop);
      bool asEq = (op == Py_EQ) != flipit;
      if (asEq)
        klass->fOperators->fEq = binop;
      else
        klass->fOperators->fNe = binop;
    }
  }
  if (!binop) {
    const char* cppop = op == Py_EQ ? "==" : "!=";
    PyCallable* pyfunc = FindBinaryOperator(self, obj, cppop);
    if (pyfunc)
      binop = (PyObject*)CPPOverload_New(cppop, pyfunc);
    else {
      Py_INCREF(Py_None);
      binop = Py_None;
    }
    // sets the operator to Py_None if not found, indicating that search was
    // done
    if (op == Py_EQ)
      klass->fOperators->fEq = binop;
    else
      klass->fOperators->fNe = binop;
  }

  if (!binop || binop == Py_None)
    return nullptr;

  PyObject* args = PyTuple_New(1);
  Py_INCREF(obj);
  PyTuple_SET_ITEM(args, 0, obj);
  // since this overload is "ours", don't have to worry about rebinding
  ((CPPOverload*)binop)->fSelf = (CPPInstance*)self;
  PyObject* result = CPPOverload_Type.tp_call(binop, args, nullptr);
  ((CPPOverload*)binop)->fSelf = nullptr;
  Py_DECREF(args);

  if (!result) {
    PyErr_Clear();
    return nullptr;
  }

  // successful result, but may need to reverse the outcome
  if (!flipit)
    return result;

  int istrue = PyObject_IsTrue(result);
  Py_DECREF(result);
  if (istrue) {
    Py_RETURN_FALSE;
  }
  Py_RETURN_TRUE;
}

static inline void* cast_actual(void* obj) {
  void* address = ((CPPInstance*)obj)->GetObject();
  if (((CPPInstance*)obj)->fFlags & CPPInstance::kIsActual)
    return address;

  interop::TCppScope_t klass = ((CPPClass*)Py_TYPE((PyObject*)obj))->fCppType;
  interop::TCppScope_t clActual = interop::GetActualClass(klass, address);
  if (clActual && clActual != klass) {
    intptr_t offset = interop::GetBaseOffset(
        clActual, klass, address, -1 /* down-cast */, true /* report errors */);
    if (offset != -1)
      address = (void*)((intptr_t)address + offset);
  }

  return address;
}

#define CPYRT_ORDERED_OPERATOR_STUB(op, ometh, label)                          \
  if (!ometh) {                                                                \
    PyCallable* pyfunc =                                                       \
        Utility::FindBinaryOperator((PyObject*)self, other, #op);              \
    if (pyfunc)                                                                \
      ometh = (PyObject*)CPPOverload_New(#label, pyfunc);                      \
  }                                                                            \
  meth = ometh;

static PyObject* op_richcompare(CPPInstance* self, PyObject* other, int op) {
  // Rich set of comparison objects; currently supported:
  //   == : Py_EQ
  //   != : Py_NE
  //
  //   <  : Py_LT
  //   <= : Py_LE
  //   >  : Py_GT
  //   >= : Py_GE
  //

  // associative comparison operators
  if (op == Py_EQ || op == Py_NE) {
    // special case for None to compare True to a null-pointer
    if ((PyObject*)other == Py_None && !self->fObject) {
      const char* msg =
          "\nComparison of C++ nullptr objects with `None` is no longer "
          "supported."
          "\n\nPreviously, `None` was treated as equivalent to a null C++ "
          "pointer, "
          "but this led to confusing behavior where `x == None` could be True "
          "even though `x is None` was False."
          "\n\nTo test whether a C++ object is null or not, check its truth "
          "value instead:"
          "\n    if not x: ..."
          "\nor use `x is None` to explicitly check for Python None."
          "\n";

      PyErr_SetString(PyExc_TypeError, msg);
      return NULL; // stop execution, raise TypeError
    }

    // use C++-side operators if available
    PyObject* result =
        eqneq_binop((CPPClass*)Py_TYPE(self), (PyObject*)self, other, op);
    if (!result && CPPInstance_Check(other))
      result =
          eqneq_binop((CPPClass*)Py_TYPE(other), other, (PyObject*)self, op);
    if (result)
      return result;

    // default behavior: type + held pointer value defines identity; if both are
    // CPPInstance objects, perform an additional autocast if need be
    bool bIsEq = false;

    if ((Py_TYPE(self) == Py_TYPE(other) &&
         self->GetObject() == ((CPPInstance*)other)->GetObject())) {
      // direct match
      bIsEq = true;
    } else if (CPPInstance_Check(other)) {
      // try auto-cast match
      void* addr1 = cast_actual(self);
      void* addr2 = cast_actual(other);
      bIsEq = addr1 && addr2 && (addr1 == addr2);
    }

    if ((op == Py_EQ && bIsEq) || (op == Py_NE && !bIsEq))
      Py_RETURN_TRUE;

    Py_RETURN_FALSE;
  }

  // ordered comparison operators
  else if (op == Py_LT || op == Py_LE || op == Py_GT || op == Py_GE) {
    CPPClass* klass = (CPPClass*)Py_TYPE(self);
    if (!klass->fOperators)
      klass->fOperators = new Utility::PyOperators{};
    PyObject* meth = nullptr;

    switch (op) {
    case Py_LT:
      CPYRT_ORDERED_OPERATOR_STUB(<, klass->fOperators->fLt, __lt__)
      break;
    case Py_LE:
      CPYRT_ORDERED_OPERATOR_STUB(<=, klass->fOperators->fLe, __le__)
      break;
    case Py_GT:
      CPYRT_ORDERED_OPERATOR_STUB(>, klass->fOperators->fGt, __gt__)
      break;
    case Py_GE:
      CPYRT_ORDERED_OPERATOR_STUB(>=, klass->fOperators->fGe, __ge__)
      break;
    }

    if (!meth) {
      PyErr_SetString(PyExc_NotImplementedError, "");
      return nullptr;
    }

    return PyObject_CallFunctionObjArgs(meth, (PyObject*)self, other, nullptr);
  }

  Py_INCREF(Py_NotImplemented);
  return Py_NotImplemented;
}

//----------------------------------------------------------------------------
static PyObject* op_repr(CPPInstance* self) {
  // Build a representation string of the object proxy that shows the address
  // of the C++ object that is held, as well as its type.
  PyObject* pyclass = (PyObject*)Py_TYPE(self);
  if (CPPScope_Check(pyclass) &&
      (((CPPScope*)pyclass)->fFlags & CPPScope::kIsPython))
    return PyBaseObject_Type.tp_repr((PyObject*)self);
  PyObject* modname = PyObject_GetAttr(pyclass, PyStrings::gModule);

  interop::TCppScope_t klass = self->ObjectIsA();
  std::string clName = klass ? interop::GetFinalName(klass) : "<unknown>";
  if (self->fFlags & CPPInstance::kIsPtrPtr)
    clName.append("**");
  else if (self->fFlags & CPPInstance::kIsReference)
    clName.append("*");

  PyObject* repr = nullptr;
  if (self->IsSmart()) {
    std::string smartPtrName = interop::GetScopedFinalName(SMART_TYPE(self));
    repr = PyUnicode_FromFormat(
        const_cast<char*>("<%s.%s object at %p held by %s at %p>"),
        PyUnicode_AsUTF8(modname), clName.c_str(), self->GetObject(),
        smartPtrName.c_str(), self->GetObjectRaw());
  } else {
    repr = PyUnicode_FromFormat(const_cast<char*>("<%s.%s object at %p>"),
                                PyUnicode_AsUTF8(modname), clName.c_str(),
                                self->GetObject());
  }

  Py_DECREF(modname);
  return repr;
}

//----------------------------------------------------------------------------
static inline Py_hash_t cpyrt_PyLong_AsHash_t(PyObject* obj) {
  // Cannot use PyLong_AsSize_t here, as it cuts of at PY_SSIZE_T_MAX, which is
  // only half of the max of std::size_t returned by the hash.
  if (sizeof(unsigned long) >= sizeof(size_t))
    return (Py_hash_t)PyLong_AsUnsignedLong(obj);
  return (Py_hash_t)PyLong_AsUnsignedLongLong(obj);
}

static Py_hash_t op_hash(CPPInstance* self) {
  // Try to locate an std::hash for this type and use that if it exists
  CPPClass* klass = (CPPClass*)Py_TYPE(self);
  if (klass->fOperators && klass->fOperators->fHash) {
    Py_hash_t h = 0;
    PyObject* hashval = PyObject_CallFunctionObjArgs(klass->fOperators->fHash,
                                                     (PyObject*)self, nullptr);
    if (hashval) {
      h = cpyrt_PyLong_AsHash_t(hashval);
      Py_DECREF(hashval);
    }
    return h;
  }

  interop::TCppScope_t stdhash = interop::GetFullScope(
      "std::hash<" + interop::GetScopedFinalName(self->ObjectIsA()) + ">");
  if (stdhash) {
    PyObject* hashcls = CreateScopeProxy(stdhash);
    PyObject* dct = PyObject_GetAttr(hashcls, PyStrings::gDict);
    bool isValid = PyMapping_HasKeyString(dct, "__call__");
    Py_DECREF(dct);
    if (isValid) {
      PyObject* hashobj = PyObject_CallObject(hashcls, nullptr);
      if (!klass->fOperators)
        klass->fOperators = new Utility::PyOperators{};
      klass->fOperators->fHash = hashobj;
      Py_DECREF(hashcls);

      Py_hash_t h = 0;
      PyObject* hashval =
          PyObject_CallFunctionObjArgs(hashobj, (PyObject*)self, nullptr);
      if (hashval) {
        h = cpyrt_PyLong_AsHash_t(hashval);
        Py_DECREF(hashval);
      }
      return h;
    }
    Py_DECREF(hashcls);
  }

  // if not valid, simply reset the hash function so as to not kill performance
  ((PyTypeObject*)Py_TYPE(self))->tp_hash = PyBaseObject_Type.tp_hash;
  return PyBaseObject_Type.tp_hash((PyObject*)self);
}

//----------------------------------------------------------------------------
static PyObject* op_str_internal(PyObject* pyobj, PyObject* lshift,
                                 bool isBound) {
  static interop::TCppScope_t sOStringStreamID =
      interop::GetFullScope("std::ostringstream");
  std::ostringstream s;
  PyObject* pys = BindCppObjectNoCast(&s, sOStringStreamID);
  Py_INCREF(pys);
  // for py3 and later, a ref-count of 2 is okay to consider the object
  // temporary, but in this case, we can't lose our existing ostrinstring
  // (otherwise, we'd have to peel it out of the return value, if moves are used
  Py_INCREF(pys);

  PyObject* res;
  if (isBound)
    res = PyObject_CallFunctionObjArgs(lshift, pys, NULL);
  else
    res = PyObject_CallFunctionObjArgs(lshift, pys, pyobj, NULL);

  Py_DECREF(pys);
  Py_DECREF(pys);

  if (res) {
    Py_DECREF(res);
    return PyUnicode_FromString(s.str().c_str());
  }

  return nullptr;
}

static inline bool ScopeFlagCheck(CPPInstance* self, CPPScope::EFlags flag) {
  return ((CPPScope*)Py_TYPE((PyObject*)self))->fFlags & flag;
}

static inline void ScopeFlagSet(CPPInstance* self, CPPScope::EFlags flag) {
  ((CPPScope*)Py_TYPE((PyObject*)self))->fFlags |= flag;
}

static PyObject* op_str(CPPInstance* self) {
  // There are three possible options here:
  //   1. Available operator<< to convert through an ostringstream
  //   2. Cling's pretty printing
  //   3. Generic printing as done in op_repr
  //
  // Additionally, there may be a mapped __str__ from the C++ type defining
  // `operator char*` or `operator const char*`. Results are memoized for
  // performance reasons.

  // 0. Protect against trying to print a typed nullptr object through an
  // insertion operator
  if (!self->GetObject())
    return op_repr(self);

  // 1. Available operator<< to convert through an ostringstream
  if (!ScopeFlagCheck(self, CPPScope::kNoOSInsertion)) {
    for (PyObject* pyname : {PyStrings::gLShift, PyStrings::gLShiftC,
                             (PyObject*)0x01, (PyObject*)0x02}) {
      if (pyname == PyStrings::gLShift &&
          ScopeFlagCheck(self, CPPScope::kGblOSInsertion))
        continue;

      else if (pyname == (PyObject*)0x01) {
        // normal lookup failed; attempt lazy install of global
        // operator<<(ostream&, type&)
        std::string rcname = Utility::ClassName((PyObject*)self);
        interop::TCppScope_t rnsID =
            interop::GetScope(TypeManip::extract_namespace(rcname));
        PyCallable* pyfunc =
            Utility::FindBinaryOperator("std::ostream", rcname, "<<", rnsID);
        if (!pyfunc)
          continue;

        Utility::AddToClass((PyObject*)Py_TYPE((PyObject*)self), "__lshiftc__",
                            pyfunc);

        pyname = PyStrings::gLShiftC;
        ScopeFlagSet(self, CPPScope::kGblOSInsertion);

      } else if (pyname == (PyObject*)0x02) {
        // TODO: the only reason this still exists, is b/c friend functions are
        // otherwise not found
        // TODO: ToString() still leaks ...
        const std::string& pretty =
            compat::ObjToString(self->ObjectIsA(), self->GetObject());
        if (!pretty.empty())
          return PyUnicode_FromString(pretty.c_str());
        continue;
      }

      PyObject* lshift = PyObject_GetAttr(
          pyname == PyStrings::gLShift ? (PyObject*)self
                                       : (PyObject*)Py_TYPE((PyObject*)self),
          pyname);

      if (lshift) {
        PyObject* result = op_str_internal((PyObject*)self, lshift,
                                           pyname == PyStrings::gLShift);
        Py_DECREF(lshift);
        if (result)
          return result;
      }

      PyErr_Clear();
    }

    // failed ostream printing; don't try again
    ScopeFlagSet(self, CPPScope::kNoOSInsertion);
  }

  // 2. Cling's pretty printing (not done through backend for performance
  // reasons)
  if (!ScopeFlagCheck(self, CPPScope::kNoPrettyPrint)) {
    PyObject* printValue = compat::GetClingPrintValue();

    if (printValue) {
      // as printValue only works well for templates taking pointer arguments,
      // we'll have to force the issue by working with a by-ptr object
      interop::TCppObject_t cppobj = self->GetObjectRaw();
      PyObject* byref = (PyObject*)self;
      if (!(self->fFlags & CPPInstance::kIsReference)) {
        byref = BindCppObjectNoCast(
            (interop::TCppObject_t)&cppobj, self->ObjectIsA(),
            CPPInstance::kIsReference | CPPInstance::kNoMemReg);
      } else {
        Py_INCREF(byref);
      }

      // explicit template lookup
      PyObject* clName =
          PyUnicode_FromString(Utility::ClassName((PyObject*)self).c_str());
      PyObject* OL = PyObject_GetItem(printValue, clName);
      Py_DECREF(clName);

      PyObject* pretty =
          OL ? PyObject_CallFunctionObjArgs(OL, byref, nullptr) : nullptr;
      Py_XDECREF(OL);
      Py_DECREF(byref);

      PyObject* result = nullptr;
      if (pretty) {
        // the std::string executor may return a Python string
        std::string pv;
        if (PyUnicode_Check(pretty)) {
          if (const char* s = PyUnicode_AsUTF8(pretty))
            pv = s;
          else
            PyErr_Clear();
        } else if (CPPInstance_Check(pretty) &&
                   ((CPPInstance*)pretty)->GetObject()) {
          pv = *(std::string*)((CPPInstance*)pretty)->GetObject();
        }
        // an address or the generic fallback means no usable pretty printer
        if (!pv.empty() && pv.find("@0x") == std::string::npos &&
            pv != "{not representable}")
          result = PyUnicode_FromString(pv.c_str());
        Py_DECREF(pretty);
        if (result)
          return result;
      }

      PyErr_Clear();
    }

    // if not available/specialized, don't try again
    ScopeFlagSet(self, CPPScope::kNoPrettyPrint);
  }

  // 3. Generic printing as done in op_repr
  return op_repr(self);
}

//-----------------------------------------------------------------------------
static PyObject* op_getownership(CPPInstance* pyobj, void*) {
  return PyBool_FromLong((long)(pyobj->fFlags & CPPInstance::kIsOwner));
}

//-----------------------------------------------------------------------------
static int op_setownership(CPPInstance* pyobj, PyObject* value, void*) {
  // Set the ownership (True is python-owns) for the given object.
  long shouldown = PyLong_AsLong(value);
  if (shouldown == -1 && PyErr_Occurred()) {
    PyErr_SetString(PyExc_ValueError,
                    "__python_owns__ should be either True or False");
    return -1;
  }

  (bool)shouldown ? pyobj->PythonOwns() : pyobj->CppOwns();

  return 0;
}

// Added for testing purposes
//-----------------------------------------------------------------------------
static PyObject* op_get_array_alloc(CPPInstance* pyobj, void*) {
  return PyBool_FromLong((long)(pyobj->fFlags & CPPInstance::kIsArrayAlloc));
}
//-----------------------------------------------------------------------------
static PyObject* op_get_no_construct(CPPInstance* pyobj, void*) {
  return PyBool_FromLong((long)(pyobj->fFlags & CPPInstance::kIsNoConstruct));
}
//-----------------------------------------------------------------------------
static PyObject* op_get_malloc(CPPInstance* pyobj, void*) {
  return PyBool_FromLong((long)(pyobj->fFlags & CPPInstance::kIsMalloc));
}
//-----------------------------------------------------------------------------
static PyGetSetDef op_getset[] = {
    {"__python_owns__", (getter)op_getownership, (setter)op_setownership,
     "If true, python manages the life time of this object", nullptr},
    {"__is_array_alloc__", (getter)op_get_array_alloc, nullptr,
     "If true, the object was allocated with new[]/operator new[]", nullptr},
    {"__is_no_construct__", (getter)op_get_no_construct, nullptr,
     "If true, the memory is raw: no constructor was run", nullptr},
    {"__is_malloc__", (getter)op_get_malloc, nullptr,
     "If true, the object was allocated with malloc", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};

//= cpyrt type number stubs to allow dynamic overrides =====================
#define CPYRT_STUB_BODY(name, op)                                              \
  bool previously_resolved_overload = (bool)meth;                              \
  if (!meth) {                                                                 \
    PyErr_Clear();                                                             \
    PyCallable* pyfunc = Utility::FindBinaryOperator(left, right, #op);        \
    if (pyfunc)                                                                \
      meth = (PyObject*)CPPOverload_New(#name, pyfunc);                        \
    else {                                                                     \
      PyErr_SetString(PyExc_NotImplementedError, "");                          \
      return nullptr;                                                          \
    }                                                                          \
  }                                                                            \
  PyObject* res = PyObject_CallFunctionObjArgs(meth, cppobj, other, nullptr);  \
  if (!res && previously_resolved_overload) {                                  \
    /* try again, in case (left, right) are different types than before */     \
    PyErr_Clear();                                                             \
    PyCallable* pyfunc = Utility::FindBinaryOperator(left, right, #op);        \
    if (pyfunc)                                                                \
      ((CPPOverload*&)meth)->AdoptMethod(pyfunc);                              \
    else {                                                                     \
      PyErr_SetString(PyExc_NotImplementedError, "");                          \
      return nullptr;                                                          \
    }                                                                          \
    /* use same overload with newly added function */                          \
    res = PyObject_CallFunctionObjArgs(meth, cppobj, other, nullptr);          \
  }                                                                            \
  return res;

#define CPYRT_OPERATOR_STUB(name, op, ometh)                                   \
  static PyObject* op_##name##_stub(PyObject* left, PyObject* right) {         \
    /* placeholder to lazily install and forward to 'ometh' if available */    \
    CPPClass* klass = (CPPClass*)Py_TYPE(left);                                \
    if (!klass->fOperators)                                                    \
      klass->fOperators = new Utility::PyOperators{};                          \
    PyObject*& meth = ometh;                                                   \
    PyObject *cppobj = left, *other = right;                                   \
    CPYRT_STUB_BODY(name, op)                                                  \
  }

#define CPYRT_ASSOCIATIVE_OPERATOR_STUB(name, op, lmeth, rmeth)                \
  static PyObject* op_##name##_stub(PyObject* left, PyObject* right) {         \
    /* placeholder to lazily install and forward do '(l/r)meth' if available   \
     */                                                                        \
    CPPClass* klass;                                                           \
    PyObject** pmeth;                                                          \
    PyObject *cppobj, *other;                                                  \
    if (CPPInstance_Check(left)) {                                             \
      klass = (CPPClass*)Py_TYPE(left);                                        \
      if (!klass->fOperators)                                                  \
        klass->fOperators = new Utility::PyOperators{};                        \
      pmeth = &lmeth;                                                          \
      cppobj = left;                                                           \
      other = right;                                                           \
    } else if (CPPInstance_Check(right)) {                                     \
      klass = (CPPClass*)Py_TYPE(right);                                       \
      if (!klass->fOperators)                                                  \
        klass->fOperators = new Utility::PyOperators{};                        \
      pmeth = &rmeth;                                                          \
      cppobj = right;                                                          \
      other = left;                                                            \
    } else {                                                                   \
      PyErr_SetString(PyExc_NotImplementedError, "");                          \
      return nullptr;                                                          \
    }                                                                          \
    PyObject*& meth = *pmeth;                                                  \
    CPYRT_STUB_BODY(name, op)                                                  \
  }

#define CPYRT_UNARY_OPERATOR(name, op, label)                                  \
  static PyObject* op_##name##_stub(PyObject* pyobj) {                         \
    /* placeholder to lazily install unary operators */                        \
    PyCallable* pyfunc =                                                       \
        Utility::FindUnaryOperator((PyObject*)Py_TYPE(pyobj), #op);            \
    if (pyfunc &&                                                              \
        Utility::AddToClass((PyObject*)Py_TYPE(pyobj), #label, pyfunc))        \
      return PyObject_CallMethod(pyobj, #label, nullptr);                      \
    PyErr_SetString(PyExc_NotImplementedError, "");                            \
    return nullptr;                                                            \
  }

// clang-format off
CPYRT_ASSOCIATIVE_OPERATOR_STUB(add, +, klass->fOperators->fLAdd, klass->fOperators->fRAdd)
CPYRT_OPERATOR_STUB(            sub, -, klass->fOperators->fSub)
CPYRT_ASSOCIATIVE_OPERATOR_STUB(mul, *, klass->fOperators->fLMul, klass->fOperators->fRMul)
CPYRT_OPERATOR_STUB(            div, /, klass->fOperators->fDiv)
CPYRT_UNARY_OPERATOR(neg,    -, __neg__)
CPYRT_UNARY_OPERATOR(pos,    +, __pos__)
CPYRT_UNARY_OPERATOR(invert, ~, __invert__)
// clang-format on

//-----------------------------------------------------------------------------
static PyNumberMethods op_as_number = {
    (binaryfunc)op_add_stub,   // nb_add
    (binaryfunc)op_sub_stub,   // nb_subtract
    (binaryfunc)op_mul_stub,   // nb_multiply
    0,                         // nb_remainder
    0,                         // nb_divmod
    0,                         // nb_power
    (unaryfunc)op_neg_stub,    // nb_negative
    (unaryfunc)op_pos_stub,    // nb_positive
    0,                         // nb_absolute
    (inquiry)op_nonzero,       // nb_bool (nb_nonzero in p2)
    (unaryfunc)op_invert_stub, // nb_invert
    0,                         // nb_lshift
    0,                         // nb_rshift
    0,                         // nb_and
    0,                         // nb_xor
    0,                         // nb_or
    0,                         // nb_int
    0,                         // nb_long (nb_reserved in p3)
    0,                         // nb_float
    0,                         // nb_inplace_add
    0,                         // nb_inplace_subtract
    0,                         // nb_inplace_multiply
    0,                         // nb_inplace_remainder
    0,                         // nb_inplace_power
    0,                         // nb_inplace_lshift
    0,                         // nb_inplace_rshift
    0,                         // nb_inplace_and
    0,                         // nb_inplace_xor
    0,                         // nb_inplace_or
    0,                         // nb_floor_divide
    (binaryfunc)op_div_stub,   // nb_true_divide
    0,                         // nb_inplace_floor_divide
    0,                         // nb_inplace_true_divide
    0,                         // nb_index
    0,                         // nb_matrix_multiply
    0                          // nb_inplace_matrix_multiply
};

//= cpyrt object proxy type ===============================================
PyTypeObject CPPInstance_Type = {
    PyVarObject_HEAD_INIT(&CPPScope_Type,
                          0) "cppjit.CPPInstance", // tp_name
    sizeof(CPPInstance),                           // tp_basicsize
    0,                                             // tp_itemsize
    (destructor)op_dealloc,                        // tp_dealloc
    0,                 // tp_vectorcall_offset / tp_print
    0,                 // tp_getattr
    0,                 // tp_setattr
    0,                 // tp_as_async / tp_compare
    (reprfunc)op_repr, // tp_repr
    &op_as_number,     // tp_as_number
    &op_as_sequence,   // tp_as_sequence
    0,                 // tp_as_mapping
    (hashfunc)op_hash, // tp_hash
    0,                 // tp_call
    (reprfunc)op_str,  // tp_str
    0,                 // tp_getattro
    0,                 // tp_setattro
    0,                 // tp_as_buffer
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC, // tp_flags
    "cppjit object proxy (internal)",                              // tp_doc
    (traverseproc)op_traverse,   // tp_traverse
    (inquiry)op_clear,           // tp_clear
    (richcmpfunc)op_richcompare, // tp_richcompare
    0,                           // tp_weaklistoffset
    0,                           // tp_iter
    0,                           // tp_iternext
    op_methods,                  // tp_methods
    0,                           // tp_members
    op_getset,                   // tp_getset
    0,                           // tp_base
    0,                           // tp_dict
    0,                           // tp_descr_get
    0,                           // tp_descr_set
    0,                           // tp_dictoffset
    0,                           // tp_init
    0,                           // tp_alloc
    (newfunc)op_new,             // tp_new
    0,                           // tp_free
    0,                           // tp_is_gc
    0,                           // tp_bases
    0,                           // tp_mro
    0,                           // tp_cache
    0,                           // tp_subclasses
    0,                           // tp_weaklist
    0,                           // tp_del
    0,                           // tp_version_tag
    0,                           // tp_finalize
    0                            // tp_vectorcall
    CPYRT_PYTYPE_TAIL};

} // namespace cppjit::cpyrt
