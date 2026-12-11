// Author: the ROOT team, CERN

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_TPython_CppJitAPI
#define ROOT_TPython_CppJitAPI

#include <Python.h>

#include <ROOT/RConfig.hxx>

#include <atomic>

/// The cppjit functions that TPython uses on proxy objects.
///
/// TPython doesn't link against cppjit. It gets the function pointers from the
/// PyCapsules in `cppjit.libcppjit.capi`. The signatures have to match the ones
/// in `CreateCAPI()` of cppjit.
namespace ROOT::Internal::CppJitAPI {

/// Get the pointer held by the PyCapsule `name`, which is the full path to it
/// including the module. On failure, prints the Python error and returns
/// nullptr. The caller holds the GIL.
void *ImportCapsule(const char *name);

/// Calls a function through the pointer in a PyCapsule. The pointer is fetched
/// on the first call, so later calls cost as much as calling a linked library.
/// The caller holds the GIL.
template <typename Signature>
class Function;

template <typename Ret, typename... Args>
class Function<Ret(Args...)> {
public:
   constexpr explicit Function(const char *capsuleName) : fCapsuleName{capsuleName} {}

   /// Returns `Ret()` if the function could not be found.
   Ret operator()(Args... args)
   {
      auto *func = fFunc.load(std::memory_order_relaxed);
      if (R__unlikely(!func)) {
         // No lock needed: concurrent first calls all store the same pointer.
         func = reinterpret_cast<Ret (*)(Args...)>(ImportCapsule(fCapsuleName));
         if (!func)
            return Ret();
         fFunc.store(func, std::memory_order_relaxed);
      }
      return func(args...);
   }

private:
   const char *fCapsuleName;
   std::atomic<Ret (*)(Args...)> fFunc{nullptr};
};

inline Function<bool(PyObject *)> Instance_Check{"cppjit.libcppjit.capi.Instance_Check"};
inline Function<bool(PyObject *)> Instance_CheckExact{"cppjit.libcppjit.capi.Instance_CheckExact"};
inline Function<bool(PyObject *)> Overload_Check{"cppjit.libcppjit.capi.Overload_Check"};
inline Function<bool(PyObject *)> Overload_CheckExact{"cppjit.libcppjit.capi.Overload_CheckExact"};
inline Function<void *(PyObject *)> Instance_AsVoidPtr{"cppjit.libcppjit.capi.Instance_AsVoidPtr"};
inline Function<PyObject *(void *addr, const char *classname, int python_owns)> Instance_FromVoidPtr{
   "cppjit.libcppjit.capi.Instance_FromVoidPtr"};
inline Function<void(PyObject *)> Instance_SetCppOwns{"cppjit.libcppjit.capi.Instance_SetCppOwns"};

} // namespace ROOT::Internal::CppJitAPI

#endif // ROOT_TPython_CppJitAPI
