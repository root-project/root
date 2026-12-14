// Author: the ROOT team, CERN

/*************************************************************************
 * Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "CppJitAPI.h"

void *ROOT::Internal::CppJitAPI::ImportCapsule(const char *name)
{
   // The caller may have a Python exception pending: the import would fail
   // with it set, and it must still be there afterwards.
#if PY_VERSION_HEX >= 0x030c0000
   PyObject *pending = PyErr_GetRaisedException();
#else
   PyObject *type, *value, *traceback;
   PyErr_Fetch(&type, &value, &traceback);
#endif

   void *ptr = PyCapsule_Import(name, 0);
   if (!ptr)
      PyErr_Print();

#if PY_VERSION_HEX >= 0x030c0000
   PyErr_SetRaisedException(pending);
#else
   PyErr_Restore(type, value, traceback);
#endif

   return ptr;
}
