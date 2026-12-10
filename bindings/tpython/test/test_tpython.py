import subprocess
import sys
import unittest


class TPython(unittest.TestCase):
    """
    Testing features of TPython from Python, to see if they still work when the
    Python interpreter was not initialized by TPython on the C++ side.
    """

    def test_exec(self):
        """
        Test TPython::Exec.
        """
        import ROOT

        ROOT.gInterpreter.Declare(
            """

            // Test TPython::Exec from multiple threads.
            int testTPythonExec(int nIn)
            {
               std::any out;
               std::stringstream cmd;
               cmd << "_anyresult = ROOT.std.make_any['int'](" << nIn << ")";
               TPython::Exec(cmd.str().c_str(), &out);
               return std::any_cast<int>(out);
            }
        """
        )

        n_in = 100
        n_out = ROOT.testTPythonExec(n_in)
        self.assertEqual(n_out, n_in)

    def test_proxy_api(self):
        """
        Test the functions of TPython and TPyReturn that deal with proxies of
        C++ objects, for which TPython gets function pointers from cppjit.
        """
        import ROOT

        ROOT.gInterpreter.Declare(
            """
            extern "C" void Py_IncRef(PyObject *);

            std::intptr_t testTPyReturnAsVoidPtr(PyObject *obj)
            {
               Py_IncRef(obj); // the TPyReturn steals a reference
               return (std::intptr_t)(void *)TPyReturn{obj};
            }
        """
        )

        obj = ROOT.TNamed("name", "title")
        addr = ROOT.addressof(obj)

        self.assertTrue(ROOT.TPython.CPPInstance_Check(obj))
        self.assertFalse(ROOT.TPython.CPPInstance_Check(42))
        self.assertFalse(ROOT.TPython.CPPInstance_CheckExact(obj))

        self.assertTrue(ROOT.TPython.CPPOverload_Check(obj.GetName))
        self.assertTrue(ROOT.TPython.CPPOverload_CheckExact(obj.GetName))
        self.assertFalse(ROOT.TPython.CPPOverload_Check(obj))

        self.assertEqual(ROOT.addressof(ROOT.TPython.CPPInstance_AsVoidPtr(obj)), addr)

        other = ROOT.TPython.CPPInstance_FromVoidPtr(obj, "TNamed")
        self.assertIs(type(other), ROOT.TNamed)
        self.assertEqual(ROOT.addressof(other), addr)

        # The conversion of a TPyReturn to a C++ object gives up the ownership
        self.assertTrue(obj.__python_owns__)
        self.assertEqual(ROOT.testTPyReturnAsVoidPtr(obj), addr)
        self.assertFalse(obj.__python_owns__)
        ROOT.SetOwnership(obj, True)

        # Other Python objects are passed through
        self.assertEqual(ROOT.testTPyReturnAsVoidPtr(ROOT), id(ROOT))

    def test_proxy_api_pending_exception(self):
        """
        The first call of a function gets its pointer from cppjit, which has to
        work with a Python exception pending. Needs a process of its own.
        """
        code = """
import ROOT

ROOT.gInterpreter.Declare('''
extern "C" void PyErr_SetString(PyObject *, const char *);
extern "C" PyObject *PyErr_Occurred();
extern "C" void PyErr_Clear();
extern "C" PyObject *PyExc_ValueError;

int testFirstCallWithPendingException(PyObject *obj)
{
   PyErr_SetString(PyExc_ValueError, "pending");
   bool isInstance = TPython::CPPInstance_Check(obj);
   bool isPending = PyErr_Occurred();
   PyErr_Clear();
   return isInstance + 2 * isPending;
}
''')

obj = ROOT.TNamed()
# Initialize TPython, which can't be done with an exception pending
ROOT.TPython.CPPOverload_Check(obj)
assert ROOT.testFirstCallWithPendingException(obj) == 3
"""
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
