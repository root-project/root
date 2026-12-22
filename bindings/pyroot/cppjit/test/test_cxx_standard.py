import os
import subprocess
import sys


def run(code):
    # the interpreter is per process, so each case needs a fresh one
    env = dict(os.environ)
    env.pop("CPPINTEROP_EXTRA_INTERPRETER_ARGS", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


class TestCXXSTANDARD:
    def test01_default(self):
        run("import cppjit; assert cppjit.macro('__cplusplus') == 201703")

    def test02_set_before_first_use(self):
        run(
            "import cppjit\n"
            "assert not cppjit._initialized\n"
            "cppjit.set_cxx_standard(20)\n"
            "from cppjit.gbl import std\n"
            "assert cppjit.macro('__cplusplus') == 202002\n"
        )

    def test03_set_after_first_use(self):
        run(
            "import cppjit, pytest\n"
            "cppjit.cppdef('int x = 1;')\n"
            "with pytest.raises(RuntimeError):\n"
            "    cppjit.set_cxx_standard(20)\n"
        )
