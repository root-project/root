// Check that the preprocessor definitions given with the ROOT_CLING_EXTRA_ARGS
// CMake variable reach both the runtime interpreter and rootcling, and that
// they are only defaults for rootcling.

#include "clingExtraArgs.h"

#include "TInterpreter.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>

namespace {

/// The macros that ROOT_CLING_EXTRA_ARGS defines (with their value, if given)
/// or undefines, in the order of the arguments: a later -D or -U wins.
std::map<std::string, std::optional<std::string>> GetExtraMacros(bool &any)
{
   std::map<std::string, std::optional<std::string>> macros;
   any = false;
   for (std::string arg : std::initializer_list<const char *>{R__CLING_EXTRA_ARGS}) {
      if (arg.size() < 3 || arg[0] != '-' || (arg[1] != 'D' && arg[1] != 'U'))
         continue;
      any = true;
      std::string name = arg.substr(2);
      std::optional<std::string> value;
      auto eq = name.find('=');
      if (eq != std::string::npos) {
         value = name.substr(eq + 1);
         name.resize(eq);
      }
      // -DNAME defines NAME as 1.
      macros[name] = arg[1] == 'D' ? std::optional<std::string>(value.value_or("1")) : std::nullopt;
   }
   return macros;
}

/// Code that fails to compile unless the macros are (un)defined as expected.
std::string GetCheckCode(const std::map<std::string, std::optional<std::string>> &macros)
{
   std::string code = "#include <string_view>\n"
                      "#define TCLINGEXTRAARGS_STR_(x) #x\n"
                      "#define TCLINGEXTRAARGS_STR(x) TCLINGEXTRAARGS_STR_(x)\n";
   for (auto &[name, value] : macros) {
      if (!value) {
         code += "#ifdef " + name + "\n#error \"" + name + " should not be defined\"\n#endif\n";
         continue;
      }
      code += "#ifndef " + name + "\n#error \"" + name + " is not defined\"\n#else\n";
      code += "static_assert(std::string_view(TCLINGEXTRAARGS_STR(" + name + ")) == std::string_view(R\"tcea(" +
              *value + ")tcea\"), \"" + name + " has the wrong value\");\n#endif\n";
   }
   return code;
}

void WriteFile(const std::string &name, const std::string &content)
{
   std::ofstream file(name);
   file << content;
}

/// Write the header `<name>.h` with the given code and a class `<name>`, and
/// generate a dictionary for the class with rootcling.
int RunRootcling(const std::string &name, const std::string &code, const std::string &args)
{
   WriteFile(name + ".h", code + "struct " + name + " {};\n");
   WriteFile(name + "LinkDef.h", "#pragma link C++ class " + name + "+;\n");
   const std::string command = std::string("\"") + ROOTCLING_EXECUTABLE + "\" -f G__" + name + ".cxx " + args + " " +
                               name + ".h " + name + "LinkDef.h";
   return std::system(command.c_str());
}

} // namespace

TEST(TClingExtraArgs, Interpreter)
{
   bool any = false;
   auto macros = GetExtraMacros(any);
   if (!any)
      GTEST_SKIP() << "ROOT_CLING_EXTRA_ARGS has no -D or -U";
   EXPECT_TRUE(gInterpreter->Declare(GetCheckCode(macros).c_str()));
}

TEST(TClingExtraArgs, Rootcling)
{
   bool any = false;
   auto macros = GetExtraMacros(any);
   if (!any)
      GTEST_SKIP() << "ROOT_CLING_EXTRA_ARGS has no -D or -U";
   EXPECT_EQ(RunRootcling("TClingExtraArgsCheck", GetCheckCode(macros), ""), 0);
}

// The arguments given to rootcling take precedence over ROOT_CLING_EXTRA_ARGS.
TEST(TClingExtraArgs, RootclingPrecedence)
{
   bool any = false;
   auto macros = GetExtraMacros(any);
   auto defined = macros.begin();
   while (defined != macros.end() && !defined->second)
      ++defined;
   if (defined == macros.end())
      GTEST_SKIP() << "ROOT_CLING_EXTRA_ARGS defines no macro";
   const std::string &name = defined->first;
   const std::string code = "#ifdef " + name + "\n#error \"-U" + name + " was overridden\"\n#endif\n";
   EXPECT_EQ(RunRootcling("TClingExtraArgsPrecedence", code, "-U" + name), 0);
}
