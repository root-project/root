// Check that rootcling annotates the forward declarations of DataA and DataB
// with their headers as given on the command line, whichever order they were
// given in (issue #24552). See CMakeLists.txt.

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Return the $clingAutoload$ annotations of the forward declaration of
// className in the dictionary source dictFile.
std::vector<std::string> GetAutoloadAnnotations(const std::string &dictFile, const std::string &className)
{
   std::vector<std::string> annotations;
   std::ifstream dict(dictFile);
   if (!dict) {
      std::cerr << "Cannot open " << dictFile << std::endl;
      return annotations;
   }
   const std::string tag = "$clingAutoload$";
   const std::string declEnd = " " + className + ";";
   std::string line;
   while (std::getline(dict, line)) {
      if (!line.empty() && line.back() == '\r')
         line.pop_back();
      if (line.find(tag) == std::string::npos || line.size() < declEnd.size() ||
          line.compare(line.size() - declEnd.size(), declEnd.size(), declEnd) != 0)
         continue;
      for (auto pos = line.find(tag); pos != std::string::npos; pos = line.find(tag, pos)) {
         pos += tag.size();
         annotations.push_back(line.substr(pos, line.find('"', pos) - pos));
      }
   }
   return annotations;
}

int checkAutoloadHeaderOrder()
{
   int errors = 0;
   for (const char *order : {"AB", "BA"}) {
      const std::string dictFile = std::string("autoloadHeaderOrder") + order + ".cxx";
      for (const char *className : {"DataA", "DataB"}) {
         const std::string expected = std::string("data/") + className + ".hpp";
         const auto annotations = GetAutoloadAnnotations(dictFile, className);
         if (annotations.size() != 1 || annotations[0] != expected) {
            std::cerr << dictFile << ": " << className << " should only be annotated with " << expected
                      << ", but is annotated with:";
            for (const auto &annotation : annotations)
               std::cerr << " " << annotation;
            std::cerr << std::endl;
            ++errors;
         }
      }
   }
   return errors;
}
