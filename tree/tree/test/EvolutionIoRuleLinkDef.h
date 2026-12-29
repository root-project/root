#ifdef __ROOTCLING__

#pragma link C++ class EvolutionItem+;
#pragma link C++ class std::vector<EvolutionItem>+;
#pragma link C++ class EvolutionHolder+;

#pragma read sourceClass = "EvolutionItem" source = "float fPy; float fPz;" version = "[2]" targetClass = \
   "EvolutionItem" target = "fCombined" code = "{ fCombined = onfile.fPy * 100 + onfile.fPz; }"

#endif
