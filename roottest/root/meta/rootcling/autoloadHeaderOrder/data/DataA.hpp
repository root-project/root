#ifndef DataA_hpp
#define DataA_hpp

// Included relative to this file's directory, as in issue #24552.
#include "DataB.hpp"

struct DataA {
   int var = 0;
   DataB obj{};
};

#endif
