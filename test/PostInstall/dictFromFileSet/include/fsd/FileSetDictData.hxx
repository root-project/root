#ifndef FSD_FILESETDICTDATA
#define FSD_FILESETDICTDATA

#include <vector>

class FileSetDictData {
public:
   std::vector<double> fValues;

   double Sum() const;
};

#endif
