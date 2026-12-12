#include "fsd/FileSetDictData.hxx"

double FileSetDictData::Sum() const
{
   double sum = 0.;
   for (auto v : fValues)
      sum += v;
   return sum;
}
