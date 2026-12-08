/*
 * Project: RooFit
 * Authors:
 *   PB, Patrick Bos, Netherlands eScience Center, p.bos@esciencecenter.nl
 *   IP, Inti Pelupessy, Netherlands eScience Center, i.pelupessy@esciencecenter.nl
 *   VC, Vince Croft, DIANA / NYU, vincent.croft@cern.ch
 *
 * Copyright (c) 2021, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#ifndef ROOT_ROOFIT_MultiProcess_tests_utils_h
#define ROOT_ROOFIT_MultiProcess_tests_utils_h

#include <sstream>

class Hex {
public:
   explicit Hex(double n) : number_(n) {}
   operator double() const { return number_; }
   bool operator==(const Hex &other) { return double(*this) == double(other); }

private:
   double number_;
};

inline ::std::ostream &operator<<(::std::ostream &os, const Hex &hex)
{
   return os << std::hexfloat << double(hex) << std::defaultfloat; // whatever needed to print bar to os
}

#endif // ROOT_ROOFIT_MultiProcess_tests_utils_h
