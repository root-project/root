// @(#)root/minuit2:$Id$
// Authors: M. Winkler, F. James, L. Moneta, A. Zsenei, E.G.P. Bos   2003-2017

/**********************************************************************
 *                                                                    *
 * Copyright (c) 2005 LCG ROOT Math team,  CERN/PH-SFT                *
 *                                                                    *
 **********************************************************************/

#include "Minuit2/MnParameterTransformation.h"

#include "Minuit2/MnMachinePrecision.h"

#include <cmath>

namespace ROOT {

namespace Minuit2 {

namespace {

// In the outer 1% of the interval, forming 1 - |sin(u)| can lose
// more than two decimal digits. Use the same switch in both directions.
constexpr double kSinSwitch = 0.98;

long double ExternalDistanceFromLimit(long double internal)
{
   // Rationalize sqrt(internal^2 + 1) - 1 to keep small distances to the limit.
   return internal * (internal / (std::sqrt(internal * internal + 1.) + 1.));
}

long double InternalDistanceSquared(long double distance)
{
   // Expand (distance + 1)^2 - 1 before rounding away small distances.
   const long double squared = distance * (distance + 2.);
   // Normalize -0 before sqrt so DExt2Int divides by positive zero.
   return (squared == 0. && std::signbit(squared)) ? 0. : squared;
}

} // namespace

long double SinParameterTransformation::Int2ext(long double Value, long double Upper, long double Lower) const
{
   // transformation from  to internal (unlimited) to external values (limited by Lower/Upper )
   const long double sine = std::sin(Value);
   if (std::fabs(sine) < kSinSwitch)
      return Lower + 0.5 * (Upper - Lower) * (sine + 1.);
   // Use 1 - |sin(x)| = cos^2(x) / (1 + |sin(x)|) to keep small distances to the nearer limit.
   const long double cosine = std::cos(Value);
   const long double distance = 0.5 * (Upper - Lower) * cosine * cosine / (1. + std::fabs(sine));
   return sine < 0. ? Lower + distance : Upper - distance;
}

long double SinParameterTransformation::Ext2int(long double Value, long double Upper, long double Lower,
                                                const MnMachinePrecision &prec) const
{
   // transformation from external (limited by Lower/Upper )  to internal (unlimited) values given the lower/upper
   // limits

   long double piby2 = 2. * std::atan(1.);
   long double distnn = 8. * std::sqrt(prec.Eps2());
   long double vlimhi = piby2 - distnn;
   long double vlimlo = -piby2 + distnn;

   // The derivative of the transformation vanishes at the limits. Only there, return a point slightly inside.
   if (Value <= Lower)
      return vlimlo;
   if (Value >= Upper)
      return vlimhi;

   const long double range = Upper - Lower;
   const long double yy = 2. * (Value - Lower) / range - 1.;
   if (std::fabs(yy) < kSinSwitch)
      return std::asin(yy);
   // Use asin(1 - 2 d) = pi/2 - 2 asin(sqrt(d)) to keep small distances d to the limit.
   return yy < 0. ? 2. * std::asin(std::sqrt((Value - Lower) / range)) - piby2
                  : piby2 - 2. * std::asin(std::sqrt((Upper - Value) / range));
}

long double SinParameterTransformation::DInt2Ext(long double Value, long double Upper, long double Lower) const
{
   // return the derivative of the transformation d Ext/ d Int
   return 0.5 * ((Upper - Lower) * std::cos(Value));
}

long double SinParameterTransformation::D2Int2Ext(long double Value, long double Upper, long double Lower) const
{
   // return the second derivative of the transformation d^2 Ext/ d Int^2
   return -0.5 * ((Upper - Lower) * std::sin(Value));
}

long double SinParameterTransformation::DExt2Int(long double Value, long double Upper, long double Lower) const
{
   // return the derivative of the transformation d Int/ d Ext
   return 1. / std::sqrt((Value - Lower) * (Upper - Value));
}

long double SqrtLowParameterTransformation::Int2ext(long double value, long double lower) const
{
   /// internal to external transformation
   return lower + ExternalDistanceFromLimit(value);
}

long double
SqrtLowParameterTransformation::Ext2int(long double value, long double lower, const MnMachinePrecision &) const
{
   // external to internal transformation
   const long double squared = InternalDistanceSquared(value - lower);
   return squared <= 0. ? 0. : std::sqrt(squared);
}

long double SqrtLowParameterTransformation::DInt2Ext(long double value, long double) const
{
   // derivative of internal to external transformation   :  d (Int2Ext) / d Int
   long double val = value / (std::sqrt(value * value + 1.));
   return val;
}

long double SqrtLowParameterTransformation::D2Int2Ext(long double value, long double) const
{
   // second derivative of internal to external transformation : d^2 (Int2Ext) / d Int^2
   long double val = std::pow(value * value + 1., -1.5);
   return val;
}

long double SqrtLowParameterTransformation::DExt2Int(long double value, long double lower) const
{
   // derivative of internal to external transformation   :  d (Ext2Int) / d Ext
   const long double distance = value - lower;
   return (distance + 1.) / std::sqrt(InternalDistanceSquared(distance));
}

long double SqrtUpParameterTransformation::Int2ext(long double value, long double upper) const
{
   // internal to external transformation
   return upper - ExternalDistanceFromLimit(value);
}

long double
SqrtUpParameterTransformation::Ext2int(long double value, long double upper, const MnMachinePrecision &) const
{
   // external to internal transformation
   const long double squared = InternalDistanceSquared(upper - value);
   return squared <= 0. ? 0. : std::sqrt(squared);
}

long double SqrtUpParameterTransformation::DInt2Ext(long double value, long double) const
{
   // derivative of internal to external transformation :  d (Int2Ext ) / d Int
   long double val = -value / (std::sqrt(value * value + 1.));
   return val;
}

long double SqrtUpParameterTransformation::D2Int2Ext(long double value, long double) const
{
   // second derivative of internal to external transformation : d^2 (Int2Ext) / d Int^2
   long double val = -std::pow(value * value + 1., -1.5);
   return val;
}

long double SqrtUpParameterTransformation::DExt2Int(long double value, long double upper) const
{
   // derivative of internal to external transformation :  d (Ext2Int ) / d Ext
   const long double distance = upper - value;
   return -(distance + 1.) / std::sqrt(InternalDistanceSquared(distance));
}

} // namespace Minuit2

} // namespace ROOT
