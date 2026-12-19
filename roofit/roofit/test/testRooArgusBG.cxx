#include "RooAbsReal.h"
#include "RooArgusBG.h"
#include "RooNumIntConfig.h"
#include "RooRealVar.h"

#include <gtest/gtest.h>

TEST(RooArgusBG, IntegralZeroSlope)
{
   struct Range {
      const char *name;
      double min;
      double max;
   };
   const Range ranges[] = {
      {"interiorRange", 2., 6.},
      {"lowerEndpointRange", 0., 6.},
      {"nearCutoffRange", 6., 9.},
   };

   RooRealVar m("m", "m", 5., 0., 12.);
   RooRealVar m0("m0", "m0", 10.);
   RooRealVar c("c", "c", 0.);
   RooRealVar p("p", "p", 0.5);
   m0.setConstant(true);
   c.setConstant(true);
   p.setConstant(true);

   RooArgusBG argus("argus", "argus", m, m0, c, p);
   RooArgusBG argusNumInt(argus);

   RooNumIntConfig intConfig(*RooAbsReal::defaultIntegratorConfig());
   intConfig.setEpsAbs(1.E-15);
   intConfig.setEpsRel(1.E-12);
   intConfig.getConfigSection("RooIntegrator1D").setRealValue("maxSteps", 100);
   argusNumInt.setIntegratorConfig(intConfig);
   argusNumInt.forceNumInt(true);

   for (const auto &range : ranges) {
      m.setRange(range.name, range.min, range.max);

      auto integral = argus.createIntegral(m, range.name);
      auto numInt = argusNumInt.createIntegral(m, range.name);

      ASSERT_TRUE(integral) << range.name;
      ASSERT_TRUE(numInt) << range.name;

      const double numericalValue = numInt->getVal();
      ASSERT_GT(numericalValue, 0.) << range.name;

      EXPECT_NEAR(integral->getVal(), numericalValue, 1.E-10 * numericalValue)
         << "Analytical and forced numerical integrals disagree for c=0 and p=0.5 in " << range.name;
   }
}
