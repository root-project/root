#include <RooFit/Evaluator.h>
#include <RooRealVar.h>
#include <RooSpHarmonic.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>

TEST(RooSpHarmonic, BatchMatchesScalar)
{
   RooRealVar x{"x", "", 0.2, -1., 1.};
   RooRealVar phi{"phi", "", 0., -3.2, 3.2};
   // Include the constant harmonic, both azimuthal conventions and a product.
   RooSpHarmonic constant{"constant", "", x, phi, 0, 0};
   RooSpHarmonic cosine{"cosine", "", x, phi, 2, 1};
   RooSpHarmonic sine{"sine", "", x, phi, 2, -1};
   RooSpHarmonic product{"product", "", x, phi, 2, 2, 1, -1};
   for (auto *h : {&constant, &cosine, &sine, &product}) {
      SCOPED_TRACE(h->GetName());
      // Batch both inputs, then broadcast x or phi.
      for (int scalar : {0, 1, 2}) {
         SCOPED_TRACE(scalar);
         double xs[] = {0.2, -0.5, 0.7};
         double angles[] = {0.4, 0., std::acos(-1.) / 2};
         std::array<double, 3> expected;
         for (std::size_t i = 0; i < expected.size(); ++i) {
            x.setVal(xs[scalar == 1 ? 0 : i]);
            phi.setVal(angles[scalar == 2 ? 0 : i]);
            expected[i] = h->getVal();
         }
         RooFit::Evaluator evaluator{*h};
         if (scalar != 1)
            evaluator.setInput("x", xs, false);
         if (scalar != 2)
            evaluator.setInput("phi", angles, false);
         auto values = evaluator.run();
         ASSERT_EQ(values.size(), expected.size());
         for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(values[i], expected[i], 1.e-12);
      }
   }
}
