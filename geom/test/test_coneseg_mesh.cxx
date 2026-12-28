#include "TGeoCone.h"
#include "TGeoManager.h"
#include "TMath.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

// The mesh points have to be on the end faces of the cone segment, also when its half-length and angles can't be
// represented exactly in single precision.
TEST(TGeoConeSeg, MeshPointsOnSurface)
{
   const int verbose = TGeoManager::GetVerboseLevel();
   TGeoManager::SetVerboseLevel(0);
   {
      TGeoManager manager("coneseg_mesh", "cone segment mesh tests");
      const double phi1 = 10.3, phi2 = 77.7;
      const int nseg = manager.GetNsegments();
      for (double dz : {20., 20.7, 500.3}) {
         SCOPED_TRACE(dz);
         TGeoConeSeg cone(dz, 5.3, 15.7, 10.1, 25.9, phi1, phi2);
         std::vector<double> points(3 * cone.GetNmeshVertices());
         ASSERT_EQ(points.size(), 3u * 4 * (nseg + 1));
         cone.SetPoints(points.data());
         for (std::size_t i = 0; i < points.size() / 3; ++i) {
            SCOPED_TRACE(i);
            const double *point = &points[3 * i];
            const double phi = phi1 + (i % (nseg + 1)) * (phi2 - phi1) / nseg;
            EXPECT_DOUBLE_EQ(std::abs(point[2]), dz);
            EXPECT_NEAR(std::atan2(point[1], point[0]) * TMath::RadToDeg(), phi, 1.e-11);
         }
      }
   }
   TGeoManager::SetVerboseLevel(verbose);
}
