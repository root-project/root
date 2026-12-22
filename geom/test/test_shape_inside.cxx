#include "TGeoBBox.h"
#include "TGeoBoolNode.h"
#include "TGeoCompositeShape.h"
#include "TGeoManager.h"
#include "TGeoMatrix.h"
#include "TGeoTrd1.h"
#include "TGeoTrd2.h"
#include "TGeoTube.h"
#include "TMath.h"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

namespace {

class ShapeInside : public testing::Test {
protected:
   int fVerbose = TGeoManager::GetVerboseLevel();
   std::unique_ptr<TGeoManager> fManager;

   void SetUp() override
   {
      TGeoManager::SetVerboseLevel(0);
      fManager = std::make_unique<TGeoManager>("inside", "shape inside tests");
   }

   void TearDown() override
   {
      fManager.reset();
      TGeoManager::SetVerboseLevel(fVerbose);
   }
};

// Points displaced from the edges and corners of a box by less than the tolerance are on the surface, no matter to
// which side of each of the faces.
TEST_F(ShapeInside, BoxEdgesWithinTolerance)
{
   TGeoBBox box(1., 2., 3.);
   const double delta = 1.e-12;
   for (double sx : {-1., 0., 1.}) {
      for (double sy : {-1., 0., 1.}) {
         for (double sz : {-1., 0., 1.}) {
            if (sx == 0. && sy == 0. && sz == 0.)
               continue;
            for (int i = 0; i < 8; ++i) {
               const double point[3] = {sx * (1. + ((i & 1) ? delta : -delta)), sy * (2. + ((i & 2) ? delta : -delta)),
                                        sz * (3. + ((i & 4) ? delta : -delta))};
               EXPECT_EQ(box.Inside(point), TGeoShape::kSurface)
                  << "sign " << sx << " " << sy << " " << sz << " displacement " << i;
            }
         }
      }
   }
}

TEST_F(ShapeInside, BoxEdgesOutOfTolerance)
{
   TGeoBBox box(1., 2., 3.);
   const double delta = 1.e-7;
   const double outside[3] = {1. + delta, 2. + delta, 3. + delta};
   const double inside[3] = {1. - delta, 2. - delta, 3. - delta};
   EXPECT_EQ(box.Inside(outside), TGeoShape::kOutside);
   EXPECT_EQ(box.Inside(inside), TGeoShape::kInside);
}

// The edge between a slanted face and the end face, at 45 degrees
TEST_F(ShapeInside, SlantedEdgeWithinTolerance)
{
   TGeoTrd1 trd(10., 20., 10., 5.);
   for (double dx : {-2.e-12, -1.e-12, 1.e-12, 2.e-12}) {
      for (double dz : {-2.e-12, -1.e-12, 1.e-12, 2.e-12}) {
         const double point[3] = {20. + dx, 0., 5. + dz};
         EXPECT_EQ(trd.Inside(point), TGeoShape::kSurface) << "displacement " << dx << " " << dz;
      }
   }
}

// The corners of a box are on the surface of a union for any rotation of the box
TEST_F(ShapeInside, RotatedBoxCorners)
{
   const double half[3] = {1., 2., 3.};
   const double delta = 1.e-12;
   const double angles[][3] = {{45., 0., 0.}, {0., 45., 0.}, {45., 45., 0.}, {10., 20., 30.}, {45., 54.7356, 0.}};
   for (const auto &angle : angles) {
      auto position = new TGeoCombiTrans("box", 0., 0., 0., new TGeoRotation("", angle[0], angle[1], angle[2]));
      position->RegisterYourself();
      auto away = new TGeoTranslation("away", 100., 0., 0.);
      away->RegisterYourself();
      TGeoCompositeShape shape(
         "shape", new TGeoUnion(new TGeoBBox(half[0], half[1], half[2]), new TGeoBBox(1., 1., 1.), position, away));
      for (int corner = 0; corner < 8; ++corner) {
         for (int i = 0; i < 8; ++i) {
            double local[3], point[3];
            for (int k = 0; k < 3; ++k)
               local[k] = ((corner >> k & 1) ? 1. : -1.) * (half[k] + ((i >> k & 1) ? delta : -delta));
            position->LocalToMaster(local, point);
            EXPECT_EQ(shape.Inside(point), TGeoShape::kSurface)
               << "angles " << angle[0] << " " << angle[1] << " " << angle[2] << " corner " << corner
               << " displacement " << i;
         }
      }
   }
}

// Subtract the upper part of a box with another box. Their upper faces are coplanar except for a rounding error, that
// leaves a layer without a real thickness. The points in it are not on the surface.
TEST_F(ShapeInside, CoplanarSubtraction)
{
   auto position = new TGeoTranslation("upper", 0., 0., 0.25);
   position->RegisterYourself();
   auto upper = new TGeoBBox(2., 2., std::nextafter(0.75, 0.));
   TGeoCompositeShape shape("shape", new TGeoSubtraction(new TGeoBBox(1., 1., 1.), upper, nullptr, position));
   for (double x : {-0.7, 0., 0.3}) {
      for (double y : {-0.6, 0., 0.2}) {
         const double removed[3] = {x, y, 1.};
         EXPECT_EQ(shape.Inside(removed), TGeoShape::kOutside) << "x " << x << " y " << y;
         const double cut[3] = {x, y, -0.5};
         EXPECT_EQ(shape.Inside(cut), TGeoShape::kSurface) << "x " << x << " y " << y;
      }
   }
}

// The union of a trapezoid and the segment of a cylinder, as the PseudoTrap in DD4hep. Rounding errors leave the
// vertices in the curved edges at either side of the surface, depending on the compiler and its flags, but all of them
// have to be in the mesh.
TEST_F(ShapeInside, CompositeCurvedEdge)
{
   const double x = 33., y = 30., z = 30., radius = 40.;
   const double halfAngle = std::asin(x / radius) * TMath::RadToDeg();
   const double delta = std::sqrt(radius * radius - x * x);

   auto trd = new TGeoTrd2(x, 15., y, 10., z);
   auto tube = new TGeoTubeSeg(0., radius, y, 270. - halfAngle, 270. + halfAngle);
   auto rotation = new TGeoRotation("rotation", 0., 90., 0.);
   rotation->RegisterYourself();
   auto cut = new TGeoBBox(1.1 * x, 1.1 * y, delta);
   auto segment = new TGeoCompositeShape("segment", new TGeoSubtraction(tube, cut, nullptr, rotation));
   auto position = new TGeoCombiTrans("position", 0., 0., delta - z, rotation);
   position->RegisterYourself();
   TGeoCompositeShape shape("shape", new TGeoUnion(trd, segment, nullptr, position));

   std::vector<double> mesh(3 * shape.GetNmeshVertices());
   shape.SetPoints(mesh.data());
   std::vector<double> vertices(3 * tube->GetNmeshVertices());
   tube->SetPoints(vertices.data());

   int onEdge = 0;
   for (std::size_t i = 0; i < vertices.size(); i += 3) {
      // Skip the vertices in the axis of the cylinder
      if (std::hypot(vertices[i], vertices[i + 1]) < 0.5 * radius)
         continue;
      ++onEdge;
      double point[3];
      position->LocalToMaster(&vertices[i], point);
      bool found = false;
      for (std::size_t j = 0; j < mesh.size() && !found; j += 3)
         found = std::abs(mesh[j] - point[0]) < 1.e-9 && std::abs(mesh[j + 1] - point[1]) < 1.e-9 &&
                 std::abs(mesh[j + 2] - point[2]) < 1.e-9;
      EXPECT_TRUE(found) << "missing vertex (" << point[0] << ", " << point[1] << ", " << point[2] << ")";
   }
   EXPECT_EQ(onEdge, 2 * (fManager->GetNsegments() + 1));
}

} // namespace
