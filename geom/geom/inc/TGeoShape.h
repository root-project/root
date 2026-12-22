// @(#)root/geom:$Id$
// Author: Andrei Gheata   31/01/02

/*************************************************************************
 * Copyright (C) 1995-2000, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#ifndef ROOT_TGeoShape
#define ROOT_TGeoShape

#include "TNamed.h"

// forward declarations
class TGeoBoolCombinator;
class TGeoBBox;
class TGeoMatrix;
class TGeoHMatrix;
class TGeoVolume;
class TBuffer3D;

class TGeoShape : public TNamed {
private:
   static TGeoMatrix *fgTransform; // current transformation matrix that applies to shape
   static Double_t fgEpsMch;       // Machine round-off error
public:
   enum EShapeType {
      kBitMask32 = 0xffffffff,
      kGeoNoShape = 0,
      kGeoBad = BIT(0),
      kGeoRSeg = BIT(1),
      kGeoPhiSeg = BIT(2),
      kGeoThetaSeg = BIT(3),
      kGeoVisX = BIT(4),
      kGeoVisY = BIT(5),
      kGeoVisZ = BIT(6),
      kGeoRunTimeShape = BIT(7),
      kGeoInvalidShape = BIT(8),
      kGeoTorus = BIT(9),
      kGeoBox = BIT(10),
      kGeoPara = BIT(11),
      kGeoSph = BIT(12),
      kGeoTube = BIT(13),
      kGeoTubeSeg = BIT(14),
      kGeoCone = BIT(15),
      kGeoConeSeg = BIT(16),
      kGeoPcon = BIT(17),
      kGeoPgon = BIT(18),
      kGeoArb8 = BIT(19),
      kGeoEltu = BIT(20),
      kGeoTrap = BIT(21),
      kGeoCtub = BIT(22),
      kGeoTrd1 = BIT(23),
      kGeoTrd2 = BIT(24),
      kGeoComb = BIT(25),
      kGeoClosedShape = BIT(26),
      kGeoXtru = BIT(27),
      kGeoParaboloid = BIT(28),
      kGeoHalfSpace = BIT(29),
      kGeoHype = BIT(30),
      kGeoScaled = BIT(31),
      kGeoSavePrimitive = BIT(20)
   };

   enum EInside {
      kInside = 1,
      kOutside = 2,
      kSurface = 3
   };

   virtual void ClearThreadData() const {}
   virtual void CreateThreadData(Int_t) {}

protected:
   // data members
   Int_t fShapeId;    // shape id
   UInt_t fShapeBits; // shape bits
                      // methods
   virtual void FillBuffer3D(TBuffer3D &buffer, Int_t reqSections, Bool_t localFrame) const;
   Int_t GetBasicColor() const;
   void SetOnBoundary(Bool_t /*flag=kTRUE*/) {}
   void TransformPoints(Double_t *points, UInt_t NbPoints) const;

public:
   // constructors
   TGeoShape();
   TGeoShape(const char *name);
   // destructor
   ~TGeoShape() override;
   // methods

   static Double_t Big() { return 1.E30; }
   static TGeoMatrix *GetTransform();
   static void SetTransform(TGeoMatrix *matrix);
   static Double_t Tolerance() { return 1.E-10; }
   static Double_t ComputeEpsMch();
   static Double_t EpsMch();
   virtual void AfterStreamer() {};
   virtual Double_t Capacity() const = 0;
   void CheckShape(Int_t testNo, Int_t nsamples = 10000, Option_t *option = "");
   virtual void ComputeBBox() = 0;
   virtual void ComputeNormal(const Double_t *point, const Double_t *dir, Double_t *norm) const = 0;
   virtual void ComputeNormal_v(const Double_t *, const Double_t *, Double_t *, Int_t) {}
   virtual Bool_t Contains(const Double_t *point) const = 0;
   virtual void Contains_v(const Double_t *, Bool_t *, Int_t) const {}
   virtual Bool_t CouldBeCrossed(const Double_t *point, const Double_t *dir) const = 0;
   Int_t DistancetoPrimitive(Int_t px, Int_t py) override = 0;
   virtual Double_t DistFromInside(const Double_t *point, const Double_t *dir, Int_t iact = 1,
                                   Double_t step = TGeoShape::Big(), Double_t *safe = nullptr) const = 0;
   virtual void DistFromInside_v(const Double_t *, const Double_t *, Double_t *, Int_t, Double_t *) const {}
   virtual Double_t DistFromOutside(const Double_t *point, const Double_t *dir, Int_t iact = 1,
                                    Double_t step = TGeoShape::Big(), Double_t *safe = nullptr) const = 0;
   virtual void DistFromOutside_v(const Double_t *, const Double_t *, Double_t *, Int_t, Double_t *) const {}
   static Double_t DistToPhiMin(const Double_t *point, const Double_t *dir, Double_t s1, Double_t c1, Double_t s2,
                                Double_t c2, Double_t sm, Double_t cm, Bool_t in = kTRUE);
   virtual TGeoVolume *
   Divide(TGeoVolume *voldiv, const char *divname, Int_t iaxis, Int_t ndiv, Double_t start, Double_t step) = 0;
   void Draw(Option_t *option = "") override; // *MENU*
   void ExecuteEvent(Int_t event, Int_t px, Int_t py) override;
   virtual const char *GetAxisName(Int_t iaxis) const = 0;
   virtual Double_t GetAxisRange(Int_t iaxis, Double_t &xlo, Double_t &xhi) const = 0;
   virtual void GetBoundingCylinder(Double_t *param) const = 0;
   virtual const TBuffer3D &GetBuffer3D(Int_t reqSections, Bool_t localFrame) const;
   virtual Int_t GetByteCount() const = 0;
   virtual Bool_t GetPointsOnSegments(Int_t npoints, Double_t *array) const = 0;
   virtual Int_t
   GetFittingBox(const TGeoBBox *parambox, TGeoMatrix *mat, Double_t &dx, Double_t &dy, Double_t &dz) const = 0;
   Int_t GetId() const { return fShapeId; }
   virtual TGeoShape *GetMakeRuntimeShape(TGeoShape *mother, TGeoMatrix *mat) const = 0;
   virtual void GetMeshNumbers(Int_t & /*nvert*/, Int_t & /*nsegs*/, Int_t & /*npols*/) const {}
   const char *GetName() const override;
   virtual Int_t GetNmeshVertices() const { return 0; }
   const char *GetPointerName() const;
   virtual EInside Inside(const Double_t *point) const;
   virtual Bool_t IsAssembly() const { return kFALSE; }
   virtual Bool_t IsComposite() const { return kFALSE; }
   virtual Bool_t IsConvex() const { return kFALSE; }
   virtual Bool_t IsCylType() const = 0;
   static Bool_t
   IsCloseToPhi(Double_t epsil, const Double_t *point, Double_t c1, Double_t s1, Double_t c2, Double_t s2);
   static Bool_t IsCrossingSemiplane(const Double_t *point, const Double_t *dir, Double_t cphi, Double_t sphi,
                                     Double_t &snext, Double_t &rxy);
   static Bool_t IsSameWithinTolerance(Double_t a, Double_t b);
   static Bool_t IsSegCrossing(Double_t x1, Double_t y1, Double_t x2, Double_t y2, Double_t x3, Double_t y3,
                               Double_t x4, Double_t y4);
   static Bool_t IsInPhiRange(const Double_t *point, Double_t phi1, Double_t phi2);
   virtual Bool_t IsReflected() const { return kFALSE; }
   virtual Bool_t IsVecGeom() const { return kFALSE; }
   Bool_t IsRunTimeShape() const { return TestShapeBit(kGeoRunTimeShape); }
   Bool_t IsValid() const { return !TestShapeBit(kGeoInvalidShape); }
   virtual Bool_t IsValidBox() const = 0;
   virtual void InspectShape() const = 0;
   virtual TBuffer3D *MakeBuffer3D() const { return nullptr; }
   static void NormalPhi(const Double_t *point, const Double_t *dir, Double_t *norm, Double_t c1, Double_t s1,
                         Double_t c2, Double_t s2);
   void Paint(Option_t *option = "") override;
   virtual Double_t Safety(const Double_t *point, Bool_t in = kTRUE) const = 0;
   virtual void Safety_v(const Double_t *, const Bool_t *, Double_t *, Int_t) const {}
   static Double_t SafetyPhi(const Double_t *point, Bool_t in, Double_t phi1, Double_t phi2);
   static Double_t SafetySeg(Double_t r, Double_t z, Double_t r1, Double_t z1, Double_t r2, Double_t z2, Bool_t outer);
   virtual void SetDimensions(Double_t *param) = 0;
   void SetId(Int_t id) { fShapeId = id; }
   virtual void SetPoints(Double_t *points) const = 0;
   virtual void SetPoints(Float_t *points) const = 0;
   virtual void SetSegsAndPols(TBuffer3D &buff) const = 0;
   void SetRuntime(Bool_t flag = kTRUE) { SetShapeBit(kGeoRunTimeShape, flag); }
   Int_t ShapeDistancetoPrimitive(Int_t numpoints, Int_t px, Int_t py) const;
   virtual void Sizeof3D() const = 0;

   //----- bit manipulation
   void SetShapeBit(UInt_t f, Bool_t set);
   void SetShapeBit(UInt_t f) { fShapeBits |= f & kBitMask32; }
   void ResetShapeBit(UInt_t f) { fShapeBits &= ~(f & kBitMask32); }
   Bool_t TestShapeBit(UInt_t f) const { return (Bool_t)((fShapeBits & f) != 0); }
   Int_t TestShapeBits(UInt_t f) const { return (Int_t)(fShapeBits & f); }
   void InvertShapeBit(UInt_t f) { fShapeBits ^= f & kBitMask32; }

   ClassDefOverride(TGeoShape, 2) // base class for shapes
};

namespace tgeo_impl {
/// @brief Generic implementation of the inside function using just Contains and GetNormal
template <typename Solid>
TGeoShape::EInside Inside(const Double_t *point, Solid const *solid)
{
   // This emulates the Inside functionality in Geant4 and VecGeom: a point is on surface if Contains changes between
   // the points around it, at a distance of 10 * TGeoShape::Tolerance() (1.e-9 cm). This is expensive for points that
   // are not on the surface: 28 calls to Contains and one to ComputeNormal.

   // Moving the point only along the normal is not enough on edges, where there is more than one face. These are the
   // directions from the center of a cube to its corners, edges and faces, which find any right-angled edge or corner
   // but can miss sharper ones (below 45 degrees for edges). The cube is rotated to avoid moving along coplanar faces
   // of the components of a composite shape, where rounding errors can look like a surface.
   constexpr double kDirections[13][3] = {{0.521, 0.842, 0.137},  {0.606, -0.714, -0.351}, {0.734, -0.166, 0.658},
                                          {0.393, 0.295, -0.871}, {0.052, -0.953, -0.299}, {0.209, -0.282, 0.936},
                                          {0.769, 0.414, 0.487},  {0.612, -0.257, -0.748}, {0.560, 0.696, -0.449},
                                          {0.821, -0.539, 0.188}, {0.111, 0.474, 0.873},   {0.185, -0.873, 0.451},
                                          {0.976, 0.111, -0.185}};
   const double delta = 10. * TGeoShape::Tolerance();
   auto containsMoved = [&](const auto &direction, double step) {
      const double moved[3] = {point[0] + step * direction[0], point[1] + step * direction[1],
                               point[2] + step * direction[2]};
      return static_cast<bool>(solid->Contains(moved));
   };

   const bool inside = containsMoved(kDirections[0], delta);
   if (containsMoved(kDirections[0], -delta) != inside)
      return TGeoShape::kSurface;
   for (int i = 1; i < 13; ++i) {
      if (containsMoved(kDirections[i], delta) != inside || containsMoved(kDirections[i], -delta) != inside)
         return TGeoShape::kSurface;
   }

   // Check also along the normal, which can be expensive to compute for composite shapes
   constexpr double dir[3] = {1., 0., 0.};
   double norm[3];
   solid->ComputeNormal(point, &dir[0], norm);
   if (containsMoved(norm, delta) != inside || containsMoved(norm, -delta) != inside)
      return TGeoShape::kSurface;

   return inside ? TGeoShape::kInside : TGeoShape::kOutside;
}
} // namespace tgeo_impl

#endif
