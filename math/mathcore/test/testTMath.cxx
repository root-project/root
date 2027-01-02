#include <TMath.h>
#include <TError.h>

#include <array>
#include <iostream>
#include <vector>
#include <string>
#include <cstring>
#include <typeinfo>

using std::cout, std::endl, std::vector, std::sort;

bool showVector = true;

template <typename T>
void testNormCross()
{
   //Float_t NormCross(const Float_t v1[3],const Float_t v2[3],Float_t out[3])

   T fv1[] = {1,2,3};
   T fv2[] = {4,5,6};
   T fout[3];

   std::string type;
   if ( strcmp( typeid(T).name(), "f" ) == 0 )
      type = "Float_t";
   else if ( strcmp( typeid(T).name(), "d" ) == 0 )
      type = "Double_t";
   else
      type = typeid(T).name();

   TMath::NormCross(fv1,fv2,fout);

   cout << "NormCross(const " << type << " v1[3],const "
   << type << " v2[3]," << type << " out[3]): out = ["
   << fout[0] << ", " << fout[1] << ", " << fout[2] << "]"
   << endl;
}

template <typename T>
bool testArrayDerivatives()
{
   bool failure = false;
   constexpr Long64_t n = 10;
   constexpr double h = 0.1;
   constexpr std::array<T, n> sa = {18, 47, 183, 98, 56, 74, 28, 75, 10, 89};
   T *gradient = TMath::Gradient(sa.size(), sa.data(), h);
   T *laplacian = TMath::Laplacian(sa.size(), sa.data(), h);

   // see https://en.wikipedia.org/wiki/Finite_difference_coefficient
   constexpr std::array<int, n> gradienta = {290, 825, 255, -635, -120, -140, 5, -90, 70, 790};
   // central differences are e.g. (sa[x-1] - 2* sa[x] + sa[x+1]) / h^2
   constexpr std::array<int, n> laplaciana = {43500, 10700, -22100, 4300, 6000, -6400, 9300, -11200, 14400, 40000};

   // test results
   for (Long64_t i = 0; i < n; i++) {
      if (gradient[i] != gradienta[i]) {
         Error("testArrayDerivatives", "For Gradient, different values found at i = %lld", i);
         failure = true;
      }

      // We have to allow a bit of rounding errors, because TMath internally computes in floating-point:
      if (abs(static_cast<int>(laplacian[i]) - laplaciana[i]) > 1) {
         Error("testArrayDerivatives", "For Laplacian, different values found at i = %lld.", i);
         std::cerr << laplacian[i] << " " << laplaciana[i] << "\n";
         failure = true;
      }
   }

   delete [] gradient;
   delete [] laplacian;

   return failure;
}

template <typename T, typename U>
void testArrayFunctions()
{
   using namespace TMath;
   const U n = 10;
   const U k = 3;
   U index[n];
   U is;

   T sa[n] = { 2, 55 ,23, 57, -9, 24, 6, 82, -4, 10};

   if ( showVector )
   {
      cout << "Vector a[] = {" << sa[0];
      for ( Int_t i = 1; i < n; ++i )
         cout << ", " << sa[i];
      cout << "}\n" << endl;
      showVector = false;
   }

   cout << "Min: a[" << LocMin(n, sa) << "] = " << MinElement(n, sa)
        << " Max: a[" << LocMax(n, sa) << "] = " << MaxElement(n, sa)
        << " Mean: " << Mean(n, sa)
        << " GeomMean: " << GeomMean(n, sa)
        << " RMS: " << RMS(n, sa)
        << " Median: " << Median(n, sa)
        << " KOrdStat(3): " << KOrdStat(n, sa, k)
        << endl;

   Sort(n, sa, index, kFALSE);
   cout << "Sorted a[] = {" << sa[index[0]];
   for ( Int_t i = 1; i < n; ++i )
      cout << ", " << sa[index[i]];
   cout << "}" << endl;

   sort(sa, sa+n);
   is = BinarySearch(n, sa, (T) 57);
   cout << "BinarySearch(n, a, 57) = " << is << "\n" << endl;
}

template <typename T>
void testIteratorFunctions()
{
   using namespace TMath;
   const Long64_t n = 10;
   vector<Int_t> index(n);
   Long64_t is;

   T tsa[n] = { 2, 55 ,23, 57, -9, 24, 6, 82, -4, 10};
   vector<T> sa(n);
   for ( int i = 0;  i < n; ++i ) sa[i] = tsa[i];

   if ( showVector )
   {
      cout << "\nVector a[] = {" << sa[0];
      for ( Int_t i = 1; i < n; ++i )
         cout << ", " << sa[i];
      cout << "}\n" << endl;
      showVector = false;
   }

   cout << "Min: " << *LocMin(sa.begin(), sa.end())
        << " Max: " << *LocMax(sa.begin(), sa.end())
        << " Mean: " << Mean(sa.begin(), sa.end())
        << " GeomMean: " << GeomMean(sa.begin(), sa.end())
        << " RMS: " << RMS(sa.begin(), sa.end())
        << endl;

   TMath::SortItr(sa.begin(), sa.end(), index.begin(), kFALSE);
   cout << "Sorted a[] = {" << sa[ index[0] ];
   for ( Int_t i = 1; i < n; ++i )
      cout << ", " << sa[ index[i] ];
   cout << "}" << endl;

   sort(&sa[0], &sa[0]+n);
   is = BinarySearch(n, &sa[0], (T) 57);
   cout << "BinarySearch(n, a, 57) = " << is << "\n" << endl;
}

template <typename T>
void testPoints(T x, T y)
{
   const Int_t n = 4;

   T dx[4] = {0, 0, 2, 2};
   T dy[4] = {0, 2, 2, 0};
   cout << "Point(" << x << "," << y << ") IsInside?: " << TMath::IsInside(x, y, n, dx, dy) << endl;
}

void testIsInsideInt()
{
   const Int_t n = 4;
   Int_t x[n] = {299, 41, 299, 558};
   Int_t y[n] = {531, 678, 825, 678};

   Double_t xd[n] = {299., 41., 299., 558.};
   Double_t yd[n] = {531., 678., 825., 678.};

   for (Int_t xp = 0; xp <= 600; ++xp) {
      for (Int_t yp = 500; yp <= 850; ++yp) {
         R__ASSERT(TMath::IsInside(xp, yp, n, x, y) ==
                   TMath::IsInside(static_cast<Double_t>(xp), static_cast<Double_t>(yp), n, xd, yd));
      }
   }
}

template <typename T>
void testPlane()
{
   T dp1[3] = {0,0,0};
   T dp2[3] = {1,0,0};
   T dp3[3] = {0,1,0};
   T dn[3];
   TMath::Normal2Plane(dp1, dp2, dp3, dn);
   cout << "Normal: ("
        << dn[0] << ", "
        << dn[1] << ", "
        << dn[2] << ")"
        << endl;
}

void testBreitWignerRelativistic()
{
  Double_t median = 5000;
  Double_t gamma = 100;
  Int_t nPoints = 10;
  Double_t xMinimum = 0; Double_t xMaximum = 10000;
  Double_t xStepSize = (xMaximum-xMinimum)/nPoints;

  for (Int_t i=0;i<=nPoints;i++) {
    Double_t currentX = xMinimum+i*xStepSize;
    cout << "BreitWignerRelativistic(" << currentX << "," << median << "," << gamma
         << ") = " << TMath::BreitWignerRelativistic(currentX, median, gamma) << endl;
  }
}

void testHalfSampleMode()
{
   // Let's compare the results with a completely independent implementation in MATLAB, see:
   // https://es.mathworks.com/matlabcentral/fileexchange/65579-ivim-model-fitting#functions_tab

   const long testdata_n = 50;
   double testdata[testdata_n] =
     {-1.8626292050574662, -1.2588261580948075, -1.2148747383283962, -0.88052174765194313, -0.85819166488158083,
      -0.70330273835955692,-0.62581680819121988, -0.60199237302865982, -0.056104207433014919, -0.048469532592846587,
      -0.045160899289979461, 0.00090904300338501276, 0.07801333189364168, 0.13270976192391337, 0.16400228933346139,
      0.20005259782423812, 0.63978982255456396, 0.67136185490980282, 0.68026440980784897, 0.7130887489094474,
      0.71656371678168229, 0.72363941257687625, 0.75056685823912761, 0.75558971232198124, 0.79884984432253403,
      0.8188843130575223, 0.83576827230628292, 0.84235396751558722, 0.85809047760873358, 0.89413700981004551,
      0.9040856696277757, 0.91910499099412069, 0.20717036575551762, 0.2161088542792593, 0.24097449144042737,
      0.24416261486911417, 0.36874321835120116, 0.37189144575412991, 0.3890935935298675, 0.40520928475289097,
      0.42184335741753576, 0.45308183033935723, 0.47769262360841214, 0.48905822724024939, 0.48979853918045224,
      0.53563861071255214, 0.61398403826022885, 0.62855905995409977, 0.92055153154640645, 0.9373728168229567};
   R__ASSERT(TMath::Abs(TMath::ModeHalfSample(testdata_n, testdata, nullptr) - 0.9198) < 1e-4);
   // Check equal weights is the same as no weights
   double testw[testdata_n]{}; // all equal zero weights
   R__ASSERT(TMath::ModeHalfSample(testdata_n, testdata, nullptr) ==
             TMath::ModeHalfSample(testdata_n, testdata, testw));

   const long testdata1_n = 5;
   unsigned short testdata1[testdata1_n] = {0, 2, 2, 1, 1};
   R__ASSERT(TMath::ModeHalfSample(testdata1_n, testdata1) == 1.);

   const long testdata2_n = 16;
   unsigned short testdata2[testdata2_n] = {0, 0, 2, 2, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2};
   R__ASSERT(TMath::ModeHalfSample(testdata2_n, testdata2) == 0.);

   const long testdata3_n = 4;
   double testdata3[testdata3_n] = {1, 2, 3, 3.25};
   R__ASSERT(TMath::ModeHalfSample(testdata3_n, testdata3) == (3 + 3.25) / 2.0);
   // Check that the low-n cases work as expected.
   R__ASSERT(TMath::ModeHalfSample(1, testdata3) == 1.);
   R__ASSERT(TMath::ModeHalfSample(2, testdata3) == 1.5);
   R__ASSERT(TMath::ModeHalfSample(3, testdata3) == 2.);
   R__ASSERT(TMath::ModeHalfSample(3, testdata3 + 1) == (3 + 3.25) / 2.0);

   const long testdata4_n = 10;
   unsigned short testdata4[testdata4_n] = {1, 1, 1, 1, 0, 0, 0, 2, 2, 2};
   R__ASSERT(TMath::ModeHalfSample(testdata4_n, testdata4) == 0.);

   const long testdata5_n = 18;
   unsigned short testdata5[testdata5_n] = {1, 1, 1, 1, 2, 2, 2, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2};
   R__ASSERT(TMath::ModeHalfSample(testdata5_n, testdata5) == 2.);

   // Test now with real weights
   const long testdata6_n = 4;
   short testdata6[testdata6_n] = {-1, 2, 3, 5};
   double weightdata6[testdata6_n] = {2, 3, 1, 6};
   R__ASSERT(TMath::ModeHalfSample(testdata6_n, testdata6, weightdata6) == 5);
   R__ASSERT(TMath::ModeHalfSample(2, testdata6, weightdata6) == TMath::Mean(2, testdata6, weightdata6));

   // Test now with real weights and duplicates
   const long testdata7_n = 5;
   short testdata7[testdata7_n] = {-1, 2, 3, 5, -1};
   double weightdata7[testdata7_n] = {2, 3, 1, 6, 5};
   R__ASSERT(TMath::ModeHalfSample(testdata7_n, testdata7, weightdata7) == -1);
}

bool testStruveL0()
{
   // Reference values computed with mpmath.struvel(0, x) at 40 digits
   constexpr std::array<double, 4> x = {20.5, 21., 25., 28.};
   constexpr std::array<double, 4> ref = {70922869.803186797, 115513961.8917726, 5774560606.4408042,
                                          109534604731.73451};

   bool failure = false;
   for (std::size_t i = 0; i < x.size(); i++) {
      const double value = TMath::StruveL0(x[i]);
      if (!(TMath::Abs(value / ref[i] - 1.) < 1e-10)) {
         Error("testStruveL0", "StruveL0(%g) = %.15g, expected %.15g", x[i], value, ref[i]);
         failure = true;
      }
   }
   return failure;
}

int main()
{
   // TODO: Warning, many tests don't yet return any success or failure information,
   // so don't trust that they will be red.
   bool failure = false;

   cout << "Starting tests on TMath..." << endl;

   cout << "\nNormCross tests: " << endl;

   testNormCross<Float_t>();
   testNormCross<Double_t>();

   cout << "\nArray functions tests: " << endl;

   testArrayFunctions<Short_t,Long64_t>();
   testArrayFunctions<Int_t,Long64_t>();
   testArrayFunctions<Float_t,Long64_t>();
   testArrayFunctions<Double_t,Long64_t>();
   testArrayFunctions<Double_t,Int_t>();
   testArrayFunctions<Long_t,Long64_t>();
   testArrayFunctions<Long64_t,Long64_t>();

   cout << "\nArray derivative tests: " << endl;

   failure |= testArrayDerivatives<Int_t>();
   failure |= testArrayDerivatives<Float_t>();
   failure |= testArrayDerivatives<Double_t>();
   failure |= testArrayDerivatives<Long_t>();
   failure |= testArrayDerivatives<Long64_t>();

   cout << "\nIterator functions tests: " << endl;

   testIteratorFunctions<Short_t>();
   testIteratorFunctions<Int_t>();
   testIteratorFunctions<Float_t>();
   testIteratorFunctions<Double_t>();
   testIteratorFunctions<Long_t>();
   testIteratorFunctions<Long64_t>();

   cout << "\nPoint functions tests: " << endl;

   testPoints<Double_t>(1.3, 0.5);
   testPoints<Float_t>(-0.2, 1.7);
   testPoints<Int_t>(1, 1);
   testIsInsideInt();

   cout << "\nPLane functions tests: " << endl;

   testPlane<Double_t>();
   testPlane<Float_t>();

   cout << "\nBreitWignerRelativistic tests: " << endl;

   testBreitWignerRelativistic();

   cout << "\nHalfSampleMode tests: " << endl;
   testHalfSampleMode();

   cout << "\nStruveL0 tests: " << endl;
   failure |= testStruveL0();

   return failure ? 1 : 0;
}
