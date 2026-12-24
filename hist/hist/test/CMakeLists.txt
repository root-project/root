# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

set(test_hist_sources
  TGraphMultiErrorsTests.cxx
  THn.cxx
  test_FillDataRange.cxx
  test_Project3D_name.cxx
  test_TEfficiency.cxx
  test_TF123_Moments.cxx
  test_TGraphErrors_polFit.cxx
  test_TGraph_SaveAs.cxx
  test_TGraph_sorting.cxx
  test_TH1.cxx
  test_TH1_FindFirstBinAbove.cxx
  test_TH1_SaveAs.cxx
  test_TH2.cxx
  test_TH2Poly_Add.cxx
  test_TH2Poly_BinError.cxx
  test_TH2Poly_GetNumberOfBins.cxx
  test_TH3.cxx
  test_THBinIterator.cxx
  test_THStack.cxx
  test_TProfile.cxx
  test_rebin2D.cxx
  test_spline.cxx
  test_tf1.cxx
  test_tf1_drawcopy.cxx
  test_tf1_simple.cxx
  test_tf2.cxx
  test_tf3.cxx
  test_tkde.cxx
  test_tprofile2poly.cxx
)

if(geom)
  list(APPEND test_hist_sources test_TFormula.cxx)
endif()

if(clad)
  list(APPEND test_hist_sources TFormulaGradientTests.cxx TFormulaHessianTests.cxx)
endif()

# The histogram tests that depend only on the Hist library itself
ROOT_ADD_GTEST(testHist ${test_hist_sources} LIBRARIES Hist)

# Separate tests because they depend also on other libraries
ROOT_ADD_GTEST(testMapCppName test_MapCppName.cxx LIBRARIES Hist Gpad)
ROOT_ADD_GTEST(testTMultiGraphGetHistogram test_TMultiGraph_GetHistogram.cxx LIBRARIES Hist Gpad)
ROOT_ADD_GTEST(test_projections test_projections.cxx LIBRARIES Hist Graf Gpad)
ROOT_ADD_GTEST(test_th1d_tpad_buildlegend test_th1d_tpad_buildlegend.cxx LIBRARIES Hist Gpad)
ROOT_ADD_GTEST(test_TPaletteAxis test_TPaletteAxis.cxx LIBRARIES Hist Gpad HistPainter)

# Separate test because it depends on specific random number generator state:
ROOT_ADD_GTEST(testTFractionFitter test_TFractionFitter.cxx LIBRARIES Hist MathCore)

# Regression test for https://github.com/root-project/root/issues/13691
# The test needs the following to be actually useful:
# - It must be compiled and run as a standalone executable, as it depends on
#   gROOT not being initialized yet.
# - It must link to any library that is not in `core`. See the linked issue
#   for details.
ROOT_EXECUTABLE(tdirectoryfile_destructor_segfault tdirectoryfile_destructor_segfault.cxx LIBRARIES RIO Hist)
ROOT_ADD_TEST(test-tdirectoryfile_destructor_segfault COMMAND tdirectoryfile_destructor_segfault)
