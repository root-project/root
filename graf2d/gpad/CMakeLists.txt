# Copyright (C) 1995-2024, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

############################################################################
# CMakeLists.txt file for building ROOT graf2d/gpad package
# @author Pere Mato, CERN
############################################################################

set(GPAD_HEADERS
  TAnnotation.h
  TAttCanvas.h
  TButton.h
  TCanvas.h
  TClassTree.h
  TColorWheel.h
  TControlBarButton.h
  TControlBar.h
  TCreatePrimitives.h
  TDialogCanvas.h
  TGroupButton.h
  TInspectCanvas.h
  TPad.h
  TPadPainterBase.h
  TPadPainterPS.h
  TPaveClass.h
  TRatioPlot.h
  TSliderBox.h
  TSlider.h
  TViewer3DPad.h
  TView.h
)

ROOT_STANDARD_LIBRARY_PACKAGE(Gpad
  HEADERS
    ${GPAD_HEADERS}
  SOURCES
    src/TAnnotation.cxx
    src/TAttCanvas.cxx
    src/TButton.cxx
    src/TCanvas.cxx
    src/TClassTree.cxx
    src/TColorWheel.cxx
    src/TControlBarButton.cxx
    src/TControlBar.cxx
    src/TCreatePrimitives.cxx
    src/TDialogCanvas.cxx
    src/TGroupButton.cxx
    src/TInspectCanvas.cxx
    src/TPad.cxx
    src/TPadPainterBase.cxx
    src/TPadPainterPS.cxx
    src/TPaveClass.cxx
    src/TRatioPlot.cxx
    src/TSliderBox.cxx
    src/TSlider.cxx
    src/TView.cxx
    src/TViewer3DPad.cxx
  DICTIONARY_OPTIONS
    -writeEmptyRootPCM
  DEPENDENCIES
    Graf
    Hist
  LIBRARIES
    ROOTclib # strlcpy.h
)

set(RELATIVE_INC_HEADERS ${GPAD_HEADERS})
list(TRANSFORM RELATIVE_INC_HEADERS PREPEND inc/)
target_sources(Gpad
PRIVATE
  FILE_SET private_header_files
  TYPE HEADERS
  BASE_DIRS inc/
  FILES
    ${RELATIVE_INC_HEADERS}
    inc/LinkDef.h
)

target_include_directories(Gpad PRIVATE ../graf/src)

ROOT_ADD_TEST_SUBDIRECTORY(test)
