# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

add_subdirectory(tree)
add_subdirectory(treeplayer)
if(NOT minimal)
  add_subdirectory(treeviewer)
  add_subdirectory(ntuplebrowse)
endif()
if(webgui)
  add_subdirectory(webviewer)
endif()
add_subdirectory(dataframe)
add_subdirectory(ntuple)
add_subdirectory(ntupleutil)
if(curl)
  add_subdirectory(ntuple_s3)
endif()
add_subdirectory(readspeed)
add_subdirectory(ml)
