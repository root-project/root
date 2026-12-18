# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

############################################################################
# CMakeLists.txt file for building ROOT tree/tree package
# @author Pere Mato, CERN
############################################################################

if (imt)
  list(APPEND TREE_EXTRA_LIBRARIES Imt)
endif(imt)

set(TREE_HEADERS
  TBasket.h
  TBasketSQL.h
  TBranchBrowsable.h
  TBranchCacheInfo.h
  TBranchClones.h
  TBranchElement.h
  TBranch.h
  TBranchObject.h
  TBranchRef.h
  TBranchSTL.h
  TBufferSQL.h
  TChainElement.h
  TChain.h
  TCut.h
  TEntryListArray.h
  TEntryListBlock.h
  TEntryListFromFile.h
  TEntryList.h
  TEventList.h
  TFriendElement.h
  TIndArray.h
  TLeafB.h
  TLeafC.h
  TLeafD.h
  TLeafD32.h
  TLeafElement.h
  TLeafF.h
  TLeafF16.h
  TLeaf.h
  TLeafI.h
  TLeafL.h
  TLeafG.h
  TLeafObject.h
  TLeafO.h
  TLeafS.h
  TNtupleD.h
  TNtuple.h
  TreeUtils.h
  TSelector.h
  TSelectorList.h
  TSelectorScalar.h
  TTreeCache.h
  TTreeCacheUnzip.h
  TTreeCloner.h
  TTree.h
  TTreeResult.h
  TTreeRow.h
  TTreeSQL.h
  TVirtualIndex.h
  TVirtualTreePlayer.h
  ROOT/InternalTreeUtils.hxx
  ROOT/RFriendInfo.hxx
  ROOT/TIOFeatures.hxx
)

ROOT_STANDARD_LIBRARY_PACKAGE(Tree
  HEADERS
    ${TREE_HEADERS}
  SOURCES
    src/InternalTreeUtils.cxx
    src/RFriendInfo.cxx
    src/TBasket.cxx
    src/TBasketSQL.cxx
    src/TBranchBrowsable.cxx
    src/TBranchClones.cxx
    src/TBranch.cxx
    src/TBranchElement.cxx
    src/TBranchIMTHelper.h
    src/TBranchObject.cxx
    src/TBranchRef.cxx
    src/TBranchSTL.cxx
    src/TBufferSQL.cxx
    src/TChain.cxx
    src/TChainElement.cxx
    src/TCut.cxx
    src/TEntryListArray.cxx
    src/TEntryListBlock.cxx
    src/TEntryList.cxx
    src/TEntryListFromFile.cxx
    src/TEventList.cxx
    src/TFriendElement.cxx
    src/TIOFeatures.cxx
    src/TLeafB.cxx
    src/TLeafC.cxx
    src/TLeaf.cxx
    src/TLeafD.cxx
    src/TLeafD32.cxx
    src/TLeafElement.cxx
    src/TLeafF.cxx
    src/TLeafF16.cxx
    src/TLeafI.cxx
    src/TLeafL.cxx
    src/TLeafG.cxx
    src/TLeafObject.cxx
    src/TLeafO.cxx
    src/TLeafS.cxx
    src/TNtuple.cxx
    src/TNtupleD.cxx
    src/TreeUtils.cxx
    src/TSelector.cxx
    src/TSelectorList.cxx
    src/TSelectorScalar.cxx
    src/TTreeCache.cxx
    src/TTreeCacheUnzip.cxx
    src/TTreeCloner.cxx
    src/TTree.cxx
    src/TTreeResult.cxx
    src/TTreeRow.cxx
    src/TTreeSQL.cxx
    src/TVirtualIndex.cxx
    src/TVirtualTreePlayer.cxx
  DICTIONARY_OPTIONS
    -writeEmptyRootPCM
  DEPENDENCIES
    Net
    RIO
  LIBRARIES
    ${ROOT_ATOMIC_LIBS}
    ${TREE_EXTRA_LIBRARIES}
    Thread
    MathCore
    ROOTclib # strlcpy.h
)

set(RELATIVE_INC_HEADERS ${TREE_HEADERS})
list(TRANSFORM RELATIVE_INC_HEADERS PREPEND inc/)
target_sources(Tree
PRIVATE
  FILE_SET private_header_files
  TYPE HEADERS
  BASE_DIRS inc/ src/
  FILES
    ${RELATIVE_INC_HEADERS}
    inc/LinkDef.h
    src/TBranchIMTHelper.h
)

ROOT_ADD_TEST_SUBDIRECTORY(test)
