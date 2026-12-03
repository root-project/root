# Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

# The tests read the JSON that REveJson writes back with nlohmann.
ROOT_ADD_UNITTEST_DIR(ROOTEve nlohmann_json::nlohmann_json)
