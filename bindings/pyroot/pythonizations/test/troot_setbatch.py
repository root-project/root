import sys
import unittest
from unittest import mock

import ROOT


class TROOTSetBatch(unittest.TestCase):
    """
    Test for the pythonization of TROOT::SetBatch.
    """

    def test_leaving_batch_mode(self):
        """
        A session that started in batch mode gets its interactive graphics set
        up when leaving batch mode (https://github.com/root-project/root/issues/18900).
        """
        # Like `python script.py -b`: the setup of the ROOT module runs in batch
        # mode on every platform, so it skips the interactive graphics.
        ROOT.PyConfig.IgnoreCommandLineOptions = False
        with mock.patch.object(sys, "argv", [sys.argv[0], "-b"]):
            self.assertTrue(ROOT.gROOT.IsBatch())
        self.addCleanup(ROOT.gROOT.SetBatch, True)

        # Setting up the interactive graphics installs a display hook
        batch_hook = sys.displayhook
        ROOT.gROOT.SetBatch(False)
        interactive_hook = sys.displayhook
        self.assertIsNot(interactive_hook, batch_hook)

        # The graphics are set up only once
        ROOT.gROOT.SetBatch(True)
        ROOT.gROOT.SetBatch(False)
        self.assertIs(sys.displayhook, interactive_hook)


if __name__ == "__main__":
    unittest.main()
