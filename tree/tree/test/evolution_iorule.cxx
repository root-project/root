#include "gtest/gtest.h"

#include "EvolutionIoRule.hxx"

#include <TBranch.h>
#include <TFile.h>
#include <TInterpreter.h>
#include <TSystem.h>
#include <TTree.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

// Covers GitHub issue #22725
TEST(TTree, CollectionIoRuleGH22725)
{
   constexpr auto fileName{"test_ttree_collection_iorule_gh22725.root"};
   struct FileGuard {
      ~FileGuard() { std::remove("test_ttree_collection_iorule_gh22725.root"); }
   };

   // Write version 2 of the classes in a child process, because version 3 is needed for reading.
   const pid_t pid = fork();
   ASSERT_NE(pid, -1);
   if (pid == 0) {
      gInterpreter->SetClassAutoLoading(false);
      const bool declared = gInterpreter->Declare(R"(
#include <TClonesArray.h>
#include <TFile.h>
#include <TTree.h>
#include <vector>
struct EvolutionItem : public TObject {
   float fPx = 0.;
   float fPy = 0.;
   float fPz = 0.;
   ClassDefOverride(EvolutionItem, 2);
};
struct EvolutionHolder : public TObject {
   TClonesArray fClones{"EvolutionItem"};
   std::vector<EvolutionItem> fVector;
   ClassDefOverride(EvolutionHolder, 2);
};
void WriteEvolutionHolder(const char *fileName)
{
   TFile file(fileName, "RECREATE");
   TTree tree("t", "test tree");
   EvolutionHolder holder;
   tree.Branch("holder", &holder);
   for (int entry = 0; entry < 3; ++entry) {
      holder.fClones.Clear();
      holder.fVector.clear();
      for (int i = 0; i <= entry; ++i) {
         EvolutionItem item;
         item.fPx = 1;
         item.fPy = entry + 1;
         item.fPz = i;
         new (holder.fClones[i]) EvolutionItem(item);
         holder.fVector.push_back(item);
      }
      tree.Fill();
   }
   file.Write();
}
)");
      TInterpreter::EErrorCode error = TInterpreter::kNoError;
      if (declared)
         gInterpreter->ProcessLine((std::string("WriteEvolutionHolder(\"") + fileName + "\");").c_str(), &error);
      _exit(declared && error == TInterpreter::kNoError ? EXIT_SUCCESS : EXIT_FAILURE);
   }
   FileGuard fileGuard;
   int status = 0;
   ASSERT_EQ(waitpid(pid, &status, 0), pid);
   ASSERT_TRUE(WIFEXITED(status));
   ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS);

   ASSERT_EQ(gSystem->Load("libEvolutionIoRule"), 0);
   auto file = std::unique_ptr<TFile>(TFile::Open(fileName));
   ASSERT_NE(file, nullptr);
   auto tree = file->Get<TTree>("t");
   ASSERT_NE(tree, nullptr);
   ASSERT_EQ(tree->GetEntries(), 3);

   EvolutionHolder *holder = nullptr;
   // Not TTree::SetBranchAddress(), which needs the library with the dictionary at link time.
   tree->GetBranch("holder")->SetAddress(&holder);

   auto checkItem = [](const EvolutionItem &item, int entry, int i) {
      EXPECT_EQ(item.fPz, i);
      EXPECT_EQ(item.fCombined, (entry + 1) * 100 + i);
      EXPECT_EQ(item.fCanary1, 33);
      EXPECT_EQ(item.fCanary2, 66);
   };
   for (int entry = 0; entry < 3; ++entry) {
      tree->GetEntry(entry);
      ASSERT_NE(holder, nullptr);
      ASSERT_EQ(holder->fClones.GetEntries(), entry + 1);
      ASSERT_EQ(holder->fVector.size(), entry + 1u);
      for (int i = 0; i <= entry; ++i) {
         checkItem(*static_cast<EvolutionItem *>(holder->fClones[i]), entry, i);
         checkItem(holder->fVector[i], entry, i);
      }
   }
   tree->ResetBranchAddresses();
   delete holder;
}
