#include "ntuple_test.hxx"
#include "ntuple_fork.hxx"
#include "ntuple_test_evolution.hxx"
#include <TSystem.h>

static void DoMerge(std::initializer_list<std::reference_wrapper<const FileRaii>> inputPaths, const FileRaii &outPath,
                    ENTupleMergingMode mergeMode = {})
{
   std::vector<std::unique_ptr<RPageSource>> sources;
   for (const auto &path : inputPaths)
      sources.push_back(RPageSource::Create("ntuple", path.get().GetPath(), RNTupleReadOptions()));
   std::vector<RPageSource *> sourcePtrs;
   for (const auto &s : sources)
      sourcePtrs.push_back(s.get());

   auto destination = std::make_unique<RPageSinkFile>("ntuple", outPath.GetPath(), RNTupleWriteOptions());
   RNTupleMerger merger{std::move(destination)};
   auto mergeOpts = RNTupleMergeOptions();
   mergeOpts.fMergingMode = mergeMode;
   auto res = merger.Merge(sourcePtrs, mergeOpts);
   ASSERT_TRUE(bool(res)) << res.GetError()->GetReport();
}

template <typename T>
static std::ostream &operator<<(std::ostream &s, const std::optional<T> &o)
{
   if (o)
      s << *o;
   else
      s << "(nullopt)";
   return s;
}

static std::string FormatTemplate(std::string_view templ, int i)
{
   // Replace all instances of '%d' in the assign template string with `i`.
   // We can't use TString::Format() since we have an unknown number of arguments.
   // This is not a great way of doing it (rescanning the string every iteration), but it's good enough for this
   // test.
   auto line = std::string(templ);
   const auto replacement = std::to_string(i);
   const auto replLen = replacement.size();
   auto idx = line.find("%d");
   while (idx != std::string::npos) {
      line = line.substr(0, idx) + replacement + line.substr(idx + 2);
      if (idx + replLen >= line.size())
         break;
      idx = line.find("%d");
   }
   return line;
}

static void CheckFieldDescriptorsAreEquivalent(const ROOT::RFieldDescriptor &a, const ROOT::RFieldDescriptor &b)
{
   std::stringstream errs;

#define CompareDescField(What) \
   if (a.What() != b.What())   \
   errs << "\n - " #What "() differs: " << a.What() << " vs " << b.What()

   CompareDescField(GetFieldVersion);
   CompareDescField(GetTypeVersion);
   CompareDescField(GetFieldName);
   CompareDescField(GetFieldDescription);
   CompareDescField(GetTypeName);
   CompareDescField(GetTypeAlias);
   CompareDescField(GetNRepetitions);
   CompareDescField(GetStructure);
   CompareDescField(GetLinkIds().size);
   CompareDescField(GetLogicalColumnIds().size);
   CompareDescField(GetTypeChecksum);
   CompareDescField(IsSoACollection);

#undef CompareDescField

   const auto errStr = errs.str();
   if (!errStr.empty()) {
      FAIL() << "field descriptors for '" << a.GetFieldName() << "' are different:" << errStr;
   }
}

static void CompareOnDiskInfo(const FileRaii &withDict, const FileRaii &withoutDict, std::string_view containerType,
                              std::string_view readTemplate)
{
   auto opts = RNTupleDescriptor::RCreateModelOptions();
   opts.SetEmulateUnknownTypes(true);
   auto reader1 = RNTupleReader::Open(opts, "ntuple", withDict.GetPath());
   auto reader2 = RNTupleReader::Open(opts, "ntuple", withoutDict.GetPath());
   const auto &desc1 = reader1->GetDescriptor();
   const auto &desc2 = reader2->GetDescriptor();

   // Verify that all fields in desc1 are also there in desc2 and they look the same.
   std::unordered_set<std::string> fieldsVisited;
   std::vector<ROOT::DescriptorId_t> toVisit;
   toVisit.push_back(desc1.GetFieldZeroId());
   while (!toVisit.empty()) {
      auto rootId = toVisit.back();
      toVisit.pop_back();
      for (const auto &fdesc1 : desc1.GetFieldIterable(rootId)) {
         const auto fqName = desc1.GetQualifiedFieldName(fdesc1.GetId());
         const auto &fdescId2 = desc2.FindFieldId(fqName);
         ASSERT_NE(fdescId2, ROOT::kInvalidDescriptorId);
         const auto &fdesc2 = desc2.GetFieldDescriptor(fdescId2);
         CheckFieldDescriptorsAreEquivalent(fdesc1, fdesc2);

         fieldsVisited.emplace(fqName);
         toVisit.emplace_back(fdesc1.GetId());
      }
   }

   // Make sure we desc2 doesn't contain any extra field
   toVisit.clear();
   toVisit.push_back(desc2.GetFieldZeroId());
   while (!toVisit.empty()) {
      auto rootId = toVisit.back();
      toVisit.pop_back();
      for (const auto &fdesc2 : desc2.GetFieldIterable(rootId)) {
         const auto fqName = desc2.GetQualifiedFieldName(fdesc2.GetId());
         EXPECT_EQ(fieldsVisited.count(fqName), 1);
         toVisit.emplace_back(fdesc2.GetId());
      }
   }

   // Check data
   ASSERT_EQ(reader1->GetNEntries(), reader2->GetNEntries());
   void *ptr1 = reader1->GetModel().GetDefaultEntry().GetPtr<void>("f").get();
   void *ptr2 = reader2->GetModel().GetDefaultEntry().GetPtr<void>("f").get();
   // const auto &m1 = reader1->GetModel().GetDefaultEntry().GetPtr<std::map<std::string,CustomMergeMap>>("f");
   ASSERT_NE(ptr1, nullptr);
   ASSERT_NE(ptr2, nullptr);
   DeclarePointer(containerType, "p", ptr1);
   for (auto idx : reader1->GetEntryRange()) {
      reader1->LoadEntry(idx);
      reader2->LoadEntry(idx);

      const auto expr = FormatTemplate(readTemplate, idx);

      // reassign the pointer `p` first to ptr1 then to ptr2 to evaluate the read template
      auto ptrString = std::to_string(reinterpret_cast<std::uintptr_t>(ptr1));
      auto decl = std::string("p = reinterpret_cast<") + std::string(containerType) + "*>(" + ptrString + ")";
      ASSERT_TRUE(gInterpreter->Declare(decl.c_str()));
      EXPECT_EVALUATE_EQ(expr.c_str(), true);

      ptrString = std::to_string(reinterpret_cast<std::uintptr_t>(ptr2));
      decl = std::string("p = reinterpret_cast<") + std::string(containerType) + "*>(" + ptrString + ")";
      ASSERT_TRUE(gInterpreter->Declare(decl.c_str()));
      EXPECT_EVALUATE_EQ(expr.c_str(), true);
   }
}

TEST(RNTupleMergeEmulated, MergeEmulatedSimple)
{
   // Merge two files containing a simple class field with no dictionary
   FileRaii fileGuard1("test_ntuple_merge_emulated1.root");
   FileRaii fileGuard2("test_ntuple_merge_emulated2.root");
   FileRaii fileGuardOut("test_ntuple_merge_emulated_out.root");

   EXPECT_NO_STREAMER_OR_DICTIONARY();

   ExecInFork([&] {
      fileGuard1.PreserveFile();
      fileGuard2.PreserveFile();

      ASSERT_TRUE(gInterpreter->Declare(R"(
         struct CustomMergeSimple {
            int fInt1 = 1;
            int fInt2 = 2;
            ClassDefNV(CustomMergeSimple, 2);
         };
      )"));

      auto model = RNTupleModel::Create();
      model->AddField(RFieldBase::Create("f", "CustomMergeSimple").Unwrap());

      auto writer = RNTupleWriter::Recreate(model->Clone(), "ntuple", fileGuard1.GetPath());
      auto writer2 = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());

      void *ptr = writer->GetModel().GetDefaultEntry().GetPtr<void>("f").get();
      void *ptr2 = writer2->GetModel().GetDefaultEntry().GetPtr<void>("f").get();
      DeclarePointer("CustomMergeSimple", "ptr", ptr);
      DeclarePointer("CustomMergeSimple", "ptr2", ptr2);

      ProcessLine("ptr->fInt1 = 11;");
      ProcessLine("ptr->fInt2 = 22;");
      writer->Fill();

      ProcessLine("ptr2->fInt1 = 22;");
      ProcessLine("ptr2->fInt2 = 44;");
      writer2->Fill();
      ProcessLine("ptr2->fInt1 = 33;");
      ProcessLine("ptr2->fInt2 = 66;");
      writer2->Fill();

      writer.reset();
      writer2.reset();
   });

   DoMerge({fileGuard1, fileGuard2}, fileGuardOut);

   {
      auto reader = RNTupleReader::Open("ntuple", fileGuardOut.GetPath());
      try {
         reader->GetModel();
         FAIL() << "reading back the merged file without fEmulateUnknownTypes should fail";
      } catch (const ROOT::RException &ex) {
         ASSERT_THAT(ex.GetError().GetReport(), testing::HasSubstr("unknown type"));
      }
   }

   auto opts = RNTupleDescriptor::RCreateModelOptions();
   opts.SetEmulateUnknownTypes(true);
   auto reader = RNTupleReader::Open(opts, "ntuple", fileGuardOut.GetPath());
   EXPECT_EQ(reader->GetNEntries(), 3);

   auto vInt1 = reader->GetView<int>("f.fInt1");
   auto vInt2 = reader->GetView<int>("f.fInt2");
   for (auto idx : reader->GetEntryRange()) {
      EXPECT_EQ(vInt1(idx), 11 * (idx + 1));
      EXPECT_EQ(vInt2(idx), 22 * (idx + 1));
   }
}

struct RNTupleMergeEmulatedParams {
   std::string fClassName;
   std::string fContainerType;
   // A format string with an arbitrary amount of '%d', which will be converted to 0, 1, ...
   // No formatter other than %d is converted.
   // This is used to assign values to the container of type fContainerType before filling.
   // The container is passed in as the pointer `p`.
   std::string fAssignTemplate;
   // Like AssignTemplate but used for reading. It is a boolean expression that must return true when %d are replaced
   // with the entry index.
   std::string fReadTemplate;

   RNTupleMergeEmulatedParams(std::string_view className, std::string_view containerType,
                              std::string_view assignTemplate, std::string_view readTemplate)
      : fClassName(className),
        fContainerType(containerType),
        fAssignTemplate(assignTemplate),
        fReadTemplate(readTemplate)
   {
   }
};

// Used by gtest
std::ostream &operator<<(std::ostream &stream, const RNTupleMergeEmulatedParams &params)
{
   return stream << "className: " << params.fClassName << ", container: " << params.fContainerType << "\n";
}

struct RNTupleMergeEmulated : public ::testing::TestWithParam<RNTupleMergeEmulatedParams> {};

TEST_P(RNTupleMergeEmulated, MergeLateEmulated)
{
   // Union-merge two files, the first containing an empty ntuple and the second a simple class field with no dictionary
   FileRaii fileGuard1("test_ntuple_merge_late_emulated1.root");
   FileRaii fileGuard2("test_ntuple_merge_late_emulated2.root");
   FileRaii fileGuardOut("test_ntuple_merge_late_emulated_out.root");
   FileRaii fileGuardOut2("test_ntuple_merge_late_emulated_out2.root");

   EXPECT_NO_STREAMER_OR_DICTIONARY();

   const auto &param = RNTupleMergeEmulated::GetParam();

   ExecInFork([&] {
      fileGuard1.PreserveFile();
      fileGuard2.PreserveFile();

      ASSERT_TRUE(gInterpreter->Declare("#include \"CustomStruct.hxx\""));
      ASSERT_EQ(gSystem->Load("libCustomStruct"), 0);
      ASSERT_TRUE(TClass::GetClass(param.fClassName.c_str())->IsLoaded());
      ASSERT_TRUE(TClass::GetClass(param.fContainerType.c_str())->IsLoaded());

      {
         auto writer = RNTupleWriter::Recreate(ROOT::RNTupleModel::Create(), "ntuple", fileGuard1.GetPath());
         writer->Fill();
         writer->Fill();
         writer->Fill();
      }

      auto model = RNTupleModel::Create();
      model->AddField(RFieldBase::Create("f", param.fContainerType).Unwrap());
      auto writer2 = RNTupleWriter::Recreate(std::move(model), "ntuple", fileGuard2.GetPath());

      void *ptr2 = writer2->GetModel().GetDefaultEntry().GetPtr<void>("f").get();
      DeclarePointer(param.fContainerType, "p", ptr2);

      for (int i = 0; i < 10; ++i) {
         // NOTE: start from 3 because we have 3 prior empty entries, and this makes it easier to check the data later
         // via param.fReadTemplate
         const auto line = FormatTemplate(param.fAssignTemplate, i + 3);
         ProcessLine(line.c_str());
         writer2->Fill();
      }

      writer2.reset();

      DoMerge({fileGuard1, fileGuard2}, fileGuardOut, ENTupleMergingMode::kUnion);
   });

   // Gather the input sources
   gInterpreter->SetClassAutoLoading(false);
   DoMerge({fileGuard1, fileGuard2}, fileGuardOut2, ENTupleMergingMode::kUnion);
   const auto *cls = TClass::GetClass(param.fClassName.c_str());
   EXPECT_FALSE(cls && cls->IsLoaded());
   cls = TClass::GetClass(param.fContainerType.c_str());
   EXPECT_FALSE(cls && cls->IsLoaded());

   ExecInFork([&] {
      // We need to load the class to perform the comparison.
      // We do it in a separate fork so we don't "pollute" the main thread with the dictionaries for future tests.
      ASSERT_TRUE(gInterpreter->Declare("#include \"CustomStruct.hxx\""));
      ASSERT_EQ(gSystem->Load("libCustomStruct"), 0);
      ASSERT_TRUE(TClass::GetClass(param.fClassName.c_str())->IsLoaded());
      ASSERT_TRUE(TClass::GetClass(param.fContainerType.c_str())->IsLoaded());
      CompareOnDiskInfo(fileGuardOut, fileGuardOut2, param.fContainerType, param.fReadTemplate);
   });
}

INSTANTIATE_TEST_SUITE_P(
   Seq, RNTupleMergeEmulated,
   testing::Values(RNTupleMergeEmulatedParams{"CustomMergeBasic", "CustomMergeBasic", "p->fA = %d", "p->fA"},
                   RNTupleMergeEmulatedParams{"CustomMergeVec", "std::vector<CustomMergeVec>", "p->emplace_back(%d)",
                                              "(%d > 2) ? p->at(%d - 3).fA == %d : p->empty()"},
                   RNTupleMergeEmulatedParams{"CustomMergeMap", "std::map<std::string, CustomMergeMap>",
                                              "p->try_emplace(\"%d\", CustomMergeMap{%d})",
                                              "(%d > 2) ? (p->at(\"%d\").fA == %d) : p->empty()"},
                   RNTupleMergeEmulatedParams{"CustomMergeSet", "std::set<CustomMergeSet>",
                                              "p->emplace(CustomMergeSet{%d})",
                                              "(%d > 2) ? (p->find(CustomMergeSet{%d})->fA == %d) : p->empty()"},
                   RNTupleMergeEmulatedParams{"CustomMergePair", "std::pair<CustomMergePair, CustomMergePair>",
                                              "*p = std::make_pair<CustomMergePair>(%d, %d)",
                                              "(%d > 2) ? (p->first.fA == %d && p->second.fA == %d) : true"})
   // TODO: tuple currently does not support emulation
   // RNTupleMergeEmulatedParams{"CustomMergeTuple",
   //                            "std::tuple<CustomMergeTuple, CustomMergeTuple, CustomMergeTuple>",
   //                            "*p = std::make_tuple<CustomMergeTuple>(%d, %d, %d)"})
);
