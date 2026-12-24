void P010_RPageSinkS3()
{
   TString configfeatures = gROOT->GetConfigFeatures();

   if (configfeatures.Contains("curl")) {
      gPluginMgr->AddHandler("ROOT::Internal::RPageSink", "^ntpl\\+s3\\+http[s]?://",
                             "ROOT::Experimental::Internal::RPageSinkS3", "ROOTNTupleS3",
                             "RPageSinkS3(std::string_view, std::string_view, const ROOT::RNTupleWriteOptions &)");
   }
}
