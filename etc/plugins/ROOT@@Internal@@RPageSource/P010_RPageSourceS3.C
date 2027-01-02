void P010_RPageSourceS3()
{
   TString configfeatures = gROOT->GetConfigFeatures();

   if (configfeatures.Contains("curl")) {
      gPluginMgr->AddHandler("ROOT::Internal::RPageSource", "^ntpl\\+s3\\+http[s]?://",
                             "ROOT::Experimental::Internal::RPageSourceS3", "ROOTNTupleS3",
                             "RPageSourceS3(std::string_view, std::string_view, const ROOT::RNTupleReadOptions &)");
   }
}
