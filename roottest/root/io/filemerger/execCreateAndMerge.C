void execCreateAndMerge() {
   //--------------------------------------------------------------------------
   for ( Int_t ifile = 0 ; ifile < 4 ; ifile++ ) {
      auto fname = TString::Format("a_file_%d.root",ifile);
      auto outputFile = TFile::Open(fname, "RECREATE");
      auto objname = TString::Format("namedObj%d",ifile);
      TNamed namedObj(objname, objname);
      namedObj.Write();
      outputFile->Close();
      delete outputFile;
   }
   std::cout << "4 a files created" << std::endl;
   //--------------------------------------------------------------------------
   //--------------------------------------------------------------------------
   for ( Int_t ifile = 0 ; ifile < 4 ; ifile++ ) {
      auto fname = TString::Format("b_file_%d.root",ifile);
      auto outputFile = TFile::Open(fname, "RECREATE");
      TNamed namedObj("namedObj","namedObj");
      namedObj.Write();
      outputFile->Close();
      delete outputFile;
   }
   std::cout << "4 b files created" << std::endl;
   //--------------------------------------------------------------------------
   //--------------------------------------------------------------------------
   TFileMerger aMerger(kFALSE);
   for ( Int_t ifile = 0 ; ifile < 4 ; ifile++ ) {
      auto fname = TString::Format("a_file_%d.root",ifile);
      auto inFile = TFile::Open(fname);
      aMerger.AddFile(inFile);
   }
   aMerger.OutputFile("a_file.root");
   aMerger.Merge();
   std::cout << "4 a files merged" << std::endl;
   //--------------------------------------------------------------------------
   //--------------------------------------------------------------------------
   TFileMerger bMerger(kFALSE);
   for (Int_t ifile = 0 ; ifile < 4 ; ifile++ ) {
      auto fname = TString::Format("b_file_%d.root",ifile);
      auto inFile = TFile::Open(fname);
      bMerger.AddFile(inFile);
   }
   bMerger.OutputFile("b_file.root");
   bMerger.Merge();
   std::cout << "4 b files merged" << std::endl;
   //--------------------------------------------------------------------------
   //--------------------------------------------------------------------------
   auto inAFile = TFile::Open("a_file.root");
   std::cout << "******* MERGED A FILE ******** 4 objects with different names" << std::endl;
   inAFile->ls();
   delete inAFile;
   std::cout << "******************************" << std::endl;
   //--------------------------------------------------------------------------
   //--------------------------------------------------------------------------
   auto inBFile = TFile::Open("b_file.root");
   std::cout << "******* MERGED B FILE ******** 4 objects with the same names" << std::endl;
   inBFile->ls();
   delete inBFile;
   std::cout << "******************************" << std::endl;
   //--------------------------------------------------------------------------
}
