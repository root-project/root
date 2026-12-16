

double dude() {
   const ULong64_t large = (ULong64_t{1} << 32);
   ROOT::Internal::TStlObjProxy<double> objectProxy;
   if (objectProxy[0] != 0. || objectProxy[large] != 0. || objectProxy[-1] != 0. ||
       myvec[large] != 0. || myvec[-1] != 0. || myvec[myvec.GetEntries()] != 0. ||
       myvecvec[large].size() != 0 || myvecvec[-1].size() != 0 ||
       myvecvec[myvecvec.GetEntries()].size() != 0 || myvec[0] != 3. || myvec[0u] != 3.) {
      fprintf(stderr, "proxy bounds check failed\n");
      return 0;
   }
   for(size_t i=0; i< myvec->size(); ++i) {
      double dval = myvec[i];
      fprintf(stdout,"myvec[%zu]==%g\n",i,dval);
   }
   for (ULong64_t j = 0; j < myvecvec.GetEntries(); ++j) {
      fprintf(stdout,"myvecvec size: %llu\n",myvecvec.GetEntries());
      for(size_t i=0; i< myvecvec[j].size(); ++i) {
         double dval = myvecvec[j][i];
         fprintf(stdout,"ptrmyvec[%llu][%zu]==%g\n",j,i,dval);
      }
   }
   return 3;
}
