int twoInts(){
    gSystem->Load("twoIntsDict");
    auto cl = TClass::GetClass("Holder<TwoInts>");
    if (!cl) return 1;
    if(!cl->HasDictionary()) return 2;
    return 0;
}