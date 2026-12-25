// https://github.com/root-project/root/issues/24638
// A branch reads into the address it is given as if it were the start of the object, so SetBranchAddress must
// refuse a pointer to a base class that does not start there, and still accept one that does.

#include "TFile.h"
#include "TTree.h"

#include <iostream>

// The issue: a base without a vtable in a class with one does not start at the start of the object.
class OffsetBase {
public:
   int x = 123;
   ClassDefNV(OffsetBase, 1);
};

class OffsetDerived : public OffsetBase {
public:
   int y = 456;
   virtual ~OffsetDerived() = default;
   ClassDef(OffsetDerived, 1);
};

// Multiple inheritance: the first base starts at the start of the object, the second does not.
struct OffsetFirst {
   int a = 11;
   ClassDefNV(OffsetFirst, 1);
};

struct OffsetSecond {
   int b = 22;
   ClassDefNV(OffsetSecond, 1);
};

struct OffsetBoth : OffsetFirst, OffsetSecond {
   int c = 33;
   ClassDefNV(OffsetBoth, 1);
};

// The same two shapes when every class has a vtable: the single base now starts at the start of the object, the
// second base still does not.
class VirtualBase {
public:
   int x = 123;
   virtual ~VirtualBase() = default;
   ClassDef(VirtualBase, 1);
};

class VirtualDerived : public VirtualBase {
public:
   int y = 456;
   ClassDefOverride(VirtualDerived, 1);
};

class VirtualFirst {
public:
   int a = 11;
   virtual ~VirtualFirst() = default;
   ClassDef(VirtualFirst, 1);
};

class VirtualSecond {
public:
   int b = 22;
   virtual ~VirtualSecond() = default;
   ClassDef(VirtualSecond, 1);
};

class VirtualBoth : public VirtualFirst, public VirtualSecond {
public:
   int c = 33;
   ClassDefOverride(VirtualBoth, 1);
};

template <typename T>
static T *Read(TTree &t, const char *branch)
{
   T *p = nullptr;
   int rc = t.SetBranchAddress(branch, &p);
   t.GetEntry(0);
   std::cout << branch << ": SetBranchAddress returned " << rc << ", pointer is " << (p ? "set" : "null") << std::endl;
   t.ResetBranchAddresses();
   return p;
}

void execBaseOffset()
{
   {
      TFile f("BaseOffset.root", "RECREATE");
      TTree t("t", "t");
      OffsetDerived derived;
      OffsetBoth both;
      VirtualDerived vderived;
      VirtualBoth vboth;
      t.Branch("derived", &derived);
      t.Branch("derived0", &derived, 32000, 0);
      t.Branch("both", &both);
      t.Branch("vderived", &vderived);
      t.Branch("vboth", &vboth);
      t.Fill();
      f.Write();
   }

   TFile f("BaseOffset.root", "READ");
   auto *t = f.Get<TTree>("t");

   // Refused: the base does not start at the start of the object.
   Read<OffsetBase>(*t, "derived");
   Read<OffsetBase>(*t, "derived0");
   Read<OffsetSecond>(*t, "both");
   Read<VirtualSecond>(*t, "vboth");

   // Accepted: the base starts at the start of the object.
   if (auto p = Read<OffsetFirst>(*t, "both")) {
      std::cout << "   a=" << p->a << std::endl;
      delete static_cast<OffsetBoth *>(p);
   }
   if (auto p = Read<VirtualBase>(*t, "vderived")) {
      auto d = dynamic_cast<VirtualDerived *>(p);
      std::cout << "   x=" << p->x << " y=" << (d ? d->y : -1) << std::endl;
      delete p;
   }
   if (auto p = Read<VirtualFirst>(*t, "vboth")) {
      auto d = dynamic_cast<VirtualBoth *>(p);
      std::cout << "   a=" << p->a << " b=" << (d ? d->b : -1) << " c=" << (d ? d->c : -1) << std::endl;
      delete p;
   }
}
