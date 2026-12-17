#include "TFile.h"
#include "TKey.h"
#include "TNamed.h"

#include <iostream>
#include <memory>
#include <utility>

// Check that WriteObjectAny persists an explicit key title in an XML file.

void runxmlkeytitle()
{
   {
      std::unique_ptr<TFile> f{TFile::Open("keytitle.xml", "recreate")};
      if (!f) {
         std::cout << "Cannot create keytitle.xml" << std::endl;
         return;
      }

      TNamed obj("object_name", "object title");
      f->WriteObjectAny(&obj, TNamed::Class(), std::make_pair("key_name", "explicit key title"));
   }

   std::unique_ptr<TFile> f{TFile::Open("keytitle.xml")};
   if (!f) {
      std::cout << "Cannot open keytitle.xml" << std::endl;
      return;
   }

   TKey *key = f->GetKey("key_name");
   if (key)
      std::cout << "key title: " << key->GetTitle() << std::endl;
   else
      std::cout << "Cannot find key_name" << std::endl;
}
