// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveLogo.hxx>
#include <ROOT/REveManager.hxx>
#include <ROOT/REveRenderData.hxx>
#include <ROOT/RLogger.hxx>

#include "REveAssetDir.hxx"

#include "TSystem.h"

#include <ROOT/REveJson.hxx>

using namespace ROOT::Experimental;
using ROOT::Experimental::Internal::REveAssetDir;

/** \class REveLogo
\ingroup REve
A screen-space image for an overlay scene, such as an experiment logo or a
watermark.

The client draws it as a RenderCore ZLogo, a screen-space ZSprite, whose
outline comes from the image alpha. SetUnits() selects the units of the
position and the size: fractions of the view, so that the logo scales with it,
or CSS pixels from an edge of the view, so that it keeps its size and margin.
The logo can be moved, and resized from its corner grip, in the client only.
Nothing is sent back, so each client places its own copy.

Images are served from the directories registered with SetImageDir() and
AddImageDir(), mapped under "eve-images/", as REveText maps its SDF fonts. An
image is served from the first directory that has it. ROOT does not ship any
images.
*/

std::string REveLogo::sImageDir;

namespace {

////////////////////////////////////////////////////////////////////////////////
/// The image directories, served under "eve-images/".

REveAssetDir &ImageDirs()
{
   static REveAssetDir s_dirs("eve-images/");
   return s_dirs;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
/// Constructor. A `file` that IsRemote() accepts selects kRemote.

REveLogo::REveLogo(std::string_view file, const Text_t *n, const Text_t *t) : REveElement(n, t), fFile(file)
{
   SetPickable(kTRUE); // otherwise it cannot be moved

   if (IsRemote(fFile))
      fSource = kRemote;
}

////////////////////////////////////////////////////////////////////////////////
/// Is the file an absolute URL, to be fetched by the client directly?

bool REveLogo::IsRemote(const std::string &f)
{
   return f.compare(0, 7, "http://") == 0 || f.compare(0, 8, "https://") == 0 || f.compare(0, 2, "//") == 0;
}

////////////////////////////////////////////////////////////////////////////////
/// Check that `dir` is readable and return it with a trailing slash, or an
/// empty string with an error from `tpfx`.

static std::string CheckImageDir(std::string_view dir, const char *tpfx)
{
   std::string sanitized = REveAssetDir::NormalizeDir(std::string(dir));
   if (sanitized.empty()) {
      ::Error(tpfx, "Empty directory given.");
      return {};
   }
   if (gSystem->AccessPathName(sanitized.c_str(), kReadPermission)) {
      ::Error(tpfx, "Image directory '%s' does not exist or is not readable.", sanitized.c_str());
      return {};
   }
   return sanitized;
}

////////////////////////////////////////////////////////////////////////////////
/// Register the directory images are served from, mapped under "eve-images/".
/// It replaces the directories added with AddImageDir(). Mirrors
/// REveText::SetSdfFontDir; can be called before REveManager::Create().

bool REveLogo::SetImageDir(std::string_view dir)
{
   std::string sanitized = CheckImageDir(dir, "REveLogo::SetImageDir");
   if (sanitized.empty())
      return false;

   sImageDir = sanitized;
   ImageDirs().SetUserDir(sImageDir);
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Add a directory images are served from, searched after the ones registered
/// before it. Can be called before REveManager::Create().

bool REveLogo::AddImageDir(std::string_view dir)
{
   std::string sanitized = CheckImageDir(dir, "REveLogo::AddImageDir");
   if (sanitized.empty())
      return false;

   if (sImageDir.empty())
      sImageDir = sanitized;
   ImageDirs().AddUserDir(sanitized);
   return true;
}

////////////////////////////////////////////////////////////////////////////////
/// Stream the file, source, position, size, opacity and resizability.

Int_t REveLogo::WriteCoreJson(REveJson &j, Int_t rnr_offset)
{
   Int_t ret = REveElement::WriteCoreJson(j, rnr_offset);

   j["fFile"] = fFile;
   j["fSource"] = (int)fSource;
   j["fPosX"] = fPosX;
   j["fPosY"] = fPosY;
   j["fSize"] = fSize;
   j["fOpacity"] = fOpacity;
   j["fResizable"] = fResizable;
   j["fUnits"] = (int)fUnits;

   return ret;
}

////////////////////////////////////////////////////////////////////////////////
/// The units of the position and the size.
///
/// - kViewport, the default: the position is in the (0,1) overlay box and the
///   image is centred on it; the size is a fraction of the view's height.
/// - kPixels: the position is the distance in CSS pixels from an edge of the
///   view to the near edge of the image, x >= 0 from the left, x < 0 from the
///   right, y >= 0 from the bottom, y < 0 from the top; an offset in (-1, 0)
///   puts the image flush with the right or the top edge. The size is in CSS
///   pixels.
///
/// The position and the size are read in the units the logo has when it is
/// drawn, so the order of the setters does not matter.

void REveLogo::SetUnits(EUnits u)
{
   if (u != kViewport && u != kPixels) {
      R__LOG_ERROR(REveLog()) << "REveLogo::SetUnits(): no units " << (int)u;
      return;
   }
   fUnits = u;
   StampObjProps();
}

////////////////////////////////////////////////////////////////////////////////
/// Name the client maker, makeLogo. The render data has no entries: the
/// client loads the image named in the core JSON.

void REveLogo::BuildRenderData()
{
   fRenderData = std::make_unique<REveRenderData>("makeLogo");
}
