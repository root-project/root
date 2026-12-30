// @(#)root/eve7:$Id$
// Authors: Matevz Tadel & Alja Mrak-Tadel: 2006, 2007

/*************************************************************************
 * Copyright (C) 1995-2019, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include <ROOT/REveManager.hxx>

#include <ROOT/REveCamera.hxx>
#include <ROOT/REveUtil.hxx>
#include <ROOT/REveSelection.hxx>
#include <ROOT/REveViewer.hxx>
#include <ROOT/REveWindowManager.hxx>
#include <ROOT/REveScene.hxx>
#include <ROOT/REveSceneInfo.hxx>
#include <ROOT/REveClient.hxx>
#include <ROOT/RWebWindow.hxx>
#include <ROOT/RLogger.hxx>
#include <ROOT/REveSystem.hxx>
#include <ROOT/RWebWindowsManager.hxx>
#include <ROOT/REveGeoTopNode.hxx>
#include <ROOT/REveText.hxx>

#include "TGeoManager.h"
#include "TGeoMatrix.h"
#include "TObjString.h"
#include "TROOT.h"
#include "TSystem.h"
#include "TFile.h"
#include "TMap.h"
#include "TExMap.h"
#include "TEnv.h"
#include "TError.h"
#include "TColor.h"
#include "TPRegexp.h"
#include "TClass.h"
#include "THttpServer.h"
#include "TTimer.h"
#include "TApplication.h"
#include "TBufferJSON.h"

#include "REveAssetDir.hxx"

#include <algorithm>
#include <charconv>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <iostream>
#include <system_error>
#include <thread>

#if defined(R__LINUX) || defined(R__MACOSX)
#include <pthread.h>
#endif

using namespace ROOT::Experimental;
namespace REX = ROOT::Experimental;

REveManager *REX::gEve = nullptr;

struct MIR_TL_Data_t
{
   std::vector<REveScene*> addedWatch;
   std::vector<REveScene*> removedWatch;

   void reset() {
      addedWatch.clear();
      removedWatch.clear();
   }
};

// Log entries for the clients, from any thread; the next EndChanges takes them.
std::mutex gEveLogMutex;
std::vector<ROOT::RLogEntry> gEveLogEntries;
thread_local MIR_TL_Data_t gMIRData;

namespace {

/// Stack size of the calling thread in bytes, or 0 if it cannot be determined.
size_t CurrentThreadStackSize()
{
#if defined(R__LINUX)
   size_t size = 0;
   pthread_attr_t attr;
   if (pthread_getattr_np(pthread_self(), &attr) == 0) {
      pthread_attr_getstacksize(&attr, &size);
      pthread_attr_destroy(&attr);
   }
   return size;
#elif defined(R__MACOSX)
   return pthread_get_stacksize_np(pthread_self());
#else
   return 0;
#endif
}

////////////////////////////////////////////////////////////////////////////////
/// Rewrite a client's "FILEDIALOG:" message so that the dialog shows the
/// directory `dir` and cannot change it. Returns an empty string when the
/// message does not parse as RFileDialog::Embed() expects.

std::string FixFileDialogMessage(const std::string &msg, const std::string &dir)
{
   // The message is the prefix "FILEDIALOG:" and a JSON array: kind, file name,
   // channel id, then the options and the filters. The JSON parser throws on
   // malformed text.
   std::unique_ptr<std::vector<std::string>> arr;
   try {
      arr = TBufferJSON::FromJSON<std::vector<std::string>>(msg.substr(11));
   } catch (const std::exception &) {
      return "";
   }
   if (!arr || arr->size() < 3)
      return "";

   // The client's path options are removed wherever they are, so none of them
   // can follow the ones inserted below.
   for (std::size_t i = 3; i < arr->size();) {
      const std::string &a = (*arr)[i];
      if (a == "__canChangePath__" || a == "__cannotChangePath__")
         arr->erase(arr->begin() + i);
      else if (a == "__workingPath__")
         arr->erase(arr->begin() + i, arr->begin() + std::min(i + 2, arr->size()));
      else
         ++i;
   }

   // The dialog starts in the directory of the file name and stays there when
   // the working path does not exist, so the file name moves into `dir`.
   std::string &fname = (*arr)[1];
   auto separ = fname.find_last_of("/\\");
   if (separ != std::string::npos)
      fname.erase(0, separ + 1);
   fname = (dir == "/" ? dir : dir + "/") + fname;

   std::vector<std::string> opts{"__cannotChangePath__", "__workingPath__", dir};
   arr->insert(arr->begin() + 3, opts.begin(), opts.end());

   return "FILEDIALOG:" + std::string(TBufferJSON::ToJSON(arr.get()).Data());
}

} // namespace

/** \class REveManager
\ingroup REve
\ingroup webwidgets

\brief Central application manager for web-based REve.

Manages elements, GUI, GL scenes and GL viewers.

Following parameters can be specified in .rootrc file

WebEve.DisableShow:   1  # do not start new web browser when REveManager::Show is called
WebEve.HTimeout:     200 # timeout in ms for elements highlight
WebEve.TableRowHeight: 33  # size of each row in pixels in the Table view, can be used to make design more compact
*/

////////////////////////////////////////////////////////////////////////////////

REveManager::REveManager()
   : // (Bool_t map_window, Option_t* opt) :
     fExcHandler(nullptr), fVizDB(nullptr), fVizDBReplace(kTRUE), fVizDBUpdate(kTRUE), fGeometries(nullptr),
     fGeometryAliases(nullptr),
     fKeepEmptyCont(kFALSE)
{
   // Constructor.

   static const REveException eh("REveManager::REveManager ");

   if (REX::gEve)
      throw eh + "There can be only one REve!";

   REX::gEve = this;

   fServerStatus.fPid = gSystem->GetPid();
   fServerStatus.fTStart = std::time(nullptr);

   fExcHandler = new RExceptionHandler;

   fGeometries = new TMap;
   fGeometries->SetOwnerKeyValue();
   fGeometryAliases = new TMap;
   fGeometryAliases->SetOwnerKeyValue();
   fVizDB = new TMap;
   fVizDB->SetOwnerKeyValue();

   fElementIdMap[0] = nullptr; // do not increase count for null element.

   fWorld = new REveScene("EveWorld", "Top-level Eve Scene");
   fWorld->IncDenyDestroy();
   AssignElementId(fWorld);

   fSelectionList = new REveElement("Selection List");
   fSelectionList->SetChildClass(TClass::GetClass<REveSelection>());
   fSelectionList->IncDenyDestroy();
   fWorld->AddElement(fSelectionList);
   fSelection = new REveSelection("Global Selection", "", kRed, kViolet, REveSelection::kRoleSelection);
   fSelection->IncDenyDestroy();
   fSelectionList->AddElement(fSelection);
   fHighlight = new REveSelection("Global Highlight", "", kGreen, kCyan, REveSelection::kRoleHighlight);
   fHighlight->IncDenyDestroy();
   fSelectionList->AddElement(fHighlight);

   fViewers = new REveViewerList("Viewers");
   fViewers->IncDenyDestroy();
   fWorld->AddElement(fViewers);

   fScenes = new REveSceneList("Scenes");
   fScenes->IncDenyDestroy();
   fWorld->AddElement(fScenes);

   // --------------------------------
   // Create camera list
   // --------------------------------
   fCameras = new REveElement("Cameras", "Camera list");
   fCameras->IncDenyDestroy();
   fWorld->AddElement(fCameras);

   // The client finds the window manager by class.
   fWindowManager = new REveWindowManager("WindowManager", "Layout of viewers");
   fWindowManager->IncDenyDestroy();
   fWorld->AddElement(fWindowManager);

   fGlobalScene = new REveScene("Geometry scene");
   fGlobalScene->IncDenyDestroy();
   fScenes->AddElement(fGlobalScene);

   fEventScene = new REveScene("Event scene");
   fEventScene->IncDenyDestroy();
   fScenes->AddElement(fEventScene);

   {
      REveViewer *v = SpawnNewViewer("Default Viewer");
      v->AddScene(fGlobalScene);
      v->AddScene(fEventScene);
   }

   // !!! AMT increase threshold to enable color pick on client
   TColor::SetColorThreshold(0.1);

   // allow multiple connections
   ROOT::RWebWindowsManager::SetSingleConnMode(false);

   fWebWindow = ROOT::RWebWindow::Create();
   fWebWindow->UseServerThreads();
   fWebWindow->SetDefaultPage("file:rootui5sys/eve7/index.html");

   // Serve the SDF font and image directories, which can be set before the manager exists.
   REX::Internal::REveAssetDir::RegisterAll();

   Int_t htimeout = gEnv->GetValue("WebEve.HTimeout", 250);
   Int_t table_row_height = gEnv->GetValue("WebEve.TableRowHeight", 0);
   fWebWindow->SetUserArgs(Form("{ HTimeout: %d, TableRowHeight: %d }", htimeout, table_row_height));

   // this is call-back, invoked when message received via websocket
   fWebWindow->SetCallBacks([this](unsigned connid) { WindowConnect(connid); },
                            [this](unsigned connid, const std::string &arg) { WindowData(connid, arg); },
                            [this](unsigned connid) { WindowDisconnect(connid); });
   fWebWindow->SetGeometry(900, 700); // configure predefined window geometry
   fWebWindow->SetConnLimit(100);     // maximal number of connections
   fWebWindow->SetMaxQueueLength(1000); // number of allowed entries in the window queue

   // The hover tooltip of GL viewers is drawn with this SDF font. Asserting it
   // also serves the sdf-fonts/ location, which otherwise only happens when an
   // REveText or viewer axes are created.
   {
      std::string fn = "LiberationSerif-Regular";
      REveText::AssertSdfFont(fn, std::string(TROOT::GetDataDir().Data()) + "/fonts/" + fn + ".ttf");
   }

   fMIRExecThread = std::thread{[this] { MIRExecThread(); }};

   // activate interpreter error report
   gInterpreter->ReportDiagnosticsToErrorHandler();
   SetErrorHandler(ErrorHandler);
}

////////////////////////////////////////////////////////////////////////////////
/// Destructor.

REveManager::~REveManager()
{
   fMIRExecThread.join();

   // QQQQ How do we stop THttpServer / fWebWindow?

   fGlobalScene->DecDenyDestroy();
   fEventScene->DecDenyDestroy();
   fScenes->DestroyScenes();
   fScenes->DecDenyDestroy();
   // Not needed - no more top-items: fScenes->Destroy();
   fScenes = nullptr;

   fViewers->DestroyElements();
   fViewers->DecDenyDestroy();
   // Not needed - no more top-items: fViewers->Destroy();
   fViewers = nullptr;

   // fWindowManager->DestroyWindows();
   // fWindowManager->DecDenyDestroy();
   // fWindowManager->Destroy();
   // fWindowManager = 0;

   fHighlight->DecDenyDestroy();
   fSelection->DecDenyDestroy();

   delete fGeometryAliases;
   delete fGeometries;
   delete fVizDB;
   delete fExcHandler;
}

////////////////////////////////////////////////////////////////////////////////
/// Create a new GL viewer.

REveViewer *REveManager::SpawnNewViewer(const char *name, const char *title)
{
   REveViewer *v = new REveViewer(name, title);
   fViewers->AddElement(v);
   return v;
}

////////////////////////////////////////////////////////////////////////////////
/// Create a new scene.

REveScene *REveManager::SpawnNewScene(const char *name, const char *title)
{
   REveScene *s = new REveScene(name, title);
   AddElement(s, fScenes);
   return s;
}

void REveManager::RegisterRedraw3D()
{
   printf("REveManager::RegisterRedraw3D() obsolete\n");
}

////////////////////////////////////////////////////////////////////////////////
/// Perform 3D redraw of scenes and viewers whose contents has
/// changed.

void REveManager::DoRedraw3D()
{
   printf("REveManager::DoRedraw3D() obsolete\n");
}

////////////////////////////////////////////////////////////////////////////////
/// Perform 3D redraw of all scenes and viewers.

void REveManager::FullRedraw3D(Bool_t /*resetCameras*/, Bool_t /*dropLogicals*/)
{
   printf("REveManager::FullRedraw3D() obsolete\n");
}

////////////////////////////////////////////////////////////////////////////////
/// Clear all selection objects. Can make things easier for EVE when going to
/// the next event. Still, destruction os selected object should still work
/// correctly as long as it is executed within a change cycle.

void REveManager::ClearAllSelections()
{
   for (auto el : fSelectionList->fChildren) {
      dynamic_cast<REveSelection *>(el)->ClearSelection();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Add an element. If parent is not specified it is added into
/// current event (which is created if does not exist).

void REveManager::AddElement(REveElement *element, REveElement *parent)
{
   if (parent == nullptr) {
      // XXXX
   }

   parent->AddElement(element);
}

////////////////////////////////////////////////////////////////////////////////
/// Add a global element, i.e. one that does not change on each
/// event, like geometry or projection manager.
/// If parent is not specified it is added to a global scene.

void REveManager::AddGlobalElement(REveElement *element, REveElement *parent)
{
   if (!parent)
      parent = fGlobalScene;

   parent->AddElement(element);
}

////////////////////////////////////////////////////////////////////////////////
/// Remove element from parent.

void REveManager::RemoveElement(REveElement *element, REveElement *parent)
{
   parent->RemoveElement(element);
}

////////////////////////////////////////////////////////////////////////////////
/// Lookup ElementId in element map and return corresponding REveElement*.
/// Returns nullptr if the id is not found

REveElement *REveManager::FindElementById(ElementId_t id) const
{
   auto it = fElementIdMap.find(id);
   return (it != fElementIdMap.end()) ? it->second : nullptr;
}

////////////////////////////////////////////////////////////////////////////////
/// Assign a unique ElementId to given element.

void REveManager::AssignElementId(REveElement *element)
{
   static const REveException eh("REveManager::AssignElementId ");

   if (fNumElementIds == fMaxElementIds)
      throw eh + "ElementId map is full.";

next_free_id:
   while (fElementIdMap.find(++fLastElementId) != fElementIdMap.end())
      ;
   if (fLastElementId == 0)
      goto next_free_id;
   // MT - alternatively, we could spawn a thread to find next thousand or so ids and
   // put them in a vector of ranges. Or collect them when they are freed.
   // Don't think this won't happen ... online event display can run for months
   // and easily produce 100000 objects per minute -- about a month to use up all id space!

   element->fElementId = fLastElementId;
   fElementIdMap.insert(std::make_pair(fLastElementId, element));
   ++fNumElementIds;
}

////////////////////////////////////////////////////////////////////////////////
/// Activate EVE browser (summary view) for specified element id

void REveManager::BrowseElement(ElementId_t id)
{
   REveJson msg = {};
   msg["content"] = "BrowseElement";
   msg["id"] = id;

   fWebWindow->Send(0, msg.dump());
}

////////////////////////////////////////////////////////////////////////////////
/// Ask every connected client to grab its GL viewers and POST each image to an
/// image collector. Each client posts the views it shows, all tagged with the
/// same `event_id`.
///
/// The body is `application/octet-stream`, width*height*4 bytes of RGBA8 with
/// straight alpha and no background, so it composites onto any backdrop.
/// Headers X-Width, X-Height, X-Event-ID and X-View-Type describe it; X-Flip-Y
/// is 1 when the rows are in WebGL bottom-up order. RenderCore's
/// util/image-gator.js is a reference receiver. The default collector is on
/// loopback; a remote one needs TLS and authentication.
///
/// \param event_id  tag recorded with the image, e.g. run/lumi/event
/// \param url       collector endpoint; empty takes rootrc `WebEve.ImageGatorUrl`,
///                  which defaults to http://localhost:3000/capture
/// \param scale     multiplier on the viewer viewport; 1 is what the operator sees
/// \param viewers   restrict to these viewer names; empty means all of them

void REveManager::GrabImages(std::string_view event_id, std::string_view url, int scale,
                             const std::vector<std::string> &viewers)
{
   std::string dest(url);
   if (dest.empty())
      dest = gEnv->GetValue("WebEve.ImageGatorUrl", "http://localhost:3000/capture");

   REveJson msg = {};
   // clang-format off
   msg["content"]  = "GrabImage";
   msg["event_id"] = std::string(event_id);
   msg["url"]      = dest;
   msg["scale"]    = scale;
   msg["viewers"]  = viewers;
   // clang-format on

   fWebWindow->Send(0, msg.dump());
}

////////////////////////////////////////////////////////////////////////////////
/// Called from REveElement prior to its destruction so the
/// framework components (like object editor) can unreference it.

void REveManager::PreDeleteElement(REveElement *el)
{
   if (el->fImpliedSelected > 0) {
      for (auto slc : fSelectionList->fChildren) {
         REveSelection *sel = dynamic_cast<REveSelection *>(slc);
         sel->RemoveImpliedSelectedReferencesTo(el);
      }

      if (el->fImpliedSelected != 0)
         Error("REveManager::PreDeleteElement", "ImpliedSelected not zero (%d) after cleanup of selections.",
               el->fImpliedSelected);
   }
   // Primary selection deregistration is handled through Niece removal from Aunts.

   if (el->fElementId != 0) {
      auto it = fElementIdMap.find(el->fElementId);
      if (it != fElementIdMap.end()) {
         if (it->second == el) {
            fElementIdMap.erase(it);
            --fNumElementIds;
         } else
            Error("PreDeleteElement", "element ptr in ElementIdMap does not match the argument element.");
      } else
         Error("PreDeleteElement", "element id %u was not registered in ElementIdMap.", el->fElementId);
   } else
      Error("PreDeleteElement", "element with 0 ElementId passed in.");
}

////////////////////////////////////////////////////////////////////////////////
/// Insert a new visualization-parameter database entry. Returns
/// true if the element is inserted successfully.
/// If entry with the same key already exists the behaviour depends on the
/// 'replace' flag:
///  - true  - The old model is deleted and new one is inserted (default).
///            Clients of the old model are transferred to the new one and
///            if 'update' flag is true (default), the new model's parameters
///            are assigned to all clients.
///  - false - The old model is kept, false is returned.
///
/// If insert is successful, the ownership of the model-element is
/// transferred to the manager.

Bool_t REveManager::InsertVizDBEntry(const TString &tag, REveElement *model, Bool_t replace, Bool_t update)
{
   TPair *pair = (TPair *)fVizDB->FindObject(tag);
   if (pair) {
      if (replace) {
         model->IncDenyDestroy();
         model->SetRnrChildren(kFALSE);

         REveElement *old_model = dynamic_cast<REveElement *>(pair->Value());
         if (old_model) {
            while (old_model->HasChildren()) {
               REveElement *el = old_model->FirstChild();
               el->SetVizModel(model);
               if (update) {
                  el->CopyVizParams(model);
                  el->PropagateVizParamsToProjecteds();
               }
            }
            old_model->DecDenyDestroy();
         }
         pair->SetValue(dynamic_cast<TObject *>(model));
         return kTRUE;
      } else {
         return kFALSE;
      }
   } else {
      model->IncDenyDestroy();
      model->SetRnrChildren(kFALSE);
      fVizDB->Add(new TObjString(tag), dynamic_cast<TObject *>(model));
      return kTRUE;
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Insert a new visualization-parameter database entry with the default
/// parameters for replace and update, as specified by members
/// fVizDBReplace(default=kTRUE) and fVizDBUpdate(default=kTRUE).
/// See docs of the above function.

Bool_t REveManager::InsertVizDBEntry(const TString &tag, REveElement *model)
{
   return InsertVizDBEntry(tag, model, fVizDBReplace, fVizDBUpdate);
}

////////////////////////////////////////////////////////////////////////////////
/// Find a visualization-parameter database entry corresponding to tag.
/// If the entry is not found 0 is returned.

REveElement *REveManager::FindVizDBEntry(const TString &tag)
{
   return dynamic_cast<REveElement *>(fVizDB->GetValue(tag));
}

////////////////////////////////////////////////////////////////////////////////
/// Load visualization-parameter database from file filename. The
/// replace, update arguments replace the values of fVizDBReplace
/// and fVizDBUpdate members for the duration of the macro
/// execution.

void REveManager::LoadVizDB(const TString &filename, Bool_t replace, Bool_t update)
{
   Bool_t ex_replace = fVizDBReplace;
   Bool_t ex_update = fVizDBUpdate;
   fVizDBReplace = replace;
   fVizDBUpdate = update;

   LoadVizDB(filename);

   fVizDBReplace = ex_replace;
   fVizDBUpdate = ex_update;
}

////////////////////////////////////////////////////////////////////////////////
/// Load visualization-parameter database from file filename.
/// State of data-members fVizDBReplace and fVizDBUpdate determine
/// how the registered entries are handled.

void REveManager::LoadVizDB(const TString &filename)
{
   REveUtil::Macro(filename);
   Redraw3D();
}

////////////////////////////////////////////////////////////////////////////////
/// Save visualization-parameter database to file filename.

void REveManager::SaveVizDB(const TString &filename)
{
   TPMERegexp re("(.+)\\.\\w+");
   if (re.Match(filename) != 2) {
      Error("SaveVizDB", "filename does not match required format '(.+)\\.\\w+'.");
      return;
   }

   TString exp_filename(filename);
   gSystem->ExpandPathName(exp_filename);

   std::ofstream out(exp_filename, std::ios::out | std::ios::trunc);
   out << "void " << re[1] << "()\n";
   out << "{\n";
   out << "   REveManager::Create();\n";

   ClearROOTClassSaved();

   Int_t var_id = 0;
   TString var_name;
   TIter next(fVizDB);
   TObjString *key;
   while ((key = (TObjString *)next())) {
      REveElement *mdl = dynamic_cast<REveElement *>(fVizDB->GetValue(key));
      if (mdl) {
         var_name.Form("x%03d", var_id++);
         mdl->SaveVizParams(out, key->String(), var_name);
      } else {
         Warning("SaveVizDB", "Saving failed for key '%s'.", key->String().Data());
      }
   }

   out << "}\n";
   out.close();
}

////////////////////////////////////////////////////////////////////////////////
/// Get geometry with given filename.
/// This is cached internally so the second time this function is
/// called with the same argument the same geo-manager is returned.
/// gGeoManager is set to the return value.

TGeoManager *REveManager::GetGeometry(const TString &filename)
{
   static const REveException eh("REveManager::GetGeometry ");

   TString exp_filename = filename;
   gSystem->ExpandPathName(exp_filename);
   printf("REveManager::GetGeometry loading: '%s' -> '%s'.\n", filename.Data(), exp_filename.Data());

   gGeoManager = (TGeoManager *)fGeometries->GetValue(filename);
   if (gGeoManager) {
      gGeoIdentity = (TGeoIdentity *)gGeoManager->GetListOfMatrices()->At(0);
   } else {
      Bool_t locked = TGeoManager::IsLocked();
      if (locked) {
         Warning("REveManager::GetGeometry", "TGeoManager is locked ... unlocking it.");
         TGeoManager::UnlockGeometry();
      }
      if (TGeoManager::Import(filename) == nullptr) {
         throw eh + "TGeoManager::Import() failed for '" + exp_filename + "'.";
      }
      if (locked) {
         TGeoManager::LockGeometry();
      }

      gGeoManager->GetTopVolume()->VisibleDaughters(true);

      // Import colors exported by Gled, if they exist.
      {
         TFile f(exp_filename, "READ");
         TObjArray *collist = (TObjArray *)f.Get("ColorList");
         f.Close();
         if (collist) {
            TIter next(gGeoManager->GetListOfVolumes());
            TGeoVolume *vol;
            while ((vol = (TGeoVolume *)next()) != nullptr) {
               Int_t oldID = vol->GetLineColor();
               TColor *col = (TColor *)collist->At(oldID);
               Float_t r, g, b;
               col->GetRGB(r, g, b);
               Int_t newID = TColor::GetColor(r, g, b);
               vol->SetLineColor(newID);
            }
         }
      }

      fGeometries->Add(new TObjString(filename), gGeoManager);
   }
   return gGeoManager;
}

////////////////////////////////////////////////////////////////////////////////
/// Get geometry with given alias.
/// The alias must be registered via RegisterGeometryAlias().

TGeoManager *REveManager::GetGeometryByAlias(const TString &alias)
{
   static const REveException eh("REveManager::GetGeometry ");

   TObjString *full_name = (TObjString *)fGeometryAliases->GetValue(alias);
   if (!full_name)
      throw eh + "geometry alias '" + alias + "' not registered.";
   return GetGeometry(full_name->String());
}

////////////////////////////////////////////////////////////////////////////////
/// Get the default geometry.
/// It should be registered via RegisterGeometryName("Default", `<URL>`).

TGeoManager *REveManager::GetDefaultGeometry()
{
   return GetGeometryByAlias("Default");
}

////////////////////////////////////////////////////////////////////////////////
/// Get the default viewer.
///

REveViewer *REveManager::GetDefaultViewer() const
{
   return dynamic_cast<REveViewer*>(fViewers->FirstChild());
}

////////////////////////////////////////////////////////////////////////////////
/// Utility function to allow remote RWebWindow connections.
/// Disable loopback when use remote client.
/// Authentification key has to be disabled in the case of multiple connections.
/// The default arguments prevent remote connections for the security reasons.
//
void REveManager::AllowMultipleRemoteConnections(bool loopBack, bool requireAuthKey)
{
   ROOT::RWebWindowsManager::SetLoopbackMode(loopBack);
   fWebWindow->SetRequireAuthKey(requireAuthKey);
}

////////////////////////////////////////////////////////////////////////////////
/// Register 'name' as an alias for geometry file 'filename'.
/// The old aliases are silently overwritten.
/// After that the geometry can be retrieved also by calling:
///   REX::gEve->GetGeometryByName(name);

void REveManager::RegisterGeometryAlias(const TString &alias, const TString &filename)
{
   fGeometryAliases->Add(new TObjString(alias), new TObjString(filename));
}

////////////////////////////////////////////////////////////////////////////////
/// Work-around uber ugly hack used in SavePrimitive and co.

void REveManager::ClearROOTClassSaved()
{
   gROOT->ResetClassSaved();
}

////////////////////////////////////////////////////////////////////////////////
/// Register new directory to THttpServer
//  For example: AddLocation("mydir/", "/test/EveWebApp/ui5");
//
void REveManager::AddLocation(const std::string &locationName, const std::string &path)
{
   fWebWindow->GetServer()->AddLocation(locationName.c_str(), path.c_str());
}

////////////////////////////////////////////////////////////////////////////////
/// Set content of default window HTML page
//  Got example: SetDefaultHtmlPage("file:currentdir/test.html")
//
void REveManager::SetDefaultHtmlPage(const std::string &path)
{
   fWebWindow->SetDefaultPage(path);
}

////////////////////////////////////////////////////////////////////////////////
/// Set client version, used as prefix in scripts URL
/// When changed, web browser will reload all related JS files while full URL will be different
/// Default is empty value - no extra string in URL
/// Version should be string like "1.2" or "ver1.subv2" and not contain any special symbols
void REveManager::SetClientVersion(const std::string &version)
{
   fWebWindow->SetClientVersion(version);
}

////////////////////////////////////////////////////////////////////////////////
/// If global REveManager* REX::gEve is not set initialize it.
/// Returns REX::gEve.

REveManager *REveManager::Create()
{
   static const REveException eh("REveManager::Create ");

   if (!REX::gEve) {
      // XXXX Initialize some server stuff ???

      REX::gEve = new REveManager();
   }
   return REX::gEve;
}

////////////////////////////////////////////////////////////////////////////////
/// Properly terminate global REveManager.

void REveManager::Terminate()
{
   if (!REX::gEve)
      return;

   delete REX::gEve;
   REX::gEve = nullptr;
}

void REveManager::ExecuteInMainThread(std::function<void()> func)
{
   class XThreadTimer : public TTimer {
      std::function<void()> foo_;
   public:
      XThreadTimer(std::function<void()> f) : foo_(f)
      {
         SetTime(0);
         R__LOCKGUARD2(gSystemMutex);
         gSystem->AddTimer(this);
      }
      Bool_t Notify() override
      {
         foo_();
         gSystem->RemoveTimer(this);
         delete this;
         return kTRUE;
      }
   };

   new XThreadTimer(func);
}

void REveManager::QuitRoot()
{
   ExecuteInMainThread([](){
      // QQQQ Should call Terminate() but it needs to:
      // - properly stop MIRExecThread;
      // - shutdown civet/THttp/RWebWindow
      gApplication->Terminate();
   });
}

////////////////////////////////////////////////////////////////////////////////
/// Process new connection from web window.
///
/// This is called in a web-server thread, which can have a small stack (the
/// builtin civetweb uses 100 KB unless configured otherwise). Streaming the
/// scenes can need much more: the first IsA() of an element class makes cling
/// load declarations, which recurses deeply. If the current thread's stack is
/// small, the streaming runs in a thread with the default stack size instead,
/// and this thread waits for it.

void REveManager::WindowConnect(unsigned connid)
{
   static constexpr size_t kMinStackSize = 1024 * 1024;

   size_t stack_size = CurrentThreadStackSize();
   if (stack_size == 0 || stack_size >= kMinStackSize) {
      StreamToNewConnection(connid);
      return;
   }

   // An exception is passed back to this thread, where it would have appeared before.
   std::exception_ptr exc;
   std::thread thrd;
   try {
      thrd = std::thread([this, connid, &exc] {
#if defined(R__LINUX)
         pthread_setname_np(pthread_self(), "eve_connect");
#endif
         try {
            StreamToNewConnection(connid);
         } catch (...) {
            exc = std::current_exception();
         }
      });
   } catch (const std::system_error &e) {
      ::Warning("REveManager::WindowConnect",
                "could not start streaming thread (%s), streaming in the web-server thread with stack size %zu",
                e.what(), stack_size);
      StreamToNewConnection(connid);
      return;
   }
   thrd.join();
   if (exc)
      std::rethrow_exception(exc);
}

////////////////////////////////////////////////////////////////////////////////
/// Register new connection and stream the world and the mandatory scenes to it.

void REveManager::StreamToNewConnection(unsigned connid)
{
   std::unique_lock<std::mutex> lock(fServerState.fMutex);

   while (fServerState.fVal == ServerState::UpdatingScenes)
   {
       fServerState.fCV.wait(lock);
   }

   fConnList.emplace_back(connid);
   printf("connection established %u\n", connid);

   // QQQQ do we want mir-time here as well? maybe set it at the end of function?
   // Note, this is all under lock, so nobody will get state out in between.
   fServerStatus.fTLastMir = fServerStatus.fTLastConnect = std::time(nullptr);
   ++fServerStatus.fNConnects;

   // This prepares core and render data buffers.
   printf("\nEVEMNG ............. streaming the world scene.\n");

   fWorld->AddSubscriber(std::make_unique<REveClient>(connid, fWebWindow));
   fWorld->StreamElements();

   printf("   sending json, len = %d\n", (int)fWorld->fOutputJson.size());
   REveUtil::StampServerTime(fWorld->fOutputJson);
   Send(connid, fWorld->fOutputJson);
   printf("   for now assume world-scene has no render data, binary-size=%d\n", fWorld->fTotalBinarySize);
   assert(fWorld->fTotalBinarySize == 0);
   // Sent to this connection only; the next SendSceneChanges() must not send
   // it to everyone again.
   fWorld->ClearOutput();

   for (auto &c : fScenes->RefChildren()) {
      REveScene *scene = dynamic_cast<REveScene *>(c);
      if (!scene->GetMandatory())
         continue;

      scene->AddSubscriber(std::make_unique<REveClient>(connid, fWebWindow));
      printf("\nEVEMNG ............. streaming scene %s [%s]\n", scene->GetCTitle(), scene->GetCName());

      // This prepares core and render data buffers.
      scene->StreamElements();

      printf("   sending json, len = %d\n", (int)scene->fOutputJson.size());
      REveUtil::StampServerTime(scene->fOutputJson);
      Send(connid, scene->fOutputJson);

      if (scene->fTotalBinarySize > 0) {
         printf("   sending binary, len = %d\n", scene->fTotalBinarySize);
         SendBinary(connid, &scene->fOutputBinary[0], scene->fTotalBinarySize);
      } else {
         printf("   NOT sending binary, len = %d\n", scene->fTotalBinarySize);
      }
      scene->ClearOutput();
   }

   fServerState.fCV.notify_all();
}

////////////////////////////////////////////////////////////////////////////////
/// Subscribe every connection to each of the mandatory `scenes`, added to the
/// scene list in the last change cycle, and stream the scene to it, as
/// StreamToNewConnection() does for the scenes that exist at connect time. The
/// stream carries the scene element too. A connection already subscribed is
/// skipped. Call with fServerState.fMutex held, before the scene changes of the
/// cycle are sent.

void REveManager::StreamAddedScenes(const std::vector<REveScene *> &scenes)
{
   for (auto scene : scenes) {
      std::vector<unsigned> conns;
      for (auto &conn : fConnList) {
         if (scene->HasSubscriber(conn.fId))
            continue;
         scene->AddSubscriber(std::make_unique<REveClient>(conn.fId, fWebWindow));
         conns.push_back(conn.fId);
      }
      if (conns.empty())
         continue;
      scene->StreamElements();
      for (auto id : conns) {
         REveUtil::StampServerTime(scene->fOutputJson);
         Send(id, scene->fOutputJson);
         if (scene->fTotalBinarySize > 0)
            SendBinary(id, &scene->fOutputBinary[0], scene->fTotalBinarySize);
      }
      // Sent to these connections only; SendSceneChanges() must not send it
      // to every subscriber.
      scene->ClearOutput();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Process disconnect of web window

void REveManager::WindowDisconnect(unsigned connid)
{
   std::unique_lock<std::mutex> lock(fServerState.fMutex);
   auto conn = fConnList.end();
   for (auto i = fConnList.begin(); i != fConnList.end(); ++i) {
      if (i->fId == connid) {
         conn = i;
         break;
      }
   }
   // this should not happen, just check
   if (conn == fConnList.end()) {
      printf("error, connection not found!");
   } else {
      printf("connection closed %u\n", connid);
      fConnList.erase(conn);
      for (auto &c : fScenes->RefChildren()) {
         REveScene *scene = dynamic_cast<REveScene *>(c);
         scene->RemoveSubscriber(connid);
      }
      fWorld->RemoveSubscriber(connid);
   }

   // User case: someone can close browser tab as clients are updateding
   // note if scene changes are in progess the new serverstate will be changes after finish those
   if (fServerState.fVal == ServerState::UpdatingClients && ClientConnectionsFree())
   {
      if (fPendingSceneChanges && !fConnList.empty()) {
         // The closed connection was the last one busy: send the changes held
         // back for it, as its acknowledgement would have.
         fPendingSceneChanges = false;
         StreamSceneChangesToJson();
         SendSceneChanges();
      } else {
         // No one left to send to; the stamps stay for the next EndChange().
         fPendingSceneChanges = false;
         fServerState.fVal = ServerState::Waiting;
      }
      fServerState.fCV.notify_all();
   }

   fServerStatus.fTLastDisconnect = std::time(nullptr);
   ++fServerStatus.fNDisconnects;

   fServerState.fCV.notify_all();
}

////////////////////////////////////////////////////////////////////////////////
/// Process data from web window

void REveManager::WindowData(unsigned connid, const std::string &arg)
{
   static const REveException eh("REveManager::WindowData ");

   // find connection object
   bool found = false;
   for (auto &conn : fConnList) {
      if (conn.fId == connid) {
         found = true;
         break;
      }
   }

   // this should not happen, just check
   if (!found) {
      R__LOG_ERROR(REveLog()) << "Internal error - no connection with id " << connid << " found";
      return;
   }


   if (arg.compare("__REveDoneChanges") == 0)
   {
      // client status data
      std::unique_lock<std::mutex> lock(fServerState.fMutex);

      for (auto &conn : fConnList) {
         if (conn.fId == connid) {
            conn.fState = Conn::Free;
            break;
         }
      }

      if (fServerState.fVal == ServerState::UpdatingClients && ClientConnectionsFree()) {
         if (fPendingSceneChanges) {
            // Changes stamped while the previous ones were in flight. Sending
            // them leaves the clients busy again.
            fPendingSceneChanges = false;
            StreamSceneChangesToJson();
            SendSceneChanges();
         } else {
            fServerState.fVal = ServerState::Waiting;
         }
         fServerState.fCV.notify_all();
      }

      return;
   }
   else if (ROOT::RWebWindow::IsFileDialogMessage(arg))
   {
      if (fHttpPublic)
      {
           R__LOG_INFO(REveLog()) << "REveManager::WindowData, file dialog is not allowed in restriced public mode";
      } else if (!fFileDialogFixedDir.empty()) {
         auto fixed = FixFileDialogMessage(arg, fFileDialogFixedDir);
         if (fixed.empty())
            R__LOG_ERROR(REveLog()) << "REveManager::WindowData, file dialog message does not parse, dialog refused";
         else
            ROOT::RWebWindow::EmbedFileDialog(fWebWindow, connid, fixed);
      } else {
         ROOT::RWebWindow::EmbedFileDialog(fWebWindow, connid, arg);
      }
      return;
   }
   else if (arg.compare(0, 11, "SETCHANNEL:") == 0) {
      // "SETCHANNEL:<element id>,<channel id>", sent by the geometry table. The ids are read
      // with std::from_chars, which does not throw: an exception from std::stoi would leave
      // the window's data handler. A message that is not two whole integers is dropped.
      std::string_view s(arg);
      s.remove_prefix(11);
      auto read_int = [](std::string_view t, int &v) {
         auto r = std::from_chars(t.data(), t.data() + t.size(), v);
         return !t.empty() && r.ec == std::errc() && r.ptr == t.data() + t.size();
      };
      auto p = s.find(',');
      int eveid = 0, chid = 0;
      if (p == std::string_view::npos || !read_int(s.substr(0, p), eveid) || !read_int(s.substr(p + 1), chid)) {
         R__LOG_ERROR(REveLog()) << "REveManager::WindowData, malformed SETCHANNEL message dropped";
         return;
      }

      REveElement* n = FindElementById(eveid);
      auto nn = dynamic_cast<REveGeoTopNodeData*>(n);
      if (nn) nn->SetChannel(connid, chid);

      return;
   } else if (arg.compare(0, 13, "NEWWINDOWURL:") == 0) {
      // URL for an additional browser window of this client, e.g. a viewer
      // dropped outside of the browser window. When the window requires
      // connection keys, the URL carries a new one-time key, which restricted
      // public mode does not hand out. Without keys the URL carries only the
      // connection token, which the client already has.
      REveJson msg = REveJson::object();
      msg["content"] = "NewWindowUrl";
      msg["tag"] = arg.substr(13);
      if (fHttpPublic && fWebWindow->IsRequireAuthKey())
         R__LOG_INFO(REveLog())
            << "REveManager::WindowData, new windows with a connection key are not allowed in restricted public mode";
      else
         msg["url"] = fWebWindow->GetUrl(true);

      fWebWindow->Send(connid, msg.dump());
      return;
   }

   // A message that is not a MIR is reported and dropped. FromJSON() throws on a
   // missing key and on a value of a wrong type, and returns nullptr on malformed
   // text and on a wrong _typename.
   std::unique_ptr<MIR> mir;
   try {
      mir = TBufferJSON::FromJSON<MIR>(arg);
   } catch (std::exception &e) {
      R__LOG_ERROR(REveLog()) << "cannot read a MIR from '" << arg.substr(0, 200) << "': " << e.what();
      return;
   }
   if (!mir) {
      R__LOG_ERROR(REveLog()) << "cannot read a MIR from '" << arg.substr(0, 200) << "'";
      return;
   }
   if (gDebug > 0)
      ::Info("REveManager::WindowData", "MIR test %s\n", arg.c_str());

   ScheduleMIR(mir->fMir, mir->fElementId, mir->fClass, connid);
}

//
//____________________________________________________________________
void REveManager::ScheduleMIR(const std::string &cmd, ElementId_t id, const std::string& ctype, unsigned connid)
{
   QueueMIR(std::make_shared<MIR>(cmd, id, ctype, connid));
}

////////////////////////////////////////////////////////////////////////////////
/// Run `call` on the MIR thread in a change cycle: in the order of arrival
/// with the MIRs of the clients, while the scenes accept changes, which are
/// then streamed to the clients. Only code in the server process can queue
/// such a call, so the call runs without the checks of a client's MIR, also in
/// public mode, and without the interpreter lock that a MIR holds. An
/// exception from the call is logged.

void REveManager::ScheduleCallAsMIR(std::function<void()> call)
{
   auto mir = std::make_shared<MIR>();
   mir->fCall = std::move(call);
   QueueMIR(std::move(mir));
}

////////////////////////////////////////////////////////////////////////////////
/// Append a MIR or a call to the queue of the MIR thread and wake the thread.

void REveManager::QueueMIR(std::shared_ptr<MIR> mir)
{
   std::unique_lock<std::mutex> lock(fServerState.fMutex);
   fServerStatus.fTLastMir = std::time(nullptr);
   fMIRqueue.push(std::move(mir));

   if (fMIRqueue.size() > 5)
      std::cout << "Warning, REveManager::QueueMIR(). queue size " << fMIRqueue.size() << std::endl;

   if (fServerState.fVal == ServerState::Waiting)
      fServerState.fCV.notify_all();
}
// Write scene change into scenes's internal json member
void REveManager::StreamSceneChangesToJson()
{
   if (fWorld->IsChanged()) fWorld->StreamRepresentationChanges();

   for (auto &el : fScenes->RefChildren())
   {
      REveScene* s = dynamic_cast<REveScene*>(el);
      if (s->IsChanged()) s->StreamRepresentationChanges();
   }
}

////////////////////////////////////////////////////////////////////////////////
/// Send transformation-only changes on the motion channel: the same websocket,
/// outside the BeginChanges/EndChanges cycle, with no acknowledgement. The
/// message is sent directly, so it goes only when every connection can take a
/// direct send. Otherwise the elements stay stamped and go out with the
/// regular changes, which carry the same matrix and motion. The motion's t0 is
/// stamped by REveTrans::SetMotion(), so the delay does not shift the
/// trajectory.

void REveManager::SendMotionChanges()
{
   if (fConnList.empty())
      return;

   for (auto &conn : fConnList)
      if (!fWebWindow->CanSend(conn.fId, true))
         return;

   REveJson arr = REveJson::array();

   fWorld->StreamMotionChanges(arr);
   for (auto &el : fScenes->RefChildren()) {
      auto s = dynamic_cast<REveScene *>(el);
      if (s)
         s->StreamMotionChanges(arr);
   }

   if (arr.empty())
      return;

   REveJson msg = {};
   // clang-format off
   msg["content"] = "Motion";
   msg["els"]     = std::move(arr);
   // clang-format on

   std::string data = msg.dump();
   REveUtil::AppendServerTime(data);

   for (auto &conn : fConnList) {
      REveUtil::StampServerTime(data);
      fWebWindow->Send(conn.fId, data);
   }
}

////////////////////////////////////////////////////////////////////////////////
// Send json and binary data to scene's connections
void REveManager::SendSceneChanges()
{
   // send  begin message
   REveJson jobj = {};
   jobj["content"] = "BeginChanges";
   SendToAllConnections(jobj.dump());

   // send the change json
   fWorld->SendChangesToSubscribers();

   for (auto &el : fScenes->RefChildren())
   {
      REveScene* s = dynamic_cast<REveScene*>(el);
      s->SendChangesToSubscribers();
   }

   // send end changes message and log messages
   jobj["content"] = "EndChanges";

   std::vector<RLogEntry> logEntries;
   {
      std::lock_guard<std::mutex> lock(gEveLogMutex);
      logEntries.swap(gEveLogEntries);
   }

   if (!logEntries.empty()) {
      constexpr static int numLevels = static_cast<int>(ELogLevel::kDebug) + 1;
      constexpr static std::array<const char *, numLevels> sTag{
        {"{unset-error-level please report}", "FATAL", "Error", "Warning", "Info", "Debug"}};

      jobj["log"] = REveJson::array();
      std::stringstream strm;
      for (auto &entry : logEntries) {
         strm.str("");
         REveJson item = {};
         item["lvl"] = entry.fLevel;
         int cappedLevel = std::min(static_cast<int>(entry.fLevel), numLevels - 1);
         strm <<  "Server " << sTag[cappedLevel] << ":";

         if (!entry.fLocation.fFuncName.empty())
            strm << " " << entry.fLocation.fFuncName;
         strm << " " << entry.fMessage;
         item["msg"] = strm.str();
         jobj["log"].push_back(std::move(item));
      }
   }
   SendToAllConnections(jobj.dump());
}

//
//____________________________________________________________________
void REveManager::MIRExecThread()
{
#if defined(R__LINUX)
   pthread_setname_np(pthread_self(), "mir_exec");
#endif
   while (true)
   {
      std::unique_lock<std::mutex> lock(fServerState.fMutex);
      underlock:
      if (fMIRqueue.empty() || fServerState.fVal == ServerState::UpdatingScenes)
      {
         fServerState.fCV.wait(lock);
         goto underlock;
      }
      else
      {
         // set server state and update the queue under lock
         //
         fServerState.fVal = ServerState::UpdatingScenes;
         std::shared_ptr<MIR> mir = fMIRqueue.front();

         // reset local thread related data
         gMIRData.reset();
         fMIRqueue.pop();

         lock.unlock();

         // Ideally, as in gled, MIR execution would be steered by scenes themselves.
         // But this requires alpha/beta/gamma MIR elements and scene dependenices,
         // so dependent scenes can be locked, too.
         // On top of that, one could also implements authorization framework, as in gled.

         gEve->GetWorld()->BeginAcceptingChanges();
         gEve->GetScenes()->BeginAcceptingChanges();

         ExecuteMIR(mir);

         auto added_scenes = gEve->GetScenes()->AnnounceAddedScenes(gEve->GetWorld());

         gEve->GetScenes()->EndAcceptingChanges();
         gEve->GetWorld()->EndAcceptingChanges();

         StreamSceneChangesToJson();

         // send changes (need to access client connection list) and set the state under lock
         //
         lock.lock();

         StreamAddedScenes(added_scenes);

         // disconnect requested scene from clients
         for (auto &scene : gMIRData.removedWatch)
            scene->RemoveSubscriber(mir->fConnId);

         // connect and stream scenes to new clients; a scene of several viewers
         // is subscribed and streamed once per connection
         for (auto &scene : gMIRData.addedWatch) {
            if (scene->HasSubscriber(mir->fConnId))
               continue;
            scene->AddSubscriber(std::make_unique<REveClient>(mir->fConnId, fWebWindow));
            scene->StreamElements();
            Send(mir->fConnId, scene->fOutputJson);
            if (scene->fTotalBinarySize > 0)
               SendBinary(mir->fConnId, &scene->fOutputBinary[0], scene->fTotalBinarySize);
            // Streamed to this connection only; SendSceneChanges() below must
            // not send it to every subscriber.
            scene->ClearOutput();
         }

         SendSceneChanges();

         fServerState.fVal = fConnList.empty() ? ServerState::Waiting : ServerState::UpdatingClients;
         fServerState.fCV.notify_all();
      }
   }
}

//____________________________________________________________________
void REveManager::DisconnectEveViewer(REveViewer* view)
{
   for (auto &c : view->RefChildren()) {
      REveSceneInfo *sinfo = dynamic_cast<REveSceneInfo *>(c);
      std::cout << "Disconnect scee " << sinfo->GetScene()->GetName();
      gMIRData.removedWatch.push_back(sinfo->GetScene());
   }
}
//____________________________________________________________________
void REveManager::ConnectEveViewer(REveViewer* view)
{
   view->StampObjProps();
   for (auto &c : view->RefChildren()) {
      REveSceneInfo *sinfo = dynamic_cast<REveSceneInfo *>(c);
      std::cout << "Connect scene " << sinfo->GetScene()->GetName();
      gMIRData.addedWatch.push_back(sinfo->GetScene());
   }
}

//____________________________________________________________________
void REveManager::SendToAllConnections(const std::string &data)
{
   for (auto &conn : fConnList) {
      fWebWindow->Send(conn.fId, data);
   }
}

void REveManager::Send(unsigned connid, const std::string &data)
{
   fWebWindow->Send(connid, data);
}

void REveManager::SendBinary(unsigned connid, const void *data, std::size_t len)
{
   fWebWindow->SendBinary(connid, data, len);
}

////////////////////////////////////////////////////////////////////////////////
/// Is there anything stamped and not yet streamed?

bool REveManager::AnySceneChanged() const
{
   if (fWorld->IsChanged())
      return true;

   for (auto &el : fScenes->RefChildren()) {
      auto s = dynamic_cast<REveScene *>(el);
      if (s && s->IsChanged())
         return true;
   }
   return false;
}

////////////////////////////////////////////////////////////////////////////////

bool REveManager::ClientConnectionsFree() const
{
   for (auto &conn : fConnList) {
      if (conn.fState != Conn::Free)
         return false;
   }

   return true;
}

// called from REveScene::SendChangesToSubscribers
void REveManager::SceneSubscriberWaitingResponse(unsigned cinnId)
{
   for (auto &conn : fConnList) {
      if (conn.fId == cinnId)
      {
         conn.fState = Conn::WaitingResponse;
         break;
      }
   }
}

//////////////////////////////////////////////////////////////////
/// Show eve manager in specified browser.

/// If rootrc variable WebEve.DisableShow is set, HTTP server will be
/// started and access URL printed on stdout.

void REveManager::Show(const RWebDisplayArgs &args)
{
   if (gEnv->GetValue("WebEve.DisableShow", 0) != 0) {
      std::string url = fWebWindow->GetUrl(true);
      printf("EVE URL %s\n", url.c_str());
   } else {
      fWebWindow->Show(args);
   }
}


//____________________________________________________________________
void REveManager::BeginChange()
{
   // set server state and tag scenes to begin accepting changees
   {
      std::unique_lock<std::mutex> lock(fServerState.fMutex);
      while (fServerState.fVal == ServerState::UpdatingScenes) {
         fServerState.fCV.wait(lock);
      }
      fServerState.fVal = ServerState::UpdatingScenes;
   }
   GetWorld()->BeginAcceptingChanges();
   GetScenes()->BeginAcceptingChanges();
}

//____________________________________________________________________
/// Stop accepting changes and stream them. If the clients have not yet
/// acknowledged the previous changes, keep the stamps and let the last
/// acknowledgement in WindowData() flush them. Stamps coalesce per element.
/// Motion changes are sent in either case when the connections can take a
/// direct send, see SendMotionChanges(). Changes made by a MIR are not held
/// back.

void REveManager::EndChange()
{
   auto added_scenes = GetScenes()->AnnounceAddedScenes(GetWorld());

   // tag scene to disable accepting chages, write the change json
   GetScenes()->EndAcceptingChanges();
   GetWorld()->EndAcceptingChanges();

   std::unique_lock<std::mutex> lock(fServerState.fMutex);

   // A new scene is streamed whole, independent of the held changes.
   StreamAddedScenes(added_scenes);

   // Motion is outside the change cycle, so it is sent even when changes
   // are held. What cannot be sent now stays stamped and goes with them.
   SendMotionChanges();

   if (!fConnList.empty() && !ClientConnectionsFree()) {
      // Previous changes not yet acknowledged. Leave everything stamped.
      if (AnySceneChanged())
         fPendingSceneChanges = true;

      fServerState.fVal = ServerState::UpdatingClients;
      fServerState.fCV.notify_all();
      return;
   }

   StreamSceneChangesToJson();
   SendSceneChanges();
   fPendingSceneChanges = false;

   fServerState.fVal = fConnList.empty() ? ServerState::Waiting : ServerState::UpdatingClients;
   fServerState.fCV.notify_all();
}

//____________________________________________________________________
void REveManager::GetServerStatus(REveServerStatus& st)
{
   std::unique_lock<std::mutex> lock(fServerState.fMutex);
   gSystem->GetProcInfo(&fServerStatus.fProcInfo);
#if defined(_MSC_VER)
   std::timespec_get(&fServerStatus.fTReport, TIME_UTC);
#else
   fServerStatus.fTReport = std::time_t(nullptr);
#endif
   st = fServerStatus;
}

/** \class REveManager::ChangeGuard
\ingroup REve
RAII guard for locking Eve manager (ctor) and processing changes (dtor).
*/

//////////////////////////////////////////////////////////////////////
//
// Helper struct to guard update mechanism
//
REveManager::ChangeGuard::ChangeGuard()
{
   gEve->BeginChange();
}

REveManager::ChangeGuard::~ChangeGuard()
{
   gEve->EndChange();
}

// gInterpreter error handlder
void REveManager::ErrorHandler(Int_t level, Bool_t abort, const char * location, const char *msg)
{
   if (level >= kError)
   {
      RLogEntry entry(ELogLevel::kError, REveLog());
      entry.fMessage = msg;
      std::lock_guard<std::mutex> lock(gEveLogMutex);
      gEveLogEntries.emplace_back(entry);
   }
   ::DefaultErrorHandler(level, abort, location, msg);
}

/** \class REveManager::RExceptionHandler
\ingroup REve
Exception handler for Eve exceptions.
*/

////////////////////////////////////////////////////////////////////////////////
/// Handle exceptions deriving from REveException.

TStdExceptionHandler::EStatus REveManager::RExceptionHandler::Handle(std::exception &exc)
{
   REveException *ex = dynamic_cast<REveException *>(&exc);
   if (ex) {
      Info("Handle", "Exception %s", ex->what());
      // REX::gEve->SetStatusLine(ex->Data());
      gSystem->Beep();
      return kSEHandled;
   }
   return kSEProceed;
}

////////////////////////////////////////////////////////////////////////////////
/// Keep the entry, of any channel, for the clients and print it as
/// RLogHandlerDefault does. Returns false: RLogHandlerDefault prints through
/// the error handler, which is ErrorHandler(), and that would keep it again.

bool REveManager::Logger::Handler::Emit(const RLogEntry &entry)
{
   {
      std::lock_guard<std::mutex> lock(gEveLogMutex);
      gEveLogEntries.emplace_back(entry);
   }

   constexpr static int numLevels = static_cast<int>(ELogLevel::kDebug) + 1;
   int cappedLevel = std::min(static_cast<int>(entry.fLevel), numLevels - 1);
   constexpr static std::array<const char *, numLevels> sTag{
      {"{unset-error-level please report}", "FATAL", "Error", "Warning", "Info", "Debug"}};
   static constexpr const int errorLevelOld[] = {kFatal /*unset*/, kFatal, kError, kWarning, kInfo, kInfo /*debug*/};

   std::stringstream strm;
   auto channel = entry.fChannel;
   if (channel && !channel->GetName().empty())
      strm << '[' << channel->GetName() << "] ";
   strm << sTag[cappedLevel];
   if (!entry.fLocation.fFile.empty())
      strm << " " << entry.fLocation.fFile << ':' << entry.fLocation.fLine;
   if (!entry.fLocation.fFuncName.empty())
      strm << " in " << entry.fLocation.fFuncName;

   ::DefaultErrorHandler(errorLevelOld[cappedLevel], entry.fLevel == ELogLevel::kFatal, strm.str().c_str(),
                         entry.fMessage.c_str());
   return false;
}


////////////////////////////////////////////////////////////////////////////////
/// Restrict functionality for this server when open to public

void REveManager::SetHttpPublic(bool x)
{
   R__LOG_INFO(REveLog()) << "Set public mode to " << x <<".";
   fHttpPublic = x;
}

////////////////////////////////////////////////////////////////////////////////
/// Fix the directory of the file dialog that a client opens. The dialog shows
/// `dir` and cannot change to another directory; the client's own path options
/// are dropped. RFileDialog then refuses a selection outside of `dir`.
/// A relative `dir` is taken from the current working directory. An empty `dir`
/// lets the client choose, as without this call.

void REveManager::SetFileDialogFixedDir(const std::string &dir)
{
   std::string d = dir;
   if (!d.empty() && !gSystem->IsAbsoluteFileName(d.c_str()))
      d = std::string(gSystem->WorkingDirectory()) + "/" + d;
   while (d.size() > 1 && d.back() == '/')
      d.pop_back();

   R__LOG_INFO(REveLog()) << "Set the file dialog's fixed directory to '" << d << "'.";
   fFileDialogFixedDir = d;
}
