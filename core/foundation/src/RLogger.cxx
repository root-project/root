/// \file RLogger.cxx
/// \author Axel Naumann <axel@cern.ch>
/// \date 2015-07-07
/// \warning This is part of the ROOT 7 prototype! It will change without notice. It might trigger earthquakes. Feedback
/// is welcome!

/*************************************************************************
 * Copyright (C) 1995-2020, Rene Brun and Fons Rademakers.               *
 * All rights reserved.                                                  *
 *                                                                       *
 * For the licensing terms see $ROOTSYS/LICENSE.                         *
 * For the list of contributors see $ROOTSYS/README/CREDITS.             *
 *************************************************************************/

#include "ROOT/RLogger.hxx"

#include "TError.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

// pin vtable
ROOT::RLogHandler::~RLogHandler() {}

namespace {
class RLogHandlerDefault : public ROOT::RLogHandler {
public:
   // Returns false if further emission of this log entry should be suppressed.
   bool Emit(const ROOT::RLogEntry &entry) override;
};

inline bool RLogHandlerDefault::Emit(const ROOT::RLogEntry &entry)
{
   constexpr static int numLevels = static_cast<int>(ROOT::ELogLevel::kDebug) + 1;
   int cappedLevel = std::min(static_cast<int>(entry.fLevel), numLevels - 1);
   constexpr static std::array<const char *, numLevels> sTag{
      {"{unset-error-level please report}", "FATAL", "Error", "Warning", "Info", "Debug"}};

   std::stringstream strm;
   auto channel = entry.fChannel;
   if (channel && !channel->GetName().empty())
      strm << '[' << channel->GetName() << "] ";
   strm << sTag[cappedLevel];

   if (!entry.fLocation.fFile.empty())
      strm << " " << entry.fLocation.fFile << ':' << entry.fLocation.fLine;
   if (!entry.fLocation.fFuncName.empty())
      strm << " in " << entry.fLocation.fFuncName;

   static constexpr const int errorLevelOld[] = {kFatal /*unset*/, kFatal, kError, kWarning, kInfo, kInfo /*debug*/};
   (*::GetErrorHandler())(errorLevelOld[cappedLevel], entry.fLevel == ROOT::ELogLevel::kFatal, strm.str().c_str(),
                          entry.fMessage.c_str());
   return true;
}

ROOT::ELogLevel ParseLogLevel(const std::string &level)
{
   if (level == "Fatal")
      return ROOT::ELogLevel::kFatal;
   if (level == "Error")
      return ROOT::ELogLevel::kError;
   if (level == "Warning")
      return ROOT::ELogLevel::kWarning;
   if (level == "Info")
      return ROOT::ELogLevel::kInfo;
   if (level == "Debug")
      return ROOT::ELogLevel::kDebug;

   const std::string prefix = "Debug(";
   if (level.compare(0, prefix.length(), prefix) != 0)
      return ROOT::ELogLevel::kUnset;
   constexpr int maxDebugLevel = std::numeric_limits<unsigned char>::max() - static_cast<int>(ROOT::ELogLevel::kDebug);
   const char *end = level.data() + level.length();
   int debugLevel = 0;
   const auto res = std::from_chars(level.data() + prefix.length(), end, debugLevel);
   if (res.ec != std::errc() || std::string(res.ptr, end) != ")" || debugLevel < 0 || debugLevel > maxDebugLevel)
      return ROOT::ELogLevel::kUnset;
   return ROOT::ELogLevel::kDebug + debugLevel;
}
} // unnamed namespace

std::map<std::string, ROOT::ELogLevel> ROOT::Internal::ParseRootLog(const std::string &config)
{
   std::map<std::string, ELogLevel> verbosities;
   std::istringstream strm(config);
   std::string entry;
   while (std::getline(strm, entry, ',')) {
      const auto posEq = entry.find('=');
      const bool hasChannel = posEq != std::string::npos;
      const auto verbosity = ParseLogLevel(hasChannel ? entry.substr(posEq + 1) : entry);
      if (verbosity != ELogLevel::kUnset && posEq != 0)
         verbosities[hasChannel ? entry.substr(0, posEq) : ""] = verbosity;
   }
   return verbosities;
}

ROOT::ELogLevel ROOT::Internal::GetConfiguredVerbosity(const std::string &channelName)
{
   static const auto verbosities = [] {
      const char *config = std::getenv("ROOT_LOG");
      return ParseRootLog(config ? config : "");
   }();
   const auto iter = verbosities.find(channelName);
   return iter == verbosities.end() ? ELogLevel::kUnset : iter->second;
}

ROOT::RLogManager &ROOT::RLogManager::Get()
{
   static RLogManager instance(std::make_unique<RLogHandlerDefault>());
   [[maybe_unused]] static const bool isConfigured = [] {
      const auto verbosity = Internal::GetConfiguredVerbosity("");
      if (verbosity != ELogLevel::kUnset)
         instance.SetVerbosity(verbosity);
      return true;
   }();
   return instance;
}

std::unique_ptr<ROOT::RLogHandler> ROOT::RLogManager::Remove(RLogHandler *handler)
{
   auto iter = std::find_if(fHandlers.begin(), fHandlers.end(), [&](const std::unique_ptr<RLogHandler> &handlerPtr) {
      return handlerPtr.get() == handler;
   });
   if (iter != fHandlers.end()) {
      std::unique_ptr<RLogHandler> ret;
      swap(*iter, ret);
      fHandlers.erase(iter);
      return ret;
   }
   return {};
}

bool ROOT::RLogManager::Emit(const ROOT::RLogEntry &entry)
{
   auto channel = entry.fChannel;

   Increment(entry.fLevel);
   if (channel != this)
      channel->Increment(entry.fLevel);

   // Is there a specific level for the channel? If so, take that,
   // overruling the global one.
   if (channel->GetEffectiveVerbosity(*this) < entry.fLevel)
      return true;

   // Lock-protected extraction of handlers, such that they don't get added during the
   // handler iteration.
   std::vector<RLogHandler *> handlers;

   {
      std::lock_guard<std::mutex> lock(fMutex);

      handlers.resize(fHandlers.size());
      std::transform(fHandlers.begin(), fHandlers.end(), handlers.begin(),
                     [](const std::unique_ptr<RLogHandler> &handlerUPtr) { return handlerUPtr.get(); });
   }

   for (auto &&handler : handlers)
      if (!handler->Emit(entry))
         return false;
   return true;
}
