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
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <memory>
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

std::string_view Trim(std::string_view sv)
{
   while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front())))
      sv.remove_prefix(1);
   while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back())))
      sv.remove_suffix(1);
   return sv;
}

bool ParseNonNegativeInt(std::string_view sv, int &out)
{
   sv = Trim(sv);
   if (sv.empty())
      return false;
   int val = 0;
   auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
   if (ec != std::errc() || ptr != sv.data() + sv.size() || val < 0)
      return false;
   out = val;
   return true;
}

ROOT::ELogLevel ParseLogLevel(std::string_view raw)
{
   std::string_view sv = Trim(raw);
   if (sv.empty())
      return ROOT::ELogLevel::kUnset;

   std::string lower;
   lower.reserve(sv.size());
   for (char c : sv)
      lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

   std::string_view tok = lower;
   if (!tok.empty() && tok.front() == 'k')
      tok.remove_prefix(1);

   if (tok == "fatal")
      return ROOT::ELogLevel::kFatal;
   if (tok == "error")
      return ROOT::ELogLevel::kError;
   if (tok == "warning")
      return ROOT::ELogLevel::kWarning;
   if (tok == "info")
      return ROOT::ELogLevel::kInfo;
   if (tok == "debug")
      return ROOT::ELogLevel::kDebug;

   if (tok.rfind("debug", 0) == 0) {
      std::string_view rest = Trim(tok.substr(5));
      int offset = 0;
      bool parsed = false;
      if (rest.size() >= 3 && rest.front() == '(' && rest.back() == ')') {
         parsed = ParseNonNegativeInt(rest.substr(1, rest.size() - 2), offset);
      } else if (rest.size() >= 2 && rest.front() == '+') {
         parsed = ParseNonNegativeInt(rest.substr(1), offset);
      }
      if (parsed) {
         constexpr int maxOffset = 255 - static_cast<int>(ROOT::ELogLevel::kDebug);
         return ROOT::ELogLevel::kDebug + std::min(offset, maxOffset);
      }
   }

   return ROOT::ELogLevel::kUnset;
}
} // unnamed namespace

ROOT::ELogLevel ROOT::RLogChannel::GetEffectiveVerbosity(const RLogManager &mgr) const
{
   if (fVerbosity != ELogLevel::kUnset)
      return fVerbosity;

   if (!fName.empty()) {
      const ELogLevel configured = mgr.GetConfiguredVerbosity(fName);
      if (configured != ELogLevel::kUnset)
         return configured;
   }

   ELogLevel global = mgr.GetVerbosity();
   if (gDebug > 0) {
      constexpr int maxOffset = 255 - static_cast<int>(ELogLevel::kDebug);
      const ELogLevel debugLevel = ELogLevel::kDebug + std::min(static_cast<int>(gDebug), maxOffset);
      if (debugLevel > global)
         return debugLevel;
   }
   return global;
}

ROOT::RLogManager &ROOT::RLogManager::Get()
{
   static RLogManager instance(std::make_unique<RLogHandlerDefault>());
   static const bool configured = (instance.ConfigureFromEnv(), true);
   (void)configured;
   return instance;
}

void ROOT::RLogManager::ConfigureFromString(std::string_view spec)
{
   std::unordered_map<std::string, ELogLevel> channelLevels;
   ELogLevel globalLevel = ELogLevel::kUnset;

   std::size_t pos = 0;
   while (pos < spec.size()) {
      std::size_t comma = spec.find(',', pos);
      std::string_view entry = (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
      pos = (comma == std::string_view::npos) ? spec.size() : comma + 1;

      entry = Trim(entry);
      if (entry.empty())
         continue;

      std::size_t eq = entry.find('=');
      std::string_view channelName;
      std::string_view levelStr;
      if (eq == std::string_view::npos) {
         levelStr = entry;
      } else {
         channelName = Trim(entry.substr(0, eq));
         levelStr = Trim(entry.substr(eq + 1));
      }

      const ELogLevel level = ParseLogLevel(levelStr);
      if (level == ELogLevel::kUnset) {
         ::Warning("RLogManager::ConfigureFromString", "Ignoring invalid ROOT_LOG entry '%.*s'.",
                   static_cast<int>(entry.size()), entry.data());
         continue;
      }

      if (channelName.empty() || channelName == "*") {
         globalLevel = level;
      } else {
         channelLevels[std::string(channelName)] = level;
      }
   }

   {
      std::lock_guard<std::mutex> lock(fMutex);
      fChannelVerbosities.swap(channelLevels);
      fHasChannelConfig.store(!fChannelVerbosities.empty(), std::memory_order_release);
   }

   if (globalLevel != ELogLevel::kUnset)
      SetVerbosity(globalLevel);
}

void ROOT::RLogManager::ConfigureFromEnv()
{
   if (const char *env = std::getenv("ROOT_LOG"))
      ConfigureFromString(env);
}

ROOT::ELogLevel ROOT::RLogManager::GetConfiguredVerbosity(const std::string &channelName) const
{
   if (!fHasChannelConfig.load(std::memory_order_acquire))
      return ELogLevel::kUnset;

   std::lock_guard<std::mutex> lock(fMutex);
   auto it = fChannelVerbosities.find(channelName);
   return (it != fChannelVerbosities.end()) ? it->second : ELogLevel::kUnset;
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
