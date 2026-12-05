/*
 * Project: RooFit
 * Authors:
 *   ZW, Zef Wolffs, Nikhef, zefwolffs@gmail.com
 *   PB, Patrick Bos, Netherlands eScience Center, p.bos@esciencecenter.nl
 *
 * Copyright (c) 2022, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#ifndef ROOT_ROOFIT_MultiProcess_ProcessTimer
#define ROOT_ROOFIT_MultiProcess_ProcessTimer

#include <chrono>
#include <cstddef>
#include <string>
#include <sys/types.h> // pid_t
#include <utility>
#include <vector>

namespace RooFit {
namespace MultiProcess {

class ProcessTimer {
public:
   static constexpr const char *trace_file_name = "roofit_multiprocess_trace.json";

   static void setup_worker(std::size_t worker_id);

   static void start_timer(std::string const &section_name);
   static void end_timer(std::string const &section_name);
   static void add_marker(std::string const &name, std::vector<std::string> const &parameter_names);

   static void write_worker_events();
   static void write_trace(std::vector<pid_t> const &worker_pids);

   /// Times a section while it is alive, so it is also ended by an exception.
   class Section {
   public:
      Section(std::string name, bool enabled) : name_{std::move(name)}, enabled_{enabled}
      {
         if (enabled_)
            start_timer(name_);
      }
      ~Section()
      {
         if (enabled_)
            end_timer(name_);
      }
      Section(Section const &) = delete;
      Section &operator=(Section const &) = delete;

   private:
      std::string name_;
      bool enabled_;
   };
};

namespace Detail {

struct TraceEvent {
   std::string name;
   char phase; // 'X' for a timed section, 'i' for a marker
   std::chrono::steady_clock::time_point start;
   std::chrono::steady_clock::time_point end;
   std::vector<std::string> parameters; // only for markers
};

std::vector<std::string> trace_event_lines(std::vector<TraceEvent> events, std::string const &process_name, pid_t pid,
                                           std::chrono::steady_clock::time_point origin);

} // namespace Detail

} // namespace MultiProcess
} // namespace RooFit

#endif // ROOT_ROOFIT_MultiProcess_ProcessTimer
