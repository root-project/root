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

#include "RooFit/MultiProcess/ProcessTimer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <unistd.h> // getpid

namespace RooFit {
namespace MultiProcess {

/** \class ProcessTimer
 *
 * \brief Records timed sections on the master and worker processes of RooFit::MultiProcess
 *
 * Each process keeps its sections in memory. When the workers shut down,
 * they write them to temporary files, and the master merges these with its
 * own sections into one file in the Chrome Trace Event Format, named
 * ProcessTimer::trace_file_name. The format is documented in the
 * RooFit::TestStatistics developer documentation
 * (roofit/doc/developers/test_statistics.md).
 *
 * Sections on the same process must nest, because each process is shown as
 * one track in trace viewers.
 */

namespace {

using Clock = std::chrono::steady_clock;

struct TimerState {
   // Set when the library is loaded, so the forked workers share it.
   Clock::time_point origin = Clock::now();
   std::string process_name = "master";
   std::map<std::string, Clock::time_point> running;
   std::vector<Detail::TraceEvent> events;
   std::vector<std::string> worker_lines; // only on master: events of workers that have exited
};

// Never destroyed, because a JobManager that lives until the end of the
// program writes the trace during static destruction.
TimerState &gState = *new TimerState;

std::string part_file_name(pid_t pid)
{
   return std::string(ProcessTimer::trace_file_name) + "." + std::to_string(pid) + ".part";
}

void append_json_string(std::string &out, std::string const &str)
{
   out += '"';
   for (char c : str) {
      if (c == '"' || c == '\\') {
         out += '\\';
         out += c;
      } else if (static_cast<unsigned char>(c) < 0x20) {
         out += c < 0x10 ? "\\u000" : "\\u001";
         out += "0123456789abcdef"[c & 0xf];
      } else {
         out += c;
      }
   }
   out += '"';
}

// Microseconds with nanosecond precision, formatted without floating point
// arithmetic or locale.
void append_microseconds(std::string &out, Clock::duration duration)
{
   auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
   if (ns < 0) {
      out += '-';
      ns = -ns;
   }
   std::string const fraction = std::to_string(ns % 1000);
   out += std::to_string(ns / 1000);
   out += '.';
   out.append(3 - fraction.size(), '0');
   out += fraction;
}

} // namespace

/// Forget what the forked worker inherited from the master.
void ProcessTimer::setup_worker(std::size_t worker_id)
{
   gState.process_name = "worker " + std::to_string(worker_id);
   gState.running.clear();
   gState.events.clear();
   gState.worker_lines.clear();
}

void ProcessTimer::start_timer(std::string const &section_name)
{
   if (!gState.running.emplace(section_name, Clock::now()).second) {
      throw std::invalid_argument("ProcessTimer: section " + section_name + " was already started");
   }
}

void ProcessTimer::end_timer(std::string const &section_name)
{
   auto const end = Clock::now();
   auto found = gState.running.find(section_name);
   if (found == gState.running.end()) {
      throw std::invalid_argument("ProcessTimer: section " + section_name + " was not started");
   }
   gState.events.push_back({section_name, 'X', found->second, end, {}});
   gState.running.erase(found);
}

/// Record an instant event that carries the names of the parameters.
void ProcessTimer::add_marker(std::string const &name, std::vector<std::string> const &parameter_names)
{
   auto const now = Clock::now();
   gState.events.push_back({name, 'i', now, now, parameter_names});
}

/// Called by each worker before it exits, see write_trace().
void ProcessTimer::write_worker_events()
{
   std::ofstream out(part_file_name(getpid()));
   for (std::string const &line :
        Detail::trace_event_lines(gState.events, gState.process_name, getpid(), gState.origin)) {
      out << line << '\n';
   }
}

/// Merge the events of the exited workers into the trace file, which is
/// overwritten with everything that was recorded since the program started.
void ProcessTimer::write_trace(std::vector<pid_t> const &worker_pids)
{
   for (pid_t pid : worker_pids) {
      std::string const part = part_file_name(pid);
      std::ifstream in(part);
      if (!in) {
         std::fprintf(stderr, "Warning: ProcessTimer found no timings of worker process %d in %s\n",
                      static_cast<int>(pid), part.c_str());
         continue;
      }
      for (std::string line; std::getline(in, line);) {
         gState.worker_lines.push_back(line);
      }
      in.close();
      std::remove(part.c_str());
   }

   std::vector<std::string> lines =
      Detail::trace_event_lines(gState.events, gState.process_name, getpid(), gState.origin);
   lines.insert(lines.end(), gState.worker_lines.begin(), gState.worker_lines.end());

   // Renamed into place, so other programs in the same directory never see
   // a partially written trace.
   std::string const tmp = std::string(trace_file_name) + "." + std::to_string(getpid()) + ".tmp";
   std::ofstream out(tmp);
   out << "{\"traceEvents\":[\n";
   for (std::size_t i = 0; i < lines.size(); ++i) {
      out << lines[i] << (i + 1 < lines.size() ? ",\n" : "\n");
   }
   out << "]}\n";
   out.close();
   if (!out || std::rename(tmp.c_str(), trace_file_name) != 0) {
      std::fprintf(stderr, "Warning: ProcessTimer could not write %s\n", trace_file_name);
      std::remove(tmp.c_str());
   }
}

/// One JSON object per event, starting with the process_name metadata event.
std::vector<std::string> Detail::trace_event_lines(std::vector<TraceEvent> events, std::string const &process_name,
                                                   pid_t pid, Clock::time_point origin)
{
   // Trace viewers want nested sections of one track ordered outer first.
   std::stable_sort(events.begin(), events.end(), [](TraceEvent const &a, TraceEvent const &b) {
      return a.start != b.start ? a.start < b.start : a.end > b.end;
   });

   std::string const ids = "\"pid\":" + std::to_string(pid) + ",\"tid\":" + std::to_string(pid);

   std::vector<std::string> lines;
   lines.reserve(events.size() + 1);

   std::string line = "{\"name\":\"process_name\",\"ph\":\"M\"," + ids + ",\"args\":{\"name\":";
   append_json_string(line, process_name);
   lines.push_back(line + "}}");

   for (TraceEvent const &event : events) {
      line = "{\"name\":";
      append_json_string(line, event.name);
      line += ",\"ph\":\"";
      line += event.phase;
      line += "\"," + ids + ",\"ts\":";
      append_microseconds(line, event.start - origin);
      if (event.phase == 'X') {
         line += ",\"dur\":";
         append_microseconds(line, event.end - event.start);
      } else {
         line += ",\"args\":{\"parameters\":[";
         for (std::size_t i = 0; i < event.parameters.size(); ++i) {
            if (i > 0)
               line += ',';
            append_json_string(line, event.parameters[i]);
         }
         line += "]}";
      }
      lines.push_back(line + '}');
   }
   return lines;
}

} // namespace MultiProcess
} // namespace RooFit
