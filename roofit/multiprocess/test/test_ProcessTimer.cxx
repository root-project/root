/*
 * Project: RooFit
 * Authors:
 *   ZW, Zef Wolffs, Nikhef, zefwolffs@gmail.com
 *
 * Copyright (c) 2022, CERN
 *
 * Redistribution and use in source and binary forms,
 * with or without modification, are permitted according to the terms
 * listed in LICENSE (http://roofit.sourceforge.net/license.txt)
 */

#include "RooFit/MultiProcess/ProcessTimer.h"
#include "RooFit/MultiProcess/Config.h"

#include "NoopJob.h"

#include "gtest/gtest.h"

#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using RooFit::MultiProcess::ProcessTimer;
using RooFit::MultiProcess::Detail::TraceEvent;

TEST(TestMPProcessTimer, TraceEventLines)
{
   std::chrono::steady_clock::time_point const origin{};
   auto at = [&](long ns) { return origin + std::chrono::nanoseconds(ns); };

   // Recorded in the order the sections end, so the inner one comes first.
   std::vector<TraceEvent> events{
      {"inner \"quoted\" \\ \n\x1f", 'X', at(2000), at(2500), {}},
      {"outer", 'X', at(2000), at(1003000), {}},
      {"minimize", 'i', at(1500), at(1500), {"a", "b"}},
   };

   std::vector<std::string> expected{
      R"({"name":"process_name","ph":"M","pid":42,"tid":42,"args":{"name":"worker 1"}})",
      R"({"name":"minimize","ph":"i","pid":42,"tid":42,"ts":1.500,"args":{"parameters":["a","b"]}})",
      R"({"name":"outer","ph":"X","pid":42,"tid":42,"ts":2.000,"dur":1001.000})",
      R"({"name":"inner \"quoted\" \\ \u000a\u001f","ph":"X","pid":42,"tid":42,"ts":2.000,"dur":0.500})",
   };

   EXPECT_EQ(RooFit::MultiProcess::Detail::trace_event_lines(events, "worker 1", 42, origin), expected);
}

namespace {

std::string const traceFile = ProcessTimer::trace_file_name;

std::vector<std::string> readLines(std::string const &fileName)
{
   std::vector<std::string> lines;
   std::ifstream in(fileName);
   for (std::string line; std::getline(in, line);) {
      lines.push_back(line);
   }
   return lines;
}

std::size_t countLinesWith(std::vector<std::string> const &lines, std::string const &substr)
{
   std::size_t n = 0;
   for (auto const &line : lines) {
      n += line.find(substr) != std::string::npos;
   }
   return n;
}

// Part and temporary files that the trace writing leaves behind.
std::vector<std::string> traceSideFiles()
{
   std::vector<std::string> out;
   DIR *dir = opendir(".");
   while (dirent *entry = dir ? readdir(dir) : nullptr) {
      if (std::string(entry->d_name).find(traceFile + ".") == 0)
         out.emplace_back(entry->d_name);
   }
   if (dir)
      closedir(dir);
   return out;
}

void removeTraceFiles()
{
   std::remove(traceFile.c_str());
   for (auto const &name : traceSideFiles()) {
      std::remove(name.c_str());
   }
}

class IdNoopJob : public NoopJob {
public:
   using NoopJob::NoopJob;
   std::size_t id() const { return id_; }
};

} // namespace

TEST(TestMPProcessTimer, TraceOfWorkers)
{
   removeTraceFiles();
   unsigned int const nWorkers = RooFit::MultiProcess::Config::getDefaultNWorkers();
   RooFit::MultiProcess::Config::setDefaultNWorkers(2);
   RooFit::MultiProcess::Config::setTimingAnalysis(true);

   ProcessTimer::add_marker("minimize", {"a", "b"});

   // Two lifetimes of the worker processes. The trace accumulates both, and the
   // workers of the second one don't repeat the master events they inherit.
   std::vector<std::size_t> jobIds;
   for (int i = 0; i < 2; ++i) {
      ProcessTimer::start_timer("job");
      IdNoopJob job(5);
      jobIds.push_back(job.id());
      job.do_the_job();
      ProcessTimer::end_timer("job");
   }

   RooFit::MultiProcess::Config::setTimingAnalysis(false);
   RooFit::MultiProcess::Config::setDefaultNWorkers(nWorkers);

   std::vector<std::string> lines = readLines(traceFile);
   ASSERT_GE(lines.size(), 2u);
   EXPECT_EQ(lines.front(), R"({"traceEvents":[)");
   EXPECT_EQ(lines.back(), "]}");
   for (std::size_t i = 1; i + 1 < lines.size(); ++i) {
      std::string const end = i + 2 == lines.size() ? "}" : "},";
      EXPECT_EQ(lines[i].substr(lines[i].size() - end.size()), end) << lines[i];
   }

   EXPECT_EQ(countLinesWith(lines, R"("name":"process_name")"), 1 + 2 * 2);
   EXPECT_EQ(countLinesWith(lines, R"("name":"worker 0")"), 2);
   EXPECT_EQ(countLinesWith(lines, R"("name":"minimize")"), 1);
   EXPECT_EQ(countLinesWith(lines, R"("name":"job")"), 2);
   EXPECT_EQ(countLinesWith(lines, R"("name":"eval_task:)"), 2 * 5);
   ASSERT_NE(jobIds[0], jobIds[1]);
   for (std::size_t id : jobIds) {
      EXPECT_EQ(countLinesWith(lines, R"("name":"eval_task:)" + std::to_string(id) + ":"), 5);
   }

   EXPECT_EQ(traceSideFiles(), std::vector<std::string>{});
   removeTraceFiles();
}

// A job that is never deleted keeps the worker processes alive until the end
// of the program, so the trace is written during static destruction. The
// markers fill the heap memory that would be freed if the timer state were
// destroyed first.
TEST(TestMPProcessTimer, TraceAtExit)
{
   removeTraceFiles();
   std::fflush(nullptr);
   pid_t const pid = fork();
   ASSERT_NE(pid, -1);
   if (pid == 0) {
      RooFit::MultiProcess::Config::setDefaultNWorkers(2);
      RooFit::MultiProcess::Config::setTimingAnalysis(true);
      for (int i = 0; i < 100; ++i) {
         ProcessTimer::add_marker("exit_marker_" + std::string(32, 'x'), {});
      }
      (new NoopJob(3))->do_the_job();
      std::exit(0);
   }
   int status = 0;
   ASSERT_EQ(waitpid(pid, &status, 0), pid);
   EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);

   std::vector<std::string> lines = readLines(traceFile);
   ASSERT_FALSE(lines.empty());
   EXPECT_EQ(lines.back(), "]}");
   EXPECT_EQ(countLinesWith(lines, R"("name":"exit_marker_)" + std::string(32, 'x') + "\""), 100);
   EXPECT_EQ(traceSideFiles(), std::vector<std::string>{});
   removeTraceFiles();
}

TEST(TestMPProcessTimer, SectionEndsOnException)
{
   EXPECT_THROW(
      {
         ProcessTimer::Section section("throwing", true);
         throw std::runtime_error("failure inside the section");
      },
      std::runtime_error);
   // Starting it again would throw if the section were still running.
   EXPECT_NO_THROW(ProcessTimer::start_timer("throwing"));
   ProcessTimer::end_timer("throwing");
}
