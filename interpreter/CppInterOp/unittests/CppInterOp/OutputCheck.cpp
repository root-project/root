//===--- OutputCheck.cpp - Show what each test prints -----------*- C++ -*-===//
//
// Part of the compiler-research project, under the Apache License v2.0 with
// LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CppInterOp reports errors through diagnostics and errors, not by printing
// them. To see where it still prints, every test runs with stdout and stderr
// redirected to a file; what a test printed is shown after it, under its name,
// and the tests that printed are listed at the end. gtest's own output is not
// redirected. CPPINTEROP_TEST_OUTPUT=off turns this off.
//
// Only the standard library and POSIX: DispatchTests links neither CppInterOp
// nor LLVM.
//
//===----------------------------------------------------------------------===//

#ifndef _WIN32

#include "gtest/gtest.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
// sigaction is POSIX, declared in <signal.h> only.
#include <signal.h> // NOLINT(modernize-deprecated-headers,hicpp-deprecated-headers)
#include <unistd.h>

namespace {

struct Handler {
  int Signal;
  struct sigaction Previous;
};

// The redirection of the running test, shared with the crash and exit paths,
// which cannot reach the listener.
struct Capture {
  int Fd = -1;
  int SavedOut = -1;
  int SavedErr = -1;
  decltype(getpid()) Pid = 0;
  std::array<Handler, 5> Handlers = {
      {{SIGABRT, {}}, {SIGBUS, {}}, {SIGFPE, {}}, {SIGILL, {}}, {SIGSEGV, {}}}};
};

// Constructed before the handlers are installed, so a signal never runs its
// initialization.
Capture& capture() {
  static Capture C;
  return C;
}

// Appends to Out what was written to Fd.
void readAll(int Fd, std::string& Out) {
  lseek(Fd, 0, SEEK_SET);
  std::array<char, 4096> Buf;
  for (auto N = read(Fd, Buf.data(), Buf.size()); N > 0;
       N = read(Fd, Buf.data(), Buf.size()))
    Out.append(Buf.data(), N);
}

// Puts back stdout and stderr and copies to stderr what the running test
// printed, if it ends without reaching OnTestEnd. Async-signal-safe.
void dumpOnAbnormalEnd() {
  Capture& C = capture();
  int Fd = C.Fd;
  if (Fd < 0 || getpid() != C.Pid)
    return;
  C.Fd = -1;
  dup2(C.SavedOut, 1);
  dup2(C.SavedErr, 2);
  constexpr std::string_view Header =
      "[ PRINTED  ] before it ended, the test printed:\n";
  (void)!write(2, Header.data(), Header.size());
  lseek(Fd, 0, SEEK_SET);
  std::array<char, 4096> Buf;
  for (auto N = read(Fd, Buf.data(), Buf.size()); N > 0;
       N = read(Fd, Buf.data(), Buf.size()))
    (void)!write(2, Buf.data(), N);
}

// Shows the output, then lets the handler installed before this one, or the
// default action, deal with the signal. LLVM installs its handlers later and
// passes the signal on to this one after printing its stack trace.
void onCrash(int Sig) {
  dumpOnAbnormalEnd();
  for (const Handler& H : capture().Handlers)
    if (H.Signal == Sig)
      sigaction(Sig, &H.Previous, nullptr);
  raise(Sig);
}

// Wraps gtest's result printer, and keeps the output of a test out of the way
// of what the printer writes.
class OutputCheck : public testing::TestEventListener {
public:
  explicit OutputCheck(testing::TestEventListener* Printer)
      : Printer(Printer) {}

  void OnTestProgramStart(const testing::UnitTest& U) override {
    Printer->OnTestProgramStart(U);
  }
  void OnTestIterationStart(const testing::UnitTest& U, int I) override {
    Printer->OnTestIterationStart(U, I);
  }
  void OnEnvironmentsSetUpStart(const testing::UnitTest& U) override {
    Printer->OnEnvironmentsSetUpStart(U);
  }
  void OnEnvironmentsSetUpEnd(const testing::UnitTest& U) override {
    Printer->OnEnvironmentsSetUpEnd(U);
  }
  void OnTestSuiteStart(const testing::TestSuite& S) override {
    Printer->OnTestSuiteStart(S);
  }

  void OnTestStart(const testing::TestInfo& T) override {
    Printer->OnTestStart(T);
    start();
  }
  void OnTestPartResult(const testing::TestPartResult& R) override {
    pause();
    Printer->OnTestPartResult(R);
    resume();
  }
  void OnTestEnd(const testing::TestInfo& T) override {
    std::string Text = stop();
    if (!Text.empty()) {
      std::string Name = std::string(T.test_suite_name()) + "." + T.name();
      std::cout << "[ PRINTED  ] " << Name << " printed:\n" << Text;
      if (Text.back() != '\n')
        std::cout << '\n';
      std::cout.flush();
      Printed.push_back(Name);
    }
    Printer->OnTestEnd(T);
  }

  void OnTestSuiteEnd(const testing::TestSuite& S) override {
    Printer->OnTestSuiteEnd(S);
  }
  void OnEnvironmentsTearDownStart(const testing::UnitTest& U) override {
    Printer->OnEnvironmentsTearDownStart(U);
  }
  void OnEnvironmentsTearDownEnd(const testing::UnitTest& U) override {
    Printer->OnEnvironmentsTearDownEnd(U);
  }
  void OnTestIterationEnd(const testing::UnitTest& U, int I) override {
    Printer->OnTestIterationEnd(U, I);
    if (Printed.empty())
      return;
    std::cout << "[ PRINTED  ] " << Printed.size() << " tests printed:\n";
    for (const std::string& Name : Printed)
      std::cout << "[ PRINTED  ] " << Name << '\n';
    std::cout.flush();
    Printed.clear();
  }
  void OnTestProgramEnd(const testing::UnitTest& U) override {
    Printer->OnTestProgramEnd(U);
  }

private:
  static void flushAll() {
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
  }

  void start() {
    flushAll();
    std::string Path = (std::filesystem::temp_directory_path() /
                        ("cppinterop-test-output-" + std::to_string(getpid()) +
                         "-" + std::to_string(++Count)))
                           .string();
    // open() is variadic in POSIX.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    Fd = open(Path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (Fd < 0)
      return;
    // Unlinked while open: nothing is left behind if the test crashes.
    unlink(Path.c_str());
    Capture& C = capture();
    C.SavedOut = dup(1);
    C.SavedErr = dup(2);
    C.Pid = getpid();
    resume();
  }

  void resume() const {
    if (Fd < 0)
      return;
    flushAll();
    dup2(Fd, 1);
    dup2(Fd, 2);
    capture().Fd = Fd;
  }

  void pause() const {
    if (Fd < 0)
      return;
    flushAll();
    Capture& C = capture();
    C.Fd = -1;
    dup2(C.SavedOut, 1);
    dup2(C.SavedErr, 2);
  }

  std::string stop() {
    if (Fd < 0)
      return {};
    pause();
    close(capture().SavedOut);
    close(capture().SavedErr);
    std::string Text;
    readAll(Fd, Text);
    close(Fd);
    Fd = -1;
    return Text;
  }

  std::unique_ptr<testing::TestEventListener> Printer;
  std::vector<std::string> Printed;
  int Fd = -1;
  unsigned Count = 0;
};

// gtest_main owns main(), so install the listener from an environment, which
// is set up before the first test runs.
class OutputCheckEnvironment : public testing::Environment {
public:
  void SetUp() override {
    const char* Mode = std::getenv("CPPINTEROP_TEST_OUTPUT");
    if (Mode && std::strcmp(Mode, "off") == 0)
      return;
    testing::TestEventListeners& L =
        testing::UnitTest::GetInstance()->listeners();
    testing::TestEventListener* Printer = L.default_result_printer();
    if (!Printer)
      return;
    L.Release(Printer);
    // The listener list takes ownership.
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    L.Append(new OutputCheck(Printer));
    // A test that crashes or calls exit() does not reach OnTestEnd.
    std::atexit([] {
      std::fflush(nullptr);
      dumpOnAbnormalEnd();
    });
    for (Handler& H : capture().Handlers) {
      struct sigaction SA = {};
      SA.sa_handler = onCrash;
      sigemptyset(&SA.sa_mask);
      sigaction(H.Signal, &SA, &H.Previous);
    }
  }
};

// gtest takes ownership.
// NOLINTBEGIN(cppcoreguidelines-owning-memory)
const testing::Environment* const Registered =
    testing::AddGlobalTestEnvironment(new OutputCheckEnvironment);
// NOLINTEND(cppcoreguidelines-owning-memory)

} // namespace

#endif // _WIN32
