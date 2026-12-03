# -*- coding:utf-8 -*-
# -----------------------------------------------------------------------------
#  Authors: Danilo Piparo
#           Omar Zapata <Omar.Zapata@cern.ch> http://oproject.org
# -----------------------------------------------------------------------------

################################################################################
# Copyright (C) 1995-2020, Rene Brun and Fons Rademakers.                      #
# All rights reserved.                                                         #
#                                                                              #
# For the licensing terms see $ROOTSYS/LICENSE.                                #
# For the list of contributors see $ROOTSYS/README/CREDITS.                    #
################################################################################

import codecs
import contextvars
import ctypes
import os
import queue
import sys
import threading
import time
import traceback
from threading import Thread

from ROOT._jupyroot import helpers

# C stdout and stderr, whose buffers have to be flushed for output to reach
# the pipes. Not fflush(NULL): it locks every FILE, so it waits for any thread
# that is blocked reading one.
if sys.platform == "win32":
    # The C runtime of this Python (of a debug build, the debug one), because
    # os.dup2() redirects its file descriptors
    _crt = ctypes.CDLL("ucrtbased" if hasattr(sys, "gettotalrefcount") else "ucrtbase")
    _crt.__acrt_iob_func.restype = ctypes.c_void_p
    _crt.__acrt_iob_func.argtypes = [ctypes.c_uint]

    def _c_streams():
        return (_crt.__acrt_iob_func(1), _crt.__acrt_iob_func(2))

else:
    _crt = ctypes.CDLL(None)
    _vars = []
    # The names of the streams in glibc and musl, then in macOS and the BSDs
    for _names in (("stdout", "stderr"), ("__stdoutp", "__stderrp")):
        try:
            _vars = [ctypes.c_void_p.in_dll(_crt, _name) for _name in _names]
            break
        except ValueError:
            pass

    def _c_streams():
        # None if the C library has neither: fflush(NULL) flushes all streams
        return [var.value for var in _vars] or [None]


_crt.fflush.argtypes = [ctypes.c_void_p]


def _flush_c_streams():
    for stream in _c_streams():
        _crt.fflush(stream)


# How long to wait at the end of a capture for the rest of the output. It only
# takes this long when a process started during the capture still holds the
# pipe, so that its end is never reached.
_END_CAPTURE_TIMEOUT = 1.0

# Code that writes while holding the GIL, like a C++ function called from
# Python, blocks forever once the pipe is full, because the reader threads
# need the GIL to empty it. A large pipe makes that take a lot of output. Its
# size can't be set on macOS.
_PIPE_SIZE = 1 << 20


def _pipe():
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        read_handle, write_handle = _winapi.CreatePipe(None, _PIPE_SIZE)
        return msvcrt.open_osfhandle(read_handle, os.O_RDONLY), msvcrt.open_osfhandle(write_handle, os.O_WRONLY)
    read_fd, write_fd = os.pipe()
    if sys.platform.startswith("linux"):
        import fcntl

        try:
            fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, _PIPE_SIZE)
        except OSError:  # larger than /proc/sys/fs/pipe-max-size
            pass
    return read_fd, write_fd


class Event(object):
    """A threading.Event that can't be cleared and that waits on a queue, not
    on a lock. In free-threaded builds of Python, a thread yields the CPU a
    number of times before it blocks on a lock. With all cores busy, that can
    take 0.1 s, in which no other Python thread runs if the GIL is enabled.
    """

    def __init__(self):
        self._queue = queue.SimpleQueue()
        self._is_set = False

    def set(self):
        self._is_set = True
        self._queue.put(None)

    def is_set(self):
        return self._is_set

    def wait(self, timeout=None):
        """Wait until the event is set, or until the timeout in seconds has
        passed. Returns whether it is set."""
        if not self._is_set:
            try:
                self._queue.get(timeout=timeout)
            except queue.Empty:
                return False
            # For the other threads that wait
            self._queue.put(None)
        return True


class _FileDescriptorCapture(object):
    """Redirects a file descriptor into a pipe and collects what is written
    to it, also by C and C++ code.

    A thread reads the pipe for as long as the capture runs, so that writers
    don't wait on a full pipe (see _PIPE_SIZE for the exception). A writer of
    C stdio does so holding the lock of the stream, and flushing the stream to
    get its output would then wait for that lock forever. The thread is kept
    for the next captures, because Thread.start() waits on a lock (see Event).
    """

    def __init__(self, fd):
        self._fd = fd
        self._saved_fd = None
        self._write_fd = None
        self._pipes = None  # queue of the reader thread: the pipe of each capture
        self._finished = None  # set when the reader has reached the end of the pipe
        self._lock = threading.Lock()
        self._pending = ""  # appended to by the reader thread
        self._text = ""  # what text and clear() see, changed only by collect()

    @property
    def text(self):
        with self._lock:
            return self._text

    def clear(self):
        with self._lock:
            self._text = ""

    def collect(self):
        """Make what the reader has read so far visible in text. The reader
        does not append to it directly, so that clear() never drops output
        that text has not returned."""
        with self._lock:
            self._text += self._pending
            self._pending = ""

    def start(self):
        self._saved_fd = os.dup(self._fd)
        read_fd, self._write_fd = _pipe()
        os.dup2(self._write_fd, self._fd)
        if self._pipes is None:
            pipes = queue.SimpleQueue()
            threading.Thread(target=self._read, args=(pipes,), name="JupyROOT capture", daemon=True).start()
            self._pipes = pipes
        self._finished = Event()
        self._pipes.put((read_fd, self._finished))

    def _read(self, pipes):
        """Read the pipe of one capture after the other, until close() or
        until wait() gives up on one"""
        while True:
            pipe = pipes.get()
            if pipe is None:
                return
            read_fd, finished = pipe
            # Decode incrementally: a read can end in the middle of a character
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            try:
                while True:
                    chunk = os.read(read_fd, 65536)
                    text = decoder.decode(chunk, final=not chunk)
                    with self._lock:
                        # After wait() gave up, the output belongs to no
                        # capture anymore
                        if self._pipes is pipes:
                            self._pending += text
                    if not chunk:
                        break
            finally:
                os.close(read_fd)
            with self._lock:
                if self._pipes is not pipes:
                    return
                finished.set()

    def stop(self):
        """Restore the file descriptor; call wait() for the rest of the output"""
        if self._saved_fd is None:
            return
        os.dup2(self._saved_fd, self._fd)
        os.close(self._saved_fd)
        os.close(self._write_fd)
        self._saved_fd = self._write_fd = None

    def wait(self, deadline):
        """Wait until the output written before stop() is collected, or until
        the deadline (from time.monotonic()) has passed or a KeyboardInterrupt
        arrives"""
        try:
            self._finished.wait(max(0.0, deadline - time.monotonic()))
        finally:
            with self._lock:
                if not self._finished.is_set():
                    # The thread ends with its pipe, the next capture starts
                    # a new one
                    self._pipes = None
                self._text += self._pending
                self._pending = ""

    def close(self):
        """End the reader thread"""
        with self._lock:
            if self._pipes is not None:
                self._pipes.put(None)
                self._pipes = None


class IOHandler(object):
    r"""Class used to capture output from C/C++ libraries.
    >>> import sys
    >>> h = IOHandler()
    >>> h.GetStdout()
    ''
    >>> h.GetStderr()
    ''
    >>> h.GetStreamsDicts()
    (None, None)
    >>> del h
    """

    def __init__(self):
        import ROOT

        # Fixes for ROOT-7999
        ROOT.SetErrorHandler(ROOT.DefaultErrorHandler)

        self._stdout = _FileDescriptorCapture(1)
        self._stderr = _FileDescriptorCapture(2)
        self._capturing = False

    def __del__(self):
        self.EndCapture()
        self._stdout.close()
        self._stderr.close()

    def Clear(self):
        self._stdout.clear()
        self._stderr.clear()

    def Poll(self):
        if self._capturing:
            _flush_c_streams()
            self._stdout.collect()
            self._stderr.collect()

    def InitCapture(self):
        if not self._capturing:
            self._stdout.start()
            self._stderr.start()
            self._capturing = True

    def EndCapture(self):
        if self._capturing:
            _flush_c_streams()
            self._stdout.stop()
            self._stderr.stop()
            # Also if a KeyboardInterrupt ends the wait below
            self._capturing = False
            deadline = time.monotonic() + _END_CAPTURE_TIMEOUT
            try:
                self._stdout.wait(deadline)
            finally:
                self._stderr.wait(deadline)

    def GetStdout(self):
        return self._stdout.text

    def GetStderr(self):
        return self._stderr.text

    def GetStreamsDicts(self):
        out = self.GetStdout()
        err = self.GetStderr()
        outDict = {"name": "stdout", "text": out} if out != "" else None
        errDict = {"name": "stderr", "text": err} if err != "" else None
        return outDict, errDict


class Poller(Thread):
    """Thread that runs the functions put into its queue.

    An exception in one of them is printed and doesn't end the thread, which
    the next cells need.
    """

    def __init__(self):
        # Run in a fresh context instead of a copy of the creator's, which is
        # the default since Python 3.14 in free-threaded builds. The ipykernel
        # output streams keep the parent message header in a context variable,
        # and a copy taken at kernel startup would pin it to an empty header
        # for the lifetime of this thread. Output written from here would then
        # not be associated with the executing cell, and therefore be lost.
        kwargs = {"context": contextvars.Context()} if sys.version_info >= (3, 14) else {}
        Thread.__init__(self, group=None, target=None, name="JupyROOT Poller Thread", **kwargs)
        self.daemon = True
        self.poll = True
        # Not a queue.Queue, which waits on a lock (see Event)
        self.queue = queue.SimpleQueue()

    def run(self):
        while self.poll:
            work_item = self.queue.get()
            if work_item is not None:
                function, argument = work_item
                try:
                    function(argument)
                except Exception:
                    try:
                        traceback.print_exc()
                    except Exception:
                        pass  # sys.stderr may be what raised
            else:
                self.poll = False

    def Stop(self):
        if self.is_alive():
            self.queue.put(None)
            self.join()


class Runner(object):
    """Asynchrously run functions
    >>> import time
    >>> def f(code):
    ...    print(code)
    >>> p = Poller(); p.start()
    >>> r= Runner(f, p)
    >>> r.Run("ss")
    ss
    >>> r.AsyncRun("ss");time.sleep(1)
    ss
    >>> def g(msg):
    ...    time.sleep(.25)
    ...    print(msg)
    >>> r= Runner(g, p)
    >>> r.AsyncRun("Asynchronous");print("Synchronous");time.sleep(1)
    Synchronous
    Asynchronous
    >>> r.AsyncRun("Asynchronous"); print(r.HasFinished())
    False
    >>> time.sleep(1)
    Asynchronous
    >>> print(r.HasFinished())
    True
    >>> p.Stop()
    """

    def __init__(self, function, poller):
        self.function = function
        self.poller = poller
        # An event, not polled with sleeps: the kernel waits on it around every
        # cell and widget message (#7684)
        self._finished = Event()
        self._finished.set()

    def Run(self, argument):
        return self.function(argument)

    def _RunAndNotify(self, work):
        argument, finished = work
        try:
            self.Run(argument)
        finally:
            finished.set()

    def AsyncRun(self, argument):
        # A new event for each run, so that an earlier run still in progress
        # can't end the wait for this one
        self._finished = Event()
        self.poller.queue.put((self._RunAndNotify, (argument, self._finished)))

    def Wait(self, timeout=None):
        """Wait until the function has finished, or until the timeout in
        seconds has passed. Returns whether it has finished."""
        return self._finished.wait(timeout)

    def HasFinished(self):
        return self._finished.is_set()


# The functions that run the code of a cell. They catch the exceptions in C++,
# because Python only gets a copy of an exception, sliced to the most derived
# class that the interpreter knows.
_CPP_CODE = r"""
#include "TClassEdit.h"
#include "TError.h"
#include "TInterpreter.h"

#include <cstdlib>
#include <exception>
#include <typeinfo>

namespace ROOT {
namespace Internal {
namespace JupyROOT {

// Report exceptions that escape the interpreted code like TRint does at the
// ROOT prompt (see TRint::HandleTermInput), instead of swallowing them
// silently (ROOT-10589).
void ReportCaughtException(const char *location, const std::exception &e)
{
   int err = 0;
   char *demangledType_c = TClassEdit::DemangleTypeIdName(typeid(e), err);
   const char *demangledType = err ? "<UNKNOWN>" : demangledType_c;
   ::Error(location, "%s caught: %s", demangledType, e.what());
   free(demangledType_c);
}

int Execute(const char *code)
{
   auto status = false;
   try {
      auto err = TInterpreter::kNoError;
      if (gInterpreter->ProcessLine(code, &err)) {
         status = true;
      }

      if (err == TInterpreter::kProcessing) {
         gInterpreter->ProcessLine(".@");
         gInterpreter->ProcessLine("cerr << \"Unbalanced braces. This cell was not processed.\" << endl;");
      }
   } catch (std::exception &e) {
      ReportCaughtException("JupyROOTExecutor", e);
   } catch (...) {
      ::Error("JupyROOTExecutor", "Exception caught!");
   }

   return status;
}

int Declare(const char *code)
{
   auto status = false;
   try {
      if (gInterpreter->Declare(code)) {
         status = true;
      }
   } catch (std::exception &e) {
      ReportCaughtException("JupyROOTDeclarer", e);
   } catch (...) {
      ::Error("JupyROOTDeclarer", "Exception caught!");
   }
   return status;
}

} // namespace JupyROOT
} // namespace Internal
} // namespace ROOT
"""

_cpp_functions = {}


def _cpp_function(name):
    """Get ROOT::Internal::JupyROOT::Execute() or Declare(), which are compiled
    on first use"""
    import ROOT

    if not _cpp_functions:
        ROOT.gInterpreter.Declare(_CPP_CODE)
        for function in ("Execute", "Declare"):
            _cpp_functions[function] = getattr(ROOT.Internal.JupyROOT, function)
            # So that output is collected and interrupts are handled while the
            # code runs
            _cpp_functions[function].__release_gil__ = True
    return _cpp_functions[name]


class JupyROOTDeclarer(Runner):
    """Asynchrously execute declarations
    >>> import ROOT
    >>> p = Poller(); p.start()
    >>> d = JupyROOTDeclarer(p)
    >>> d.Run("int f(){return 3;}")
    1
    >>> ROOT.f()
    3
    >>> p.Stop()
    """

    def __init__(self, poller):
        super(JupyROOTDeclarer, self).__init__(_cpp_function("Declare"), poller)


class JupyROOTExecutor(Runner):
    r"""Asynchrously execute process lines
    >>> import ROOT
    >>> p = Poller(); p.start()
    >>> d = JupyROOTExecutor(p)
    >>> d.Run('cout << "Here am I" << endl;')
    1
    >>> p.Stop()
    """

    def __init__(self, poller):
        import ROOT

        super(JupyROOTExecutor, self).__init__(_cpp_function("Execute"), poller)
        # Compile the call now: later it is made while the interpreter runs a
        # cell in the poller thread
        self._setInterrupt = ROOT.gROOT.SetInterrupt
        self._setInterrupt(False)

    def SetInterrupt(self, flag=True):
        """Ask the running code to stop, which loops that check
        gROOT->IsInterrupted() do"""
        self._setInterrupt(flag)


def display_drawables(displayFunction):
    drawers = helpers.utils.GetDrawers()
    for drawer in drawers:
        drawer.Draw(displayFunction)


class JupyROOTDisplayer(Runner):
    """Display all canvases"""

    def __init__(self, poller):
        super(JupyROOTDisplayer, self).__init__(display_drawables, poller)


def RunAsyncAndPrint(executor, code, ioHandler, printFunction, displayFunction, silent=False, timeout=0.1):
    """Run code with a JupyROOTExecutor, printing its output as it comes.

    A KeyboardInterrupt asks the code to stop and is raised again once it has,
    because the interpreter must not be used from two threads at once.
    """
    ioHandler.Clear()
    ioHandler.InitCapture()
    executor.AsyncRun(code)
    interrupted = False
    try:
        while True:
            try:
                if executor.Wait(timeout):
                    break
                ioHandler.Poll()
                if not silent:
                    printFunction(ioHandler)
                    ioHandler.Clear()
            except KeyboardInterrupt:
                interrupted = True
                executor.SetInterrupt()
        ioHandler.EndCapture()
    finally:
        # Also if another KeyboardInterrupt ends EndCapture(): code in later
        # cells checks the flag too, like the entry loop of TTree::Draw()
        if interrupted:
            executor.SetInterrupt(False)
    if interrupted:
        raise KeyboardInterrupt


def Display(displayer, displayFunction):
    displayer.AsyncRun(displayFunction)
    displayer.Wait()
