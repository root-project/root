# Copyright (C) 1995-2026, Rene Brun and Fons Rademakers.
# All rights reserved.
#
# For the licensing terms see $ROOTSYS/LICENSE.
# For the list of contributors see $ROOTSYS/README/CREDITS.

#---------------------------------------------------------------------------------------------------
#  RootBundleSystemHeaders.cmake
#   - copies the C and C++ standard library headers of the compiler to etc/cling/sysheaders
#
# The C++ modules (std.pcm, libc.pcm, ...) embed the headers they are built from, and the
# interpreter does not check them against the files on disk. Headers that are not part of a module
# (<latch>, <sys/socket.h>, ...) are parsed from disk on top of those declarations, though. If they
# belong to another version of the C or C++ standard library, the interpreter fails or silently
# gets the layout of types wrong. Bundling the headers with the interpreter, and making both
# rootcling (at build time) and cling (at run time) use them, keeps the two consistent whatever
# compiler and C library headers are installed, if any.
#
# The C++ standard library directories are copied in full. Of the C library directories, which on
# most systems also hold the headers of unrelated libraries, only the headers that the C++
# standard library and the C, POSIX and Linux headers listed below include are copied. The system
# directories stay in the interpreter's search path after the bundled ones for everything else.
# On macOS only libc++ is copied: the C headers come with the SDK, whose Darwin module the
# interpreter uses.
#
# ROOT_BUNDLE_SYSTEM_HEADERS() sets CLING_BUNDLED_CXX_INCL and CLING_BUNDLED_C_INCL in the parent
# scope: the bundled directories, relative to etc/cling, in search order and separated by ':'.
#---------------------------------------------------------------------------------------------------

# The C library headers to bundle, together with everything they include. Those that the C library
# at hand does not provide are skipped. Headers that Linux distributions ship with other packages,
# like <ndbm.h> (gdbm) or <crypt.h> (libxcrypt), are left out on purpose.
set(ROOT_BUNDLED_C_HEADERS
  # C23
  assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h math.h
  setjmp.h signal.h stdalign.h stdarg.h stdatomic.h stdbit.h stdbool.h stdckdint.h stddef.h
  stdint.h stdio.h stdlib.h stdnoreturn.h string.h tgmath.h threads.h time.h uchar.h wchar.h
  wctype.h
  # POSIX.1-2024
  aio.h arpa/inet.h cpio.h dirent.h dlfcn.h endian.h fcntl.h fmtmsg.h fnmatch.h ftw.h glob.h grp.h
  iconv.h langinfo.h libgen.h libintl.h monetary.h mqueue.h net/if.h netdb.h netinet/in.h
  netinet/tcp.h nl_types.h poll.h pthread.h pwd.h regex.h sched.h search.h semaphore.h spawn.h
  strings.h sys/ipc.h sys/mman.h sys/msg.h sys/resource.h sys/select.h sys/sem.h sys/shm.h
  sys/socket.h sys/stat.h sys/statvfs.h sys/time.h sys/times.h sys/types.h sys/uio.h sys/un.h
  sys/utsname.h sys/wait.h syslog.h tar.h termios.h unistd.h utime.h utmpx.h wordexp.h
  # Common extensions of glibc and other Linux C libraries
  alloca.h argp.h byteswap.h elf.h err.h error.h execinfo.h features.h fts.h getopt.h
  gnu/libc-version.h ifaddrs.h link.h malloc.h memory.h mntent.h net/ethernet.h net/if_arp.h
  net/route.h netinet/icmp6.h netinet/if_ether.h netinet/ip.h netinet/ip6.h netinet/ip_icmp.h
  netinet/udp.h netpacket/packet.h obstack.h paths.h printf.h pty.h shadow.h stdio_ext.h
  sysexits.h sys/auxv.h sys/cdefs.h sys/epoll.h sys/eventfd.h sys/file.h sys/inotify.h sys/ioctl.h
  sys/mount.h sys/param.h sys/personality.h sys/poll.h sys/prctl.h sys/ptrace.h sys/queue.h
  sys/random.h sys/sendfile.h sys/signalfd.h sys/statfs.h sys/syscall.h sys/sysinfo.h
  sys/sysmacros.h sys/timerfd.h sys/ucontext.h sys/user.h sys/vfs.h sys/xattr.h ucontext.h utmp.h
  values.h
)

# Sets OUT to the directories that the compiler command in ARGN searches for `#include <...>` in
# C++, in search order and as the compiler prints them.
function(_root_sysheaders_search_dirs OUT)
  execute_process(COMMAND ${ARGN} -xc++ -E -v /dev/null
                  OUTPUT_QUIET ERROR_VARIABLE out RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "bundle_system_headers: cannot query the include directories of '${ARGN}':\n${out}")
  endif()
  string(REPLACE "\n" ";" lines "${out}")
  set(dirs)
  set(in_list FALSE)
  foreach(line IN LISTS lines)
    if(line MATCHES "^#include <\\.\\.\\.> search starts here")
      set(in_list TRUE)
    elseif(line MATCHES "^End of search list")
      break()
    elseif(in_list AND line MATCHES "^ +([^ ].*)$")
      set(dir "${CMAKE_MATCH_1}")
      # Frameworks belong to the macOS SDK, which is not bundled.
      if(NOT dir MATCHES "\\(framework directory\\)$" AND IS_DIRECTORY "${dir}")
        list(APPEND dirs "${dir}")
      endif()
    endif()
  endforeach()
  set(${OUT} "${dirs}" PARENT_SCOPE)
endfunction()

function(ROOT_BUNDLE_SYSTEM_HEADERS)
  set(dest_name sysheaders)
  set(dest ${CMAKE_BINARY_DIR}/etc/cling/${dest_name})

  # The compiler, with the flags that select the standard libraries it uses.
  separate_arguments(compiler_arg1 UNIX_COMMAND "${CMAKE_CXX_COMPILER_ARG1}")
  set(compiler ${CMAKE_CXX_COMPILER} ${compiler_arg1})
  string(REGEX MATCHALL "(--gcc-toolchain|--gcc-install-dir|--sysroot|--target|-stdlib)=[^ ]+"
         compiler_flags "${CMAKE_CXX_FLAGS}")
  list(APPEND compiler ${compiler_flags})
  if(APPLE AND CMAKE_OSX_SYSROOT)
    list(APPEND compiler -isysroot ${CMAKE_OSX_SYSROOT})
  endif()

  # The directory with the compiler's own headers (stddef.h, ...), whose role clang's resource
  # directory takes in the interpreter.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${compiler} -print-file-name=include
                    OUTPUT_VARIABLE compiler_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(compiler_dir "${compiler_dir}" DIRECTORY)
  else()
    execute_process(COMMAND ${compiler} -print-resource-dir
                    OUTPUT_VARIABLE compiler_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  if(compiler_dir AND IS_DIRECTORY "${compiler_dir}")
    file(REAL_PATH "${compiler_dir}" compiler_dir)
  else()
    set(compiler_dir)
  endif()

  # The directories that remain with -nostdinc are not the compiler's default ones but come from
  # its configuration (an -isystem in a configuration file of clang or in the specs of gcc), and
  # hold the headers of other libraries.
  _root_sysheaders_search_dirs(extra_dirs ${compiler} -nostdinc)
  set(real_extra_dirs)
  foreach(dir IN LISTS extra_dirs)
    file(REAL_PATH "${dir}" dir)
    list(APPEND real_extra_dirs "${dir}")
  endforeach()

  # Sort the search directories into those of the C++ standard library, those of the C library
  # and the others, which are not bundled.
  _root_sysheaders_search_dirs(dirs ${compiler})
  set(roles)    # the role of each of dirs: cxx, c or other
  set(cxx_dirs) # real paths
  set(c_dirs)   # real paths
  foreach(dir IN LISTS dirs)
    file(REAL_PATH "${dir}" real_dir)
    set(role other)
    if(compiler_dir)
      cmake_path(IS_PREFIX compiler_dir "${real_dir}" in_compiler_dir)
    endif()
    if(real_dir IN_LIST real_extra_dirs)
      # Headers of other libraries, see above.
    elseif(real_dir MATCHES "\\+\\+")
      # The criterion that cling uses when it asks the compiler for the C++ include directories at
      # run time. It is checked first, as libstdc++ can be inside of the compiler's directory.
      set(role cxx)
      list(APPEND cxx_dirs "${real_dir}")
    elseif(compiler_dir AND in_compiler_dir)
      # The compiler's own headers, see above.
    elseif(NOT APPLE)
      set(role c)
      list(APPEND c_dirs "${real_dir}")
    endif()
    list(APPEND roles ${role})
  endforeach()
  if(NOT cxx_dirs)
    message(FATAL_ERROR "bundle_system_headers: cannot find the C++ standard library headers of '${compiler}'")
  endif()
  if(NOT APPLE AND NOT c_dirs)
    message(FATAL_ERROR "bundle_system_headers: cannot find the C library headers of '${compiler}'")
  endif()

  # The bundle mirrors the layout below the closest common ancestor of the parents of the bundled
  # directories, e.g. it has include/c++/14 and include for /usr/include/c++/14 and /usr/include.
  # This keeps their relative positions and shows where each header comes from.
  list(GET cxx_dirs 0 root)
  cmake_path(GET root PARENT_PATH root)
  foreach(dir IN LISTS cxx_dirs c_dirs)
    cmake_path(IS_PREFIX root "${dir}" inside)
    while(NOT inside)
      cmake_path(GET root PARENT_PATH root)
      cmake_path(IS_PREFIX root "${dir}" inside)
    endwhile()
  endforeach()

  # Copy the headers again only if the compiler or its directories changed: new copies would
  # rebuild all modules.
  execute_process(COMMAND ${compiler} --version OUTPUT_VARIABLE compiler_version)
  string(SHA256 key "${compiler};${compiler_version};${CMAKE_CXX_STANDARD};${dirs};${ROOT_BUNDLED_C_HEADERS}")
  if(IS_DIRECTORY ${dest} AND key STREQUAL "${ROOT_BUNDLED_SYSTEM_HEADERS_KEY}")
    message(STATUS "Using the bundled system headers in ${dest}")
    set(CLING_BUNDLED_CXX_INCL "${ROOT_BUNDLED_SYSTEM_HEADERS_CXX_INCL}" PARENT_SCOPE)
    set(CLING_BUNDLED_C_INCL "${ROOT_BUNDLED_SYSTEM_HEADERS_C_INCL}" PARENT_SCOPE)
    return()
  endif()
  message(STATUS "Bundling the system headers in ${dest}")
  file(REMOVE_RECURSE ${dest})

  # The C++ standard library is copied in full, including the headers that are not part of the
  # std module, like <latch> or <print>. A directory inside of another one (like the
  # target-specific one of libstdc++) comes with the outer one.
  set(cxx_incl)
  set(copied)
  foreach(dir IN LISTS cxx_dirs)
    file(RELATIVE_PATH rel "${root}" "${dir}")
    list(APPEND cxx_incl "${dest_name}/${rel}")
    set(inside FALSE)
    foreach(done IN LISTS copied)
      cmake_path(IS_PREFIX done "${dir}" inside)
      if(inside)
        break()
      endif()
    endforeach()
    if(NOT inside)
      file(COPY "${dir}/" DESTINATION "${dest}/${rel}" PATTERN "*.gch" EXCLUDE)
      list(APPEND copied "${dir}")
    endif()
  endforeach()

  set(c_incl)
  if(c_dirs)
    # The preprocessor lists the C library headers that the C++ standard library and the headers
    # listed above include. It gets the same search path, but with the C library directories
    # relative to the root of the bundle, so that their headers come out as relative paths, which
    # are where they go in the bundle, whatever symbolic links or '..' the absolute paths contain.
    set(scan_flags -std=c++${CMAKE_CXX_STANDARD} -nostdinc -xc++ -M)
    foreach(dir role IN ZIP_LISTS dirs roles)
      if(role STREQUAL "c")
        file(REAL_PATH "${dir}" dir)
        file(RELATIVE_PATH dir "${root}" "${dir}")
      endif()
      list(APPEND scan_flags -isystem "${dir}")
    endforeach()
    list(GET cxx_dirs 0 first_cxx_dir)
    file(GLOB cxx_headers RELATIVE "${first_cxx_dir}" "${first_cxx_dir}/*")
    list(FILTER cxx_headers INCLUDE REGEX "^[a-z][a-z0-9_]*(\\.h)?$")
    set(scan_file ${CMAKE_CURRENT_BINARY_DIR}/sysheaders-scan.cxx)
    set(scan "")
    foreach(header IN LISTS ROOT_BUNDLED_C_HEADERS cxx_headers)
      string(APPEND scan "#if __has_include(<${header}>)\n#include <${header}>\n#endif\n")
    endforeach()
    file(WRITE ${scan_file} "${scan}")
    execute_process(COMMAND ${compiler} ${scan_flags} ${scan_file} WORKING_DIRECTORY ${root}
                    OUTPUT_VARIABLE deps ERROR_QUIET RESULT_VARIABLE rc)
    if(NOT rc EQUAL 0)
      # Some header cannot be included with this compiler, e.g. because it needs a newer C++
      # standard: scan them one by one, skipping those.
      set(deps "")
      foreach(header IN LISTS ROOT_BUNDLED_C_HEADERS cxx_headers)
        file(WRITE ${scan_file} "#if __has_include(<${header}>)\n#include <${header}>\n#endif\n")
        execute_process(COMMAND ${compiler} ${scan_flags} ${scan_file} WORKING_DIRECTORY ${root}
                        OUTPUT_VARIABLE header_deps ERROR_QUIET RESULT_VARIABLE rc)
        if(rc EQUAL 0)
          string(APPEND deps "\n${header_deps}")
        else()
          message(STATUS "bundle_system_headers: skipping <${header}>, which cannot be included")
        endif()
      endforeach()
    endif()
    # The output is a make rule: "sysheaders-scan.o: <dep> <dep> \<newline> <dep> ..."
    string(REGEX REPLACE "[^ \n]*\\.o:" " " deps "${deps}")
    string(REPLACE "\\\n" " " deps "${deps}")
    separate_arguments(deps UNIX_COMMAND "${deps}")
    list(REMOVE_DUPLICATES deps)
    # The absolute paths are the scanned file and the headers of the other directories.
    # COPY_FILE copies the content of symbolic links, which might point outside of the directory.
    foreach(header IN LISTS deps)
      if(NOT IS_ABSOLUTE "${header}")
        get_filename_component(header_dir "${dest}/${header}" DIRECTORY)
        file(MAKE_DIRECTORY "${header_dir}")
        file(COPY_FILE "${root}/${header}" "${dest}/${header}")
      endif()
    endforeach()
    foreach(dir IN LISTS c_dirs)
      file(RELATIVE_PATH rel "${root}" "${dir}")
      if(IS_DIRECTORY "${dest}/${rel}")
        list(APPEND c_incl "${dest_name}/${rel}")
      endif()
    endforeach()
  endif()

  string(REPLACE ";" ":" cxx_incl "${cxx_incl}")
  string(REPLACE ";" ":" c_incl "${c_incl}")
  set(ROOT_BUNDLED_SYSTEM_HEADERS_KEY "${key}" CACHE INTERNAL "")
  set(ROOT_BUNDLED_SYSTEM_HEADERS_CXX_INCL "${cxx_incl}" CACHE INTERNAL "")
  set(ROOT_BUNDLED_SYSTEM_HEADERS_C_INCL "${c_incl}" CACHE INTERNAL "")
  set(CLING_BUNDLED_CXX_INCL "${cxx_incl}" PARENT_SCOPE)
  set(CLING_BUNDLED_C_INCL "${c_incl}" PARENT_SCOPE)
endfunction()
