# Check that libCling exports no LLVM or Clang symbols. libCling links LLVM and
# Clang statically; if their symbols are exported, they can clash with other
# copies of LLVM loaded in the same process.
#
# Usage: cmake -DNM=<nm> -DLIBCLING=<path to libCling> -P check-libCling-exports.cmake

if(NOT EXISTS "${LIBCLING}")
  message(FATAL_ERROR "libCling not found: '${LIBCLING}'")
endif()

if(CMAKE_HOST_APPLE)
  set(nm_flags -g -U)
else()
  set(nm_flags -D --defined-only)
endif()

# Prefer nm's own demangler; fall back to c++filt for an nm without -C.
execute_process(COMMAND ${NM} ${nm_flags} -C ${LIBCLING}
  OUTPUT_VARIABLE nm_output
  ERROR_VARIABLE nm_error
  RESULT_VARIABLE nm_result)
if(NOT nm_result EQUAL 0)
  get_filename_component(nm_dir "${NM}" DIRECTORY)
  find_program(CXXFILT NAMES c++filt llvm-cxxfilt HINTS "${nm_dir}")
  if(NOT CXXFILT)
    message(FATAL_ERROR "'${NM} ${nm_flags} -C ${LIBCLING}' failed and c++filt was not found:\n${nm_error}")
  endif()
  execute_process(COMMAND ${NM} ${nm_flags} ${LIBCLING}
    COMMAND ${CXXFILT}
    OUTPUT_VARIABLE nm_output
    ERROR_VARIABLE nm_error
    RESULTS_VARIABLE nm_results)
  if(NOT nm_results STREQUAL "0;0")
    message(FATAL_ERROR "'${NM} ${nm_flags} ${LIBCLING} | ${CXXFILT}' failed (${nm_results}):\n${nm_error}")
  endif()
endif()

# Turn the output into a list of demangled symbol names. Escape ';' and drop
# '[' / ']', which would otherwise confuse CMake's list handling.
string(REPLACE ";" "\\;" nm_output "${nm_output}")
string(REGEX REPLACE "[][]" "" nm_output "${nm_output}")
string(REPLACE "\n" ";" nm_lines "${nm_output}")

set(n_symbols 0)
set(found_entry_point FALSE)
set(offenders)
foreach(line IN LISTS nm_lines)
  # "<address> <type> <name>"
  if(NOT line MATCHES "^[0-9a-fA-F]+ +[A-Za-z] +(.+)$")
    continue()
  endif()
  set(symbol "${CMAKE_MATCH_1}")
  math(EXPR n_symbols "${n_symbols} + 1")
  # Mach-O C symbols keep their leading underscore.
  if(symbol MATCHES "^_?CreateInterpreter$")
    set(found_entry_point TRUE)
  endif()
  # The entity itself, without the parameter list: functions in other
  # namespaces may well take LLVM or Clang types as arguments.
  string(REGEX REPLACE "\\(.*$" "" entity "${symbol}")
  # Catches llvm::foo, vtable for clang::Bar and std::vector<llvm::Baz>::...
  if(entity MATCHES "(^|[ <,(*&])(llvm|clang)::")
    list(APPEND offenders "${symbol}")
  endif()
endforeach()

# Guard against silently passing because nm printed something unexpected.
if(NOT found_entry_point)
  string(SUBSTRING "${nm_output}" 0 2000 nm_output)
  message(FATAL_ERROR "CreateInterpreter not found among the ${n_symbols} symbols "
                      "exported by ${LIBCLING}; is '${NM}' working? Its output starts with:\n${nm_output}")
endif()

list(LENGTH offenders n_offenders)
if(n_offenders GREATER 0)
  list(SUBLIST offenders 0 20 some_offenders)
  list(JOIN some_offenders "\n  " some_offenders)
  message(FATAL_ERROR "${LIBCLING} exports ${n_offenders} LLVM/Clang symbols "
                      "(out of ${n_symbols}), for example:\n  ${some_offenders}")
endif()

message(STATUS "${LIBCLING} exports ${n_symbols} symbols, none from LLVM or Clang")
