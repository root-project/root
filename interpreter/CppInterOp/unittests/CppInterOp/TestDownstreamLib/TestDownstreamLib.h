#ifndef UNITTESTS_CPPINTEROP_TESTDOWNSTREAMLIB_TESTDOWNSTREAMLIB_H
#define UNITTESTS_CPPINTEROP_TESTDOWNSTREAMLIB_TESTDOWNSTREAMLIB_H

// Probe entry that ODR-uses the inline JitCall fast path. JC is opaque
// so the optimizer can't DCE the inlined references at any -O level.
namespace Cpp {
class JitCall;
}
#ifdef _WIN32
#define TESTDOWNSTREAM_EXPORT extern "C" __declspec(dllexport)
#else
#define TESTDOWNSTREAM_EXPORT extern "C" __attribute__((visibility("default")))
#endif
TESTDOWNSTREAM_EXPORT void downstream_link_probe(Cpp::JitCall* JC);

/// Loads the API of libpath through LoadDispatchAPI from this DSO. Returns 0
/// on success, 1 if LoadDispatchAPI failed.
TESTDOWNSTREAM_EXPORT int downstream_load_dispatch_api(const char* libpath);

#endif // UNITTESTS_CPPINTEROP_TESTDOWNSTREAMLIB_TESTDOWNSTREAMLIB_H
