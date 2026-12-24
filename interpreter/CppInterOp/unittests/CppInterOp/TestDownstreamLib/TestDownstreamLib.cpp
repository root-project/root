#include "TestDownstreamLib.h"

#include "CppInterOp/Dispatch.h"

// Per-DSO slot storage, mirroring cppyy-backend's cppinterop_dispatch.cxx.
namespace CppInternal {
namespace DispatchRaw {
#define CPPINTEROP_API_FUNC(DN, CN, Ret, DeclArgs, CallArgs, RawTypes)         \
  Ret(*DN) RawTypes = nullptr;
#include "CppInterOp/CppInterOpAPI.inc"
} // namespace DispatchRaw
} // namespace CppInternal

// ODR-uses the inline JitCall fast path. JC is opaque so the optimizer
// can't DCE the calls at any -O level. The body never runs at test
// time; only the .o's UND-symbol surface matters.
void downstream_link_probe(Cpp::JitCall* JC) {
  JC->Invoke();
  JC->InvokeConstructor(nullptr);
  JC->InvokeDestructor(nullptr);
}

int downstream_load_dispatch_api(const char* libpath) {
  return Cpp::LoadDispatchAPI(libpath) ? 0 : 1;
}
