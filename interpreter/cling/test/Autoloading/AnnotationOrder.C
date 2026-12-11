//------------------------------------------------------------------------------
// CLING - the C++ LLVM-based InterpreterG :)
//
// This file is dual-licensed: you can choose to license it under the University
// of Illinois Open Source License or the GNU Lesser General Public License. See
// LICENSE.TXT for details.
//------------------------------------------------------------------------------

// RUN: cat %s | %cling -I%S 2>&1 | FileCheck %s

// When a declaration is reached through several headers, the forward
// declaration printer writes two $clingAutoload$ annotations: first the header
// that directly declares it, then the top-level header given to the dictionary.
// Only the top-level header has to be found at run time: the direct header is
// often spelled relative to its includer (see root-project/root#24552).
// Each line is one transaction, as the autoloading map marker must be in it.

extern int __Cling_AutoLoading_Map; struct __attribute__((annotate("$clingAutoload$NotOnIncludePath.h"))) __attribute__((annotate("$clingAutoload$Def2b.h"))) DirectHeaderNotFound;
// CHECK-NOT: requested to autoload type DirectHeaderNotFound

extern int __Cling_AutoLoading_Map; struct __attribute__((annotate("$clingAutoload$Def2b.h"))) __attribute__((annotate("$clingAutoload$NotOnIncludePath.h"))) TopLevelHeaderNotFound;
// CHECK: Error in cling::AutoLoadingVisitor::InsertIntoAutoLoadingState:
// CHECK-NEXT: Missing FileEntry for NotOnIncludePath.h
// CHECK-NEXT: requested to autoload type TopLevelHeaderNotFound

.q
