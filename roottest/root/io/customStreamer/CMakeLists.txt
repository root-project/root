ROOTTEST_ADD_TEST(run
                  MACRO run.C
                  OUTREF customStreamerTest.ref)

ROOTTEST_GENERATE_DICTIONARY(StreamerThrowClass
                             StreamerThrowClass.h
                             LINKDEF StreamerThrowClass_LinkDef.h)

# ACLiC compiled to work around problems with exceptions in Apple Silicon.
ROOTTEST_ADD_TEST(StreamerThrow
                  MACRO StreamerThrow.C+
                  OUTREF StreamerThrow.ref)

ROOTTEST_GENERATE_DICTIONARY(MemberStreamerLib
                             MemberStreamerLib.h
                             LINKDEF MemberStreamerLib_LinkDef.h)

ROOTTEST_ADD_TEST(MemberStreamer
                  MACRO testMemberStreamer.C
                  PASSRC 0)

ROOTTEST_ADD_TEST(MemberStreamer2
                  MACRO testMemberStreamer2.C
                  PASSRC 0)
