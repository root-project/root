constexpr auto modelHeaderSuffix = "_FromONNX.hxx";
constexpr auto modelDataSuffix = "_FromONNX.dat";
#include "test_helpers.h"

#include "gtest/gtest.h"

TEST(ONNX, Linear16)
{
   SofieReference ref = readReference("Linear_16");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Linear_16", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Linear32)
{
   SofieReference ref = readReference("Linear_32");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Linear_32", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Sub)
{
   SofieReference ref = readReference("Sub");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Sub", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Add)
{
   SofieReference ref = readReference("Add");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Add", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Mul)
{
   SofieReference ref = readReference("Mul");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Mul", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Div)
{
   SofieReference ref = readReference("Div");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Div", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Neg)
{
   SofieReference ref = readReference("Neg");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Neg", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Elu)
{
   SofieReference ref = readReference("Elu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Elu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}
TEST(ONNX, EluAlpha)
{
   SofieReference ref = readReference("EluAlpha");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "EluAlpha", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Constant)
{
   SofieReference ref = readReference("Constant");

   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "Constant");

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ComplexTopK)
{
   SofieReference ref = readReference("ComplexTopK");

   ASSERT_INCLUDE_AND_RUN(TupleFloatInt64_t, "ComplexTopK", ref.f32("input0"));

   expectNear(std::get<0>(output), ref.f32("output0"), DEFAULT_TOLERANCE);
   expectEqual(std::get<1>(output), ref.i64("output1"));
}
TEST(ONNX, TopK)
{
   SofieReference ref = readReference("TopK");

   ASSERT_INCLUDE_AND_RUN(TupleFloatInt64_t, "TopK", ref.f32("input0"));

   expectNear(std::get<0>(output), ref.f32("output0"), DEFAULT_TOLERANCE);
   expectEqual(std::get<1>(output), ref.i64("output1"));
}
   TEST(ONNX, EyeLike)
{
   SofieReference ref = readReference("EyeLike");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "EyeLike", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Cast)
{
   SofieReference ref = readReference("Cast");

   ASSERT_INCLUDE_AND_RUN(std::vector<double>, "Cast", ref.i64("input0"));

   expectNear(output, ref.f64("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Linear64)
{
   SofieReference ref = readReference("Linear_64");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Linear_64", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, LinearWithSelu)
{
   SofieReference ref = readReference("LinearWithSelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LinearWithSelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Tanh)
{
   SofieReference ref = readReference("Tanh");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Tanh", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, SeluAttributes)
{
   SofieReference ref = readReference("SeluAttributes");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "SeluAttributes", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Erf)
{
   SofieReference ref = readReference("Erf");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Erf", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Log)
{
   SofieReference ref = readReference("Log");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Log", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LinearWithLeakyRelu)
{
   SofieReference ref = readReference("LinearWithLeakyRelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LinearWithLeakyRelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ThresholdedRelu)
{
   SofieReference ref = readReference("ThresholdedRelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ThresholdedRelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LinearWithSigmoid)
{
   SofieReference ref = readReference("LinearWithSigmoid");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LinearWithSigmoid", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, ConvWithPadding)
{
   SofieReference ref = readReference("ConvWithPadding");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithPadding", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, ConvWithoutPadding)
{
   SofieReference ref = readReference("ConvWithoutPadding");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithoutPadding", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, ConvWithAutopadSameLower)
{
   SofieReference ref = readReference("ConvWithAutopadSameLower");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithAutopadSameLower", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvWithAutopadSameUpper)
{
   SofieReference ref = readReference("ConvWithAutopadSameUpper");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithAutopadSameUpper", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvWithStridesPadding)
{
   SofieReference ref = readReference("ConvWithStridesPadding");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithStridesPadding", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, ConvWithDilation)
{
   SofieReference ref = readReference("ConvWithDilation");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithDilation", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}


TEST(ONNX, ConvWithStridesNoPadding)
{
   SofieReference ref = readReference("ConvWithStridesNoPadding");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithStridesNoPadding", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvAddRelu)
{
   SofieReference ref = readReference("ConvAddRelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvAddRelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvWithDynShapeStride)
{
   // Conv1d with dynamic spatial dimension W and stride=2.
   // Verifies fix for output dimension formula: ((W+pad-kernel)/stride+1)
   // was incorrectly generated as ((W+pad-kernel)/stride1) before the fix.
   //
   // Model: kernel=3, stride=2, pad=0, weight=all-ones, input shape (1,1,W)
   // With W=7: output shape (1,1,3), output = [0+1+2, 2+3+4, 4+5+6] = [3, 9, 15]

   std::vector<float> input = {0, 1, 2, 3, 4, 5, 6}; // shape (1,1,7)
   std::vector<float> correct_output = {3, 9, 15};

   // model is dynamic in spatial dim W, use W = 7
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "ConvWithDynShapeStride",
                                       "\"ConvWithDynShapeStride_FromONNX.dat\", 7", 7, input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvWithAsymmetricPadding)
{
   SofieReference ref = readReference("ConvWithAsymmetricPadding");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvWithAsymmetricPadding", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The models below pad differently at the beginning and at the end of the same
// axis, which is what SAME_UPPER / SAME_LOWER produce for an even kernel size.
// They cover the 1d, 2d, 3d and grouped code paths of ROperator_Conv.

TEST(ONNX, ConvSameUpperEvenKernel)
{
   SofieReference ref = readReference("ConvSameUpperEvenKernel");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvSameUpperEvenKernel", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvSameLowerEvenKernel)
{
   SofieReference ref = readReference("ConvSameLowerEvenKernel");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvSameLowerEvenKernel", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvAsymmetricPads1d)
{
   SofieReference ref = readReference("ConvAsymmetricPads1d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvAsymmetricPads1d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvAsymmetricPads2d)
{
   SofieReference ref = readReference("ConvAsymmetricPads2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvAsymmetricPads2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvAsymmetricPads3d)
{
   SofieReference ref = readReference("ConvAsymmetricPads3d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvAsymmetricPads3d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvAsymmetricPadsGrouped)
{
   SofieReference ref = readReference("ConvAsymmetricPadsGrouped");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvAsymmetricPadsGrouped", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool1d)
{
   SofieReference ref = readReference("MaxPool1d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool1d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool2d)
{
   SofieReference ref = readReference("MaxPool2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool2d_AsymPad)
{
   SofieReference ref = readReference("MaxPool2d_AsymPad");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool2d_AsymPad", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool2d_CeilMode)
{
   SofieReference ref = readReference("MaxPool2d_CeilMode");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool2d_CeilMode", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool1d_CeilMode_Overhang)
{
   SofieReference ref = readReference("MaxPool1d_CeilMode_Overhang");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool1d_CeilMode_Overhang", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool2d_CeilMode_Pads)
{
   SofieReference ref = readReference("MaxPool2d_CeilMode_Pads");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool2d_CeilMode_Pads", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MaxPool3d)
{
   SofieReference ref = readReference("MaxPool3d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "MaxPool3d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool1d_CeilMode)
{
   SofieReference ref = readReference("AveragePool1d_CeilMode");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool1d_CeilMode", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool1d_CeilMode_Overhang)
{
   SofieReference ref = readReference("AveragePool1d_CeilMode_Overhang");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool1d_CeilMode_Overhang", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool2d_CeilMode)
{
   SofieReference ref = readReference("AveragePool2d_CeilMode");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool2d_CeilMode", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool2d_CeilMode_Pads)
{
   SofieReference ref = readReference("AveragePool2d_CeilMode_Pads");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool2d_CeilMode_Pads", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool2d_CeilMode_CountIncludePad)
{
   SofieReference ref = readReference("AveragePool2d_CeilMode_CountIncludePad");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool2d_CeilMode_CountIncludePad", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool2d_Pads_CountIncludePad)
{
   SofieReference ref = readReference("AveragePool2d_Pads_CountIncludePad");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool2d_Pads_CountIncludePad", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AveragePool3d_CeilMode)
{
   SofieReference ref = readReference("AveragePool3d_CeilMode");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AveragePool3d_CeilMode", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AvgPool)
{
   SofieReference ref = readReference("AvgPool");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AvgPool", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Pow)
{
   SofieReference ref = readReference("Pow");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Pow", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Pow_broadcast)
{
   SofieReference ref = readReference("Pow_broadcast");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Pow_broadcast", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, FMod_ConstantFolding)
{
   // Both inputs are Constant nodes, so SOFIE constant-folds via Func().
   // fmod([10, 7, 5], [3, 3, 3]) = [1, 1, 2]
   std::vector<float> correct_output = {1, 1, 2};
   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "FMod_ConstantFolding");
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Mod_ConstantFolding)
{
   // Both inputs are Constant nodes, so SOFIE constant-folds via Func().
   // [10, 7, 5] % [3, 3, 3] = [1, 1, 2]
   std::vector<int64_t> correct_output = {1, 1, 2};
   ASSERT_INCLUDE_AND_RUN_0(std::vector<int64_t>, "Mod_ConstantFolding");
   expectEqual(output, correct_output);
}

TEST(ONNX, Gemm_ConstantFolding)
{
   // A, B and bias C are all initializers, so this constant-folds instead of calling Gemm_Call.
   // A = [[1,2,3],[4,5,6]], B = [[7,8],[9,10],[11,12]], C = [[1,1],[1,1]]
   // Y = A*B + C = [[59,65],[140,155]]
   std::vector<float> correct_output = {59, 65, 140, 155};
   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "Gemm_ConstantFolding");
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Gemm_ConstantFolding_Shared)
{
   // Node 1 (A1,B,C1 all initializers) folds; node 2 (A2 is a graph input, B shared with
   // node 1, C2 an initializer) can't. Checks B still gets written to the weight file for
   // node 2 despite node 1 marking it not-writable while folding.
   // B is the identity: Y1 = A1+C1 = [[2,3],[4,5]], Y2 = A2+C2 = [[15,16],[17,18]]
   std::vector<float> A2 = {5, 6, 7, 8};
   std::vector<float> correct_Y1 = {2, 3, 4, 5};
   std::vector<float> correct_Y2 = {15, 16, 17, 18};

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "Gemm_ConstantFolding_Shared", A2);

   ASSERT_EQ(output.size(), 2u);
   expectNear(output[0], correct_Y1, DEFAULT_TOLERANCE);
   expectNear(output[1], correct_Y2, DEFAULT_TOLERANCE);
}

   TEST(ONNX, ReduceMean)
{
   SofieReference ref = readReference("ReduceMean");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceMean", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ReduceMean_kFirst)
{
   // ReduceMean over axis=0 (kFirst path) on a [3,4] tensor.
   std::vector<float> input(12);
   std::iota(input.begin(), input.end(), 0.0f);
   std::vector<float> correct_output = {4, 5, 6, 7};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceMean_kFirst", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ReduceMax)
{
   // reduce over axis 1 of a [1,2,3] tensor, not keeping the dimension
   std::vector<float> input({5, 2, 3, 5, 5, 4});
   std::vector<float> correct_output({5, 5, 4});

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceMax", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ReduceMin)
{
   std::vector<float> input({5, 2, 3, 5, 5, 4});
   std::vector<float> correct_output({5, 2, 3});

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceMin", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ArgMax)
{
   // default attributes: axis=0, keepdims=1 on a [2,3] tensor
   std::vector<float> input({1, 9, 3, 7, 2, 8});
   std::vector<int64_t> correct_output({1, 0, 1});

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMax", input);

   expectEqual(output, correct_output);
}

TEST(ONNX, ArgMax_Axis1_NoKeepdims)
{
   std::vector<float> input({1, 9, 3, 7, 2, 8});
   std::vector<int64_t> correct_output({1, 2});

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMax_Axis1_NoKeepdims", input);

   expectEqual(output, correct_output);
}

TEST(ONNX, ArgMax_NegAxis_SelectLast)
{
   // axis=-1 with ties: select_last_index=1 picks the last maximum
   std::vector<float> input({5, 5, 1, 2, 7, 7});
   std::vector<int64_t> correct_output({1, 2});

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMax_NegAxis_SelectLast", input);

   expectEqual(output, correct_output);
}

TEST(ONNX, ArgMin)
{
   // default attributes: axis=0, keepdims=1, select_last_index=0 (includes ties picking first index)
   SofieReference ref = readReference("ArgMin");

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMin", ref.f32("input0"));

   expectEqual(output, ref.i64("output0"));
}

TEST(ONNX, ArgMin_Axis1_NoKeepdims)
{
   SofieReference ref = readReference("ArgMin_Axis1_NoKeepdims");

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMin_Axis1_NoKeepdims", ref.f32("input0"));

   expectEqual(output, ref.i64("output0"));
}

TEST(ONNX, ArgMin_Rank3_Axis1)
{
   // rank-3 reduction over the middle axis (both outer and inner sizes > 1)
   SofieReference ref = readReference("ArgMin_Rank3_Axis1");

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMin_Rank3_Axis1", ref.f32("input0"));

   expectEqual(output, ref.i64("output0"));
}

TEST(ONNX, ArgMin_NegAxis_SelectLast)
{
   // axis=-1 with ties: select_last_index=1 picks the last minimum
   SofieReference ref = readReference("ArgMin_NegAxis_SelectLast");

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "ArgMin_NegAxis_SelectLast", ref.f32("input0"));

   expectEqual(output, ref.i64("output0"));
}

TEST(ONNX, PRelu)
{
   SofieReference ref = readReference("PRelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "PRelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, PRelu_Broadcast)
{
   SofieReference ref = readReference("PRelu_Broadcast");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "PRelu_Broadcast", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, PRelu_Channel)
{
   SofieReference ref = readReference("PRelu_Channel");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "PRelu_Channel", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, PRelu_Scalar)
{
   SofieReference ref = readReference("PRelu_Scalar");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "PRelu_Scalar", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// Elu on a tensor whose first dimension is only known at run time.
TEST(ONNX, EluDynShape)
{
   std::vector<float> input({-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, -1.0, 3.0});
   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(x >= 0 ? x : std::exp(x) - 1);

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "EluDynShape", "\"EluDynShape_FromONNX.dat\", 2", 2, input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

// K reaches TopK as a shape tensor: K = min(N, 4) with N the dynamic dimension.
TEST(ONNX, TopKWithDynShapeK)
{
   std::vector<float> input({5, 1, 9, 2, 8, 3, 7, 4, 6, 0, 5, 5, 3, 3, 3});
   std::vector<float> correct_values({7, 8, 9, 5, 5, 6, 3, 4, 5, 2, 3, 3});
   std::vector<int64_t> correct_indices({2, 1, 0, 0, 3, 2, 4, 2, 3, 1, 4, 1});

   // model is dynamic in N, use N = 5, so K = min(5, 4) = 4
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(TupleFloatInt64_t, "TopKWithDynShapeK", "\"TopKWithDynShapeK_FromONNX.dat\", 5",
                                       5, input);

   expectNear(std::get<0>(output), correct_values, DEFAULT_TOLERANCE);
   expectEqual(std::get<1>(output), correct_indices);
}

// Reduction over an interior axis with a parametric outer dimension. The strides
// are then expressions rather than single tokens, which used to be emitted
// unparenthesised and gave wrong indices.
TEST(ONNX, ReduceMean_kMiddle_DynShape)
{
   std::vector<float> input(24);
   std::iota(input.begin(), input.end(), 0.0f);
   std::vector<float> correct_output = {4, 5, 6, 7, 16, 17, 18, 19};

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "ReduceMean_kMiddle_DynShape",
                                       "\"ReduceMean_kMiddle_DynShape_FromONNX.dat\", 2", 2, input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

// largest=1 with sorted=0 used to return the K smallest elements. ONNX leaves the
// order unspecified for sorted=0; SOFIE returns them ordered, as for sorted=1.
TEST(ONNX, TopKLargestUnsorted)
{
   std::vector<float> input({1, 6, 3, 2, 5, 4, 10, 40, 20, 60, 30, 50});
   std::vector<float> correct_values({6, 5, 4, 60, 50, 40});
   std::vector<int64_t> correct_indices({1, 4, 5, 3, 5, 1});

   ASSERT_INCLUDE_AND_RUN(TupleFloatInt64_t, "TopKLargestUnsorted", input);

   expectNear(std::get<0>(output), correct_values, DEFAULT_TOLERANCE);
   expectEqual(std::get<1>(output), correct_indices);
}

   TEST(ONNX, ReduceProd)
{
   SofieReference ref = readReference("ReduceProd");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceProd", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ReduceSum){
   // Preparing the standard  input
   std::vector<float> input({
      5, 2, 3,
      5, 5, 4
   });

   // test Reduce sum in all axis and  keeping the dimension
   // input tensor is shape [1,2,3]
   // output tensod is shape [1,1,1] and value = 24 (sum of all elements)

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceSum", input);
   std::vector<float> correct{24};

   expectNear(output, correct, DEFAULT_TOLERANCE);
}

TEST(ONNX, ReduceSumSquare){
   // Preparing the standard  input
   std::vector<float> input({
      5, 2, 3,
      5, 5, 4
   });

   // reduce on last axis and do not keep dimension
   // output should be [1,2] and [25+4+9, 25+25+16]


   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReduceSumSquare", input);
   std::vector<float> correct{38, 66};

   expectNear(output, correct, DEFAULT_TOLERANCE);
}

TEST(ONNX, Max)
{
   SofieReference ref = readReference("Max");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Max", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MinInt64)
{
   std::vector<int64_t> a({1, -7, 3, 100, 0});
   std::vector<int64_t> b({2, -2, -3, 50, 0});
   std::vector<int64_t> c({0, 5, 9, 75, 1});
   std::vector<int64_t> correct_output({0, -7, -3, 50, 0});

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "MinInt64", a, b, c);

   expectEqual(output, correct_output);
}

TEST(ONNX, MaxInt64)
{
   std::vector<int64_t> a({1, -7, 3, 100, 0});
   std::vector<int64_t> b({2, -2, -3, 50, 0});
   std::vector<int64_t> c({0, 5, 9, 75, 1});
   std::vector<int64_t> correct_output({2, 5, 9, 100, 1});

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "MaxInt64", a, b, c);

   expectEqual(output, correct_output);
}

TEST(ONNX, MaxMultidirectionalBroadcast)
{
   SofieReference ref = readReference("MaxMultidirectionalBroadcast");

   ASSERT_INCLUDE_AND_RUN(
      std::vector<float>,
      "MaxMultidirectionalBroadcast",
      ref.f32("input0"),
      ref.f32("input1"),
      ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MinMultidirectionalBroadcast)
{
   SofieReference ref = readReference("MinMultidirectionalBroadcast");

   ASSERT_INCLUDE_AND_RUN(
      std::vector<float>,
      "MinMultidirectionalBroadcast",
      ref.f32("input0"),
      ref.f32("input1"),
      ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, MeanMultidirectionalBroadcast)
{
   SofieReference ref = readReference("MeanMultidirectionalBroadcast");

   ASSERT_INCLUDE_AND_RUN(
      std::vector<float>,
      "MeanMultidirectionalBroadcast",
      ref.f32("input0"),
      ref.f32("input1"),
      ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, SumMultidirectionalBroadcast)
{
   SofieReference ref = readReference("SumMultidirectionalBroadcast");

   ASSERT_INCLUDE_AND_RUN(
      std::vector<float>,
      "SumMultidirectionalBroadcast",
      ref.f32("input0"),
      ref.f32("input1"),
      ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Shape)
{
   SofieReference ref = readReference("Shape");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Shape", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNBatchwise)
{
   SofieReference ref = readReference("RNNBatchwise");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNBatchwise", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNBidirectional)
{
   SofieReference ref = readReference("RNNBidirectional");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNBidirectional", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNBidirectionalBatchwise)
{
   SofieReference ref = readReference("RNNBidirectionalBatchwise");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNBidirectionalBatchwise", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNDefaults)
{
   SofieReference ref = readReference("RNNDefaults");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNDefaults", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNClip)
{
   SofieReference ref = readReference("RNNClip");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNClip", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNSeqLength)
{
   SofieReference ref = readReference("RNNSeqLength");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNSeqLength", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNSequence)
{
   SofieReference ref = readReference("RNNSequence");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNSequence", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RNNSequenceBatchwise)
{
   SofieReference ref = readReference("RNNSequenceBatchwise");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "RNNSequenceBatchwise", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LSTMBatchwise)
{
   SofieReference ref = readReference("LSTMBatchwise");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LSTMBatchwise", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LSTMBidirectional)
{
   SofieReference ref = readReference("LSTMBidirectional");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LSTMBidirectional", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
   expectNear(output[2], ref.f32("output2"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LSTMDefaults)
{
   SofieReference ref = readReference("LSTMDefaults");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LSTMDefaults", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LSTMInitialBias)
{
   SofieReference ref = readReference("LSTMInitialBias");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LSTMInitialBias", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LSTMPeepholes)
{
   SofieReference ref = readReference("LSTMPeepholes");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LSTMPeepholes", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

// GRU tests
TEST(ONNX, GRUBatchwise)
{
   SofieReference ref = readReference("GRUBatchwise");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "GRUBatchwise", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GRUBidirectional)
{
   SofieReference ref = readReference("GRUBidirectional");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "GRUBidirectional", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GRUDefaults)
{
   SofieReference ref = readReference("GRUDefaults");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "GRUDefaults", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GRUInitialBias)
{
   SofieReference ref = readReference("GRUInitialBias");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "GRUInitialBias", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GRUSeqLength)
{
   SofieReference ref = readReference("GRUSeqLength");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "GRUSeqLength", ref.f32("input0"));

   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Softmax1d)
{
   SofieReference ref = readReference("Softmax1d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Softmax1d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Softmax2d)
{
   SofieReference ref = readReference("Softmax2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Softmax2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Softmax3d)
{
   SofieReference ref = readReference("Softmax3d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Softmax3d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Softmax4d)
{
   SofieReference ref = readReference("Softmax4d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Softmax4d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LogSoftmaxLargeRange)
{
   SofieReference ref = readReference("LogSoftmaxLargeRange");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LogSoftmaxLargeRange", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LogSoftmaxLargeRangeAxis0)
{
   SofieReference ref = readReference("LogSoftmaxLargeRangeAxis0");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LogSoftmaxLargeRangeAxis0", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvTranspose1d)
{
   SofieReference ref = readReference("ConvTranspose1d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTranspose1d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvTranspose2d)
{
   SofieReference ref = readReference("ConvTranspose2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTranspose2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvTranspose2dOutputShape)
{
   SofieReference ref = readReference("ConvTranspose2dOutputShape");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTranspose2dOutputShape", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

/* ConvTranspose3d is not supported yet; a ConvTranspose3d model would have
   to be added to generate_input_models.py to enable this test.
TEST(ONNX, ConvTranspose3d)
{
   SofieReference ref = readReference("ConvTranspose3d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTranspose3d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}
*/

TEST(ONNX, ConvTransposeBias2d)
{
   SofieReference ref = readReference("ConvTransposeBias2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTransposeBias2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvTransposeBias2dBatched)
{
   SofieReference ref = readReference("ConvTransposeBias2dBatched");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTransposeBias2dBatched", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConvTransposeGroup2d)
{
   SofieReference ref = readReference("ConvTransposeGroup2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTransposeGroup2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Sqrt)
{
   SofieReference ref = readReference("Sqrt");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Sqrt", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Reciprocal)
{
   SofieReference ref = readReference("Reciprocal");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Reciprocal", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Exp)
{
   SofieReference ref = readReference("Exp");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Exp", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast1)
{
   SofieReference ref = readReference("AddBroadcast1");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast1", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast2)
{
   SofieReference ref = readReference("AddBroadcast2");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast2", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast3)
{
   SofieReference ref = readReference("AddBroadcast3");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast3", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast4)
{
   SofieReference ref = readReference("AddBroadcast4");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast4", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast5)
{
   SofieReference ref = readReference("AddBroadcast5");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast5", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast6)
{
   SofieReference ref = readReference("AddBroadcast6");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast6", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AddBroadcast7)
{
   SofieReference ref = readReference("AddBroadcast7");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AddBroadcast7", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Concat0D) {
   // input
   std::vector<float> input({1.40519865e+00, -2.87660856e-01});
   std::vector<float> expected_output({1.40519865e+00, -2.87660856e-01, 1.40519865e+00, -2.87660856e-01});
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Concat_0D", input);

   expectNear(output, expected_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, LayerNormalization2d)
{
   SofieReference ref = readReference("LayerNormalization2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LayerNormalization2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LayerNormalization4d)
{
   SofieReference ref = readReference("LayerNormalization4d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "LayerNormalization4d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, LayerNormalizationAxis0)
{
   SofieReference ref = readReference("LayerNormalizationAxis0");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "LayerNormalizationAxis0", ref.f32("input0"));

   ASSERT_EQ(output.size(), 3u);
   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
   expectNear(output[2], ref.f32("output2"), DEFAULT_TOLERANCE);
}

TEST(ONNX, InstanceNormalization)
{
   SofieReference ref = readReference("InstanceNormalization");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "InstanceNormalization", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, InstanceNormalization3d)
{
   SofieReference ref = readReference("InstanceNormalization3d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "InstanceNormalization3d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, InstanceNormalizationEpsilon)
{
   SofieReference ref = readReference("InstanceNormalizationEpsilon");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "InstanceNormalizationEpsilon", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Equal)
{
   SofieReference ref = readReference("Equal");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::uint8_t>, "Equal", ref.f32("input0"), ref.f32("input1"));

   expectEqual(output, ref.u8("output0"));
}

TEST(ONNX, LessOrEqual)
{
   SofieReference ref = readReference("LessOrEqual");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::uint8_t>, "LessOrEqual", ref.f32("input0"), ref.f32("input1"));

   expectEqual(output, ref.u8("output0"));
}

TEST(ONNX, GreaterOrEqual)
{
   SofieReference ref = readReference("GreaterOrEqual");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::uint8_t>, "GreaterOrEqual", ref.f32("input0"), ref.f32("input1"));

   expectEqual(output, ref.u8("output0"));
}

TEST(ONNX, Greater)
{
   SofieReference ref = readReference("Greater");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::uint8_t>, "Greater", ref.f32("input0"), ref.f32("input1"));

   expectEqual(output, ref.u8("output0"));
}

TEST(ONNX, Less)
{
   SofieReference ref = readReference("Less");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::uint8_t>, "Less", ref.f32("input0"), ref.f32("input1"));

   expectEqual(output, ref.u8("output0"));
}

TEST(ONNX, ExpandSameSize)
{
   SofieReference ref = readReference("ExpandSameSize");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ExpandSameSize", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ExpandDiffSize)
{
   SofieReference ref = readReference("ExpandDiffSize");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ExpandDiffSize", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherAxis0)
{
   SofieReference ref = readReference("GatherAxis0");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherAxis0", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherAxis1)
{
   SofieReference ref = readReference("GatherAxis1");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherAxis1", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherAxis2)
{
   SofieReference ref = readReference("GatherAxis2");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherAxis2", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherAxis3)
{
   SofieReference ref = readReference("GatherAxis3");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherAxis3", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Gather2d)
{
   SofieReference ref = readReference("Gather2d");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Gather2d", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherNegativeIndices)
{
   SofieReference ref = readReference("GatherNegativeIndices");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherNegativeIndices", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The gather indices are a graph input here, so the generated code receives
// them as an "int64_t const*": correcting the negative ones must not write
// back into the indices tensor, otherwise the model does not even compile.
TEST(ONNX, GatherRuntimeNegativeIndices)
{
   SofieReference ref = readReference("GatherRuntimeNegativeIndices");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherRuntimeNegativeIndices", ref.f32("input0"), ref.i64("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice)
{
   SofieReference ref = readReference("Slice");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Slice", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice_Default_Axis)
{
   SofieReference ref = readReference("Slice_Default_Axis");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Slice_Default_Axis", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice_Default_Steps)
{
   SofieReference ref = readReference("Slice_Default_Steps");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Slice_Default_Steps", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice_Neg)
{
   SofieReference ref = readReference("Slice_Neg");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Slice_Neg", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice_Indivisible_Step)
{
   SofieReference ref = readReference("Slice_Indivisible_Step");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Slice_Indivisible_Step", ref.f32("input0"));

   EXPECT_EQ(output.size(), ref.f32("output0").size());
   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Slice_DynDim)
{
   // start = 1 and end = 10 on a parameterized dimension
   SofieReference ref = readReference("Slice_DynDim");

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "Slice_DynDim", "\"Slice_DynDim_FromONNX.dat\", 3", 3,
                                       ref.f32("input0"));

   EXPECT_EQ(output.size(), ref.f32("output0").size());
   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RangeFloat)
{
   SofieReference ref = readReference("RangeFloat");

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(
      std::vector<float>,
      "RangeFloat",
      "\"RangeFloat_FromONNX.dat\", 5",
      ref.f32("input0"),
      ref.f32("input1"),
      ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RangeInt)
{
   SofieReference ref = readReference("RangeInt");

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(
      std::vector<int64_t>,
      "RangeInt",
      "\"RangeInt_FromONNX.dat\", 5",
      ref.i64("input0"),
      ref.i64("input1"),
      ref.i64("input2"));

   expectEqual(output, ref.i64("output0"));
}

// The size of these outputs depends on values only known at run time (a shape given as an input). Like the
// dynamic input shapes, the parameters are the maximum the Session is created for.
TEST(ONNX, ReshapeRuntimeShape)
{
   SofieReference ref = readReference("ReshapeRuntimeShape");

   // the output shape is (3, 2)
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "ReshapeRuntimeShape",
                                       "\"ReshapeRuntimeShape_FromONNX.dat\", 3, 2", ref.f32("input0"),
                                       ref.i64("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ExpandRuntimeShape)
{
   SofieReference ref = readReference("ExpandRuntimeShape");

   // the target shape is (4, 3)
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "ExpandRuntimeShape",
                                       "\"ExpandRuntimeShape_FromONNX.dat\", 4, 3", ref.f32("input0"),
                                       ref.i64("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ConstantOfShapeRuntimeShape)
{
   SofieReference ref = readReference("ConstantOfShapeRuntimeShape");

   // the shape is (2, 4)
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "ConstantOfShapeRuntimeShape",
                                       "\"ConstantOfShapeRuntimeShape_FromONNX.dat\", 2, 4", ref.i64("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// An intermediate tensor whose size is only known at run time lives in the memory of the Session,
// sized from the same parameters (here the Range size: 5 elements).
TEST(ONNX, RangeIntermediate)
{
   SofieReference ref = readReference("RangeIntermediate");

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "RangeIntermediate", "\"RangeIntermediate_FromONNX.dat\", 5",
                                       ref.f32("input0"), ref.f32("input1"), ref.f32("input2"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, RuntimeSizeBeyondSessionThrows)
{
   ASSERT_TRUE(includeModel("RangeIntermediate"));
   ASSERT_TRUE(includeModel("RangeFloat"));
   ASSERT_TRUE(includeModel("ReshapeRuntimeShape"));

   // Returns 100 if the call threw, 0 if the snippet did not compile, 1 if it did not throw.
   auto thrown = [](std::string const &model, const char *sessionArgs, const char *call) {
      const std::string code = "#include \"" + model + modelHeaderSuffix +
                               "\"\n#include <cstdint>\n#include <stdexcept>\nint main() { try { SOFIE_" + model +
                               "::Session s(" + sessionArgs + "); " + call +
                               " return 1; } catch (std::runtime_error const &) { return 100; } }\n";
      const DriverResult result = compileAndRunDriver(code);
      return result.compiled ? result.exitCode : 0;
   };
   const char *range = "float a = 1, b = 10, c = 2; s.infer(&a, &b, &c);"; // 5 elements
   const char *reshape = "float x[6] = {}; int64_t shape[2] = {3, 2}; s.infer(x, shape);"; // 3 x 2

   // the default Session is created for 0, and 4 < 5
   EXPECT_EQ(thrown("RangeIntermediate", "\"RangeIntermediate_FromONNX.dat\"", range), 100);
   EXPECT_EQ(thrown("RangeIntermediate", "\"RangeIntermediate_FromONNX.dat\", 4", range), 100);
   EXPECT_EQ(thrown("RangeFloat", "\"RangeFloat_FromONNX.dat\", 4", range), 100);
   EXPECT_EQ(thrown("ReshapeRuntimeShape", "\"ReshapeRuntimeShape_FromONNX.dat\", 3, 1", reshape), 100);
   // a Session that is big enough does not throw
   EXPECT_EQ(thrown("RangeFloat", "\"RangeFloat_FromONNX.dat\", 5", range), 1);
}

// constant INT64 Range(0, 5, 2) folds at generation time; the count is ceiled, not floored
TEST(ONNX, Range_ConstantFolding)
{
   std::vector<int64_t> correct_output = {0, 2, 4};
   ASSERT_INCLUDE_AND_RUN_0(std::vector<int64_t>, "Range_ConstantFolding");
   expectEqual(output, correct_output);
}

// Range(1, K, 1) with the limit K read via Shape; the emitted size expression must compile
TEST(ONNX, RangeWithDynShapeStart)
{
   std::vector<float> input(5);
   std::vector<int64_t> correct_output = {1, 2, 3, 4};

   // model is dynamic in K, use K = 5
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<int64_t>, "RangeWithDynShapeStart",
                                       "\"RangeWithDynShapeStart_FromONNX.dat\", 5", 5, input);

   expectEqual(output, correct_output);
}

// Range(0, K, 2): the symbolic count is ceil(K / delta), not the floored (K)/delta
TEST(ONNX, RangeWithDynShapeDelta)
{
   std::vector<float> input(5);
   std::vector<int64_t> correct_output = {0, 2, 4};

   // model is dynamic in K, use K = 5
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<int64_t>, "RangeWithDynShapeDelta",
                                       "\"RangeWithDynShapeDelta_FromONNX.dat\", 5", 5, input);

   expectEqual(output, correct_output);
}

// Range(1, K, 2): both start and delta in play; pre-fix expression had unbalanced parentheses
TEST(ONNX, RangeWithDynShapeStartDelta)
{
   std::vector<float> input(5);
   std::vector<int64_t> correct_output = {1, 3};

   // model is dynamic in K, use K = 5
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<int64_t>, "RangeWithDynShapeStartDelta",
                                       "\"RangeWithDynShapeStartDelta_FromONNX.dat\", 5", 5, input);

   expectEqual(output, correct_output);
}
TEST(ONNX, Tile5D)
{
   SofieReference ref = readReference("Tile5D");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Tile5D", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}
TEST(ONNX, Pad) {
   // add constant pad values of zeros
   // input tensor [1,2,2] and pad in (1,0),(0,1),(2,1) -> with shape (2,3,5)
   std::vector<float> input = {1,2,3,4};
   std::vector<float> correct = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 3,
       4, 0, 0, 0, 0, 0, 0, 0};
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Pad", input);

   expectEqual(output, correct);
}
TEST(ONNX, If) {
   // If with two outputs per branch: cond = true selects the then branch
   std::vector<uint8_t> cond = {true};
   std::vector<std::vector<float>> correct = { {1, 2}, {3, 4} };
   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "If", cond);

   expectNear(output, correct, DEFAULT_TOLERANCE);
}
TEST(ONNX, Where) {
   // test of Where using [[1,2]] and [[3,4],[5,6],[7,8]] with condition [[true],[false],[true]] -> [[1,2],[5,6],[1,2]]
   // test also the broadcast of boolean tensors
   std::vector<float> input1 = {1,2};
   std::vector<float> input2 = {3,4,5,6};
   std::vector<uint8_t> cond = {true, false, true};
   std::vector<float> correct = {1,2,5,6,1,2};
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Where", input1, input2, cond);

   expectEqual(output, correct);
}
TEST(ONNX, WhereMultidirectionalBroadcast)
{
   // regression test for issue #23523:
   // cond (2,1), inputA (1,3) and inputB (1) only agree via full multidirectional
   // broadcasting, giving an output shape (2,3) that is larger than every input.
   std::vector<float> input1 = {1, 2, 3};
   std::vector<float> input2 = {-1};
   std::vector<uint8_t> cond = {true, false};
   std::vector<float> correct = {1, 2, 3, -1, -1, -1};
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "WhereMultidirectionalBroadcast", input1, input2, cond);

   expectEqual(output, correct);
}
TEST(ONNX, WhereBroadcastHighRankCond)
{
   // regression test for issue #23523:
   // cond (2,1,1), X (4,), and Y (1) broadcast to (2,1,4). X has the most elements,
   // so the previous "choose largest input shape" logic incorrectly produced (4,).
   std::vector<float> input1 = {10, 20, 30, 40};
   std::vector<float> input2 = {-1};
   std::vector<uint8_t> cond = {true, false}; // cond, shape (2,1,1)
   std::vector<float> correct = {10, 20, 30, 40, -1, -1, -1, -1};
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "WhereBroadcastHighRankCond", input1, input2, cond);

   expectEqual(output, correct);
}
TEST(ONNX, WhereBroadcastEqualElementCount)
{
   // regression test for issue #23523:
   // cond (2,1), X (1,2) and Y (1,2) all have the same number of elements (2) but
   // different shapes, so they only agree via multidirectional broadcasting to (2,2).
   std::vector<float> input1 = {1, 2};
   std::vector<float> input2 = {-1, -2};
   std::vector<uint8_t> cond = {true, false};
   std::vector<float> correct = {1, 2, -1, -2};
   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "WhereBroadcastEqualElementCount", input1, input2, cond);

   expectEqual(output, correct);
}

TEST(ONNX, Sin)
{
   // Preparing some random input
   std::vector<float> input({
     -0.786738,-0.197796,-0.187787,0.142758,0.876096,-0.653239,0.145444,-1.107658,2.259171,-0.947054,-0.506689,1.801250
   });

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Sin", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::sin(x));

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Asinh)
{
   std::vector<float> input({
     -0.786738,-0.197796,-0.187787,0.142758,0.876096,-0.653239,0.145444,-1.107658,2.259171,-0.947054,-0.506689,1.801250
   });

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Asinh", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::asinh(x));
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Acosh)
{
   // acosh is only defined for x >= 1
   std::vector<float> input({
     1.0, 1.001, 1.5, 2.0, 3.789, 5.234, 10.0, 1.234, 7.891, 2.345, 1.999, 100.0
   });

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Acosh", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::acosh(x));
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Atanh)
{
   // atanh is only defined for |x| < 1
   std::vector<float> input({
     -0.99,-0.786738,-0.5,-0.197796,0.0,0.142758,0.5,0.876096,-0.653239,0.3,0.99,-0.142758
   });

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Atanh", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::atanh(x));
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Cos)
{
   // Preparing the random input
   std::vector<float> input({
     1.152504,-1.459324,0.691594,0.347690,-1.307323,1.832516,-1.261772,0.014224,1.311477,1.147405,-0.567206,-0.530606
   });

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Cos", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::cos(x));

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Abs)
{
   // Preparing the random input
   std::vector<float> input({1.,-2.,-3,4,-5.,6});

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Abs", input);

   std::vector<float> correct_output;
   for (float x : input)
      correct_output.push_back(std::abs(x));

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Softplus)
{
   // Inputs spanning stable region, threshold boundary, and overflow-prone range
   std::vector<float> input({0.1f, -0.2f, 100.0f, 89.0f, 0.0f, 50.0f});

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Softplus", input);

   ASSERT_EQ(output.size(), input.size());

   for (size_t i = 0; i < output.size(); ++i) {
      EXPECT_FALSE(std::isinf(output[i])) << "Inf at input=" << input[i];
      EXPECT_FALSE(std::isnan(output[i])) << "NaN at input=" << input[i];
      // For large positive x (>= 20.0), softplus(x) ≈ x
      if (input[i] >= 20.0f) {
         EXPECT_NEAR(output[i], input[i], DEFAULT_TOLERANCE);
      } else {
         float exp_value = std::log1p(std::exp(input[i]));
         EXPECT_LE(std::abs(output[i] - exp_value), DEFAULT_TOLERANCE);
      }
   }
}

TEST(ONNX, Mish)
{
   SofieReference ref = readReference("Mish");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Mish", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}
// tests of Einsum operator
TEST(ONNX, Einsum_matmul)
{
   std::vector<float> input1{1, 2, 3, 4};
   std::vector<float> input2{5, 6, 7, 8};
   std::vector<float> correct_output = {19, 22, 43, 50};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Einsum_matmul", input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}
// test dot prod using Einsum
TEST(ONNX, Einsum_dotprod)
{
   std::vector<float> input1{1, 2, 3};
   std::vector<float> input2{5, 6, 7};
   std::vector<float> correct_output {5 +  12 + 21};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Einsum_dotprod", input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}
// test tensor contraction of rank 3 tensors
TEST(ONNX, Einsum_3)
{
   // test abc,abd->ad   [2,2,3] , [2,2,3] -> [2,3]
   std::vector<float> input1 {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<float> input2 {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<float> correct_output {66. , 87. , 108., 498.,  555., 612. };

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Einsum_3", input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}
// test tensor contraction of rank 4 tensors
TEST(ONNX, Einsum_4)
{
   // test abcd,abed->abce  [2,1,2,3] , [2,1,3,3] -> [2,1,2,3]
   std::vector<float> input1 {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<float> input2 {1.,2.,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18};
   std::vector<float> correct_output { 14., 32.,  50., 32.,  77.,  122.,
                                      266., 338., 410., 365., 464., 563. };

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Einsum_4", input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}
TEST(ONNX, RandomUniform)
{
   // output of std::uniform_real_distribution(10,20) with seed 111 -> shape(2,3), with the
   // std::mt19937 engine seeded as TRandom3 (which gives the same values as gRandom->Uniform(10,20))
   std::vector<float> correct_output = {16.1217, 11.2076, 11.6907, 13.0179, 14.3606, 18.5391};

   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "RandomUniform");

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, RandomNormal)
{
   // The generated code samples std::normal_distribution(1,3) with seed 111 -> shape(2,3).
   // The exact values depend on the implementation of the standard library, so
   // only check the shape and that the values are compatible with the distribution.
   const float mean = 1.f;
   const float scale = 3.f;

   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "RandomNormal");

   ASSERT_EQ(output.size(), 6u);
   for (float x : output) {
      EXPECT_TRUE(std::isfinite(x));
      EXPECT_NEAR(x, mean, 5.f * scale);
   }
}

TEST(ONNX, Split_0)
{
   // split in axis 0  in 2 tensor {2,2,3}
   std::vector<float> input {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<std::vector<float>> correct_output ={ {1,2,3,4,5,6}, {7,8,9,10,11,12} };

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "Split_0", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Split_1)
{
   // split in axis 1  in 2 tensor {2,2,3}
   std::vector<float> input {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<std::vector<float>> correct_output ={ {1,2,3,7,8,9}, {4,5,6,10,11,12} };

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "Split_1", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Split_2)
{
   // split in axis 2  in 2 tensor {2,2,3} -> { 2,2,2} and {2,2,1}
   std::vector<float> input {1.,2.,3,4,5,6,7,8,9,10,11,12};
   std::vector<std::vector<float>> correct_output ={ {1,2,4,5,7,8,10,11}, {3,6,9,12} };

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "Split_2", input);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ScatterElements)
{
   // test scatter elements (similar test as in ONNX doc)
   std::vector<float> input(9, 0.);    // input tensor shape is (3.3)
   std::vector<int64_t> indices = { 1, 0, 2, 0, 2, 1};
   std::vector<float> updates = { 1, 1.1, 1.2, 2, 2.1, 2.2};
   std::vector<float> correct_output = {2, 1.1, 0., 1., 0., 2.2, 0., 2.1, 1.2 };

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ScatterElements", input, indices, updates);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, MatMul_1D_Constant)
{
   // A is 1-D, B is 2-D, both initializers; A gets padded to (1,3) internally so this
   // still constant-folds like a normal Gemm.
   // A = [1,2,3], B = [[1,2],[3,4],[5,6]], Y = A.B = [22, 28]
   std::vector<float> correct_output = {22, 28};
   ASSERT_INCLUDE_AND_RUN_0(std::vector<float>, "MatMul_1D_Constant");
   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, MatMul_Stacked)
{
   // test stacked matrix multiplication with same second matrix
   std::vector<float> input1 = {1,2,3,4,5,6,7,8};    // input tensor shape is (2,2,2)
   std::vector<float> input2 = {2,3};                // shape is (2,1)

   std::vector<float> correct_output = {8,18, 28,38};

   // model is dynamic , use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "MatMul_Stacked", "\"MatMul_Stacked_FromONNX.dat\", 2", 2, input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, MatMul_Stacked2)
{
   // test stacked matrix multiplication with different second matrix
   std::vector<float> input1 = {1,2,3,4,5,6,7,8};    // input tensor shape is (2,2,2)
   std::vector<float> input2 = {2,3,3,2};                // shape is (2,2,1)

   std::vector<float> correct_output = {8,18, 27,37};

   // model is dynamic , use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "MatMul_Stacked2", "\"MatMul_Stacked2_FromONNX.dat\", 2", 2, input1, input2);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, GatherND_1)
{
   // test  gatherND elements
   std::vector<float> input(18, 0.);    // input tensor shape is (2, 3, 3)
   std::iota(input.begin(), input.end(), 1.);
   // input : {1,2,3},{4,5,6},{7,8,9}  {10,11,12}{13,14,15}{16,17,18}
   std::vector<int64_t> indices = { 1, 0, 2,   0, 2, 1};  // get x(1,0,2) and x(0,2,1)
   std::vector<float> correct_output = {12, 8};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherND_1", input, indices);

   expectEqual(output, correct_output);
}

TEST(ONNX, GatherND_2)
{
   // test GatherND using slices
   std::vector<float> input(18, 0.);    // input tensor shape is (2, 3, 3)
   // input : {1,2,3},{4,5,6},{7,8,9}......
   std::iota(input.begin(), input.end(), 1.);  // { 1,...,18}
   std::vector<int64_t> indices = { 1, 1, 0, 2}; // get x(1,1,:) and x(0,2:)
   std::vector<float> correct_output = {13,14,15, 7,8,9};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherND_2", input, indices);

   expectEqual(output, correct_output);
}

TEST(ONNX, GatherND_3)
{
   // test GatherND elements using batch size as first dim (bs=2)
   std::vector<float> input(24, 0.);    // input tensor shape is (2, 3, 2, 2)
   std::iota(input.begin(), input.end(), 1.);  // { 1,...,24}
   std::vector<int64_t> indices = { 2, 0, 0, 1}; // shape is (2,2,1)
   // indices are { [[2],[0]] , [[0],[1]]}  :
   // data[0,2,:] data[0,0:] ,  data[1,0:] data[1,1,:]
   std::vector<float> correct_output = {9,10,11,12, 1,2,3,4, 13,14,15,16, 17,18,19,20};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherND_3", input, indices);

   expectEqual(output, correct_output);
}

TEST(ONNX, NonZero)
{
   // test with input uint8_t   (note int8_t is not supported in the test_helper code)
   std::vector<uint8_t> input = {0,1,0, 1,1,0, 0,0,1, 0,1,1 }; // shape is (2x2x3)
   // output is tensor shape { 3, number of non zeros}
   std::vector<int64_t> correct_output = { 0,0,0,1,1,1 ,   0,1,1,0,1,1 ,    1,0,1,2,1,2 };

   ASSERT_INCLUDE_AND_RUN(std::vector<int64_t>, "NonZero", input);

   expectEqual(output, correct_output);
}

TEST(ONNX, NonZero_Constant)
{
   // input is a constant tensor in the model
   // output is tensor shape { 3, number of non zeros}
   std::vector<int64_t> correct_output = { 0,0,0,1,1,1 ,   0,1,1,0,1,1 ,    1,0,1,2,1,2 };

   ASSERT_INCLUDE_AND_RUN_0(std::vector<int64_t>, "NonZero_Constant");

   expectEqual(output, correct_output);
}
TEST(ONNX, IsInf)
{
   // expected input
   std::vector<float> input = { 1, static_cast<float>(1./0.), 2.};
   std::vector<uint8_t> correct_output = { 0,1,0 };

   // not cannot use input.size() in string because input symbol  will not be visible when running inference
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<uint8_t>, "IsInf",std::string("\"\", ") + std::to_string(input.size()), input.size(),input);

   expectEqual(output, correct_output);
}

TEST(ONNX, NotIsNaN)
{
   // expected input
   std::vector<float> input = { 1, static_cast<float>(0./0.), 2.};
   std::vector<uint8_t> correct_output = { 1,0,1 };

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<uint8_t>, "NotIsNaN",std::string("\"\", ") + std::to_string(input.size()), input.size(),input);

   expectEqual(output, correct_output);
}

TEST(ONNX, ScatterND_1)
{
   // test 1-D scatter (k=1, scalar slice)
   std::vector<float> input = {1.,2.,3.,4.,5.};  // shape {5}
   std::vector<int64_t> indices = { 0, 2, 4};    // shape {3,1}
   std::vector<float> updates = { 10.,30.,50.};  // shape {3}
   std::vector<float> correct_output = {10., 2., 30., 4., 50.};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ScatterND_1", input, indices, updates);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ScatterND_2)
{
   // test 2-d Scatter - scatter rows - reduction = 'add
   std::vector<float> input = {1.,1.,2.,2.,3.,3.};  // shape {3,2}
   std::vector<int64_t> indices = { 0, 1};          // shape {2,1}
   std::vector<float> updates = { 10.,10.,20.,20.};  // shape { 2,2}
   std::vector<float> correct_output = {11., 11., 22., 22., 3., 3.};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ScatterND_2", input, indices, updates);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, ScatterND_3)
{
   // test element wise scatter (k==rank input)  reduction = 'mul'
   std::vector<float> input = {1.,2.,3.,4.};  // shape {2,2}
   std::vector<int64_t> indices = { 0,0, 1,1};          // shape {2,2}
   std::vector<float> updates = { 11.,22.};  // shape { 2}
   std::vector<float> correct_output = {11., 2., 3., 88.};

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ScatterND_3", input, indices, updates);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

TEST(ONNX, Clip)
{
   // test Clip operator : input is [N,2,2] use N= 2 using min/max of -1,1
   std::vector<float> input = {-2.0,  0.5, 1.5, -0.3, 0.0,  3.0, -1.5,  0.8};
   std::vector<float> correct_output1 = {-1, 0.5, 1., -0.3, 0., 1.0, -1, 0.8};
   std::vector<float> correct_output2 = {-1, 0.5, 1.5, -0.3, 0., 3.0, -1, 0.8};

   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<std::vector<float>>, "Clip", "\"Clip_FromONNX.dat\", 2", 2, input);

   ASSERT_EQ(output.size(), 2u);
   expectNear(output[0], correct_output1, DEFAULT_TOLERANCE);
   expectNear(output[1], correct_output2, DEFAULT_TOLERANCE);
}

TEST(ONNX, Gelu)
{
   SofieReference ref = readReference("Gelu");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Gelu", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, Swish)
{
   SofieReference ref = readReference("Swish");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "Swish", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, SwishWithAlpha)
{
   SofieReference ref = readReference("SwishWithAlpha");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "SwishWithAlpha", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, HardSigmoid)
{
   SofieReference ref = readReference("HardSigmoid");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "HardSigmoid", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, HardSwish)
{
   SofieReference ref = readReference("HardSwish");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "HardSwish", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ComparisonBroadcast)
{
   // A shape [1, 4]
   std::vector<float> input_A = {0.0f, 1.0f, 2.0f, 3.0f};

   // B shape [4]
   std::vector<float> input_B = {4.0f, 4.0f, 2.0f, 2.0f};

   // (A < B)
   std::vector<uint8_t> expected_output_less = {1, 1, 0, 0};

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<uint8_t>>, "Comparison_broadcast", input_A, input_B);

   ASSERT_EQ(output.size(), 3u);
   const std::vector<uint8_t> &output_less = output[2];

   expectEqual(output_less, expected_output_less);
}

TEST(ONNX, ComparisonBroadcast3d)
{
   std::vector<float> input_A = {1.0f, 6.0f, 2.0f, 9.0f, 0.0f, 5.0f, 3.0f, 1.0f,
                                 2.0f, 4.0f, 4.0f, 2.0f, 1.0f, 7.0f, 0.0f, 3.0f};

   std::vector<float> input_B = {1.0f, 5.0f, 3.0f, 2.0f};

   // (A > B)
   // [
   //   [[F, T, F, T], [F, F, F, F]], -> {0,1,0,1, 0,0,0,0}
   //   [[T, F, T, F], [F, T, F, T]]  -> {1,0,1,0, 0,1,0,1}
   // ]
   std::vector<uint8_t> expected_greater = {0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1};

   // (A == B)
   // [
   //   [[T, F, F, F], [F, T, T, F]], -> {1,0,0,0, 0,1,1,0}
   //   [[F, F, F, T], [T, F, F, F]]  -> {0,0,0,1, 1,0,0,0}
   // ]
   std::vector<uint8_t> expected_equal = {1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0};

   // (A < B)
   // [
   //   [[F, F, T, F], [T, F, F, T]], -> {0,0,1,0, 1,0,0,1}
   //   [[F, T, F, F], [F, F, T, F]]  -> {0,1,0,0, 0,0,1,0}
   // ]
   std::vector<uint8_t> expected_less = {0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0};

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<uint8_t>>, "Comparison_broadcast_3d", input_A, input_B);

   ASSERT_EQ(output.size(), 3);

   const std::vector<uint8_t> &output_greater = output[0];
   const std::vector<uint8_t> &output_equal = output[1];
   const std::vector<uint8_t> &output_less = output[2];

   ASSERT_EQ(output_greater, expected_greater);
   ASSERT_EQ(output_equal, expected_equal);
   ASSERT_EQ(output_less, expected_less);
}

// ---------------------------------------------------------------------------
// Regression tests for operator and parser fixes: each model is the smallest
// graph that exercises the bug.
// ---------------------------------------------------------------------------

// Two convolutions reading the same input: their private workspaces must not collide.
TEST(ONNX, ConvSharedInput)
{
   SofieReference ref = readReference("ConvSharedInput");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvSharedInput", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The same for the transposed convolution.
TEST(ONNX, ConvTransposeSharedInput)
{
   SofieReference ref = readReference("ConvTransposeSharedInput");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvTransposeSharedInput", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The Add after a bias-less Conv is a residual connection, not the bias of that
// convolution, and must not be fused into it.
TEST(ONNX, ConvResidualAdd)
{
   SofieReference ref = readReference("ConvResidualAdd");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ConvResidualAdd", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// Two NonZero nodes on the same input share the parameter holding the number of
// non-zero elements, which is therefore declared once.
TEST(ONNX, NonZeroTwice)
{
   std::vector<uint8_t> input = {0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1}; // shape is (2x2x3)
   std::vector<int64_t> correct_output = {0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 2, 1, 2};

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<int64_t>>, "NonZeroTwice", input);

   ASSERT_EQ(output.size(), 2u);
   expectEqual(output[0], correct_output);
   expectEqual(output[1], correct_output);
}

// Negative indices are resolved into locals, so the second gather reads the
// index tensor unchanged.
TEST(ONNX, GatherNDNegativeIndicesTwice)
{
   SofieReference ref = readReference("GatherNDNegativeIndicesTwice");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GatherNDNegativeIndicesTwice", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The scale of the batch normalization is an Identity of a weight, which has to
// still be resolvable when the code is generated.
TEST(ONNX, IdentityWeightBatchNorm)
{
   SofieReference ref = readReference("IdentityWeightBatchNorm");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "IdentityWeightBatchNorm", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, BatchNormEpsilon)
{
   SofieReference ref = readReference("BatchNormEpsilon");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "BatchNormEpsilon", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, BatchNormReluEpsilon)
{
   SofieReference ref = readReference("BatchNormReluEpsilon");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "BatchNormReluEpsilon", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// Clip on an integer tensor: the bounds have to carry the type of the tensor.
TEST(ONNX, ClipInt)
{
   std::vector<int> input = {-5, -2, 0, 3, 5, 9};
   std::vector<int> correct_output = {-2, -2, 0, 3, 5, 5};

   ASSERT_INCLUDE_AND_RUN(std::vector<int>, "ClipInt", input);

   expectEqual(output, correct_output);
}

// Tanh of a tensor whose first dimension is only known at run time.
TEST(ONNX, TanhDynShape)
{
   SofieReference ref = readReference("TanhDynShape");

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "TanhDynShape", "\"TanhDynShape_FromONNX.dat\", 2", 2,
                                       ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// Range reading inputs whose ONNX names are not valid C++ identifiers.
TEST(ONNX, RangeCleanName)
{
   std::vector<float> start = {0.0};
   std::vector<float> limit = {5.0};
   std::vector<float> delta = {1.0};
   std::vector<float> correct_output = {0.0, 1.0, 2.0, 3.0, 4.0};

   // the length of a Range output is only known at run time, so the Session is given
   // an upper bound for it; this model has no weights, hence the empty file name
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "RangeCleanName", "\"\", 5", start, limit, delta);

   expectNear(output, correct_output, DEFAULT_TOLERANCE);
}

// A Gemm bias that is broadcast to the output is still scaled by beta.
TEST(ONNX, GemmBroadcastBiasBeta)
{
   SofieReference ref = readReference("GemmBroadcastBiasBeta");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GemmBroadcastBiasBeta", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, GemmBroadcastColumnBiasBeta)
{
   SofieReference ref = readReference("GemmBroadcastColumnBiasBeta");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "GemmBroadcastColumnBiasBeta", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// A Gemm bias that already has the shape of the output needs no broadcasting,
// which Initialize cannot see while the output is dynamic.
TEST(ONNX, GemmDynBias)
{
   SofieReference ref = readReference("GemmDynBias");

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "GemmDynBias", "\"GemmDynBias_FromONNX.dat\", 2", 2,
                                       ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The graph output s is an Identity of a weight: no operator writes it at run
// time, so the model has to copy it into the output buffer.
TEST(ONNX, IdentityWeightOutput)
{
   SofieReference ref = readReference("IdentityWeightOutput");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "IdentityWeightOutput", ref.f32("input0"));

   ASSERT_EQ(output.size(), 2u);
   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

// ---------------------------------------------------------------------------
// Memory shared between an operator that only reinterprets its input and that
// input. An alias and a copy have to compute the same values; whether the alias
// was granted at all is checked in TestSofieAlias.cxx.
// ---------------------------------------------------------------------------

TEST(ONNX, ReshapeAlias)
{
   SofieReference ref = readReference("ReshapeAlias");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReshapeAlias", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, ReshapeAliasGraphOutput)
{
   SofieReference ref = readReference("ReshapeAliasGraphOutput");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "ReshapeAliasGraphOutput", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, SliceIdentityAlias)
{
   SofieReference ref = readReference("SliceIdentityAlias");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "SliceIdentityAlias", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, IdentityAlias)
{
   SofieReference ref = readReference("IdentityAlias");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "IdentityAlias", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

// The memory shared with the alias has to stay reserved as long as either of the
// two tensors is still read: these are the models where a wrong lifetime would
// hand it out to somebody else, or release it too early.

TEST(ONNX, AliasAcrossNewTensor)
{
   SofieReference ref = readReference("AliasAcrossNewTensor");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AliasAcrossNewTensor", ref.f32("input0"), ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AliasOwnerReadAfterAlias)
{
   SofieReference ref = readReference("AliasOwnerReadAfterAlias");

   ASSERT_INCLUDE_AND_RUN(std::vector<std::vector<float>>, "AliasOwnerReadAfterAlias", ref.f32("input0"),
                          ref.f32("input1"));

   ASSERT_EQ(output.size(), 2u);
   expectNear(output[0], ref.f32("output0"), DEFAULT_TOLERANCE);
   expectNear(output[1], ref.f32("output1"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AliasChain)
{
   SofieReference ref = readReference("AliasChain");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AliasChain", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AliasChainSingle)
{
   SofieReference ref = readReference("AliasChainSingle");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "AliasChainSingle", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, UnsqueezeUnsortedAxes)
{
   SofieReference ref = readReference("UnsqueezeUnsortedAxes");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "UnsqueezeUnsortedAxes", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, UnsqueezeNegativeAxes)
{
   SofieReference ref = readReference("UnsqueezeNegativeAxes");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "UnsqueezeNegativeAxes", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, UnsqueezeAxesAttribute)
{
   SofieReference ref = readReference("UnsqueezeAxesAttribute");

   ASSERT_INCLUDE_AND_RUN(std::vector<float>, "UnsqueezeAxesAttribute", ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AliasDynShape)
{
   SofieReference ref = readReference("AliasDynShape");

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "AliasDynShape", "\"AliasDynShape_FromONNX.dat\", 2", 2,
                                       ref.f32("input0"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}

TEST(ONNX, AliasDynShapeAcrossNewTensor)
{
   SofieReference ref = readReference("AliasDynShapeAcrossNewTensor");

   // model is dynamic in N, use N = 2
   ASSERT_INCLUDE_AND_RUN_SESSION_ARGS(std::vector<float>, "AliasDynShapeAcrossNewTensor",
                                       "\"AliasDynShapeAcrossNewTensor_FromONNX.dat\", 2", 2, ref.f32("input0"),
                                       ref.f32("input1"));

   expectNear(output, ref.f32("output0"), DEFAULT_TOLERANCE);
}
