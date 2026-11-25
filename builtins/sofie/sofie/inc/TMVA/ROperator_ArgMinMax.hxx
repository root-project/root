#ifndef TMVA_SOFIE_ROPERATOR_ARGMINMAX
#define TMVA_SOFIE_ROPERATOR_ARGMINMAX

#include "TMVA/SOFIE_common.hxx"
#include "TMVA/ROperator.hxx"
#include "TMVA/RModel.hxx"

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace TMVA {
namespace Experimental {
namespace SOFIE {

enum class EArgMinMaxMode {
   kArgMax,
   kArgMin
};

class ROperator_ArgMinMax final : public ROperator {
private:
   EArgMinMaxMode fMode = EArgMinMaxMode::kArgMax;

   /* Attributes */
   int64_t fAttrAxis = 0;
   int fKeepdims = 1;
   int fSelectLastIndex = 0;

   /* Normalized axis index computed during Initialize() */
   size_t fAxis = 0;

   /* Tensor names */
   std::string fNX; // input
   std::string fNY; // output

   /* Tensor shapes */
   std::vector<Dim> fShapeX;
   std::vector<Dim> fShapeY;

   std::string OpName() const { return (fMode == EArgMinMaxMode::kArgMin) ? "ArgMin" : "ArgMax"; }

public:
   ROperator_ArgMinMax() {}
   ROperator_ArgMinMax(EArgMinMaxMode mode, int64_t axis, int keepdims, int selectLastIndex, std::string nameX,
                       std::string nameY)
      : fMode(mode),
        fAttrAxis(axis),
        fKeepdims(keepdims),
        fSelectLastIndex(selectLastIndex),
        fNX(UTILITY::Clean_name(nameX)),
        fNY(UTILITY::Clean_name(nameY))
   {
      fInputTensorNames = {fNX};
      fOutputTensorNames = {fNY};
   }

   void Initialize(RModel &model) override
   {
      if (!model.CheckIfTensorAlreadyExist(fNX)) {
         throw std::runtime_error("TMVA SOFIE " + OpName() + " Op Input Tensor " + fNX + " is not found in model");
      }
      fShapeX = model.GetDimTensorShape(fNX);
      int64_t rank = static_cast<int64_t>(fShapeX.size());

      // validate [-rank, rank-1] before normalizing so repeated Initialize() calls throw consistently
      if (fAttrAxis < -rank || fAttrAxis >= rank) {
         throw std::runtime_error("TMVA SOFIE " + OpName() + " Op - invalid axis value " + std::to_string(fAttrAxis) +
                                  " for input tensor " + fNX + " of rank " + std::to_string(rank));
      }
      // negative axis counts from the end (e.g. -1 is the last dimension)
      fAxis = static_cast<size_t>((fAttrAxis < 0) ? (fAttrAxis + rank) : fAttrAxis);

      // compute output shape: reduced axis becomes 1 (keepdims) or is removed
      fShapeY = fShapeX;
      if (fKeepdims != 0) {
         fShapeY[fAxis] = Dim{1};
      } else {
         fShapeY.erase(fShapeY.begin() + static_cast<std::ptrdiff_t>(fAxis));
      }
      // output contains indices, so its type is always INT64 regardless of the input type
      model.AddIntermediateTensor(fNY, ETensorType::INT64, fShapeY);
   }

   std::string Generate(std::string opName) override
   {
      // split the input shape around the axis: [outer..., axisDim, inner...]
      auto axisIt = fShapeX.begin() + static_cast<std::ptrdiff_t>(fAxis);
      std::string outer = ConvertDimShapeToLength(std::vector<Dim>(fShapeX.begin(), axisIt));
      std::string axisDim = fShapeX[fAxis].GetVal();
      std::string inner = ConvertDimShapeToLength(std::vector<Dim>(axisIt + 1, fShapeX.end()));

      // element (o, k, i) of the input is at o * axisDim * inner + k * inner + i
      std::string stride = "(" + axisDim + ") * (" + inner + ")";
      // with strict '>' / '<' ties keep the first index; with '>=' / '<=' they move to the last one
      std::string cmp = (fMode == EArgMinMaxMode::kArgMin) ? ((fSelectLastIndex != 0) ? "<=" : "<")
                                                           : ((fSelectLastIndex != 0) ? ">=" : ">");

      std::stringstream out;
      out << "\n//------ " << OpName() << "  " << opName << "\n";
      out << SP << "for (size_t o = 0; o < " << outer << "; o++) {\n";
      out << SP << SP << "for (size_t i = 0; i < " << inner << "; i++) {\n";
      out << SP << SP << SP << "size_t base = o * " << stride << " + i;\n";
      out << SP << SP << SP << "auto bestValue = tensor_" << fNX << "[base];\n";
      out << SP << SP << SP << "int64_t bestIndex = 0;\n";
      out << SP << SP << SP << "for (size_t k = 1; k < " << axisDim << "; k++) {\n";
      out << SP << SP << SP << SP << "auto value = tensor_" << fNX << "[base + k * (" << inner << ")];\n";
      out << SP << SP << SP << SP << "if (value " << cmp << " bestValue) {\n";
      out << SP << SP << SP << SP << SP << "bestValue = value;\n";
      out << SP << SP << SP << SP << SP << "bestIndex = static_cast<int64_t>(k);\n";
      out << SP << SP << SP << SP << "}\n";
      out << SP << SP << SP << "}\n";
      out << SP << SP << SP << "tensor_" << fNY << "[o * (" << inner << ") + i] = bestIndex;\n";
      out << SP << SP << "}\n";
      out << SP << "}\n";
      return out.str();
   }
};

} // namespace SOFIE
} // namespace Experimental
} // namespace TMVA

#endif // TMVA_SOFIE_ROPERATOR_ARGMINMAX
