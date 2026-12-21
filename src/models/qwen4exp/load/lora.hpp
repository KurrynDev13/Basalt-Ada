#pragma once
// src/models/qwen4exp/load/lora.hpp - --lora: merge a PEFT-style LoRA safetensors file into the pack's int8-row
// dense projections at start.  The conventions it reproduces are the converter's (tools/convert i8_quantize and
// model_sections gdn_index); see load/lora.cpp for which and why.
#include <string>

namespace basalt::core {
struct ModelGeometry;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

/// Merge `path` into the weight table's int8 projections in place, on the device the copies were placed on.
/// False with a named reason in `err`: an unreadable file, metadata without rank/alpha, a module v1 does not
/// merge, a shape or GDN geometry that disagrees with the pack, or a target the pack does not serve from an int8
/// copy.  Nothing is merged when it returns false - the check runs per tensor before any bytes move for it.
bool apply_lora(const std::string& path, basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g,
                std::string& err);

}  // namespace basalt::models::qwen4exp