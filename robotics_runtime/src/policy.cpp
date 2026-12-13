#include "roboforge_runtime/policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace rf {
namespace {

bool finite(auto const & values) {
  return std::ranges::all_of(values, [](auto value) { return std::isfinite(value); });
}

float median(std::vector<double> & points) {
  auto center = points.begin() + points.size() / 2;
  std::nth_element(points.begin(), center, points.end());
  double value = *center;
  if (points.size() % 2 == 0) {
    value = (value + *std::max_element(points.begin(), center)) / 2.0;
  }
  return static_cast<float>(value);
}

void check_tensor(const Ort::TypeInfo & info, const std::vector<int64_t> & shape) {
  auto tensor = info.GetTensorTypeAndShapeInfo();
  if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      tensor.GetShape() != shape) {
    throw std::runtime_error("unexpected ONNX tensor type or shape");
  }
}

}  // namespace

Features preprocess(std::span<const std::uint8_t> rgb, std::span<const float> depth,
                    const Camera & camera, float q0, float q3, int task) {
  const auto [w, x, y, z] = camera.wxyz;
  const auto norm_squared = w*w + x*x + y*y + z*z;
  if (rgb.size() != 3*pixels || depth.size() != pixels || !finite(camera.position) ||
      !std::isfinite(norm_squared) || std::abs(norm_squared - 1.0) > 1e-6 ||
      !std::isfinite(camera.focal) || camera.focal <= 0.0 ||
      !std::isfinite(q0) || !std::isfinite(q3) || (task != 0 && task != 1)) {
    throw std::invalid_argument("invalid RGB-D, calibration, joint state or task");
  }

  const std::array<std::array<double, 3>, 3> rotation{{
    {1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)},
    {2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)},
    {2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)},
  }};
  std::vector<double> candidates_x, candidates_y;
  for (std::size_t index = 0; index < pixels; ++index) {
    const auto d = static_cast<double>(depth[index]);
    const auto colors = rgb.subspan(3 * index, 3);
    const auto [low, high] = std::ranges::minmax(colors);
    if (!std::isfinite(d) || d <= 0 || high - low <= 25) {
      continue;
    }
    const double u = (index % width + 0.5 - width / 2.0) * d / camera.focal;
    const double v = (height / 2.0 - index / width - 0.5) * d / camera.focal;
    std::array<double, 3> point{};
    for (std::size_t axis = 0; axis < point.size(); ++axis) {
      const auto & r = rotation[axis];
      point[axis] = r[0]*u + r[1]*v - r[2]*d + camera.position[axis];
    }
    const auto [px, py, pz] = point;
    const double lane = task == 0 ? py : -py;
    if (px > .30 && px < .53 && lane > .065 && lane < .26 && std::abs(pz - .038) < .006) {
      candidates_x.push_back(px);
      candidates_y.push_back(py);
    }
  }
  if (candidates_x.size() < 3) {
    throw std::domain_error("initial_perception_failed");
  }
  return {(median(candidates_x) - .42f) / .05f, (std::abs(median(candidates_y)) - .15f) / .05f,
          static_cast<float>(1 - 2*task), q0 / .25f, (q3 + 2.1f) / .25f};
}

struct Policy::Session {
  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "roboforge"};
  Ort::SessionOptions options;
  Ort::Session model{nullptr};

  explicit Session(const std::filesystem::path & path) {
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    model = Ort::Session(environment, path.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;
    if (model.GetInputCount() != 1 || model.GetOutputCount() != 1 ||
        std::string(model.GetInputNameAllocated(0, allocator).get()) != "features" ||
        std::string(model.GetOutputNameAllocated(0, allocator).get()) != "waypoints") {
      throw std::runtime_error("unexpected ONNX model inputs or outputs");
    }
    check_tensor(model.GetInputTypeInfo(0), {1, 5});
    check_tensor(model.GetOutputTypeInfo(0), {8, 8});
  }
};

Policy::Policy(const std::filesystem::path & model) : session_(std::make_unique<Session>(model)) {}
Policy::~Policy() = default;

Plan Policy::predict(Features features) {
  if (!finite(features)) {
    throw std::invalid_argument("nonfinite model input");
  }
  constexpr std::array<int64_t, 2> shape{1, 5};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<float>(
    memory, features.data(), features.size(), shape.data(), shape.size());
  const char * inputs[]{"features"};
  const char * outputs[]{"waypoints"};
  auto result = session_->model.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
  const auto * values = result.front().GetTensorData<float>();
  Plan plan;
  for (auto & command : plan) {
    std::copy_n(values, command.size(), command.begin());
    values += command.size();
    if (!finite(command) || (command.back() != 0 && command.back() != 255)) {
      throw std::runtime_error("invalid ONNX action");
    }
  }
  return plan;
}

}  // namespace rf
