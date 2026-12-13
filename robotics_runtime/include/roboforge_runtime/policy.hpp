#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace rf {

inline constexpr std::size_t width = 80;
inline constexpr std::size_t height = 64;
inline constexpr std::size_t pixels = width * height;
inline constexpr std::array<int, 8> durations{32, 26, 19, 25, 32, 27, 22, 25};
using Features = std::array<float, 5>;
using Command = std::array<float, 8>;
using Plan = std::array<Command, durations.size()>;

struct Camera {
  std::array<double, 3> position;
  std::array<double, 4> wxyz;
  double focal;
};

Features preprocess(std::span<const std::uint8_t> rgb, std::span<const float> depth,
                    const Camera & camera, float q0, float q3, int task);

class Policy {
public:
  explicit Policy(const std::filesystem::path & model);
  ~Policy();
  Plan predict(Features features);

private:
  struct Session;
  std::unique_ptr<Session> session_;
};

}  // namespace rf
