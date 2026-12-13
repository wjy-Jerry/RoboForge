#include "roboforge_runtime/policy.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

namespace {

TEST(Preprocess, BackprojectsAndUsesMedianWithHalfPixelCenters) {
  const rf::Camera calibration{{.42, .15, 1.038}, {1, 0, 0, 0}, 100.0};
  std::array<uint8_t, rf::pixels*3> rgb{};
  std::array<float, rf::pixels> depth{};
  for (std::size_t col : {39, 40, 41, 42}) {
    auto index = 31 * rf::width + col;
    rgb[index*3] = 120;
    depth[index] = 1.0f;
  }
  auto features = rf::preprocess(rgb, depth, calibration, .125f, -2.1f, 0);
  EXPECT_NEAR(features[0], .2, 1e-6);
  EXPECT_NEAR(features[1], .1, 1e-6);
  EXPECT_FLOAT_EQ(features[2], 1);
  EXPECT_FLOAT_EQ(features[3], .5);
  EXPECT_FLOAT_EQ(features[4], 0);
  EXPECT_THROW(rf::preprocess(rgb, depth, calibration, 0, -2.1f, 1), std::domain_error);
  EXPECT_THROW(rf::preprocess(rgb, depth, calibration, 0, -2.1f, 2), std::invalid_argument);
  depth[31 * rf::width + 39] = std::numeric_limits<float>::quiet_NaN();
  depth[31 * rf::width + 40] = 0;
  EXPECT_THROW(rf::preprocess(rgb, depth, calibration, 0, -2.1f, 0), std::domain_error);
}

TEST(Policy, MissingModelRejectsStartup) {
  EXPECT_THROW(rf::Policy("file-that-does-not-exist.onnx"), std::exception);
}

}  // namespace
