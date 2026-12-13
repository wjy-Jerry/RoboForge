#include "roboforge_runtime/policy.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>

namespace {

void report(char * buffer, std::size_t size, const std::exception & error) {
  if (size > 0) {
    std::snprintf(buffer, size, "%s", error.what());
  }
}

}  // namespace

extern "C" {

rf::Policy * rf_open(const char * model, char * error, std::size_t size) {
  try {
    return new rf::Policy(model);
  } catch (const std::exception & exception) {
    report(error, size, exception);
    return nullptr;
  }
}

void rf_close(rf::Policy * policy) { delete policy; }

int rf_predict(rf::Policy * policy, const uint8_t * rgb, const float * depth,
               const double * camera, const float * joints, int task,
               float * output, char * error, std::size_t size) {
  try {
    const rf::Camera calibration{{camera[0], camera[1], camera[2]},
                                 {camera[3], camera[4], camera[5], camera[6]}, camera[7]};
    const auto features = rf::preprocess(
      {rgb, 3*rf::pixels}, {depth, rf::pixels}, calibration, joints[0], joints[3], task);
    const auto plan = policy->predict(features);
    for (const auto & command : plan) {
      output = std::copy(command.begin(), command.end(), output);
    }
    return 0;
  } catch (const std::domain_error & exception) {
    report(error, size, exception);
    return 1;
  } catch (const std::exception & exception) {
    report(error, size, exception);
    return 2;
  }
}

}  // extern "C"
