#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace rf {

inline std::uint64_t steady_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

class Trace {
public:
  Trace() {
    if (const auto * directory = std::getenv("ROBOFORGE_TRACE")) {
      out_.open(std::filesystem::path(directory) / "policy.csv", std::ios::app);
      if (!out_) {
        throw std::runtime_error("cannot open policy trace");
      }
    }
  }

  void event(std::string_view name, std::uint64_t episode, std::uint32_t tick,
             std::uint64_t a = 0, std::uint64_t b = 0) {
    if (out_.is_open()) {
      out_ << steady_ns() << ',' << name << ',' << episode << ',' << tick << ',' << a << ',' << b << '\n';
    }
  }

  void flush() {
    if (out_.is_open()) {
      out_.flush();
    }
  }

private:
  std::ofstream out_;
};

}  // namespace rf
