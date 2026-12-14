#include "roboforge_runtime/policy.hpp"
#include "roboforge_runtime/runtime_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include "roboforge_runtime/action/run_policy.hpp"
#include "roboforge_runtime/msg/feedback.hpp"
#include "roboforge_runtime/msg/frame.hpp"
#include "roboforge_runtime/msg/servo_command.hpp"

namespace {

using namespace std::chrono_literals;
using Steady = std::chrono::steady_clock;
using Frame = roboforge_runtime::msg::Frame;
using Feedback = roboforge_runtime::msg::Feedback;
using ServoCommand = roboforge_runtime::msg::ServoCommand;
using Action = roboforge_runtime::action::RunPolicy;
using Handle = rclcpp_action::ServerGoalHandle<Action>;

volatile std::sig_atomic_t interrupted = 0;

void signal_received(int) { interrupted = 1; }

std::uint64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Steady::now().time_since_epoch()).count();
}

struct Inference {
  rf::Plan plan{};
  std::uint64_t ns = 0;
  std::string failure;
};

Inference infer(rf::Policy & policy, const Frame & frame, const Feedback & feedback, int task) {
  auto started = Steady::now();
  Inference result;
  try {
    const auto & rgb = frame.rgb;
    const auto & depth = frame.depth;
    if (rgb.width != rf::width || rgb.height != rf::height || rgb.encoding != "rgb8" ||
        rgb.step != 3*rf::width || rgb.data.size() != 3*rf::pixels ||
        depth.width != rf::width || depth.height != rf::height || depth.encoding != "32FC1" ||
        depth.step != sizeof(float)*rf::width || depth.data.size() != sizeof(float)*rf::pixels ||
        depth.is_bigendian || rgb.header.stamp != frame.header.stamp ||
        depth.header.stamp != frame.header.stamp || rgb.header.frame_id != frame.header.frame_id ||
        depth.header.frame_id != frame.header.frame_id) {
      throw std::invalid_argument("invalid synchronized RGB-D frame");
    }
    std::array<float, rf::pixels> metres;
    std::memcpy(metres.data(), depth.data.data(), depth.data.size());
    const auto & p = frame.camera.position;
    const auto & q = frame.camera.orientation;
    const rf::Camera camera{{p.x, p.y, p.z}, {q.w, q.x, q.y, q.z}, frame.focal_px};
    result.plan = policy.predict(rf::preprocess(rgb.data, metres, camera,
                          feedback.position[0], feedback.position[3], task));
  } catch (const std::domain_error & error) {
    result.failure = error.what();
  } catch (const std::exception & error) {
    result.failure = std::string("inference_error: ") + error.what();
  }
  result.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Steady::now() - started).count();
  return result;
}

class Node final : public rclcpp::Node {
public:
  Node() : rclcpp::Node("policy_runtime"), policy_(declare_parameter<std::string>("model", "")) {
    commands_ = create_publisher<ServoCommand>("servo_command", 10);
    frames_ = create_subscription<Frame>("rgbd", rclcpp::QoS(1).transient_local(),
      [this](Frame::ConstSharedPtr frame, const rclcpp::MessageInfo & info) {
        trace_.event("frame_rx", frame->episode, frame->tick, frame->monotonic_ns,
                     info.get_rmw_message_info().received_timestamp);
        frame_ = std::move(frame);
        frame_received_ = Steady::now();
      });
    feedback_ = create_subscription<Feedback>("control_feedback", rclcpp::QoS(1).transient_local(),
      [this](Feedback::ConstSharedPtr feedback, const rclcpp::MessageInfo & info) {
        trace_.event("feedback_rx", feedback->episode, feedback->tick, feedback->monotonic_ns,
                     info.get_rmw_message_info().received_timestamp);
        state_ = std::move(feedback);
        state_received_ = Steady::now();
        advance();
      });
    server_ = rclcpp_action::create_server<Action>(
      this, "run_policy",
      [this](const rclcpp_action::GoalUUID &, std::shared_ptr<const Action::Goal> goal) {
        if (goal_ || reserved_ || worker_ || goal->episode == 0 || goal->task > 1 ||
            goal->timeout_ms == 0 || goal->timeout_ms > 60000 ||
            goal->inference_budget_us == 0 || goal->inference_budget_us > 500000) {
          return rclcpp_action::GoalResponse::REJECT;
        }
        reserved_ = true;
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](const std::shared_ptr<Handle>) { return rclcpp_action::CancelResponse::ACCEPT; },
      [this](std::shared_ptr<Handle> goal) {
        goal_ = std::move(goal);
        reserved_ = false;
        started_ = Steady::now();
        result_ = std::make_shared<Action::Result>();
        plan_.reset();
        last_sent_.reset();
      });
    timer_ = create_wall_timer(2ms, [this](const rclcpp::TimerInfo & info) {
      if (goal_) {
        trace_.event("timer", goal_->get_goal()->episode, result_->ticks,
                     info.expected_call_time.nanoseconds(), info.actual_call_time.nanoseconds());
      }
      advance();
    });
  }

  void stop() {
    if (goal_) {
      finish("policy_shutdown");
    }
  }

private:
  void finish(std::string reason, bool completed = false) {
    ServoCommand hold;
    hold.header.stamp = now();
    hold.monotonic_ns = monotonic_ns();
    hold.episode = goal_->get_goal()->episode;
    hold.tick = result_->ticks;
    hold.hold = true;
    hold.reason = reason;
    trace_.event("stop_" + reason, hold.episode, hold.tick,
                 state_ && state_->episode == hold.episode ? state_->monotonic_ns : 0,
                 frame_ && frame_->episode == hold.episode ? frame_->monotonic_ns : 0);
    commands_->publish(hold);
    trace_.event("hold_sent", hold.episode, hold.tick, hold.monotonic_ns);
    trace_.flush();
    result_->reason = std::move(reason);
    if (goal_->is_canceling()) {
      goal_->canceled(result_);
    } else if (completed) {
      goal_->succeed(result_);
    } else {
      goal_->abort(result_);
    }
    goal_.reset();
  }

  bool joint_state_valid() const {
    for (std::size_t j = 0; j < state_->lower.size(); ++j) {
      const double low = state_->lower[j], high = state_->upper[j];
      if (!std::isfinite(low) || !std::isfinite(high) || low >= high) {
        return false;
      }
      if (j < 7 && (!std::isfinite(state_->position[j]) ||
                    state_->position[j] < low - .03 || state_->position[j] > high + .03)) {
        return false;
      }
    }
    return true;
  }

  void constrain(rf::Plan & plan) {
    for (auto & action : plan) {
      for (std::size_t j = 0; j < action.size(); ++j) {
        auto safe = static_cast<float>(std::clamp<double>(
          action[j], state_->lower[j], state_->upper[j]));
        result_->constrained_targets += static_cast<std::uint32_t>(safe != action[j]);
        action[j] = safe;
      }
    }
  }

  void advance() {
    std::optional<Inference> inferred;
    if (worker_ && worker_->wait_for(0ms) == std::future_status::ready) {
      inferred = worker_->get();
      worker_.reset();
    }
    if (!goal_) {
      return;
    }
    const auto request = goal_->get_goal();
    const auto time = Steady::now();
    const auto sensor_deadline = 350ms;
    if (goal_->is_canceling()) {
      finish("canceled");
      return;
    }
    if (time - started_ >= std::chrono::milliseconds(request->timeout_ms)) {
      finish("goal_timeout");
      return;
    }
    auto budget = std::chrono::microseconds(request->inference_budget_us);
    if ((worker_ && time - inference_started_ > budget) ||
        (inferred && inferred->ns > static_cast<std::uint64_t>(request->inference_budget_us)*1000)) {
      if (inferred) {
        result_->inference_ns = inferred->ns;
      }
      finish("inference_timeout");
      return;
    }
    if (state_ && state_->episode == request->episode) {
      result_->ticks = state_->tick;
      if (state_->stopped) {
        finish(state_->stop_reason);
        return;
      }
      if (state_->task != request->task || !joint_state_valid()) {
        finish("invalid_joint_state_or_task");
        return;
      }
    }
    if (!state_ || state_->episode != request->episode ||
        !frame_ || frame_->episode != request->episode) {
      if (time - started_ > sensor_deadline) {
        finish("sensor_unavailable");
      }
      return;
    }
    const auto stamp_is_current = [](const auto & msg) {
      auto tick_ns = monotonic_ns();
      return msg.monotonic_ns <= tick_ns && tick_ns - msg.monotonic_ns <= 350'000'000;
    };
    if (time - state_received_ > sensor_deadline || time - frame_received_ > sensor_deadline ||
        !stamp_is_current(*state_) || !stamp_is_current(*frame_)) {
      finish("sensor_watchdog");
      return;
    }
    if (inferred) {
      result_->inference_ns = inferred->ns;
      trace_.event("inferred", request->episode, state_->tick, inferred->ns);
      if (!inferred->failure.empty()) {
        finish(inferred->failure);
        return;
      }
      constrain(inferred->plan);
      plan_ = inferred->plan;
    }
    if (!plan_) {
      if (!worker_) {
        if (state_->tick != 0 || frame_->tick != 0) {
          finish("episode_not_at_start");
          return;
        }
        inference_started_ = time;
        trace_.event("infer_start", request->episode, state_->tick);
        worker_ = std::async(std::launch::async, [this, frame=frame_, state=state_, task=request->task] {
          return infer(policy_, *frame, *state, task);
        });
      }
      return;
    }
    auto remaining = state_->tick;
    std::size_t stage = 0;
    while (stage < rf::durations.size() &&
           remaining >= static_cast<std::uint32_t>(rf::durations[stage])) {
      remaining -= rf::durations[stage++];
    }
    if (stage == rf::durations.size()) {
      finish("trajectory_completed", true);
      return;
    }
    const bool first_for_tick = last_sent_ != state_->tick;
    if (!first_for_tick && time - last_sent_at_ < 32ms) {
      return;
    }
    trace_.event("command_generate", state_->episode, state_->tick, stage);
    ServoCommand command;
    command.header.stamp = now();
    command.monotonic_ns = monotonic_ns();
    command.episode = state_->episode;
    command.tick = state_->tick;
    command.position = (*plan_)[stage];
    trace_.event("command_pub_begin", command.episode, command.tick, command.monotonic_ns);
    commands_->publish(command);
    trace_.event("command_pub_end", command.episode, command.tick, command.monotonic_ns);
    last_sent_ = state_->tick;
    last_sent_at_ = time;
    if (first_for_tick && remaining == 0) {
      auto feedback = std::make_shared<Action::Feedback>();
      feedback->tick = state_->tick;
      feedback->stage = static_cast<uint8_t>(stage);
      goal_->publish_feedback(feedback);
    }
  }

  rf::Policy policy_;
  rf::Trace trace_;
  rclcpp::Publisher<ServoCommand>::SharedPtr commands_;
  rclcpp::Subscription<Frame>::SharedPtr frames_;
  rclcpp::Subscription<Feedback>::SharedPtr feedback_;
  rclcpp_action::Server<Action>::SharedPtr server_;
  rclcpp::TimerBase::SharedPtr timer_;
  Frame::ConstSharedPtr frame_;
  Feedback::ConstSharedPtr state_;
  std::shared_ptr<Handle> goal_;
  std::shared_ptr<Action::Result> result_;
  std::optional<std::uint32_t> last_sent_;
  std::optional<rf::Plan> plan_;
  bool reserved_ = false;
  Steady::time_point started_, inference_started_, frame_received_, state_received_, last_sent_at_;
  std::optional<std::future<Inference>> worker_;
};

}  // namespace

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, signal_received);
  std::signal(SIGTERM, signal_received);
  int code = 0;
  try {
    auto node = std::make_shared<Node>();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    while (!interrupted && rclcpp::ok()) {
      executor.spin_once(std::chrono::milliseconds(100));
    }
    node->stop();
    executor.remove_node(node);
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("policy_runtime"), "%s", error.what());
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
