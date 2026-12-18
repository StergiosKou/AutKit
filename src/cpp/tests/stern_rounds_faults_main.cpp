// Fault injection for Stern's epoch lane (run_stream_rounds): a merge that throws, a stream that throws and a thread
// that cannot start (with the started streams waiting at the barrier) must each end the search with that exception,
// every started thread joined, at any thread count; then SternRounds directly, for the paths a search reaches only by
// timing (a merge thrown from leave(), abandon with streams at the barrier or blocked on a slot, the first failure).
// A thread left joinable would terminate the process; a stuck barrier fails the per-case deadline.
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <system_error>
#include <thread>

#include "../core/algebra/deadline_clock.hpp"

namespace {
std::atomic<int> g_merge_fault{-1};   // 0-based merge that throws; -1 for none
std::atomic<int> g_merges{0};
std::atomic<int> g_stream_fault{-1};  // stream that throws once it holds a slot; -1 for none
std::atomic<int> g_launch_fault{-1};  // stream whose thread cannot start; -1 for none
std::atomic<int> g_arrivals{0};       // streams that reached a round's end

void stream_rounds_test_merge() {
  if (g_merges.fetch_add(1) == g_merge_fault.load()) throw std::runtime_error("injected merge fault");
}
void stream_rounds_test_stream(int stream) {
  if (stream == g_stream_fault.load()) throw std::runtime_error("injected stream fault");
}
void stream_rounds_test_arrive() { g_arrivals.fetch_add(1); }
void stream_rounds_test_launch(int stream) {
  if (stream == g_launch_fault.load()) {
    // Fail only once every started stream is at (or past) its first barrier, so abandon must wake waiters.
    const auto deadline = autkit_clock::Clock::now() + std::chrono::seconds(20);
    while (g_arrivals.load() < stream && autkit_clock::Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "injected launch fault");
  }
}
}  // namespace
#define AUTKIT_STREAM_ROUNDS_TEST_MERGE stream_rounds_test_merge
#define AUTKIT_STREAM_ROUNDS_TEST_STREAM stream_rounds_test_stream
#define AUTKIT_STREAM_ROUNDS_TEST_LAUNCH stream_rounds_test_launch
#define AUTKIT_STREAM_ROUNDS_TEST_ARRIVE stream_rounds_test_arrive
#include "../core/low_weight/stern_low_weight.cpp"

#include <chrono>
#include <cstdio>
#include <future>
#include <string>
#include <vector>

namespace {
int g_failures = 0;

void check(bool condition, const std::string &message) {
  std::fprintf(condition ? stdout : stderr, "%s: %s\n", condition ? "PASS" : "FAIL", message.c_str());
  if (!condition) ++g_failures;
}

// The [15, 11] Hamming code, systematic [I | P]: 35 words of weight 3.
std::vector<std::int8_t> hamming15() {
  std::vector<std::int8_t> rows(11U * 15U, 0);
  int row = 0;
  for (int value = 1; value < 16; ++value) {
    if ((value & (value - 1)) == 0) continue;  // the parity columns are the powers of two
    rows[static_cast<std::size_t>(row) * 15U + static_cast<std::size_t>(row)] = 1;
    for (int bit = 0; bit < 4; ++bit) {
      rows[static_cast<std::size_t>(row) * 15U + 11U + static_cast<std::size_t>(bit)] =
          static_cast<std::int8_t>((value >> (3 - bit)) & 1);
    }
    ++row;
  }
  return rows;
}

// A fixed random 24 x 60 generator: its classes are large and their rows rarely produced, so no row reaches the
// 255-hit minimum and the search runs its budget over many rounds.
std::vector<std::int8_t> random24x60() {
  std::vector<std::int8_t> rows(24U * 60U, 0);
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  for (std::int8_t &bit : rows) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    bit = static_cast<std::int8_t>((state >> 33U) & 1U);
  }
  return rows;
}

// Runs one epoch-lane search; returns "" on success or the exception's message.
std::string run(bool cc_walk, int threads) {
  const std::vector<std::int8_t> rows = cc_walk ? hamming15() : random24x60();
  const std::size_t row_count = cc_walk ? 11U : 24U;
  const std::size_t cols = cc_walk ? 15U : 60U;
  low_weight_native::SternOptions options;
  options.seed = 3;
  options.seed_count = cc_walk ? 0 : 3;
  options.cc_walk = cc_walk;
  options.threads = threads;
  options.stab_trials = 5;
  // A minimum no row reaches, so the search runs its budget: several rounds of every stream, then the end.
  options.saturation_target = 0.01;
  options.saturation_min_hits = 255;
  options.iter_count = cc_walk ? 100000 : 6000;
  options.low_weight_timeout_sec = 20.0;
  options.low_weight_class_count = 1;
  low_weight_native::prepare_stern_options_from_environment(options);
  try {
    low_weight_native::run_stern(low_weight_native::DenseMatrixView{rows.data(), row_count, cols}, options, "");
  } catch (const std::exception &error) {
    return error.what();
  }
  return "";
}

// Runs a case with a deadline, so a stuck barrier fails instead of hanging the harness.
std::string run_with_deadline(bool cc_walk, int threads, bool &finished) {
  auto result = std::async(std::launch::async, [=]() { return run(cc_walk, threads); });
  finished = result.wait_for(std::chrono::seconds(60)) == std::future_status::ready;
  if (!finished) {
    std::fprintf(stderr, "FAIL: search did not return within 60 s (stuck barrier)\n");
    std::fflush(stderr);
    std::_Exit(3);  // the stuck threads cannot be joined
  }
  return result.get();
}

void reset() {
  g_merge_fault = -1;
  g_merges = 0;
  g_stream_fault = -1;
  g_launch_fault = -1;
  g_arrivals = 0;
}

std::string what(const std::exception_ptr &failure) {
  try {
    if (failure) std::rethrow_exception(failure);
  } catch (const std::exception &error) {
    return error.what();
  }
  return "";
}

// Runs `body` with a deadline, so a stuck barrier fails instead of hanging the harness.
template <typename Body>
void within(Body body) {
  auto result = std::async(std::launch::async, body);
  if (result.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
    std::fprintf(stderr, "FAIL: SternRounds case did not return within 20 s\n");
    std::fflush(stderr);
    std::_Exit(3);
  }
  result.get();
}

// SternRounds on its own, for the paths a search reaches only by timing.
void test_rounds_directly() {
  within([] {
    // A merge that throws when the last stream leaves rather than arrives.
    SternRounds rounds(2, 1, []() -> bool { throw std::runtime_error("merge on leave"); });
    std::atomic<int> arrived{-1};
    check(rounds.enter(), "SternRounds: the first stream takes the slot");
    std::thread a([&] {
      arrived = rounds.arrive() ? 1 : 0;
      rounds.leave(arrived == 1);
    });
    std::thread b([&] { rounds.leave(rounds.enter()); });
    a.join();
    b.join();
    check(arrived == 0, "SternRounds: a waiter returns false when the merge run by leave() throws");
    check(what(rounds.failure()) == "merge on leave", "SternRounds: that merge's exception is kept");
    check(rounds.rounds() == 0, "SternRounds: a failed merge counts no round");
  });
  within([] {
    // Abandon (a thread that could not start) while the started streams wait at the barrier.
    SternRounds rounds(3, 3, []() { return false; });
    std::atomic<int> waiting{0};
    std::atomic<int> refused{0};
    std::vector<std::thread> streams;
    streams.reserve(2U);
    for (int i = 0; i < 2; ++i) {
      streams.emplace_back([&] {
        bool held = rounds.enter();
        ++waiting;
        held = rounds.arrive();
        if (!held) ++refused;
        rounds.leave(held);
      });
    }
    while (waiting < 2) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    rounds.abandon(std::make_exception_ptr(std::runtime_error("launch")));
    for (std::thread &stream : streams) stream.join();
    check(refused == 2, "SternRounds: streams waiting at the barrier wake on abandon");
    check(what(rounds.failure()) == "launch", "SternRounds: the abandon's exception is kept");
  });
  within([] {
    // A stream blocked waiting for a slot wakes on abandon.
    SternRounds rounds(2, 1, []() { return false; });
    check(rounds.enter(), "SternRounds: one stream holds the only slot");
    std::atomic<int> got{-1};
    std::thread waiter([&] {
      got = rounds.enter() ? 1 : 0;
      rounds.leave(got == 1);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    rounds.abandon(std::make_exception_ptr(std::runtime_error("stop")));
    waiter.join();
    check(got == 0, "SternRounds: a stream blocked on a slot returns false on abandon");
    rounds.leave(true);
  });
  within([] {
    // The first failure wins, whether abandon or a merge came first.
    SternRounds abandoned(2, 2, []() -> bool { throw std::runtime_error("merge"); });
    abandoned.abandon(std::make_exception_ptr(std::runtime_error("stream")));
    abandoned.abandon(std::make_exception_ptr(std::runtime_error("launch")));
    check(what(abandoned.failure()) == "stream", "SternRounds: the first abandon is kept");
    SternRounds merged(1, 1, []() -> bool { throw std::runtime_error("merge"); });
    check(merged.enter(), "SternRounds: the only stream enters");
    check(!merged.arrive(), "SternRounds: an arrival whose own merge throws returns false");
    merged.abandon(std::make_exception_ptr(std::runtime_error("stream")));
    merged.leave(false);
    check(what(merged.failure()) == "merge", "SternRounds: a merge failure is kept over a later abandon");
  });
}
}  // namespace

int main() {
  for (const bool cc_walk : {false, true}) {
    const std::string lane = cc_walk ? "16 CC walks on [15, 11]" : "3 seed streams on a random [60, 24]";
    for (const int threads : {1, 4, 0}) {
      const std::string where = lane + ", threads=" + std::to_string(threads);
      bool finished = false;
      reset();
      check(run_with_deadline(cc_walk, threads, finished).empty() && g_merges.load() >= 2,
            where + ": a search without faults runs several rounds and returns");
      for (const int fault : {0, 1}) {
        reset();
        g_merge_fault = fault;
        check(run_with_deadline(cc_walk, threads, finished) == "injected merge fault",
              where + ": merge " + std::to_string(fault) + " throws and the call raises it");
      }
      reset();
      g_stream_fault = 1;
      check(run_with_deadline(cc_walk, threads, finished) == "injected stream fault",
            where + ": a stream that throws ends the search with its exception");
      for (const int stream : {0, 2}) {
        reset();
        g_launch_fault = stream;
        check(run_with_deadline(cc_walk, threads, finished).find("injected launch fault") != std::string::npos,
              where + ": thread " + std::to_string(stream) + " cannot start and the call raises it");
      }
    }
  }
  test_rounds_directly();
  if (g_failures == 0) std::printf("stern_rounds_faults: ok\n");
  return g_failures == 0 ? 0 : 1;
}
