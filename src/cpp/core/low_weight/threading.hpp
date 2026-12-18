// Thread-budget discovery and the persistent worker pool shared by GE and Stern.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include "../io/text.hpp"

namespace low_weight {

// One native thread-budget policy for the random-GE and Stern entry points.
// Auto mode (0) respects every discoverable process limit; explicit -1 keeps
// its documented all-hardware meaning, and positive requests are unchanged.
static inline int positive_min_threads(std::initializer_list<int> values) {
  int out = 0;
  for (int value : values) {
    if (value > 0) {
      out = out <= 0 ? value : std::min(out, value);
    }
  }
  return out > 0 ? out : 1;
}

static inline bool decode_mountinfo_path(const std::string &encoded,
                                         std::string &decoded) {
  decoded.clear();
  decoded.reserve(encoded.size());
  for (std::size_t index = 0; index < encoded.size();) {
    if (encoded[index] != '\\') {
      decoded.push_back(encoded[index++]);
      continue;
    }
    if (index + 3U >= encoded.size()) {
      return false;
    }
    const std::string escape = encoded.substr(index + 1U, 3U);
    if (escape == "040") {
      decoded.push_back(' ');
    } else if (escape == "011") {
      decoded.push_back('\t');
    } else if (escape == "012") {
      decoded.push_back('\n');
    } else if (escape == "134") {
      decoded.push_back('\\');
    } else {
      return false;
    }
    index += 4U;
  }
  return true;
}

static inline bool absolute_cgroup_path_parts(
    const std::string &path, std::vector<std::string> &parts) {
  parts.clear();
  if (path.empty() || path.front() != '/') {
    return false;
  }
  std::size_t begin = 1U;
  while (begin <= path.size()) {
    const std::size_t end = path.find('/', begin);
    const std::size_t count =
        end == std::string::npos ? path.size() - begin : end - begin;
    if (count > 0U) {
      const std::string part = path.substr(begin, count);
      if (part == "." || part == "..") {
        return false;
      }
      parts.push_back(part);
    }
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1U;
  }
  return true;
}

struct CgroupMountCandidate {
  int mapping_kind = 0;
  std::size_t root_depth = 0U;
  std::string mount_point;
  std::vector<std::string> relative_parts;
};

// The process's cgroup-v2 hierarchy, mount point first and the process's own
// cgroup last. Returns false when it cannot be discovered unambiguously.
struct CgroupHierarchy {
  std::vector<std::string> directories;
  std::string mount_point;
  std::size_t root_depth = 0U;
};

static inline bool discover_cgroup_hierarchy(
    CgroupHierarchy &out,
    const std::string &proc_self_cgroup_path,
    const std::string &proc_self_mountinfo_path) {
  std::ifstream cgroup_in(proc_self_cgroup_path);
  std::ifstream mountinfo_in(proc_self_mountinfo_path);
  if (!cgroup_in || !mountinfo_in) {
    return false;
  }

  std::string unified_path;
  std::size_t unified_count = 0U;
  std::string line;
  while (std::getline(cgroup_in, line)) {
    if (line.rfind("0::", 0U) == 0U) {
      unified_path = line.substr(3U);
      ++unified_count;
    }
  }
  std::vector<std::string> cgroup_parts;
  if (unified_count != 1U ||
      !absolute_cgroup_path_parts(unified_path, cgroup_parts)) {
    return false;
  }

  std::vector<CgroupMountCandidate> candidates;
  while (std::getline(mountinfo_in, line)) {
    std::istringstream parser(line);
    std::vector<std::string> fields;
    std::string field;
    while (parser >> field) {
      fields.push_back(field);
    }
    const auto separator = std::find(fields.begin(), fields.end(), "-");
    if (separator == fields.end()) {
      continue;
    }
    const std::size_t separator_index =
        static_cast<std::size_t>(separator - fields.begin());
    if (separator_index + 1U >= fields.size() ||
        fields[separator_index + 1U] != "cgroup2") {
      continue;
    }
    if (separator_index < 6U) {
      return false;
    }

    std::string mount_root;
    std::string mount_point;
    if (!decode_mountinfo_path(fields[3], mount_root) ||
        !decode_mountinfo_path(fields[4], mount_point)) {
      return false;
    }
    std::vector<std::string> root_parts;
    std::vector<std::string> mount_parts;
    if (!absolute_cgroup_path_parts(mount_root, root_parts) ||
        !absolute_cgroup_path_parts(mount_point, mount_parts)) {
      return false;
    }

    const bool contains_host_path =
        root_parts.size() <= cgroup_parts.size() &&
        std::equal(root_parts.begin(), root_parts.end(), cgroup_parts.begin());
    CgroupMountCandidate candidate;
    candidate.mapping_kind = contains_host_path ? 2 : 1;
    candidate.root_depth = root_parts.size();
    candidate.mount_point = mount_point;
    while (candidate.mount_point.size() > 1U &&
           candidate.mount_point.back() == '/') {
      candidate.mount_point.pop_back();
    }
    const auto relative_begin = contains_host_path
                                    ? cgroup_parts.begin() +
                                          static_cast<std::ptrdiff_t>(root_parts.size())
                                    : cgroup_parts.begin();
    candidate.relative_parts.assign(relative_begin, cgroup_parts.end());
    candidates.push_back(std::move(candidate));
  }
  if (candidates.empty()) {
    return false;
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const CgroupMountCandidate &left,
               const CgroupMountCandidate &right) {
              if (left.mapping_kind != right.mapping_kind) {
                return left.mapping_kind > right.mapping_kind;
              }
              return left.root_depth > right.root_depth;
            });
  const CgroupMountCandidate &best = candidates.front();
  if (candidates.size() > 1U &&
      candidates[1].mapping_kind == best.mapping_kind &&
      candidates[1].root_depth == best.root_depth &&
      (candidates[1].mount_point != best.mount_point ||
       candidates[1].relative_parts != best.relative_parts)) {
    return false;
  }

  out.directories.clear();
  out.directories.push_back(best.mount_point);
  std::string current = best.mount_point;
  for (const std::string &part : best.relative_parts) {
    if (current != "/") {
      current.push_back('/');
    }
    current += part;
    out.directories.push_back(current);
  }
  out.mount_point = best.mount_point;
  out.root_depth = best.root_depth;
  return true;
}

static inline int cgroup_cpu_quota_threads(
    const std::string &proc_self_cgroup_path = "/proc/self/cgroup",
    const std::string &proc_self_mountinfo_path = "/proc/self/mountinfo") {
  CgroupHierarchy hierarchy;
  if (!discover_cgroup_hierarchy(hierarchy, proc_self_cgroup_path,
                                 proc_self_mountinfo_path)) {
    return 0;
  }
  const std::vector<std::string> &directories = hierarchy.directories;
  int tightest = 0;
  const std::uint64_t maximum =
      static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  for (auto directory = directories.rbegin(); directory != directories.rend();
       ++directory) {
    const std::string cpu_max_path =
        *directory == "/" ? "/cpu.max" : *directory + "/cpu.max";
    std::ifstream cpu_max_in(cpu_max_path);
    if (!cpu_max_in) {
      // cpu.max is absent at the actual cgroup-v2 root, but a mounted
      // subtree root can still impose a quota.
      struct stat cpu_max_stat {};
      if (*directory == hierarchy.mount_point && hierarchy.root_depth == 0 &&
          ::stat(cpu_max_path.c_str(), &cpu_max_stat) != 0 && errno == ENOENT) {
        continue;
      }
      return 0;
    }
    std::string quota_text;
    std::string period_text;
    std::string extra;
    if (!(cpu_max_in >> quota_text >> period_text) ||
        (cpu_max_in >> extra)) {
      return 0;
    }
    std::uint64_t period = 0U;
    if (!native_common::try_parse_ascii_u64(period_text, period) ||
        period == 0U) {
      return 0;
    }
    if (quota_text == "max") {
      continue;
    }
    std::uint64_t quota = 0U;
    if (!native_common::try_parse_ascii_u64(quota_text, quota) ||
        quota == 0U) {
      return 0;
    }
    const std::uint64_t rounded =
        quota / period + (quota % period != 0U ? 1U : 0U);
    const int threads = static_cast<int>(std::min(rounded, maximum));
    tightest = tightest == 0 ? threads : std::min(tightest, threads);
  }
  return tightest;
}

static inline int affinity_cpu_threads() {
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) {
    return 0;
  }
  const int count = CPU_COUNT(&mask);
  return count > 0 ? count : 0;
#else
  return 0;
#endif
}

static inline int hardware_cpu_threads() {
  const unsigned int count = std::thread::hardware_concurrency();
  const unsigned int maximum =
      static_cast<unsigned int>(std::numeric_limits<int>::max());
  return count == 0U ? 0 : static_cast<int>(std::min(count, maximum));
}

static inline int default_worker_threads() {
  return positive_min_threads(
      {hardware_cpu_threads(), cgroup_cpu_quota_threads(),
       affinity_cpu_threads()});
}

// Memory plans size retained-row capacities as if up to this many workers ran
// (`reference_row_capacity`), and then run the most workers (up to the
// request) that fit beside those rows, so a capacity, and every eviction or
// stop it causes, is the same at every thread count and on every host.
inline constexpr int kPlanReferenceWorkers = 128;

// The retained-row capacity of a memory plan at `budget`, the same at every
// thread count and non-decreasing in the budget. `capacity(workers, budget)`
// is the row capacity that many workers leave (0 when they do not fit) and
// `fits(workers, budget)` whether it is nonzero; the capacity is
// non-decreasing in the budget and non-increasing in the worker count.
//
// The plan admits reference workers up to `kPlanReferenceWorkers` while extra
// workers beyond the first consume at most half of the budget left after one
// worker (so large core counts never starve retained rows on tight budgets).
// Each extra worker that enters as the budget grows takes its fixed bytes out
// of the rows, so the capacity is held at the level reached just before that
// worker entered until the larger worker count's own capacity passes it. The
// result is at most the one-worker capacity, so one worker always fits beside
// it.
template <class Capacity, class Fits>
std::uint64_t reference_row_capacity(const Capacity &capacity, const Fits &fits, std::uint64_t budget) {
  if (!fits(1, budget)) {
    return 0U;
  }
  std::uint64_t min_b1 = 0U;
  {
    std::uint64_t low = 0U;
    std::uint64_t high = budget;
    while (low < high) {
      const std::uint64_t middle = low + (high - low) / 2U;
      if (fits(1, middle)) {
        high = middle;
      } else {
        low = middle + 1U;
      }
    }
    min_b1 = low;
  }
  const std::uint64_t max_extra = (budget - min_b1) / 2U;
  std::uint64_t held_rows = 0U;
  std::uint64_t min_bw = min_b1;
  int fitting = 1;
  for (int workers = 2; workers <= kPlanReferenceWorkers; ++workers) {
    if (!fits(workers, budget)) {
      break;
    }
    // Smallest budget (not below the previous worker count's) at which this
    // worker count fits.
    std::uint64_t low = min_bw;
    std::uint64_t high = budget;
    while (low < high) {
      const std::uint64_t middle = low + (high - low) / 2U;
      if (fits(workers, middle)) {
        high = middle;
      } else {
        low = middle + 1U;
      }
    }
    min_bw = low;
    const std::uint64_t extra = min_bw - min_b1;
    if (extra > max_extra) {
      break;
    }
    const std::uint64_t entry_budget = min_b1 + 2U * extra;
    if (entry_budget > 0U) {
      held_rows = std::max(held_rows, capacity(workers - 1, entry_budget - 1U));
    }
    fitting = workers;
  }
  return std::max(capacity(fitting, budget), held_rows);
}

static inline int resolve_worker_threads(int requested) {
  if (requested < -1) {
    throw std::invalid_argument("threads must be >= -1");
  }
  if (requested > 0) {
    return requested;
  }
  if (requested == -1) {
    return std::max(1, hardware_cpu_threads());
  }
  return default_worker_threads();
}

// Reads one cgroup integer. `no_value` is set for "max" and for a missing or
// unparseable file, so a literal 0 stays distinguishable from "no limit".
static inline std::uint64_t read_cgroup_u64(const std::string &path,
                                            bool &no_value) {
  no_value = true;
  std::ifstream in(path);
  std::string text;
  if (!in || !(in >> text) || text == "max") {
    return 0U;
  }
  std::uint64_t value = 0U;
  if (!native_common::try_parse_ascii_u64(text, value)) {
    return 0U;
  }
  no_value = false;
  return value;
}

// Out-of-band "no cgroup memory limit" value: unlimited or undiscoverable.
// A finite limit with no headroom left is 0 and stays a real limit.
inline constexpr std::uint64_t kNoCgroupMemoryLimit =
    std::numeric_limits<std::uint64_t>::max();

// Memory the process's cgroup-v2 hierarchy still allows it to use: the
// tightest `memory.max - memory.current + inactive_file` over the hierarchy.
// kNoCgroupMemoryLimit when unlimited or undiscoverable.
static inline std::uint64_t cgroup_memory_available_bytes(
    const std::string &proc_self_cgroup_path = "/proc/self/cgroup",
    const std::string &proc_self_mountinfo_path = "/proc/self/mountinfo") {
  CgroupHierarchy hierarchy;
  if (!discover_cgroup_hierarchy(hierarchy, proc_self_cgroup_path,
                                 proc_self_mountinfo_path)) {
    return kNoCgroupMemoryLimit;
  }
  std::uint64_t tightest = kNoCgroupMemoryLimit;
  for (const std::string &directory : hierarchy.directories) {
    const std::string base = directory == "/" ? "" : directory;
    bool no_limit = false;
    const std::uint64_t limit = read_cgroup_u64(base + "/memory.max", no_limit);
    if (no_limit) {
      continue;
    }
    bool ignored = false;
    const std::uint64_t current = read_cgroup_u64(base + "/memory.current", ignored);
    std::uint64_t inactive_file = 0U;
    std::ifstream stat_in(base + "/memory.stat");
    std::string key;
    std::uint64_t value = 0U;
    while (stat_in >> key >> value) {
      if (key == "inactive_file") {
        inactive_file = value;
        break;
      }
    }
    const std::uint64_t used = current > inactive_file ? current - inactive_file : 0U;
    const std::uint64_t available = limit > used ? limit - used : 0U;
    tightest = std::min(tightest, available);
  }
  return tightest;
}

// Physical memory the process can use now. macOS: the kernel's own
// `kern.memorystatus_level` (percent of RAM available, counting reclaimable
// file-backed and compressible pages) times `hw.memsize`; Linux: MemAvailable;
// otherwise installed RAM.
static inline std::uint64_t available_physical_memory_bytes() {
#if defined(__APPLE__)
  std::uint64_t memsize = 0U;
  std::size_t length = sizeof(memsize);
  if (::sysctlbyname("hw.memsize", &memsize, &length, nullptr, 0) != 0) {
    return 0U;
  }
  int level = 0;
  length = sizeof(level);
  if (::sysctlbyname("kern.memorystatus_level", &level, &length, nullptr, 0) == 0 &&
      level > 0 && level <= 100) {
    return memsize / 100U * static_cast<std::uint64_t>(level);
  }
  return memsize;
#else
#if defined(__linux__)
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  while (std::getline(meminfo, line)) {
    if (line.rfind("MemAvailable:", 0U) == 0U) {
      std::uint64_t value_kib = 0U;
      if (std::istringstream(line.substr(13U)) >> value_kib) {
        return value_kib * 1024U;
      }
      break;
    }
  }
#endif
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return pages > 0 && page_size > 0
             ? static_cast<std::uint64_t>(pages) *
                   static_cast<std::uint64_t>(page_size)
             : 0U;
#endif
}

// The one default run memory budget: about 75% of the memory available to the
// process (the tighter of available physical RAM and the cgroup headroom),
// leaving at least max(1 GiB, 10%) free, MiB-aligned with a 64 MiB floor. A
// positive AUTKIT_MEMORY_BUDGET_MB overrides it; a positive
// `memory_budget_mb` request always wins over both. Measured fresh on every
// call: a top-level run measures once and passes the value down.
inline constexpr std::uint64_t kMemoryBudgetFloorBytes = 64ULL << 20U;
inline constexpr std::uint64_t kMemoryBudgetMinHeadroomBytes = 1ULL << 30U;

static inline std::uint64_t memory_budget_from_available(std::uint64_t available) {
  const std::uint64_t three_quarters = available / 4U * 3U;
  const std::uint64_t headroom =
      std::max(kMemoryBudgetMinHeadroomBytes, available / 10U);
  const std::uint64_t after_headroom = available > headroom ? available - headroom : 0U;
  const std::uint64_t budget = std::min(three_quarters, after_headroom);
  return std::max(kMemoryBudgetFloorBytes, budget >> 20U << 20U);
}

// `cgroup` is kNoCgroupMemoryLimit or a finite headroom (possibly 0). A finite
// headroom bounds the available memory, and a run whose budget floor does not
// fit in it is refused.
static inline std::uint64_t memory_budget_from_available_limits(std::uint64_t physical,
                                                                std::uint64_t cgroup) {
  if (cgroup == kNoCgroupMemoryLimit) {
    return memory_budget_from_available(physical);
  }
  const std::uint64_t available = physical == 0U ? cgroup : std::min(physical, cgroup);
  const std::uint64_t budget = memory_budget_from_available(available);
  if (budget > cgroup) {
    throw std::runtime_error(
        "cgroup memory limit leaves " + std::to_string(cgroup >> 20U) +
        " MiB of headroom, below the " + std::to_string(budget >> 20U) +
        " MiB minimum run budget; raise the limit or set AUTKIT_MEMORY_BUDGET_MB");
  }
  return budget;
}

static inline std::uint64_t default_memory_budget_bytes() {
  if (const char *raw = std::getenv("AUTKIT_MEMORY_BUDGET_MB")) {
    std::uint64_t mb = 0U;
    if (native_common::try_parse_ascii_u64(raw, mb) && mb > 0U &&
        mb <= (std::numeric_limits<std::uint64_t>::max() >> 20U)) {
      return mb << 20U;
    }
  }
  return memory_budget_from_available_limits(available_physical_memory_bytes(),
                                            cgroup_memory_available_bytes());
}

static inline int default_memory_budget_mb() {
  return static_cast<int>(std::min<std::uint64_t>(
      default_memory_budget_bytes() >> 20U,
      static_cast<std::uint64_t>(std::numeric_limits<int>::max())));
}

// Persistent worker pool for batch-structured searches.
// One logical worker stays on the caller thread; background threads block on
// a condition variable between batches and persist across them.
// Both random-GE and Stern use this owner so per-worker state can persist
// across batches without duplicate pool implementations.
class WorkerPool {
 public:
  explicit WorkerPool(int worker_count) {
    const int background_workers = std::max(0, worker_count - 1);
    try {
      threads_.reserve(static_cast<std::size_t>(background_workers));
      for (int worker = 0; worker < background_workers; ++worker) {
        threads_.emplace_back([this]() { worker_loop(); });
      }
    } catch (...) {
      // A partially constructed vector of joinable std::threads would call
      // std::terminate during unwinding. Stop and join workers that started
      // before propagating the allocation or thread-creation failure.
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
      }
      cv_.notify_all();
      for (std::thread &thread : threads_) {
        if (thread.joinable()) {
          thread.join();
        }
      }
      throw;
    }
  }

  WorkerPool(const WorkerPool &) = delete;
  WorkerPool &operator=(const WorkerPool &) = delete;

  ~WorkerPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    cv_.notify_all();
    for (std::thread &thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

  int worker_count() const { return static_cast<int>(threads_.size()) + 1; }

  // Run fn(worker_index) for worker_index in [0, workers); index 0 executes
  // on the caller thread. Returns after every index has completed; the first
  // worker exception (if any) is rethrown on the caller. When `faulted` is
  // non-null, it is set to true on any worker or submission exception so
  // multi-item worker loops can abort cooperatively without cross-caller state.
  template <typename Fn>
  void run_indexed(int workers, Fn &&fn, std::atomic<bool> *faulted = nullptr) {
    if (faulted != nullptr) {
      faulted->store(false, std::memory_order_relaxed);
    }
    const int effective = std::max(1, std::min(workers, worker_count()));
    if (effective <= 1) {
      try {
        fn(0);
      } catch (...) {
        if (faulted != nullptr) {
          faulted->store(true, std::memory_order_relaxed);
        }
        throw;
      }
      return;
    }
    struct DispatchFrame {
      void (*call)(void *, int) = nullptr;
      void *fn_ptr = nullptr;
      std::atomic<bool> *faulted = nullptr;
      std::mutex done_mutex;
      std::condition_variable done_cv;
      int pending = 0;
      std::exception_ptr first_error;
    };
    using FnRef = typename std::remove_reference<Fn>::type;
    DispatchFrame frame;
    frame.call = [](void *ctx, int worker) {
      (*static_cast<FnRef *>(ctx))(worker);
    };
    frame.fn_ptr = const_cast<void *>(static_cast<const void *>(&fn));
    frame.faulted = faulted;
    frame.pending = effective - 1;
    static const auto run_frame_task = [](void *raw_frame, int worker) {
      auto *f = static_cast<DispatchFrame *>(raw_frame);
      std::exception_ptr error;
      try {
        f->call(f->fn_ptr, worker);
      } catch (...) {
        if (f->faulted != nullptr) {
          f->faulted->store(true, std::memory_order_relaxed);
        }
        error = std::current_exception();
      }
      // Decrement pending and notify under done_mutex so the caller cannot
      // observe pending == 0 and destroy DispatchFrame before notify_one runs.
      std::lock_guard<std::mutex> done_lock(f->done_mutex);
      if (error != nullptr && f->first_error == nullptr) {
        f->first_error = std::move(error);
      }
      if (--f->pending == 0) {
        f->done_cv.notify_one();
      }
    };
    int next_worker = 1;
    bool submission_failed = false;
    try {
      {
#if defined(AUTKIT_WORKER_POOL_TEST_BEFORE_ENQUEUE)
        std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
#else
        std::lock_guard<std::mutex> lock(mutex_);
#endif
        for (; next_worker < effective; ++next_worker) {
#if defined(AUTKIT_WORKER_POOL_TEST_BEFORE_ENQUEUE)
          if (lock.owns_lock()) {
            lock.unlock();
            cv_.notify_all();
          }
          AUTKIT_WORKER_POOL_TEST_BEFORE_ENQUEUE();
          lock.lock();
#endif
          tasks_.push_back(Task{run_frame_task, &frame, next_worker});
        }
      }
      cv_.notify_all();
    } catch (...) {
      // Queue growth can fail after earlier tasks started. Keep their
      // referenced stack state alive until they all finish, discounting only
      // the failed and not-yet-submitted indices.
      if (faulted != nullptr) {
        faulted->store(true, std::memory_order_relaxed);
      }
      if (next_worker > 1) {
        cv_.notify_all();
      }
      std::lock_guard<std::mutex> done_lock(frame.done_mutex);
      frame.pending -= effective - next_worker;
      submission_failed = true;
      if (frame.first_error == nullptr) {
        frame.first_error = std::current_exception();
      }
    }
    if (!submission_failed) {
      try {
        fn(0);
      } catch (...) {
        if (faulted != nullptr) {
          faulted->store(true, std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> done_lock(frame.done_mutex);
        if (frame.first_error == nullptr) {
          frame.first_error = std::current_exception();
        }
      }
    }
    {
      std::unique_lock<std::mutex> done_lock(frame.done_mutex);
      frame.done_cv.wait(done_lock, [&]() { return frame.pending == 0; });
    }
    if (frame.first_error != nullptr) {
      std::rethrow_exception(frame.first_error);
    }
  }

  template <typename Fn>
  void parallel_chunks(std::size_t count, int requested_workers, Fn &&fn) {
    if (count == 0U) {
      return;
    }
    const int workers = static_cast<int>(std::min(
        count, static_cast<std::size_t>(
                   std::max(1, std::min(requested_workers, worker_count())))));
    if (workers <= 1) {
      fn(0U, count, 0);
      return;
    }

    const std::size_t divisor = static_cast<std::size_t>(workers);
    const std::size_t chunk = count / divisor + (count % divisor != 0U);
    run_indexed(workers, [&](int worker) {
      const std::size_t index = static_cast<std::size_t>(worker);
      // Clamp before multiplication/addition so even SIZE_MAX-sized logical
      // ranges are representable without allocating their elements.
      const std::size_t begin = index > count / chunk ? count : index * chunk;
      const std::size_t end = begin + std::min(chunk, count - begin);
      if (begin < end) {
        fn(begin, end, worker);
      }
    });
  }

 private:
  struct Task {
    void (*fn)(void *, int) = nullptr;
    void *ctx = nullptr;
    int worker = 0;
  };

  void worker_loop() {
    while (true) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&]() { return stopping_ || !tasks_.empty(); });
        if (stopping_ && tasks_.empty()) {
          return;
        }
        task = tasks_.front();
        tasks_.pop_front();
      }
      task.fn(task.ctx, task.worker);
    }
  }

  std::vector<std::thread> threads_;
  std::deque<Task> tasks_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stopping_ = false;
};

}  // namespace low_weight
