// Shared tiny CLI parsing helpers for native automorphisms executables.
//
// The C++ helpers keep their option tables local, but they all
// need the same argv "consume the next value or throw" invariant. Centralizing
// that small rule keeps error messages consistent without introducing a larger
// command-line framework.
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <system_error>

namespace native_common {

static inline std::string require_cli_value(
    int &index,
    int argc,
    char **argv,
    const std::string &arg) {
  if (index + 1 >= argc) {
    throw std::runtime_error("missing value for " + arg);
  }
  ++index;
  return argv[index];
}

// Trailing option table shared by the CSS logical-operator helpers: the
// profile/quiet/verbose switches, --help, and the unknown-argument refusal.
// Call it from the final `else` of a parser's option chain.
template <typename Usage>
static inline void handle_common_tail_option(const std::string &arg,
                                             bool &profile,
                                             bool &quiet,
                                             Usage &&usage) {
  if (arg == "--profile") {
    profile = true;
  } else if (arg == "--quiet") {
    quiet = true;
  } else if (arg == "--verbose") {
    quiet = false;
  } else if (arg == "-h" || arg == "--help") {
    usage();
    std::exit(0);
  } else {
    throw std::runtime_error("unknown argument: " + arg);
  }
}

template <typename IsExecutable, typename NormalizePath>
static inline std::filesystem::path find_executable_on_path(const std::string &name,
                                                            IsExecutable &&is_executable,
                                                            NormalizePath &&normalize_path) {
  const char *path_env = std::getenv("PATH");
  if (path_env == nullptr || *path_env == '\0') {
    return std::filesystem::path();
  }
#if defined(_WIN32)
  const char sep = ';';
#else
  const char sep = ':';
#endif
  std::string paths(path_env);
  std::size_t start = 0;
  while (start <= paths.size()) {
    const std::size_t end = paths.find(sep, start);
    const std::string item =
        (end == std::string::npos) ? paths.substr(start) : paths.substr(start, end - start);
    const std::filesystem::path candidate =
        item.empty() ? std::filesystem::path(name) : (std::filesystem::path(item) / name);
    if (is_executable(candidate)) {
      return normalize_path(candidate);
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1U;
  }
  return std::filesystem::path();
}

// Executable-path resolution used by automorphisms to locate its sibling native
// helpers (desauto) when invoked via a relative argv[0], a bare PATH lookup
// name, or a repo-relative override.

static inline bool has_slash(const std::string &s) {
  return s.find('/') != std::string::npos;
}

static inline bool is_executable_file(const std::filesystem::path &path) {
  std::error_code ec;
  const std::filesystem::file_status st = std::filesystem::status(path, ec);
  if (ec || !std::filesystem::exists(st) || !std::filesystem::is_regular_file(st)) {
    return false;
  }
#if defined(_WIN32)
  return true;
#else
  const std::filesystem::perms perms = st.permissions();
  return (perms & std::filesystem::perms::owner_exec) != std::filesystem::perms::none ||
         (perms & std::filesystem::perms::group_exec) != std::filesystem::perms::none ||
         (perms & std::filesystem::perms::others_exec) != std::filesystem::perms::none;
#endif
}

static inline std::filesystem::path normalize_existing_path(const std::filesystem::path &path) {
  std::error_code ec;
  std::filesystem::path canon = std::filesystem::weakly_canonical(path, ec);
  if (!ec) {
    return canon;
  }
  const std::filesystem::path abs = std::filesystem::absolute(path, ec);
  if (!ec) {
    return abs.lexically_normal();
  }
  return path.lexically_normal();
}

static inline std::filesystem::path resolve_invoked_executable(const std::string &argv0) {
  if (argv0.empty()) {
    return std::filesystem::path();
  }
  if (has_slash(argv0)) {
    std::filesystem::path candidate(argv0);
    if (!candidate.is_absolute()) {
      std::error_code ec;
      candidate = std::filesystem::absolute(candidate, ec);
      if (ec) {
        return std::filesystem::path();
      }
    }
    if (is_executable_file(candidate)) {
      return normalize_existing_path(candidate);
    }
    return std::filesystem::path();
  }
  return find_executable_on_path(argv0, is_executable_file, normalize_existing_path);
}

static inline std::filesystem::path repo_root_from_invoked_executable(const std::string &argv0) {
  const std::filesystem::path exe = resolve_invoked_executable(argv0);
  if (exe.empty()) {
    return std::filesystem::path();
  }
  const std::filesystem::path parent = exe.parent_path();
  if (parent.filename() == "bin") {
    return parent.parent_path();
  }
  return std::filesystem::path();
}

static inline std::string resolve_helper_path_for_invocation(
    const std::string &requested,
    const std::string &argv0,
    const std::initializer_list<std::filesystem::path> &repo_rel_candidates,
    const bool explicit_request = false) {
  if (requested.empty()) {
    if (explicit_request) {
      throw std::runtime_error("explicit helper executable path is empty");
    }
    return requested;
  }
  const std::filesystem::path repo_root = repo_root_from_invoked_executable(argv0);
  if (explicit_request) {
    if (has_slash(requested)) {
      const std::filesystem::path requested_path(requested);
      if (is_executable_file(requested_path)) {
        return normalize_existing_path(requested_path).string();
      }
    } else {
      const std::filesystem::path on_path =
          find_executable_on_path(requested, is_executable_file, normalize_existing_path);
      if (!on_path.empty()) {
        return on_path.string();
      }
    }
    throw std::runtime_error(
        "explicit helper executable is missing or not executable: " + requested);
  }
  if (has_slash(requested)) {
    const std::filesystem::path requested_path(requested);
    if (requested_path.is_absolute()) {
      if (is_executable_file(requested_path)) {
        return normalize_existing_path(requested_path).string();
      }
      return requested;
    }
    if (is_executable_file(requested_path)) {
      return normalize_existing_path(requested_path).string();
    }
    if (!repo_root.empty()) {
      const std::filesystem::path repo_candidate = (repo_root / requested_path).lexically_normal();
      if (is_executable_file(repo_candidate)) {
        return normalize_existing_path(repo_candidate).string();
      }
    }
    const std::string leaf = requested_path.filename().string();
    if (!leaf.empty()) {
      const std::filesystem::path on_path =
          find_executable_on_path(leaf, is_executable_file, normalize_existing_path);
      if (!on_path.empty()) {
        return on_path.string();
      }
    }
    return requested;
  }
  if (!repo_root.empty()) {
    for (const std::filesystem::path &rel : repo_rel_candidates) {
      const std::filesystem::path candidate = (repo_root / rel).lexically_normal();
      if (is_executable_file(candidate)) {
        return normalize_existing_path(candidate).string();
      }
    }
  }
  const std::filesystem::path on_path =
      find_executable_on_path(requested, is_executable_file, normalize_existing_path);
  if (!on_path.empty()) {
    return on_path.string();
  }
  return requested;
}

}  // namespace native_common
