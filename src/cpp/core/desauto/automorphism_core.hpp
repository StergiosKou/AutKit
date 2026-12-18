// Public, dependency-light facade for the compiled automorphisms implementation.
//
// The CLI and nanobind extension depend only on this interface.
// Algorithm types and implementation details remain private to automorphisms.cpp,
// so neither adapter needs to include an implementation translation unit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace automorphism_core {

struct MatrixView {
  const std::uint8_t *data = nullptr;
  std::size_t rows = 0U;
  std::size_t cols = 0U;
};

struct ByteView {
  const std::uint8_t *data = nullptr;
  std::size_t size = 0U;
};

struct RunOptions {
  std::vector<std::string> argv;
  bool capture_vectors = false;
  std::string codeword_store_path;
  bool environment_controls_prepared = false;
  bool prepared_timeline_enabled = false;
  int prepared_random_ge_paired = -1;
  // Random-GE's pair pass: -1 gated (the default), 0 off, 1 wherever it applies (AUTKIT_RANDOM_GE_PAIR_SCAN).
  int prepared_random_ge_pair_scan = -1;
};

void prepare_run_options_from_environment(RunOptions &options);

struct RunResponse {
  std::string payload_json;
  std::string vectors_binary_blob;
  int return_code = 0;
};

RunResponse run_dense(MatrixView matrix, const RunOptions &options);

RunResponse run_binary(ByteView matrix_blob,
                       std::optional<ByteView> vectors_blob,
                       const RunOptions &options);

int cli_main(int argc, char **argv);

}  // namespace automorphism_core
