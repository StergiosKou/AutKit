"""Native input trust boundaries: strict full-token numeric parsing, hostile binary headers rejected before allocation, text/bmat reader agreement, path-swap and overlong-line bounds, and exact binary C-int8 arrays at binding entry points."""

from __future__ import annotations

import json
import os
import shlex
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from _native_harness import compile_cpp, run_native
from _test_paths import ROOT


@pytest.fixture(scope="module")
def fresh_stern_cli(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the current Stern sources so parser tests never use a stale bin/."""
    build = tmp_path_factory.mktemp("fresh-stern-cli")
    executable = build / "stern_low_weight"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O1",
            "-pthread",
            "-I",
            str(ROOT / "src" / "cpp" / "core"),
            "-I",
            str(ROOT / "src" / "cpp" / "cli"),
            str(ROOT / "src" / "cpp" / "core" / "low_weight" / "stern_low_weight.cpp"),
            str(ROOT / "src" / "cpp" / "cli" / "stern_low_weight_main.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return executable


@pytest.fixture(scope="module")
def matrix_reader_probe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build = tmp_path_factory.mktemp("shared-matrix-reader")
    source = build / "probe.cpp"
    source.write_text(
        r"""
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "io/binary_io.hpp"

using DenseRow = std::vector<std::uint8_t>;
using Dense = std::vector<DenseRow>;
using IntRow = std::vector<long long>;
using IntMatrix = std::vector<IntRow>;

struct GuardedDense {
  std::vector<DenseRow> rows;
  void assign(std::size_t count, const DenseRow &row) {
    if (count > 16U || row.size() > 128U) {
      throw std::runtime_error("oversized allocation attempted");
    }
    rows.assign(count, row);
  }
  void reserve(std::size_t count) { rows.reserve(count); }
  void push_back(DenseRow &&row) { rows.push_back(std::move(row)); }
  DenseRow &operator[](std::size_t index) { return rows[index]; }
};

struct Packed {
  std::size_t rows = 0, cols = 0, words = 0;
  std::vector<std::uint64_t> data;
  Packed(std::size_t r, std::size_t c)
      : rows(r), cols(c), words(c / 64U + (c % 64U != 0U)),
        data(r * words, 0U) {}
  std::uint64_t *row(std::size_t r) { return data.data() + r * words; }
};

int main(int argc, char **argv) {
  if (argc < 3 || argc > 4) return 64;
  try {
    const std::string mode(argv[1]);
    const std::string path(argv[2]);
    if (mode == "dense-known-swap") {
      if (argc != 4) return 64;
      const auto dimensions =
          native_common::read_dense_binary_matrix_file_dimensions(
              path, true);
      if (std::rename(argv[3], argv[2]) != 0) {
        throw std::runtime_error("cannot replace matrix fixture");
      }
      const GuardedDense matrix =
          native_common::read_dense_binary_matrix_file<GuardedDense, DenseRow>(
              path, true, &dimensions);
      std::cout << matrix.rows.size() << "\n";
    } else if (mode == "packed-known-swap") {
      if (argc != 4) return 64;
      const auto dimensions =
          native_common::read_dense_binary_matrix_file_dimensions(
              path, true);
      if (std::rename(argv[3], argv[2]) != 0) {
        throw std::runtime_error("cannot replace matrix fixture");
      }
      const Packed matrix =
          native_common::read_packed_dense_binary_matrix_file<Packed>(
              path, true, &dimensions);
      std::cout << matrix.rows << "\n";
    } else if (mode == "packed-open-swap") {
      if (argc != 4) return 64;
      std::ifstream input(path, std::ios::binary);
      native_common::DenseBinaryMatrixDimensions dimensions;
      if (!native_common::try_read_dense_bmat_stream_dimensions(
              input, path, dimensions)) {
        throw std::runtime_error("fixture is not binary");
      }
      if (std::rename(argv[3], argv[2]) != 0) {
        throw std::runtime_error("cannot replace matrix fixture");
      }
      const Packed matrix =
          native_common::load_packed_dense_bmat_stream<Packed>(
              input, path, dimensions);
      std::cout << matrix.data.at(0) << "\n";
    } else if (mode == "dense") {
      const Dense matrix =
          native_common::read_dense_binary_matrix_file<Dense, DenseRow>(
              path, true);
      std::cout << matrix.size() << " " << matrix.front().size() << "\n";
      for (const auto &row : matrix) {
        for (std::uint8_t value : row) std::cout << int(value);
        std::cout << "\n";
      }
    } else if (mode == "packed") {
      const Packed matrix =
          native_common::read_packed_dense_binary_matrix_file<Packed>(
              path, true);
      std::cout << matrix.rows << " " << matrix.cols << "\n";
      for (std::size_t r = 0; r < matrix.rows; ++r) {
        for (std::size_t c = 0; c < matrix.cols; ++c) {
          std::cout << ((matrix.data[r * matrix.words + c / 64U] >>
                         (c % 64U)) & 1ULL);
        }
        std::cout << "\n";
      }
    } else if (mode == "int") {
      const auto parse = [&](const std::string &token) {
        return static_cast<long long>(native_common::parse_ascii_i64(
            token, -1000000, 1000000, "probe integer"));
      };
      const IntMatrix matrix =
          native_common::read_text_int_matrix_file<IntMatrix, IntRow>(
              path, parse);
      std::cout << matrix.size() << " "
                << (matrix.empty() ? 0U : matrix.front().size()) << "\n";
      for (const auto &row : matrix) {
        for (std::size_t c = 0; c < row.size(); ++c) {
          if (c != 0U) std::cout << ',';
          std::cout << row[c];
        }
        std::cout << "\n";
      }
    } else if (mode == "imat") {
      IntMatrix matrix;
      const auto decode = [](std::uint64_t value) {
        return static_cast<long long>(static_cast<std::int64_t>(value));
      };
      if (!native_common::try_read_binary_int_matrix_file<IntMatrix, IntRow>(
              path, matrix, decode)) {
        return 65;
      }
      std::cout << matrix.size() << " "
                << (matrix.empty() ? 0U : matrix.front().size()) << "\n";
    } else if (mode == "dimensions") {
      const auto dimensions =
          native_common::read_dense_binary_matrix_file_dimensions(
              path, true);
      std::cout << dimensions.rows << " " << dimensions.cols << " "
                << dimensions.text_max_logical_line_bytes << " "
                << dimensions.text_peak_line_storage_bytes << " "
                << dimensions.text_peak_scan_storage_bytes << " "
                << native_common::matrix_text_scan_scratch_bytes(dimensions)
                << " "
                << native_common::matrix_text_second_pass_scratch_bytes(
                       dimensions)
                << "\n";
    } else {
      return 65;
    }
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 2;
  }
}
""",
        encoding="utf-8",
    )
    executable = build / "probe"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-O2",
            "-I",
            str(ROOT / "src" / "cpp" / "core"),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return executable


def _probe(probe: Path, *args: object, timeout: float = 5) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(probe), *map(str, args)], check=False, capture_output=True, text=True, timeout=timeout)


def _bmat(rows: int, cols: int, *words: int) -> bytes:
    return b"CBM1BMAT" + struct.pack("<QQQ", rows, cols, (cols + 63) // 64) + struct.pack(f"<{len(words)}Q", *words)


@pytest.mark.parametrize("mode", ["dense", "packed", "int"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [("0 1\n", ["1 2"]), ("1 0\n", ["1 2"]), ("1 1\n0\n", ["1 1", "0"])],
    ids=["one-row-0-1-is-data", "one-row-1-0-is-data", "header-only-when-data-shape-invalid"],
)
def test_ambiguous_first_row_is_data_unless_shape_requires_header(
    tmp_path: Path, matrix_reader_probe: Path, mode: str, text: str, expected: list[str]
) -> None:
    matrix = tmp_path / "ambiguous.txt"
    matrix.write_text(text, encoding="utf-8")
    proc = _probe(matrix_reader_probe, mode, matrix)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[: len(expected)] == expected


def test_direct_packed_reader_matches_dense_text_and_bmat(tmp_path: Path, matrix_reader_probe: Path) -> None:
    rows = ["1" + "0" * 68 + "1", "01" * 35]
    text_matrix = tmp_path / "matrix.txt"
    text_matrix.write_text("2 70\n" + "\n".join(rows) + "\n", encoding="utf-8")
    words = [
        sum((int(bit) << offset) for offset, bit in enumerate(row[start : start + 64]))
        for row in rows
        for start in range(0, 70, 64)
    ]
    bmat = tmp_path / "matrix.bmat"
    bmat.write_bytes(_bmat(2, 70, *words))
    outputs = set()
    for path in (text_matrix, bmat):
        for mode in ("dense", "packed"):
            proc = _probe(matrix_reader_probe, mode, path)
            assert proc.returncode == 0, proc.stderr
            outputs.add(proc.stdout)
    assert len(outputs) == 1


@pytest.mark.parametrize(
    ("mode", "replacement", "returncode", "expected"),
    [
        # A swapped-in huge file is refused before the replacement allocation.
        ("dense-known-swap", _bmat(200_000, 64, *([0] * 200_000)), 2, ("changed after dimension scan",)),
        ("packed-known-swap", _bmat(2, 2, 1, 2), 2, ("changed after dimension scan",)),
        ("packed-known-swap", _bmat(1, 2), 2, ("changed after dimension scan", "invalid binary matrix payload length")),
        # The already-validated open file is decoded, not the replacement path.
        ("packed-open-swap", _bmat(1, 2, 2), 0, ("1",)),
    ],
    ids=["dense-huge", "packed-different-dimensions", "packed-truncated", "packed-open-file"],
)
def test_bmat_path_swap_after_preflight_fails_closed(
    tmp_path: Path, matrix_reader_probe: Path, mode: str, replacement: bytes, returncode: int, expected: tuple[str, ...]
) -> None:
    admitted = tmp_path / "admitted.bmat"
    admitted.write_bytes(_bmat(1, 2, 1))
    swapped = tmp_path / "replacement.bmat"
    swapped.write_bytes(replacement)
    proc = _probe(matrix_reader_probe, mode, admitted, swapped)
    assert proc.returncode == returncode, proc.stderr
    if returncode == 0:
        assert proc.stdout.strip() in expected
    else:
        assert any(token in proc.stderr for token in expected)
    assert "oversized allocation attempted" not in proc.stderr


@pytest.mark.parametrize("mode", ["dense", "packed", "int"])
def test_text_reader_rejects_overlong_single_logical_line(tmp_path: Path, matrix_reader_probe: Path, mode: str) -> None:
    matrix = tmp_path / f"overlong-{mode}.txt"
    matrix.write_bytes(b"0" * (8 * 1024 * 1024 + 1))
    proc = _probe(matrix_reader_probe, mode, matrix, timeout=10)
    assert proc.returncode == 2
    assert "logical line exceeds" in proc.stderr


def test_dimension_scan_accounts_retained_large_first_comment(tmp_path: Path, matrix_reader_probe: Path) -> None:
    comment_bytes = 128 * 1024
    matrix = tmp_path / "commented.txt"
    matrix.write_bytes(b"#" + b"x" * (comment_bytes - 1) + b"\n0 1\n")
    proc = _probe(matrix_reader_probe, "dimensions", matrix, timeout=10)
    assert proc.returncode == 0, proc.stderr
    rows, cols, max_line, peak_line, peak_scan, scan_scratch, decode_scratch = map(int, proc.stdout.split())
    assert (rows, cols, max_line) == (1, 2, comment_bytes)
    assert peak_scan >= peak_line >= max_line
    assert scan_scratch > peak_scan and decode_scratch > peak_line


@pytest.mark.parametrize(
    ("blob", "returncode", "expected"),
    [
        (b"CIM1IMAT" + struct.pack("<QQ", (1 << 64) - 1, 1), 2, "binary integer matrix"),
        (b"CIM1IMAT" + struct.pack("<QQ", 1, 0), 2, "binary integer matrix"),
        (b"CIM1IMAT" + struct.pack("<QQQ", 1, 1, 7) + b"trailing", 2, "binary integer matrix"),
        (b"CIM1IMAT" + struct.pack("<QQQQ", 1, 2, 7, 11), 0, "1 2"),
    ],
    ids=["huge-rows", "zero-cols", "trailing-bytes", "valid"],
)
def test_binary_integer_reader_rejects_hostile_headers_before_allocation(
    tmp_path: Path, matrix_reader_probe: Path, blob: bytes, returncode: int, expected: str
) -> None:
    matrix = tmp_path / "input.imat"
    matrix.write_bytes(blob)
    proc = _probe(matrix_reader_probe, "imat", matrix)
    assert proc.returncode == returncode, proc.stderr
    assert (proc.stdout.strip() == expected) if returncode == 0 else (expected in proc.stderr.lower())


_STERN_ARGS = ("--iter-count", "1", "--threads", "1", "--memory-budget-mb", "1")


def test_fresh_stern_cli_tiny_text_matches_bmat_under_one_mib_budget(tmp_path: Path, fresh_stern_cli: Path) -> None:
    text_matrix = tmp_path / "tiny.txt"
    text_matrix.write_text("0 1\n", encoding="utf-8")
    binary_matrix = tmp_path / "tiny.bmat"
    binary_matrix.write_bytes(_bmat(1, 2, 2))
    env = {key: value for key, value in os.environ.items() if key != "AUTKIT_LW_TIMELINE"}
    payloads, outputs = [], []
    for index, matrix in enumerate((text_matrix, binary_matrix)):
        output = tmp_path / f"rows-{index}.txt"
        command = [fresh_stern_cli, "--matrix", matrix, "--output", output, "--window", "1", *_STERN_ARGS]
        proc = subprocess.run(list(map(str, command)), env=env, check=False, capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        payloads.append(json.loads(proc.stdout))
        outputs.append(output.read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]
    for field in (
        "rows_h",
        "cols",
        "input_rank",
        "rows_v",
        "min_weight",
        "max_weight",
        "weight_counts",
        "stern_memory_plan_total_bytes",
        "stern_memory_plan_timeline_bytes",
    ):
        assert payloads[0][field] == payloads[1][field], field
    assert payloads[0]["stern_memory_budget_bytes"] == 1 << 20
    assert payloads[0]["search_timelines"] == []


def test_fresh_stern_cli_refuses_budget_exceeding_text_line_before_search(
    tmp_path: Path, fresh_stern_cli: Path
) -> None:
    matrix = tmp_path / "oversized-comment.txt"
    matrix.write_bytes(b"#" + b"x" * (300 * 1024) + b"\n0 1\n")
    output = tmp_path / "must-not-exist.txt"
    proc = _probe(fresh_stern_cli, "--matrix", matrix, "--output", output, *_STERN_ARGS, timeout=15)
    assert proc.returncode != 0
    assert "logical line exceeds" in proc.stdout + proc.stderr
    assert not output.exists()


def test_low_weight_deadlines_saturate_large_finite_budgets(tmp_path: Path) -> None:
    source = tmp_path / "deadline.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <chrono>
#include <limits>
#include <stdexcept>
#include "low_weight/search_control.hpp"

using Clock = autkit_clock::Clock;
struct Config {
  double low_weight_timeout_sec;
  Clock::time_point timeout_deadline;
};

int main() {
  const auto maximum = Clock::time_point::max();
  const auto epoch = Clock::time_point{};
  const auto near_limit = maximum - std::chrono::seconds(2);
  assert(low_weight::deadline_after_seconds(1.0, epoch) ==
         epoch + std::chrono::seconds(1));
  assert(low_weight::deadline_after_seconds(1.0, near_limit) ==
         near_limit + std::chrono::seconds(1));
  assert(low_weight::deadline_after_seconds(3.0, near_limit) == maximum);
  assert(low_weight::deadline_after_seconds(0.0, epoch) == maximum);
  const auto negative_epoch = Clock::time_point(Clock::duration::min());
  assert(low_weight::deadline_after_seconds(1.0, negative_epoch) ==
         negative_epoch + std::chrono::seconds(1));
  for (double budget : {1e10, 1e20, 1e300,
                        std::numeric_limits<double>::max()}) {
    Config cfg{budget, epoch};
    low_weight::start_low_weight_timeout(cfg);
    assert(cfg.timeout_deadline == maximum);
    assert(!low_weight::low_weight_timeout_expired(cfg));
  }
  for (double budget : {std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected = false;
    try {
      low_weight::deadline_after_seconds(budget, epoch);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected);
  }
}
""",
        encoding="utf-8",
    )
    executable = compile_cpp(
        source,
        tmp_path / "deadline",
        flags=("-O1", "-fsanitize=undefined,float-cast-overflow", "-fno-sanitize-recover=all"),
        includes=(ROOT / "src" / "cpp" / "core",),
    )
    run_native([executable], timeout=5)


@pytest.mark.parametrize(
    ("matrix_text", "extra", "expected", "forbidden"),
    [
        ("0 3\n1 0 1\n", [], "matrix header", None),
        ("2 0\n1\n0\n", [], "matrix header", None),
        # Schedule diagnostics are source-independent: the malformed token is never echoed.
        (
            "2 3\n1 0 1\n0 1 1\n",
            ["--lw-mode", "random-ge", "--trials", "1", "--stab-trials", "1", "--stab-target", "0"]
            + ["--threads", "1", "--max-exhaustive-rows", "0", "--perm-schedule", "SCHEDULE"],
            "invalid ascii decimal integer for permutation schedule value",
            "0junk",
        ),
    ],
    ids=["zero-rows", "zero-cols", "suffix-schedule-token"],
)
def test_cli_rejects_malformed_matrix_and_schedule_tokens(
    tmp_path: Path, matrix_text: str, extra: list[str], expected: str, forbidden: str | None
) -> None:
    native_bin = str(ROOT / "bin" / "automorphisms")
    if not os.path.isfile(native_bin) or not os.access(native_bin, os.X_OK):
        pytest.skip("repo-local automorphisms binary is not built")
    matrix = tmp_path / "matrix.txt"
    matrix.write_text(matrix_text, encoding="utf-8")
    schedule = tmp_path / "schedule.txt"
    schedule.write_text("0junk 1 2\n", encoding="utf-8")
    args = [str(schedule) if arg == "SCHEDULE" else arg for arg in extra]
    proc = subprocess.run(
        [native_bin, "--matrix", str(matrix), "--backend", "none", *args], capture_output=True, text=True, check=False
    )
    assert proc.returncode != 0
    diagnostic = f"{proc.stdout}\n{proc.stderr}".lower()
    assert expected in diagnostic
    if forbidden:
        assert forbidden not in diagnostic


_RANDOM_ARGS = [
    "--backend",
    "none",
    "--lw-mode",
    "random-ge",
    "--max-exhaustive-rows",
    "0",
    "--trials",
    "1",
    "--stab-trials",
    "1",
    "--stab-target",
    "0",
    "--threads",
    "1",
    "--memory-budget-mb",
    "4",
]


_VALID = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.int8)


_ENTRY_POINTS = (
    "run_stern_ge_low_weight_packed",
    "run_stern_ge_low_weight_store",
    "run_native_low_weight",
)


def _wrong_dense_inputs() -> tuple[np.ndarray, ...]:
    fortran = np.asfortranarray(_VALID)
    noncontiguous = np.array([[1, 9, 0, 9, 1, 9], [0, 9, 1, 9, 1, 9]], dtype=np.int8)[:, ::2]
    assert fortran.flags.f_contiguous and not noncontiguous.flags.c_contiguous
    uint = np.array([[1, 256, 0], [0, 1, 1]], dtype=np.uint16)
    fractional = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    return uint, fractional, fortran, noncontiguous


def _call_entry_point(name: str, matrix: np.ndarray, tmp_path) -> object:
    if name.startswith("run_stern"):
        function = getattr(pytest.importorskip("autkit._stern_ge_lw_native"), name)
        kwargs = {"iter_count": 1, "threads": 1, "memory_budget_mb": 4, "p1": 1, "p2": 1, "window": 1}
        if name.endswith("_store"):
            return function(matrix, str(tmp_path / "stern.cw.npz"), **kwargs)
        return function(matrix, **kwargs)
    native = pytest.importorskip("autkit._automorphism_native")
    return native.run_native_low_weight(matrix, _RANDOM_ARGS)


@pytest.mark.parametrize("name", _ENTRY_POINTS)
def test_dense_transports_require_exact_binary_c_int8(name: str, tmp_path) -> None:
    _call_entry_point(name, _VALID.copy(order="C"), tmp_path)
    for matrix in _wrong_dense_inputs():
        with pytest.raises(TypeError):
            _call_entry_point(name, matrix, tmp_path)
    for bad_value in (-1, 2):
        with pytest.raises(ValueError, match=r"binary \(0 or 1\)"):
            _call_entry_point(name, np.array([[1, bad_value, 0]], dtype=np.int8), tmp_path)


def test_random_blob_transport_accepts_bytes_only() -> None:
    native = pytest.importorskip("autkit._automorphism_native")
    blob = b"CBM1BMAT" + struct.pack("<QQQ", 0, 3, 1)
    native.run_native_low_weight_binary(blob, _RANDOM_ARGS)
    for wrong in (bytearray(blob), memoryview(blob), list(blob)):
        with pytest.raises(TypeError):
            native.run_native_low_weight_binary(wrong, _RANDOM_ARGS)


def test_binary_matrix_transport_boundaries(tmp_path: Path) -> None:
    # Includes a zero-width .bmat header naming 4M rows: nested-vector readers refuse it (a 32-byte file
    # allocated 438 MB in css_logical_comm).
    binary = compile_cpp(
        ROOT / "src/cpp/tests/binary_io_validation_main.cpp", tmp_path / "binary_io_validation", flags=["-O1"]
    )
    assert run_native([binary], timeout=30).stdout.strip() == "all native binary I/O checks PASSED"
