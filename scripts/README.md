# scripts

Maintainer utilities: build helpers, install checks, lint and sanitizer lanes.
Run them from the repository root (`./scripts/<name>.sh`).

## Build / install / CI

| script | does |
| --- | --- |
| `build_leon.sh` | build and smoke-test the bundled Leon desauto helper |
| `build_nauty.sh` | build the bundled nauty/Traces into `third_party/local`, then delete the extracted sources (`NAUTY_KEEP_SOURCE=1` keeps them) |
| `install_smoke_clean_venv.sh` | install autkit into a clean virtual environment and check the development profile from outside the checkout |
| `wheel_smoke.py` | check an installed `autkit` package outside the repository on inline codes |
| `prune_local_artifacts.sh` | remove packaging outputs (`build/`, `dist/`, `src/autkit.egg-info`) and tool caches, and with `--prune-benchmark-outputs` the benchmark runs |
| `lint_cpp.sh` | clang-tidy (or cppcheck) on `src/cpp` with the curated checks in `src/cpp/.clang-tidy` (`make lint`) |
| `sanitize_native.sh` | build sanitized extensions and CLIs under `build/asan/` (CLIs only under `build/tsan/`) and run them, with `sanitize_smoke.py` (`make sanitize`, `make tsan`) |

The Makefile calls these build helpers:

| helper | role |
| --- | --- |
| `make_python.sh` | choose the interpreter `make` builds for when `PYTHON=` is not given |
| `native_arch_flags.sh` | select safe host-tuning flags for the compiler target |
| `find_machine_specific_flags.sh` | reject ISA-specific flags from portable builds |
| `write_build_flags_stamp.sh` | record effective compiler/build inputs atomically |
| `python_ldshared_flags.py` | print the linker flags of the active Python for extension builds |

## Environment variables

Each script reads these variables; unset ones keep the defaults in the script.

| script | variables |
| --- | --- |
| `build_leon.sh` | `LEON_BUILD_PROFILE` (`large` or `safe`), `LEON_BUILD_JOBS`, `COMPILE` (C compiler; default: `CC`, else `cc`), `CC`, `LEON_OPT_LEVEL`, `LEON_ARCH_FLAGS`, `LEON_TUNE_FLAGS`, `LEON_LTO`, `LEON_NDEBUG`, `LEON_SAFE_CFLAGS`, `LEON_EXTRA_CFLAGS`, `LEON_EXTRA_LDFLAGS`, `LEON_EXTRA_DEFINES`, `LEON_DEFAULT_MAX_BASE_SIZE`, `LEON_MAX_NAME_LENGTH`, `LEON_MAX_FILE_NAME_LENGTH`, `LEON_KNOWN_IRREDUCIBLE_MAX`, `LEON_HARDEN=1`, `LEON_SANITIZE` (`asan`, `ubsan` or `both`), `PYTHON` |
| `build_nauty.sh` | `CC`, `PREFIX` (install prefix), `SRC_ROOT` (source directory), `JOBS`, `MODE`, `NAUTY_VERSION`, `NAUTY_DIRNAME`, `NAUTY_SHA256`, `NAUTY_BUNDLED_ARCHIVE`, `NAUTY_SRC`, `NAUTY_KEEP_SOURCE`, `NAUTY_WORDSIZE`, `NAUTY_PORTABLE`, `NAUTY_CFLAGS`, `PYTHON`, `TMPDIR`; the script sets `AUTKIT_NAUTY_CC_GUARD`, `AUTKIT_NAUTY_CC_GUARD_DIR`, `AUTKIT_NAUTY_CC_GUARD_LOG` and `AUTKIT_NAUTY_REAL_CC` for its own compiler guard |
| `install_smoke_clean_venv.sh` | `SOURCE_ROOT`, `VENV_DIR`, `KEEP_VENV`, `CONSTRAINTS`, `INSTALL_EXTRAS`, `AUTKIT_PURE_PYTHON`, `PYTHON`, `TMPDIR` |
| `lint_cpp.sh` | `CLANG_TIDY`, `CXX`, `LINT_JOBS`, `LINT_CPP_OPTIONAL=1`, `PYTHON` |
| `make_python.sh` | `VIRTUAL_ENV`, `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, `PATH` |
| `native_arch_flags.sh` | `AUTKIT_COMPILER_TARGET`, `AUTKIT_HOST_ARCH`, `AUTKIT_HOST_PLATFORM`, `CXX` |
| `sanitize_native.sh` | `SANITIZE_JOBS`, `CXX`, `PYTHON`, `ASAN_OPTIONS`, `UBSAN_OPTIONS`, `TSAN_OPTIONS`; it sets `SANITIZE_TREE` for `sanitize_smoke.py` |
| `write_build_flags_stamp.sh` | `AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD` and the `*_VALUE` build inputs the Makefile passes |

`tools/` holds the generators of `docs/api.md`, `docs/cli.md`, `docs/low_weight_params.md` and the C++ default
headers; `make docs` runs them all. For measurements, use the [benchmark scripts](../benchmarking/README.md).
