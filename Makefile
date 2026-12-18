# Build native helper binaries/extensions, build the bundled Leon helpers, and run smoke checks.
.DELETE_ON_ERROR:

# The extensions load only in the interpreter they were built for. Without
# PYTHON=, build for the one the package runs in: the active environment, else
# the checkout's .venv, else `python` on PATH (scripts/make_python.sh). The
# build prints its choice.
ifeq ($(origin PYTHON),undefined)
PYTHON_CHOICE := $(shell bash scripts/make_python.sh .)
ifeq ($(strip $(PYTHON_CHOICE)),)
$(error no Python interpreter to build for (see the message above); pass PYTHON=<interpreter>)
endif
PYTHON := $(word 1,$(PYTHON_CHOICE))
PYTHON_CHOSEN_BY := $(word 2,$(PYTHON_CHOICE))
else
PYTHON_CHOSEN_BY := PYTHON=
endif
CXX ?= g++
CPPFLAGS ?=
BASE_CXXFLAGS ?= -O3 -std=c++17 -pthread
ifeq ($(origin NATIVE_ARCH_CXXFLAGS),undefined)
NATIVE_ARCH_CXXFLAGS := $(shell bash scripts/native_arch_flags.sh $(CXX))
endif
ARCH_CXXFLAGS ?= $(NATIVE_ARCH_CXXFLAGS)
PRODUCTION_CXXFLAGS ?= -DNDEBUG
# GNU make treats an environment/command-line CXXFLAGS as a complete
# replacement for a `?=` default. Capture it as additive user flags so the
# default optimization/target policy remains active for CLIs and DSOs.
SUPPLIED_CXXFLAGS := $(if $(filter undefined,$(origin CXXFLAGS)),,$(CXXFLAGS))
# `make` builds every native component with performance defaults (the
# `development` bootstrap profile); `pip install .` runs the same build. The
# in-process extensions need nanobind in $(PYTHON) (`pip install -e '.[dev]'`).
.DEFAULT_GOAL := bootstrap
PROFILE ?= development
# Build switches:
# - PORTABLE=1 replaces host tuning with a baseline ISA (x86-64-v2 on x86-64).
# - OPENMP=1 enables OpenMP flags and auto-detects Homebrew libomp on macOS.
PORTABLE ?= 0
# PORTABLE is a correctness promise, not merely a request to omit our default
# tuning flags. Set this escape only for an explicitly non-redistributable
# diagnostic build whose externally supplied flags are intentionally unsafe.
ALLOW_UNSAFE_PORTABLE_FLAGS ?= 0
# Redistributable ISA baseline used by PORTABLE=1 (x86-64-v2 on x86-64).
ifeq ($(origin PORTABLE_ARCH_CXXFLAGS),undefined)
PORTABLE_ARCH_CXXFLAGS := $(shell bash scripts/native_arch_flags.sh --portable $(CXX))
endif
ifeq ($(PORTABLE),1)
LEON_PORTABLE_ENV := LEON_ARCH_FLAGS="$(PORTABLE_ARCH_CXXFLAGS)" LEON_TUNE_FLAGS=
else
LEON_PORTABLE_ENV :=
endif
# OPENMP defaults to the compiler's detected support. Override explicitly with
# `make OPENMP=0` / `OPENMP=1`.
ifeq ($(origin OPENMP),undefined)
# Bare -fopenmp fails on Apple clang even when Homebrew libomp is installed
# (it needs the libomp include/lib wiring that the OPENMP_HOME block below
# already provides), so treat a staged libomp as detected support too.
OPENMP := $(shell printf 'int main(){return 0;}' | $(CXX) -fopenmp -x c++ - -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(OPENMP),0)
ifneq ($(wildcard /opt/homebrew/opt/libomp/include/omp.h /usr/local/opt/libomp/include/omp.h),)
OPENMP := 1
endif
endif
endif
OPENMP_HOME ?=
OPENMP_CXXFLAGS ?=
OPENMP_LDFLAGS ?=
OPENMP_LDLIBS ?=
ifeq ($(PORTABLE),1)
ARCH_CXXFLAGS := $(PORTABLE_ARCH_CXXFLAGS)
endif
CXX_VERSION := $(shell $(CXX) --version 2>/dev/null | head -n 1)
IS_APPLE_CLANG := $(findstring Apple clang,$(CXX_VERSION))
UNAME_S := $(shell uname -s 2>/dev/null || echo "")
ifeq ($(UNAME_S),Darwin)
  SHARED_STRIP_LDFLAG := -Wl,-dead_strip
else
  SHARED_STRIP_LDFLAG := -Wl,--gc-sections
endif
ifeq ($(OPENMP),1)
  ifeq ($(strip $(OPENMP_HOME)),)
    ifneq ($(wildcard /opt/homebrew/opt/libomp/include/omp.h),)
      OPENMP_HOME := /opt/homebrew/opt/libomp
    else ifneq ($(wildcard /usr/local/opt/libomp/include/omp.h),)
      OPENMP_HOME := /usr/local/opt/libomp
    endif
  endif
  ifeq ($(strip $(OPENMP_CXXFLAGS)),)
    ifneq ($(strip $(IS_APPLE_CLANG)),)
      ifneq ($(strip $(OPENMP_HOME)),)
        OPENMP_CXXFLAGS := -Xpreprocessor -fopenmp -I$(OPENMP_HOME)/include
      else
        OPENMP_CXXFLAGS := -Xpreprocessor -fopenmp
      endif
    else
      OPENMP_CXXFLAGS := -fopenmp
    endif
  endif
  ifeq ($(strip $(OPENMP_LDFLAGS)),)
    ifneq ($(strip $(IS_APPLE_CLANG)),)
      ifneq ($(strip $(OPENMP_HOME)),)
        OPENMP_LDFLAGS := -L$(OPENMP_HOME)/lib -Wl,-rpath,$(OPENMP_HOME)/lib
      endif
    else
      OPENMP_LDFLAGS := -fopenmp
    endif
  endif
  ifeq ($(strip $(OPENMP_LDLIBS)),)
    ifneq ($(strip $(IS_APPLE_CLANG)),)
      ifneq ($(strip $(OPENMP_HOME)),)
        OPENMP_LDLIBS := $(OPENMP_HOME)/lib/libomp.dylib
      else
        OPENMP_LDLIBS := -lomp
      endif
    endif
  endif
endif
override CXXFLAGS := $(strip $(BASE_CXXFLAGS) $(ARCH_CXXFLAGS) $(SUPPLIED_CXXFLAGS))
LDFLAGS ?=
LDLIBS ?=
override CXXFLAGS += $(OPENMP_CXXFLAGS)
override CXXFLAGS += $(PRODUCTION_CXXFLAGS)
override LDFLAGS += $(OPENMP_LDFLAGS)
override LDLIBS += $(OPENMP_LDLIBS)
# Core implementations are grouped by domain and use relative local includes.
# Keep the source roots available to standalone harnesses and binding adapters.
CPP_TREE_INCLUDE_FLAGS := -Isrc/cpp -Isrc/cpp/core -Isrc/cpp/cli -Isrc/cpp/bindings
override CXXFLAGS += $(CPP_TREE_INCLUDE_FLAGS)
# Every compile writes a dependency file (-MMD -MP) next to its object, so a
# header change rebuilds exactly the objects that include it.
DEPFLAGS := -MMD -MP
# Harness binaries compile and link in one step; name their dependency file.
BIN_DEPFLAGS = $(DEPFLAGS) -MF $@.d -MT $@
BIN_DIR ?= bin
ifeq ($(origin PY_SOABI),undefined)
PY_SOABI := $(shell $(PYTHON) -c 'import sysconfig; print((sysconfig.get_config_var("SOABI") or "py").replace("-", "_"))')
endif
ifeq ($(origin NB_VERSION),undefined)
NB_VERSION := $(shell $(PYTHON) -c 'import importlib.metadata as md; print(md.version("nanobind").replace(".", "_"))' 2>/dev/null || echo unknown)
endif
ifeq ($(origin NB_BUILD_VARIANT),undefined)
NB_BUILD_VARIANT := $(PY_SOABI)-nb$(NB_VERSION)-omp$(OPENMP)-portable$(PORTABLE)
endif
ifeq ($(origin NB_BUILD_DIR),undefined)
NB_BUILD_DIR := build/nb/$(NB_BUILD_VARIANT)
endif
CPP_CORE_BUILD_DIR ?= build/cpp/omp$(OPENMP)-portable$(PORTABLE)
CPP_BUILD_INPUT_STAMP := $(CPP_CORE_BUILD_DIR)/.build-inputs
NB_BUILD_INPUT_STAMP := $(NB_BUILD_DIR)/.build-inputs
GRAPH_NB_BUILD_INPUT_STAMP := $(NB_BUILD_DIR)/.graph-build-inputs
# Apple ships GNU make 3.81, which compares dependency mtimes only to whole
# seconds. Tell the atomic stamp writer to cross a second boundary only when
# its bytes change; otherwise a rapid flag change can be invisible to make.
COARSE_MAKE_TIMESTAMP_GUARD ?= $(if $(filter 3.8%,$(MAKE_VERSION)),1,0)
NAUTY_PREFIX ?= third_party/local
# Setword width the graph wrappers are compiled with. Must match the staged
# libnautyS.a build or nauty_check() aborts at runtime; scripts/build_nauty.sh
# selects the matching S/W/L/Q archive and verifies it at build time. The
# default is 16: other widths help individual graph shapes but give no
# consistent end-to-end win on the reference workload.
NAUTY_WORDSIZE ?= 16
GRAPH_AUT_INCLUDE_FLAGS ?= -I$(NAUTY_PREFIX)/include
GRAPH_AUT_LIBS ?= $(NAUTY_PREFIX)/lib/libnautyS.a
ifeq ($(origin PY_EXT_SUFFIX),undefined)
PY_EXT_SUFFIX := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")')
endif
ifeq ($(origin PY_INCLUDE_FLAGS),undefined)
PY_INCLUDE_FLAGS := $(shell $(PYTHON) -c 'import sysconfig; vals=[]; [vals.append("-I"+p) for p in [sysconfig.get_config_var("INCLUDEPY"), sysconfig.get_config_var("CONFINCLUDEPY")] if p and ("-I"+p) not in vals]; print(" ".join(vals))')
endif
ifeq ($(origin PY_LDSHARED_FLAGS),undefined)
PY_LDSHARED_FLAGS := $(shell $(PYTHON) scripts/python_ldshared_flags.py)
endif
ifeq ($(origin NB_DIR),undefined)
NB_DIR := $(shell $(PYTHON) -c 'import importlib.util, os; spec = importlib.util.find_spec("nanobind"); print(os.path.dirname(spec.origin) if spec else "")' 2>/dev/null)
endif
NB_INCLUDE_FLAGS := $(PY_INCLUDE_FLAGS) -I$(NB_DIR)/include -I$(NB_DIR)/ext/robin_map/include
NB_COMBINED_SRC := $(NB_DIR)/src/nb_combined.cpp
NB_AVAILABLE := $(if $(and $(strip $(NB_DIR)),$(wildcard $(NB_COMBINED_SRC))),1,0)
NB_COMMON_CXXFLAGS := $(CXXFLAGS) -fvisibility=hidden -DNB_COMPACT_ASSERTIONS -fPIC -ffunction-sections -fdata-sections
# nanobind's own runtime (nb_combined.cpp) is built with -fno-strict-aliasing
# upstream; the autkit kernels keep strict aliasing.
NB_RUNTIME_CXXFLAGS := $(NB_COMMON_CXXFLAGS) -fno-strict-aliasing
# Evaluate the portability promise only after every compiler/linker channel is
# defined.  Otherwise a late default (notably Python's LDSHARED flags or graph
# include/library flags) can escape the check even though it reaches a recipe.
PORTABLE_FLAG_INPUT := $(strip $(CXX) $(CPPFLAGS) $(BASE_CXXFLAGS) $(ARCH_CXXFLAGS) $(CXXFLAGS) $(PRODUCTION_CXXFLAGS) $(LDFLAGS) $(LDLIBS) $(PY_LDSHARED_FLAGS) $(PY_INCLUDE_FLAGS) $(NB_INCLUDE_FLAGS) $(GRAPH_AUT_INCLUDE_FLAGS) $(GRAPH_AUT_LIBS))
ifeq ($(PORTABLE),1)
ifneq ($(ALLOW_UNSAFE_PORTABLE_FLAGS),1)
PORTABLE_FORBIDDEN_FLAGS := $(shell bash scripts/find_machine_specific_flags.sh "$(PORTABLE_FLAG_INPUT)")
ifneq ($(strip $(PORTABLE_FORBIDDEN_FLAGS)),)
$(error PORTABLE=1 rejects machine-specific flags leaked through build variables: $(PORTABLE_FORBIDDEN_FLAGS); remove them or set ALLOW_UNSAFE_PORTABLE_FLAGS=1 for an explicitly unsafe diagnostic build)
endif
endif
endif
AUTOMORPHISM_NB_OBJ := $(NB_BUILD_DIR)/nb_automorphisms.o
AUTOMORPHISM_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/automorphism_core.o
GRAPH_BUILD_NB_OBJ := $(NB_BUILD_DIR)/nb_graph_build.o
GRAPH_AUT_NB_OBJ := $(NB_BUILD_DIR)/nb_graph_aut.o
GRAPH_PIPELINE_NB_OBJ := $(NB_BUILD_DIR)/nb_graph_pipeline.o
GRAPH_BUILD_CORE_OBJ := $(NB_BUILD_DIR)/graph_build_core.o
GRAPH_AUT_CORE_OBJ := $(NB_BUILD_DIR)/graph_aut_core.o
CSS_LOGICAL_COMM_NB_OBJ := $(NB_BUILD_DIR)/nb_css_logical_comm.o
CSS_LOGICAL_DIAG_NB_OBJ := $(NB_BUILD_DIR)/nb_css_logical_diag.o
CSS_LOGICAL_COMM_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/css_logical_comm_core.o
CSS_LOGICAL_DIAG_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/css_logical_diag_core.o
# The depth-one CLI is one translation unit; its object keeps a relink from recompiling it.
CSS_LOGICAL_DEPTH1_OBJ := $(CPP_CORE_BUILD_DIR)/css_logical_depth1.o
STERN_GE_LW_NB_OBJ := $(NB_BUILD_DIR)/nb_stern_ge_lw.o
BZ_LW_NB_OBJ := $(NB_BUILD_DIR)/nb_bz_lw.o
LOGICAL_GROUP_NB_OBJ := $(NB_BUILD_DIR)/nb_logical_group.o
STERN_GE_LW_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/stern_ge_lw_core.o
BZ_LW_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/bz_lw_core.o
WEIGHT_COUNT_CORE_OBJ := $(CPP_CORE_BUILD_DIR)/weight_count_core.o
# One string, the key of the native sources (src/autkit/_native_build_key.py), linked into every helper
# and extension. The package refuses to run one whose key differs from the sources beside it, so a
# checkout that moved on without `make` fails with that message, not with an old binary's behaviour.
NATIVE_BUILD_KEY_OBJ := $(CPP_CORE_BUILD_DIR)/native_build_key.o
NB_COMBINED_OBJ := $(NB_BUILD_DIR)/nb_combined.o
AUTOMORPHISM_NB_EXT := src/autkit/_automorphism_native$(PY_EXT_SUFFIX)
GRAPH_BUILD_NB_EXT := src/autkit/_graph_build_native$(PY_EXT_SUFFIX)
GRAPH_AUT_NB_EXT := src/autkit/_graph_aut_native$(PY_EXT_SUFFIX)
GRAPH_PIPELINE_NB_EXT := src/autkit/_graph_pipeline_native$(PY_EXT_SUFFIX)
CSS_LOGICAL_COMM_NB_EXT := src/autkit/_css_logical_comm_native$(PY_EXT_SUFFIX)
CSS_LOGICAL_DIAG_NB_EXT := src/autkit/_css_logical_diag_native$(PY_EXT_SUFFIX)
STERN_GE_LW_NB_EXT := src/autkit/_stern_ge_lw_native$(PY_EXT_SUFFIX)
BZ_LW_NB_EXT := src/autkit/_bz_lw_native$(PY_EXT_SUFFIX)
LOGICAL_GROUP_NB_EXT := src/autkit/_logical_group_native$(PY_EXT_SUFFIX)

AUTOMORPHISMS_BIN := $(BIN_DIR)/automorphisms
GRAPH_AUT_BIN := $(BIN_DIR)/graph_aut
CSS_LOGICAL_DIAG_BIN := $(BIN_DIR)/css_logical_diag
CSS_LOGICAL_DEPTH1_BIN := $(BIN_DIR)/css_logical_depth1
CSS_LOGICAL_COMM_BIN := $(BIN_DIR)/css_logical_comm
STERN_GE_LW_BIN := $(BIN_DIR)/stern_low_weight
CANONICAL_NATIVE_BINS := $(AUTOMORPHISMS_BIN) \
	$(GRAPH_AUT_BIN) $(CSS_LOGICAL_DIAG_BIN) \
	$(CSS_LOGICAL_DEPTH1_BIN) $(CSS_LOGICAL_COMM_BIN) $(STERN_GE_LW_BIN)

# Link into a same-directory temporary and publish with one rename.  Forced
# relinks must never truncate a previously working CLI/DSO if the linker is
# killed or fails; the EXIT trap also prevents abandoned temporary artifacts.
define ATOMIC_LINK
@set -eu; \
	tmp="$$(mktemp "$@.tmp.XXXXXX")"; \
	cleanup() { rm -f "$$tmp"; }; \
	trap 'cleanup' 0; \
	trap 'exit 128' 1 2 15; \
	$(1) -o "$$tmp"; \
	chmod 0755 "$$tmp"; \
	mv -f "$$tmp" "$@"; \
	trap - 0 1 2 15
endef

NAUTY_DEV_ARTIFACTS := $(NAUTY_PREFIX)/include/nauty.h \
	$(NAUTY_PREFIX)/include/nausparse.h $(NAUTY_PREFIX)/include/traces.h \
	$(NAUTY_PREFIX)/lib/libnautyS.a
NAUTY_DEV_ARTIFACTS_AVAILABLE := $(if $(filter 4,$(words $(wildcard $(NAUTY_DEV_ARTIFACTS)))),1,0)
BASE_NATIVE_EXTENSION_TARGETS := $(AUTOMORPHISM_NB_EXT) $(GRAPH_BUILD_NB_EXT) \
	$(CSS_LOGICAL_COMM_NB_EXT) $(CSS_LOGICAL_DIAG_NB_EXT) $(STERN_GE_LW_NB_EXT) $(BZ_LW_NB_EXT) \
	$(LOGICAL_GROUP_NB_EXT)
GRAPH_NATIVE_EXTENSION_TARGETS := $(GRAPH_AUT_NB_EXT) $(GRAPH_PIPELINE_NB_EXT)
PYTHON_NATIVE_ARTIFACT_TARGETS :=
ifeq ($(NB_AVAILABLE),1)
PYTHON_NATIVE_ARTIFACT_TARGETS += $(BASE_NATIVE_EXTENSION_TARGETS)
ifeq ($(NAUTY_DEV_ARTIFACTS_AVAILABLE),1)
PYTHON_NATIVE_ARTIFACT_TARGETS += $(GRAPH_NATIVE_EXTENSION_TARGETS)
endif
endif

.PHONY: install docs lint require-nauty-artifacts require-nanobind build verify-nauty-artifacts build-automorphisms build-graph-aut build-css-logical-diag build-css-logical-depth1 build-css-logical-comm build-stern-ge-lw build-python-native bootstrap build-leon build-sanitized-cpp-tests sanitize-cpp-tests sanitize tsan clean-sanitize \
        test test-fast test-medium test-slow test-ci test-all clean FORCE_NB_LINK FORCE_BUILD_INPUT_STAMP FORCE_NATIVE_LINK

# The full build never drops the graph components silently.
require-nauty-artifacts:
ifeq ($(NAUTY_DEV_ARTIFACTS_AVAILABLE),0)
	@echo "error: nauty dev artifacts not found under $(NAUTY_PREFIX); run ./scripts/build_nauty.sh --mode auto (or plain make)." >&2
	@exit 1
else
	@:
endif

build: require-nauty-artifacts build-automorphisms build-graph-aut build-css-logical-diag build-css-logical-depth1 build-css-logical-comm build-python-native

# Test tiers (markers in pyproject.toml; tests/README.md has the table).
# `pytest` alone runs the fast tier; `-m ""` selects every tier.
PYTEST_ARGS ?=
test:
	$(PYTHON) -m pytest -q $(PYTEST_ARGS)

# Parallel fast tier when pytest-xdist is installed; wall-clock timer cells run isolated afterwards.
test-fast:
ifneq ($(strip $(PYTEST_ARGS)),)
ifneq ($(strip $(foreach arg,$(filter-out -%,$(PYTEST_ARGS)),$(if $(or $(filter %.py,$(arg)),$(findstring tests/,$(arg)),$(findstring benchmarking/,$(arg))),$(arg),))),)
	@if $(PYTHON) -c "import xdist" >/dev/null 2>&1; then \
		$(PYTHON) -m pytest -q -n auto --dist loadfile $(PYTEST_ARGS); \
	else \
		$(PYTHON) -m pytest -q $(PYTEST_ARGS); \
	fi
else
	@if $(PYTHON) -c "import xdist" >/dev/null 2>&1; then \
		$(PYTHON) -m pytest -q -n auto --dist loadfile --ignore=tests/runtime/test_timers_win.py $(PYTEST_ARGS) && \
		{ $(PYTHON) -m pytest -q tests/runtime/test_timers_win.py $(PYTEST_ARGS); rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 5 ]; }; \
	else \
		$(PYTHON) -m pytest -q $(PYTEST_ARGS); \
	fi
endif
else
	@if $(PYTHON) -c "import xdist" >/dev/null 2>&1; then \
		$(PYTHON) -m pytest -q -n auto --dist loadfile --ignore=tests/runtime/test_timers_win.py && \
		{ $(PYTHON) -m pytest -q tests/runtime/test_timers_win.py; rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 5 ]; }; \
	else \
		$(PYTHON) -m pytest -q; \
	fi
endif

test-medium:
	$(PYTHON) -m pytest -q -m medium $(PYTEST_ARGS)

test-slow:
	$(PYTHON) -m pytest -q -m slow $(PYTEST_ARGS)

# CI gate: fast and medium tiers.
test-ci:
	$(PYTHON) -m pytest -q -m "not slow" tests benchmarking/tests $(PYTEST_ARGS)

test-all:
	$(PYTHON) -m pytest -q -m "" tests benchmarking/tests $(PYTEST_ARGS)

.PHONY: check-types
check-types:
	$(PYTHON) -m mypy --strict --follow-imports=silent \
		src/autkit/__init__.py \
		src/autkit/advanced.py \
		src/autkit/types.py \
		src/autkit/api.py \
		src/autkit/automorphism/automorphism_finder.py \
		src/autkit/automorphism/aut_maps.py \
		src/autkit/quantum/circuits.py \
		src/autkit/quantum/cycle_input.py \
		src/autkit/quantum/code_isomorphism.py \
		src/autkit/quantum/dem_detectors.py \
		src/autkit/quantum/dem_isomorphism.py \
		src/autkit/quantum/_circuit_classes.py \
		src/autkit/logical/group.py \
		src/autkit/logical/automorphisms.py \
		src/autkit/logical/gates.py \
		src/autkit/logical/membership.py \
		src/autkit/_code_spec.py \
		src/autkit/_facade_options.py \
		src/autkit/automorphism/plan.py \
		src/autkit/automorphism/_value_contract.py \
		src/autkit/automorphism/result.py \
		src/autkit/automorphism/permutation_validation.py \
		src/autkit/_finder/group_intersection.py \
		src/autkit/_hashing.py \
		src/autkit/_native_build_key.py \
		src/autkit/runtime/native_build.py \
		src/autkit/_linalg/packing.py \
		src/autkit/_linalg/gf2_rref.py \
		src/autkit/_linalg/gf2_factor.py \
		src/autkit/_linalg/gf2_solve.py \
		src/autkit/matrix_io.py \
		src/autkit/quantum/css_code.py \
		src/autkit/quantum/css_actions.py \
		src/autkit/quantum/distance.py \
		src/autkit/quantum/dem_matrices.py

build-automorphisms: $(AUTOMORPHISMS_BIN)

ifeq ($(NAUTY_DEV_ARTIFACTS_AVAILABLE),1)
build-graph-aut: $(GRAPH_AUT_BIN)
	@:
else
build-graph-aut:
	@echo "Skipping $(GRAPH_AUT_BIN): nauty dev artifacts not found."
	@echo "Run ./scripts/build_nauty.sh --mode auto, or override NAUTY_PREFIX."
endif

verify-nauty-artifacts:
	@PREFIX="$(NAUTY_PREFIX)" NAUTY_WORDSIZE="$(NAUTY_WORDSIZE)" \
		./scripts/build_nauty.sh --check-link-compatible \
		$(if $(filter 1,$(PORTABLE)),--portable,--native)


build-css-logical-diag: $(CSS_LOGICAL_DIAG_BIN)

build-css-logical-depth1: $(CSS_LOGICAL_DEPTH1_BIN)

build-css-logical-comm: $(CSS_LOGICAL_COMM_BIN)

build-stern-ge-lw: $(STERN_GE_LW_BIN)


# Keep every graph artifact in this outer DAG: recursive makes cannot share
# target ownership and would race while compiling GRAPH_AUT_CORE_OBJ.
require-nanobind:
ifeq ($(NB_AVAILABLE),0)
	@echo "error: nanobind is not importable from $(PYTHON); install the development environment with" >&2
	@echo "  python -m pip install -e '.[dev]'   (or rebuild with python -m pip install -e .)" >&2
	@exit 1
endif
	@$(PYTHON) -c 'import os, sys, sysconfig; d = sysconfig.get_paths()["include"]; sys.exit(0 if os.path.isfile(os.path.join(d, "Python.h")) else 1)' || { \
	  echo "error: $(PYTHON) has no development headers (Python.h), which the extensions need." >&2; \
	  echo "  Use a Python that ships them, for example one managed by uv (no admin rights needed):" >&2; \
	  echo "    uv venv --managed-python --python 3.12 .venv && . .venv/bin/activate && uv pip install -e '.[dev]'" >&2; \
	  echo "  or install your distribution's python3-dev package." >&2; \
	  exit 1; }

build-python-native: require-nanobind $(AUTOMORPHISM_CORE_OBJ) $(GRAPH_BUILD_CORE_OBJ) $(CSS_LOGICAL_COMM_CORE_OBJ) $(CSS_LOGICAL_DIAG_CORE_OBJ) $(STERN_GE_LW_CORE_OBJ) $(BZ_LW_CORE_OBJ) $(WEIGHT_COUNT_CORE_OBJ) $(PYTHON_NATIVE_ARTIFACT_TARGETS)
	@echo "[autkit] extensions built for $(PYTHON) (*$(PY_EXT_SUFFIX))"
ifeq ($(NAUTY_DEV_ARTIFACTS_AVAILABLE),0)
	@echo "Skipping $(GRAPH_AUT_NB_EXT) and $(GRAPH_PIPELINE_NB_EXT): nauty dev artifacts not found."
	@echo "Run ./scripts/build_nauty.sh --mode auto, or override NAUTY_PREFIX."
else
	@:
endif

bootstrap:
	@echo "[autkit] building for $(PYTHON), chosen by $(PYTHON_CHOSEN_BY)"
	PYTHONPATH=src $(PYTHON) -m autkit.console.bootstrap --root . --profile "$(PROFILE)" \
		$(if $(filter 1,$(PORTABLE)),--portable,) \
		$(if $(filter 1,$(OPENMP)),--openmp,--no-openmp)

install:
	$(PYTHON) -m pip install -e .

# Regenerate the generated docs (docs/api.md, docs/cli.md, docs/low_weight_params.md)
# and the C++ default headers from the code.
docs:
	PYTHONPATH=src $(PYTHON) tools/generate_api_reference.py
	PYTHONPATH=src $(PYTHON) tools/generate_cli_reference.py
	PYTHONPATH=src $(PYTHON) tools/generate_low_weight_defaults.py --target parameter-doc --output docs/low_weight_params.md
	PYTHONPATH=src $(PYTHON) tools/generate_low_weight_defaults.py --target random-ge-header --output src/cpp/core/low_weight/random_ge_defaults.hpp
	PYTHONPATH=src $(PYTHON) tools/generate_low_weight_defaults.py --target stern-header --output src/cpp/core/low_weight/stern_defaults.hpp

# One lint gate: ruff (rule set in pyproject.toml), ruff format, and the
# curated clang-tidy/cppcheck pass over src/cpp (src/cpp/.clang-tidy).
lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	PYTHON=$(PYTHON) bash scripts/lint_cpp.sh

# Leon desauto with the `large` profile (-O3, NDEBUG, host tuning, base size
# 128); `LEON_BUILD_PROFILE=safe ./scripts/build_leon.sh` builds the -O2
# diagnostic variant with assertions.
# The smoke check runs under $(PYTHON); a parent `-jN` (GNU make >= 4.2) or
# LEON_BUILD_JOBS bounds the Leon build's jobs.
build-leon:
	$(LEON_PORTABLE_ENV) LEON_BUILD_PROFILE=large PYTHON="$(PYTHON)" ./scripts/build_leon.sh

FORCE_NB_LINK:

$(AUTOMORPHISMS_BIN): src/cpp/cli/automorphisms_main.cpp $(AUTOMORPHISM_CORE_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(AUTOMORPHISM_CORE_OBJ) $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(LDLIBS))

$(GRAPH_AUT_BIN): src/cpp/cli/graph_aut_main.cpp $(GRAPH_AUT_CORE_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DWORDSIZE=$(NAUTY_WORDSIZE) $(GRAPH_AUT_INCLUDE_FLAGS) $< $(GRAPH_AUT_CORE_OBJ) $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(GRAPH_AUT_LIBS) $(LDLIBS))

$(CSS_LOGICAL_DIAG_BIN): src/cpp/cli/css_logical_diag_main.cpp $(CSS_LOGICAL_DIAG_CORE_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(CSS_LOGICAL_DIAG_CORE_OBJ) $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(LDLIBS))

$(CSS_LOGICAL_DEPTH1_BIN): $(CSS_LOGICAL_DEPTH1_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(LDLIBS))

$(CSS_LOGICAL_COMM_BIN): src/cpp/cli/css_logical_comm_main.cpp $(CSS_LOGICAL_COMM_CORE_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(CSS_LOGICAL_COMM_CORE_OBJ) $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(LDLIBS))

$(STERN_GE_LW_BIN): src/cpp/cli/stern_low_weight_main.cpp $(STERN_GE_LW_CORE_OBJ)
	mkdir -p $(BIN_DIR)
	$(call ATOMIC_LINK,$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(STERN_GE_LW_CORE_OBJ) $(NATIVE_BUILD_KEY_OBJ) $(LDFLAGS) $(LDLIBS))

# Canonical CLI paths are shared by portable/native and OpenMP variants. A
# path linked for another variant can be newer than the object for the
# selected variant, so every explicitly requested canonical binary must relink.
FORCE_NATIVE_LINK:

$(CANONICAL_NATIVE_BINS): FORCE_NATIVE_LINK $(CPP_BUILD_INPUT_STAMP) $(NATIVE_BUILD_KEY_OBJ)

$(NB_BUILD_DIR):
	mkdir -p $(NB_BUILD_DIR)

$(CPP_CORE_BUILD_DIR):
	mkdir -p $(CPP_CORE_BUILD_DIR)

FORCE_BUILD_INPUT_STAMP:

$(CPP_BUILD_INPUT_STAMP): FORCE_BUILD_INPUT_STAMP | $(CPP_CORE_BUILD_DIR)
	@CXX_VALUE="$(CXX)" \
	 CPPFLAGS_VALUE="$(CPPFLAGS)" \
	 BASE_CXXFLAGS_VALUE="$(BASE_CXXFLAGS)" \
	 ARCH_CXXFLAGS_VALUE="$(ARCH_CXXFLAGS)" \
	 CXXFLAGS_VALUE="$(CXXFLAGS)" \
	 PRODUCTION_CXXFLAGS_VALUE="$(PRODUCTION_CXXFLAGS)" \
	 LDFLAGS_VALUE="$(LDFLAGS)" LDLIBS_VALUE="$(LDLIBS)" \
	 PORTABLE_VALUE="$(PORTABLE)" OPENMP_VALUE="$(OPENMP)" \
	 AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD="$(COARSE_MAKE_TIMESTAMP_GUARD)" \
	 bash scripts/write_build_flags_stamp.sh "$@"

$(NB_BUILD_INPUT_STAMP): FORCE_BUILD_INPUT_STAMP | $(NB_BUILD_DIR)
	@CXX_VALUE="$(CXX)" \
	 CPPFLAGS_VALUE="$(CPPFLAGS)" \
	 BASE_CXXFLAGS_VALUE="$(BASE_CXXFLAGS)" \
	 ARCH_CXXFLAGS_VALUE="$(ARCH_CXXFLAGS)" \
	 CXXFLAGS_VALUE="$(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS)" \
	 PRODUCTION_CXXFLAGS_VALUE="$(PRODUCTION_CXXFLAGS)" \
	 LDFLAGS_VALUE="$(PY_LDSHARED_FLAGS) $(LDFLAGS)" LDLIBS_VALUE="$(LDLIBS)" \
	 PORTABLE_VALUE="$(PORTABLE)" OPENMP_VALUE="$(OPENMP)" \
	 AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD="$(COARSE_MAKE_TIMESTAMP_GUARD)" \
	 bash scripts/write_build_flags_stamp.sh "$@"

$(GRAPH_NB_BUILD_INPUT_STAMP): FORCE_BUILD_INPUT_STAMP | $(NB_BUILD_DIR)
	@CXX_VALUE="$(CXX)" \
	 CPPFLAGS_VALUE="$(CPPFLAGS)" \
	 BASE_CXXFLAGS_VALUE="$(BASE_CXXFLAGS)" \
	 ARCH_CXXFLAGS_VALUE="$(ARCH_CXXFLAGS)" \
	 CXXFLAGS_VALUE="$(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(GRAPH_AUT_INCLUDE_FLAGS)" \
	 PRODUCTION_CXXFLAGS_VALUE="$(PRODUCTION_CXXFLAGS)" \
	 LDFLAGS_VALUE="$(PY_LDSHARED_FLAGS) $(LDFLAGS)" LDLIBS_VALUE="$(GRAPH_AUT_LIBS) $(LDLIBS)" \
	 PORTABLE_VALUE="$(PORTABLE)" OPENMP_VALUE="$(OPENMP)" \
	 EXTRA_IDENTITY_VALUE="nauty_wordsize=$(NAUTY_WORDSIZE) graph_include=$(GRAPH_AUT_INCLUDE_FLAGS) graph_libs=$(GRAPH_AUT_LIBS)" \
	 AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD="$(COARSE_MAKE_TIMESTAMP_GUARD)" \
	 bash scripts/write_build_flags_stamp.sh "$@"

# Compiled on every make: the sources decide the key, and hashing them costs less than tracking them.
$(NATIVE_BUILD_KEY_OBJ): FORCE_BUILD_INPUT_STAMP $(CPP_BUILD_INPUT_STAMP) | $(CPP_CORE_BUILD_DIR)
	@set -eu; \
		marker="$$($(PYTHON) src/autkit/_native_build_key.py --marker-source .)"; \
		printf '%s\n' "$$marker" | $(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -x c++ -c - -o $@

$(AUTOMORPHISM_CORE_OBJ): src/cpp/core/desauto/automorphisms.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_COMM_CORE_OBJ): src/cpp/core/css_logical/css_logical_comm.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_DIAG_CORE_OBJ): src/cpp/core/css_logical/css_logical_diag.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(STERN_GE_LW_CORE_OBJ): src/cpp/core/low_weight/stern_low_weight.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(BZ_LW_CORE_OBJ): src/cpp/core/low_weight/bz_low_weight.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(WEIGHT_COUNT_CORE_OBJ): src/cpp/core/low_weight/weight_count.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_DEPTH1_OBJ): src/cpp/cli/css_logical_depth1.cpp | $(CPP_CORE_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# --- Sanitizer build variant: the standalone C++ harnesses in
# src/cpp/tests, with the automorphisms and css_logical_comm cores they
# link, and the threaded depth-one search CLI on a fixed input. LW_SANITIZE selects the sanitizer combination -- asan
# (AddressSanitizer + UndefinedBehaviorSanitizer, the default) or tsan
# (ThreadSanitizer, incompatible with asan so it needs its own build).
# Applied ONLY here, never to the default optimized build.
# Mirrors scripts/build_leon.sh's LEON_SANITIZE convention.
LW_SANITIZE ?= asan
ifeq ($(LW_SANITIZE),asan)
  LW_SANITIZE_CXXFLAGS := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
  LW_SANITIZE_LDFLAGS := -fsanitize=address,undefined
else ifeq ($(LW_SANITIZE),tsan)
  LW_SANITIZE_CXXFLAGS := -O1 -g -fsanitize=thread -fno-omit-frame-pointer
  LW_SANITIZE_LDFLAGS := -fsanitize=thread
else ifeq ($(LW_SANITIZE),valgrind)
  # Uninstrumented debug build for valgrind memcheck (Linux CI).
  LW_SANITIZE_CXXFLAGS := -O1 -g -fno-omit-frame-pointer
  LW_SANITIZE_LDFLAGS :=
else
  $(error unknown LW_SANITIZE='$(LW_SANITIZE)' (expected: asan, tsan or valgrind))
endif
# GCC TSan needs a fixed shadow-memory range.  Some WSL kernels randomize a
# PIE into that range and abort before main with "unexpected memory mapping".
# Use a fixed process layout only when the local kernel permits it; ordinary
# Linux/macOS runners without a usable setarch continue to execute directly.
LW_SANITIZE_RUN_PREFIX :=
# ASan's fake stack (its stack-use-after-return check) does not keep the 64-byte
# stack alignment that AVX-512 code relies on, so ASan runs go without it.
ifeq ($(LW_SANITIZE),asan)
  LW_SANITIZE_RUN_PREFIX := env ASAN_OPTIONS=detect_stack_use_after_return=0$${ASAN_OPTIONS:+:$$ASAN_OPTIONS}
endif
ifeq ($(LW_SANITIZE),tsan)
  LW_SANITIZE_RUN_PREFIX := $(shell if command -v setarch >/dev/null 2>&1 && setarch "$$(uname -m)" -R true >/dev/null 2>&1; then printf 'setarch %s -R' "$$(uname -m)"; fi)
endif
# SANITIZE_EXEC wraps every harness run in `sanitize-cpp-tests`.
SANITIZE_EXEC := $(LW_SANITIZE_RUN_PREFIX)
SANITIZE_SIMD_ARCH_CXXFLAGS := $(NATIVE_ARCH_CXXFLAGS)
ifeq ($(LW_SANITIZE),valgrind)
  SANITIZE_EXEC := valgrind --tool=memcheck --error-exitcode=1 --leak-check=full \
	--errors-for-leak-kinds=definite --track-origins=yes --quiet
  # Valgrind emulates AVX2 but not AVX-512: cap the explicit-SIMD harness at v3.
  SANITIZE_SIMD_ARCH_CXXFLAGS := $(if $(filter x86_64 amd64,$(shell uname -m)),-march=x86-64-v3,)
endif
# -O1 trades optimization for sanitizer accuracy and reasonable runtime.
# Sanitizer builds use a closed, fixed flag policy: user compile/link channels
# are intentionally not inherited because they may legally contain host ISA
# selectors for the ordinary PORTABLE=0 release build.
# Every sanitized artifact lives under build/$(LW_SANITIZE)/ so it can never
# replace a release binary or extension.
SANITIZE_DIR := build/$(LW_SANITIZE)
LW_SANITIZE_BUILD_DIR := $(SANITIZE_DIR)/obj
SANITIZE_BIN_DIR := $(SANITIZE_DIR)/bin
LW_SANITIZE_BUILD_INPUT_STAMP := $(LW_SANITIZE_BUILD_DIR)/.build-inputs
LW_SANITIZE_OPENMP_BUILD_INPUT_STAMP := $(LW_SANITIZE_BUILD_DIR)/.openmp-build-inputs
LW_SANITIZE_BASE_CXXFLAGS := -std=c++17 -pthread
LW_SANITIZE_COMMON_CXXFLAGS := $(LW_SANITIZE_BASE_CXXFLAGS) $(CPP_TREE_INCLUDE_FLAGS) $(LW_SANITIZE_CXXFLAGS)
RANDOM_GE_SANITIZE_CORE_OBJ := $(LW_SANITIZE_BUILD_DIR)/automorphism_core.o
CSS_LOGICAL_COMM_SANITIZE_CORE_OBJ := $(LW_SANITIZE_BUILD_DIR)/css_logical_comm_core.o
CSS_LOGICAL_MODULAR_ARITHMETIC_TEST_BIN := $(SANITIZE_BIN_DIR)/css_logical_modular_arithmetic
NATIVE_BINARY_IO_TEST_BIN := $(SANITIZE_BIN_DIR)/native_binary_io
WORKER_POOL_STRESS_BIN := $(SANITIZE_BIN_DIR)/worker_pool_stress
STERN_WORKER_ADAPTER_BIN := $(SANITIZE_BIN_DIR)/stern_worker_adapter
STERN_ROUNDS_FAULTS_BIN := $(SANITIZE_BIN_DIR)/stern_rounds_faults
RANDOM_GE_PARALLEL_STRESS_BIN := $(SANITIZE_BIN_DIR)/random_ge_parallel_stress
PACKED_SIMD_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/packed_simd
PACKED_SIMD_SCALAR_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/packed_simd_scalar
PARALLEL_EXCEPTION_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/parallel_exception
RANK_FRONTIER_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/random_ge_rank_frontier
ROW_STORE_ALLOCATOR_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/row_store_allocator
RANDOM_GE_MATERIALIZATION_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/random_ge_materialization
CSS_LOGICAL_WORD_HOWELL_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/css_logical_word_howell
LOGICAL_GROUP_EXTEND_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/logical_group_extend
IN_PROCESS_DESAUTO_BUDGET_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/in_process_desauto_budget
BZ_COUNT_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/bz_count
CC_WALK_LAYOUT_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/cc_walk_layout
RANDOM_GE_PAIR_SCAN_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/random_ge_pair_scan
GRAPH_SEARCH_DEADLINE_SANITIZE_BIN := $(SANITIZE_BIN_DIR)/graph_search_deadline
BZ_SANITIZE_OBJ := $(LW_SANITIZE_BUILD_DIR)/bz_low_weight.o
WEIGHT_COUNT_SANITIZE_OBJ := $(LW_SANITIZE_BUILD_DIR)/weight_count.o
# The materialization harness drives OpenMP teams. The OpenMP runtime is not
# TSan-instrumented, so it runs under ASan+UBSan and valgrind only.
SANITIZE_OPENMP_TEST_BINS :=
ifeq ($(OPENMP),1)
  ifneq ($(LW_SANITIZE),tsan)
    SANITIZE_OPENMP_TEST_BINS := $(RANDOM_GE_MATERIALIZATION_SANITIZE_BIN)
  endif
endif
SANITIZE_CPP_TEST_BINS := $(WORKER_POOL_STRESS_BIN) $(STERN_WORKER_ADAPTER_BIN) $(STERN_ROUNDS_FAULTS_BIN) \
	$(RANDOM_GE_PARALLEL_STRESS_BIN) $(CSS_LOGICAL_MODULAR_ARITHMETIC_TEST_BIN) \
	$(NATIVE_BINARY_IO_TEST_BIN) $(PACKED_SIMD_SANITIZE_BIN) $(PACKED_SIMD_SCALAR_SANITIZE_BIN) \
	$(PARALLEL_EXCEPTION_SANITIZE_BIN) $(RANK_FRONTIER_SANITIZE_BIN) $(ROW_STORE_ALLOCATOR_SANITIZE_BIN) \
	$(CSS_LOGICAL_WORD_HOWELL_SANITIZE_BIN) \
	$(LOGICAL_GROUP_EXTEND_SANITIZE_BIN) $(IN_PROCESS_DESAUTO_BUDGET_SANITIZE_BIN) \
	$(BZ_COUNT_SANITIZE_BIN) $(CC_WALK_LAYOUT_SANITIZE_BIN) $(RANDOM_GE_PAIR_SCAN_SANITIZE_BIN) \
	$(GRAPH_SEARCH_DEADLINE_SANITIZE_BIN) $(SANITIZE_OPENMP_TEST_BINS)
RANDOM_GE_STRESS_REPETITIONS ?= 2
RANDOM_GE_STRESS_TRIALS ?= 64

$(LW_SANITIZE_BUILD_DIR):
	mkdir -p $(LW_SANITIZE_BUILD_DIR)

$(LW_SANITIZE_BUILD_INPUT_STAMP): FORCE_BUILD_INPUT_STAMP | $(LW_SANITIZE_BUILD_DIR)
	@CXX_VALUE="$(CXX)" \
	 CPPFLAGS_VALUE= \
	 BASE_CXXFLAGS_VALUE="$(LW_SANITIZE_BASE_CXXFLAGS)" ARCH_CXXFLAGS_VALUE="" \
	 CXXFLAGS_VALUE="$(LW_SANITIZE_COMMON_CXXFLAGS)" \
	 PRODUCTION_CXXFLAGS_VALUE="" \
	 LDFLAGS_VALUE="$(LW_SANITIZE_LDFLAGS)" LDLIBS_VALUE= \
	 PORTABLE_VALUE="1" OPENMP_VALUE="0" \
	 EXTRA_IDENTITY_VALUE="lw_sanitize=$(LW_SANITIZE)" \
	 AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD="$(COARSE_MAKE_TIMESTAMP_GUARD)" \
	 bash scripts/write_build_flags_stamp.sh "$@"

# The OpenMP harnesses also compile and link with the OpenMP settings.
$(LW_SANITIZE_OPENMP_BUILD_INPUT_STAMP): FORCE_BUILD_INPUT_STAMP | $(LW_SANITIZE_BUILD_DIR)
	@CXX_VALUE="$(CXX)" \
	 CPPFLAGS_VALUE= \
	 BASE_CXXFLAGS_VALUE="$(LW_SANITIZE_BASE_CXXFLAGS)" ARCH_CXXFLAGS_VALUE="" \
	 CXXFLAGS_VALUE="$(LW_SANITIZE_COMMON_CXXFLAGS) $(OPENMP_CXXFLAGS)" \
	 PRODUCTION_CXXFLAGS_VALUE="" \
	 LDFLAGS_VALUE="$(LW_SANITIZE_LDFLAGS) $(OPENMP_LDFLAGS)" LDLIBS_VALUE="$(OPENMP_LDLIBS)" \
	 PORTABLE_VALUE="1" OPENMP_VALUE="$(OPENMP)" \
	 EXTRA_IDENTITY_VALUE="lw_sanitize=$(LW_SANITIZE)" \
	 AUTKIT_COARSE_MAKE_TIMESTAMP_GUARD="$(COARSE_MAKE_TIMESTAMP_GUARD)" \
	 bash scripts/write_build_flags_stamp.sh "$@"

$(RANDOM_GE_SANITIZE_CORE_OBJ): src/cpp/core/desauto/automorphisms.cpp | $(LW_SANITIZE_BUILD_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) -fPIC $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_COMM_SANITIZE_CORE_OBJ): src/cpp/core/css_logical/css_logical_comm.cpp | $(LW_SANITIZE_BUILD_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) -fPIC $(DEPFLAGS) -c $< -o $@

$(BZ_SANITIZE_OBJ): src/cpp/core/low_weight/bz_low_weight.cpp | $(LW_SANITIZE_BUILD_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(WEIGHT_COUNT_SANITIZE_OBJ): src/cpp/core/low_weight/weight_count.cpp | $(LW_SANITIZE_BUILD_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# Random-GE's pair pass against brute force, on the host ISA so its explicit NEON blocks run.
$(RANDOM_GE_PAIR_SCAN_SANITIZE_BIN): src/cpp/tests/random_ge_pair_scan_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $(SANITIZE_SIMD_ARCH_CXXFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

# Threaded BZ (plain, with images, tiny budgets and timeouts) and the threaded weight-count walk.
$(BZ_COUNT_SANITIZE_BIN): src/cpp/tests/bz_count_sanitize_main.cpp $(BZ_SANITIZE_OBJ) $(WEIGHT_COUNT_SANITIZE_OBJ)
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(BZ_SANITIZE_OBJ) $(WEIGHT_COUNT_SANITIZE_OBJ) \
		$(LW_SANITIZE_LDFLAGS) -o $@

$(WORKER_POOL_STRESS_BIN): src/cpp/tests/worker_pool_stress_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(STERN_WORKER_ADAPTER_BIN): src/cpp/tests/stern_worker_adapter_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(STERN_ROUNDS_FAULTS_BIN): src/cpp/tests/stern_rounds_faults_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(RANDOM_GE_PARALLEL_STRESS_BIN): src/cpp/tests/random_ge_parallel_stress_main.cpp $(RANDOM_GE_SANITIZE_CORE_OBJ)
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(RANDOM_GE_SANITIZE_CORE_OBJ) $(LW_SANITIZE_LDFLAGS) -o $@

$(CSS_LOGICAL_MODULAR_ARITHMETIC_TEST_BIN): src/cpp/tests/css_logical_modular_arithmetic_main.cpp $(CSS_LOGICAL_COMM_SANITIZE_CORE_OBJ)
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(CSS_LOGICAL_COMM_SANITIZE_CORE_OBJ) $(LW_SANITIZE_LDFLAGS) -o $@

$(NATIVE_BINARY_IO_TEST_BIN): src/cpp/tests/binary_io_validation_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

# Host ISA on purpose here: the explicit NEON/dotprod/AVX2/AVX-512 kernels are
# what this harness checks against the per-bit reference.
$(PACKED_SIMD_SANITIZE_BIN): src/cpp/tests/packed_simd_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $(SANITIZE_SIMD_ARCH_CXXFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(PACKED_SIMD_SCALAR_SANITIZE_BIN): src/cpp/tests/packed_simd_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) -DAUTKIT_DISABLE_EXPLICIT_SIMD=1 $< $(LW_SANITIZE_LDFLAGS) -o $@

$(PARALLEL_EXCEPTION_SANITIZE_BIN): src/cpp/tests/parallel_exception_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(RANK_FRONTIER_SANITIZE_BIN): src/cpp/tests/random_ge_rank_frontier_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(ROW_STORE_ALLOCATOR_SANITIZE_BIN): src/cpp/tests/row_store_allocator_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(CSS_LOGICAL_WORD_HOWELL_SANITIZE_BIN): src/cpp/tests/css_logical_word_howell_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(LOGICAL_GROUP_EXTEND_SANITIZE_BIN): src/cpp/tests/logical_group_extend_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(IN_PROCESS_DESAUTO_BUDGET_SANITIZE_BIN): src/cpp/tests/in_process_desauto_budget_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

# Stage the bundled dependency when building the deadline harness on a clean checkout.
$(NAUTY_PREFIX)/lib/libnautyS.a:
	NAUTY_WORDSIZE="$(NAUTY_WORDSIZE)" ./scripts/build_nauty.sh --mode auto --portable --prefix "$(abspath $(NAUTY_PREFIX))"

# The graph search and its kill timer, with the release nauty library (uninstrumented).
# Two sources make one binary, which a single dependency file cannot describe: the headers are named instead.
$(GRAPH_SEARCH_DEADLINE_SANITIZE_BIN): src/cpp/tests/graph_search_deadline_main.cpp src/cpp/core/graph/graph_aut.cpp \
		src/cpp/core/graph/graph_native_types.hpp src/cpp/core/algebra/deadline_clock.hpp $(filter %.a,$(GRAPH_AUT_LIBS))
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) -DDEADLINE_TEST_SLACK_SEC=$(if $(filter valgrind,$(LW_SANITIZE)),15,1) \
		-DWORDSIZE=$(NAUTY_WORDSIZE) $(GRAPH_AUT_INCLUDE_FLAGS) \
		$(filter %.cpp,$^) $(LW_SANITIZE_LDFLAGS) $(GRAPH_AUT_LIBS) -o $@

$(CC_WALK_LAYOUT_SANITIZE_BIN): src/cpp/tests/cc_walk_layout_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) -o $@

$(RANDOM_GE_MATERIALIZATION_SANITIZE_BIN): src/cpp/tests/random_ge_materialization_main.cpp
	mkdir -p $(SANITIZE_BIN_DIR)
	$(CXX) $(LW_SANITIZE_COMMON_CXXFLAGS) $(OPENMP_CXXFLAGS) $(BIN_DEPFLAGS) $< $(LW_SANITIZE_LDFLAGS) \
		$(OPENMP_LDFLAGS) $(OPENMP_LDLIBS) -o $@

# One recipe line per harness, so make reports and stops at the failing one.
define run_sanitized_harness
$(SANITIZE_EXEC) ./$(1)

endef

build-sanitized-cpp-tests: $(SANITIZE_CPP_TEST_BINS)

# Every standalone C++ harness under the selected sanitizer (small inputs).
sanitize-cpp-tests: build-sanitized-cpp-tests
	$(SANITIZE_EXEC) ./$(WORKER_POOL_STRESS_BIN)
	$(SANITIZE_EXEC) ./$(STERN_WORKER_ADAPTER_BIN)
	$(SANITIZE_EXEC) ./$(STERN_ROUNDS_FAULTS_BIN)
	$(SANITIZE_EXEC) ./$(RANDOM_GE_PARALLEL_STRESS_BIN) --repetitions $(RANDOM_GE_STRESS_REPETITIONS) --trials $(RANDOM_GE_STRESS_TRIALS)
	AUTKIT_RANDOM_GE_PAIR_SCAN=1 $(SANITIZE_EXEC) ./$(RANDOM_GE_PARALLEL_STRESS_BIN) --repetitions $(RANDOM_GE_STRESS_REPETITIONS) --trials $(RANDOM_GE_STRESS_TRIALS)
	$(SANITIZE_EXEC) ./$(CSS_LOGICAL_MODULAR_ARITHMETIC_TEST_BIN)
	$(SANITIZE_EXEC) ./$(NATIVE_BINARY_IO_TEST_BIN)
	$(SANITIZE_EXEC) ./$(PACKED_SIMD_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(PACKED_SIMD_SCALAR_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(PARALLEL_EXCEPTION_SANITIZE_BIN)
	printf '4 2 0 3 1 2 4\n4 4 1 5 1 3 5 7 15\n8 4 1 6 3 5 9 17 33 255\n' | $(SANITIZE_EXEC) ./$(RANK_FRONTIER_SANITIZE_BIN) >/dev/null
	$(SANITIZE_EXEC) ./$(ROW_STORE_ALLOCATOR_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(CSS_LOGICAL_WORD_HOWELL_SANITIZE_BIN) 200
	$(SANITIZE_EXEC) ./$(LOGICAL_GROUP_EXTEND_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(IN_PROCESS_DESAUTO_BUDGET_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(BZ_COUNT_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(CC_WALK_LAYOUT_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(RANDOM_GE_PAIR_SCAN_SANITIZE_BIN)
	$(SANITIZE_EXEC) ./$(GRAPH_SEARCH_DEADLINE_SANITIZE_BIN)
	$(foreach bin,$(SANITIZE_OPENMP_TEST_BINS),$(call run_sanitized_harness,$(bin)))

# `make sanitize`: ASan+UBSan C++ harnesses, then a sanitized copy of the
# extensions/CLIs (build/asan/root) running a small Python subset and
# Stern/random-GE/desauto smoke runs. `make tsan`: the same harnesses and the
# threaded Stern/random-GE/graph paths under ThreadSanitizer. Neither touches
# the release artifacts; `make clean-sanitize` removes build/asan and build/tsan.
# The sanitizer script changes directory, so a PYTHON given as a relative
# path (such as .venv/bin/python) is passed as an absolute one.
SANITIZE_PYTHON = $(if $(findstring /,$(PYTHON)),$(abspath $(PYTHON)),$(PYTHON))

sanitize:
	$(MAKE) LW_SANITIZE=asan sanitize-cpp-tests
	PYTHON=$(SANITIZE_PYTHON) bash scripts/sanitize_native.sh asan

tsan:
	$(MAKE) LW_SANITIZE=tsan sanitize-cpp-tests
	PYTHON=$(SANITIZE_PYTHON) bash scripts/sanitize_native.sh tsan

clean-sanitize:
	rm -rf build/asan build/tsan

$(NB_COMBINED_OBJ): $(NB_COMBINED_SRC) | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_RUNTIME_CXXFLAGS) $(NB_INCLUDE_FLAGS) -c $< -o $@

$(AUTOMORPHISM_NB_OBJ): src/cpp/bindings/nb_automorphisms.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(GRAPH_BUILD_NB_OBJ): src/cpp/bindings/nb_graph_build.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(GRAPH_AUT_NB_OBJ): src/cpp/bindings/nb_graph_aut.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) -DWORDSIZE=$(NAUTY_WORDSIZE) $(GRAPH_AUT_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(GRAPH_BUILD_CORE_OBJ): src/cpp/core/graph/graph_build.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(GRAPH_AUT_CORE_OBJ): src/cpp/core/graph/graph_aut.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) -DWORDSIZE=$(NAUTY_WORDSIZE) $(GRAPH_AUT_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(GRAPH_PIPELINE_NB_OBJ): src/cpp/bindings/nb_graph_pipeline.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_COMM_NB_OBJ): src/cpp/bindings/nb_css_logical_comm.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(CSS_LOGICAL_DIAG_NB_OBJ): src/cpp/bindings/nb_css_logical_diag.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(STERN_GE_LW_NB_OBJ): src/cpp/bindings/nb_stern_ge_lw.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(BZ_LW_NB_OBJ): src/cpp/bindings/nb_bz_lw.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(LOGICAL_GROUP_NB_OBJ): src/cpp/bindings/nb_logical_group.cpp | $(NB_BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(NB_COMMON_CXXFLAGS) $(NB_INCLUDE_FLAGS) $(DEPFLAGS) -c $< -o $@

$(AUTOMORPHISM_CORE_OBJ) $(CSS_LOGICAL_COMM_CORE_OBJ) $(CSS_LOGICAL_DIAG_CORE_OBJ) $(STERN_GE_LW_CORE_OBJ) $(BZ_LW_CORE_OBJ) $(WEIGHT_COUNT_CORE_OBJ) \
$(CSS_LOGICAL_DEPTH1_OBJ): $(CPP_BUILD_INPUT_STAMP)

$(AUTOMORPHISM_NB_OBJ) $(GRAPH_BUILD_NB_OBJ) $(GRAPH_AUT_NB_OBJ) $(GRAPH_PIPELINE_NB_OBJ) \
$(GRAPH_BUILD_CORE_OBJ) $(GRAPH_AUT_CORE_OBJ) $(CSS_LOGICAL_COMM_NB_OBJ) \
$(CSS_LOGICAL_DIAG_NB_OBJ) $(STERN_GE_LW_NB_OBJ) $(BZ_LW_NB_OBJ) $(LOGICAL_GROUP_NB_OBJ) $(NB_COMBINED_OBJ): $(NB_BUILD_INPUT_STAMP)

$(GRAPH_AUT_NB_OBJ) $(GRAPH_AUT_CORE_OBJ): $(GRAPH_NB_BUILD_INPUT_STAMP)
$(GRAPH_AUT_NB_OBJ) $(GRAPH_AUT_CORE_OBJ): | verify-nauty-artifacts

$(RANDOM_GE_SANITIZE_CORE_OBJ) \
$(CSS_LOGICAL_COMM_SANITIZE_CORE_OBJ) $(CSS_LOGICAL_MODULAR_ARITHMETIC_TEST_BIN) \
$(NATIVE_BINARY_IO_TEST_BIN) \
$(WORKER_POOL_STRESS_BIN) $(STERN_WORKER_ADAPTER_BIN) $(STERN_ROUNDS_FAULTS_BIN) $(RANDOM_GE_PARALLEL_STRESS_BIN) \
$(PACKED_SIMD_SANITIZE_BIN) $(PACKED_SIMD_SCALAR_SANITIZE_BIN) $(PARALLEL_EXCEPTION_SANITIZE_BIN) \
$(RANK_FRONTIER_SANITIZE_BIN) $(ROW_STORE_ALLOCATOR_SANITIZE_BIN) \
$(CSS_LOGICAL_WORD_HOWELL_SANITIZE_BIN) \
$(LOGICAL_GROUP_EXTEND_SANITIZE_BIN) $(IN_PROCESS_DESAUTO_BUDGET_SANITIZE_BIN) \
$(BZ_SANITIZE_OBJ) $(WEIGHT_COUNT_SANITIZE_OBJ) $(BZ_COUNT_SANITIZE_BIN) $(CC_WALK_LAYOUT_SANITIZE_BIN) $(RANDOM_GE_PAIR_SCAN_SANITIZE_BIN) \
$(GRAPH_SEARCH_DEADLINE_SANITIZE_BIN): \
	$(LW_SANITIZE_BUILD_INPUT_STAMP)
$(RANDOM_GE_MATERIALIZATION_SANITIZE_BIN): $(LW_SANITIZE_OPENMP_BUILD_INPUT_STAMP)

NB_LINK_OBJECTS = $(filter-out FORCE_NB_LINK,$^)

# Every extension links the build key; as a prerequisite it reaches NB_LINK_OBJECTS.
$(BASE_NATIVE_EXTENSION_TARGETS) $(GRAPH_NATIVE_EXTENSION_TARGETS): $(NATIVE_BUILD_KEY_OBJ)

$(AUTOMORPHISM_NB_EXT): FORCE_NB_LINK $(AUTOMORPHISM_NB_OBJ) $(AUTOMORPHISM_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(GRAPH_BUILD_NB_EXT): FORCE_NB_LINK $(GRAPH_BUILD_NB_OBJ) $(GRAPH_BUILD_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(GRAPH_AUT_NB_EXT): FORCE_NB_LINK $(GRAPH_AUT_NB_OBJ) $(GRAPH_BUILD_CORE_OBJ) $(GRAPH_AUT_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(GRAPH_AUT_LIBS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(GRAPH_PIPELINE_NB_EXT): FORCE_NB_LINK $(GRAPH_PIPELINE_NB_OBJ) $(GRAPH_BUILD_CORE_OBJ) $(GRAPH_AUT_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(GRAPH_AUT_LIBS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(CSS_LOGICAL_COMM_NB_EXT): FORCE_NB_LINK $(CSS_LOGICAL_COMM_NB_OBJ) $(CSS_LOGICAL_COMM_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(CSS_LOGICAL_DIAG_NB_EXT): FORCE_NB_LINK $(CSS_LOGICAL_DIAG_NB_OBJ) $(CSS_LOGICAL_DIAG_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(STERN_GE_LW_NB_EXT): FORCE_NB_LINK $(STERN_GE_LW_NB_OBJ) $(STERN_GE_LW_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(BZ_LW_NB_EXT): FORCE_NB_LINK $(BZ_LW_NB_OBJ) $(BZ_LW_CORE_OBJ) $(WEIGHT_COUNT_CORE_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

$(LOGICAL_GROUP_NB_EXT): FORCE_NB_LINK $(LOGICAL_GROUP_NB_OBJ) $(NB_COMBINED_OBJ)
	$(call ATOMIC_LINK,$(CXX) $(PY_LDSHARED_FLAGS) $(LDFLAGS) $(NB_LINK_OBJECTS) $(LDLIBS) $(SHARED_STRIP_LDFLAG))

clean:
	rm -f $(AUTOMORPHISMS_BIN) $(GRAPH_AUT_BIN) $(CSS_LOGICAL_DIAG_BIN) $(CSS_LOGICAL_DEPTH1_BIN) $(CSS_LOGICAL_COMM_BIN) $(STERN_GE_LW_BIN)
	@# Native extensions for every interpreter version, not only the current $(PY_EXT_SUFFIX).
	rm -f src/autkit/_*_native*.so src/autkit/_*_native*.pyd src/autkit/_*_native*.dylib
	rm -rf $(NB_BUILD_DIR)
	rm -rf build dist src/autkit.egg-info
	rm -f third_party/leon/desauto
	rm -f third_party/leon/desauto.nativebin third_party/leon/desauto.nativebin.candidate.*
	rm -f third_party/leon/src/.flags.stamp third_party/leon/src/.autkit-build-key
	rm -f bin/desauto bin/desauto.nativebin

-include $(wildcard $(CPP_CORE_BUILD_DIR)/*.d $(NB_BUILD_DIR)/*.d $(LW_SANITIZE_BUILD_DIR)/*.d $(SANITIZE_BIN_DIR)/*.d)
