# Install

## From PyPI

```bash
pip install autkit
autkit doctor
```

Wheels cover Python 3.10–3.15 on Linux (x86-64 and ARM64, glibc 2.28+) and macOS 15+ (Apple silicon and Intel). They contain the compiled kernels, the bundled nauty/Traces and Leon's `desauto`, and OpenMP, and pick AVX-512, AVX2, NEON or scalar code at run time; no compiler is needed. `autkit doctor --smoke-desauto` also runs Leon's backend once.

On any other platform pip builds from the source archive, which needs a C++17 compiler (GCC 9+ or Clang) and `make` (Xcode Command Line Tools on macOS; `build-essential` on Debian/Ubuntu; `gcc-c++` and `make` on Fedora/RHEL) and Python development headers. OpenMP is optional there: Apple clang has none, so kernels run single-threaded unless Homebrew `libomp` (`brew install libomp`) is installed.

## Extras

Install extras with quotes around the brackets, e.g. `pip install 'autkit[stim,qiskit]'`:

| Extra | Adds |
| --- | --- |
| `sparse` | SciPy sparse matrix inputs |
| `stim` | Detector error models (DEMs) and low-weight detector search |
| `stimflow` | Verified StimFlow gate chunks |
| `qiskit` | Physical and logical `QuantumCircuit` objects via `autkit.gate_circuits` |
| `bench` | Benchmark drivers (`scipy`, `sympy`, `stim`) |
| `dev` | Tests, lint, and type checks (`pytest`, `pytest-xdist`, `ruff`, `mypy`, `nanobind`, `stim`, `build`) |

## From a clone

The PyPI wheels contain the library only. The [code corpus](../codes/README.md), examples, tests and benchmarks are in the repository:

```bash
git clone https://github.com/StergiosKou/autkit && cd autkit
pip install -e '.[dev]'
make test                    # fast test suite
```

After pulling or editing `src/cpp/` or `third_party/`, run `make` to rebuild the native extensions and helpers for the active environment (or pass `PYTHON=/path/to/python`). `make clean` removes compiled AutKit and Leon artifacts (staged nauty in `third_party/local/` is kept). `pip install .` (not editable) builds the same portable wheel as PyPI.

A source build needs a Python with its development headers (`Python.h`). Debian and Ubuntu ship them separately in `python3-dev`; without admin rights, use a Python that includes them: the python.org installers, Homebrew, Miniforge/conda or [uv](https://docs.astral.sh/uv/).

## Build options

Set environment variables before installing from source or running `make` (e.g. `PORTABLE=0 pip install .`):

| Variable | Default | Effect |
| --- | --- | --- |
| `PORTABLE` | `1` for `pip install .`, `0` for editable/`make` | `1` builds a portable wheel; `0` tunes for the build machine. |
| `OPENMP` | Auto-detected | `0` disables OpenMP (single-threaded kernels; avoids `libomp` on macOS). |
| `AUTKIT_PURE_PYTHON` | Unset | `1` skips C/C++ compilation (`autkit doctor --profile minimal`; native calls raise `ImportError`). |
| `NAUTY_KEEP_SOURCE` | `0` | Bundled nauty/Traces is extracted, built, and staged under `third_party/local`, then deleted. Set `1` to keep the extracted sources. |

Compiler overrides: `CC`, `CXX`, `CPPFLAGS`, `CXXFLAGS`, `LDFLAGS`, `LDLIBS`. At runtime, `AUTKIT_MEMORY_BUDGET_MB` overrides the automatic free-RAM budget when `memory_budget_mb=0`.

## SIMD dispatch

x86-64 builds dispatch at run time between AVX-512, AVX2, and a scalar path; ARM64 uses NEON (with `DotProd` where supported). Wheels and `pip install .` target a portable baseline (`x86-64-v2` on x86-64); `PORTABLE=0` and editable/`make` builds tune for the build machine. See the [SIMD notes](../src/cpp/core/algebra/simd/README.md).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `externally-managed-environment` | Install into a virtual environment: `python3 -m venv .venv && . .venv/bin/activate`, then rerun `pip install`. |
| `python3 -m venv` fails: `ensurepip is not available` (Ubuntu without `python3-venv`) | `python3 -m venv --without-pip .venv && . .venv/bin/activate && curl -sS https://bootstrap.pypa.io/get-pip.py \| python` |
| `make`, `g++`, or `cc` not found (source build) | Install the compiler tools above, or set `CC` and `CXX`. |
| `has no development headers (Python.h)` or `Python.h: No such file or directory` (source build) | Install `python3-dev` / `python3-devel`, or use a Python that includes its headers (see [From a clone](#from-a-clone)). |
| Python older than 3.10 | Install a newer Python: python.org, Homebrew, Miniforge/conda or uv. |
| `StaleNativeBuildError` or `StaleNativeExtensionError` | Run `make` (editable) or `pip install --force-reinstall --no-deps .` (wheel). |
| Extensions built for another interpreter | Run the `make PYTHON=<interpreter>` command printed by `autkit doctor`. |
| Interrupted build or missing `nanobind`/`numpy` | Run `make clean && make` with the Python you installed into (`make PYTHON=<interpreter>`). |
