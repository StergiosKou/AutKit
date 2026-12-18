# Maintainer changes to Leon's partition-backtrack programs

`src/` contains Jeffrey S. Leon's partition-backtrack programs (`desauto` and its
supporting group-theory and refinement routines) with the modifications below.
The original educational/research-use notice is retained in
[LICENSE.leon](LICENSE.leon) and in the upstream source entry points.

## Overview of modifications

| Area | Files modified | Summary |
| --- | --- | --- |
| 1. Group orders, degree bounds & prime factorization | `group.h`, `desauto.c`, `factor.c` | Raises `LEON_MAX_DEGREE` to `65536` and `MAX_PRIME_FACTORS` to `6542` ($\pi(65536)$); enforces the degree limit on input codes; replaces static prime-table factorization with unbounded trial division; normalizes `CLK_TCK` to `CLOCKS_PER_SEC`. |
| 2. R-base bounds, search options & CLI flags | `cstrbas.c`, `desauto.c`, `inter.c`, `cdesauto.c`, `cmatauto.c` | Guards `constructRBase` against `options.maxBaseSize` overflow; preserves explicit `-mw:<int>` word-length bounds; expands comment buffers and `LEON_KNOWN_IRREDUCIBLE_MAX`. |
| 3. Known-subgroup (`-k`) soundness validation | `code.c`, `code.h`, `cdesauto.c`, `cmatauto.c` | Adds `validateKnownCodeSubgroup` to verify every seed generator preserves the full linear code before adopting it for coset pruning. |
| 4. Bit-packed & SIMD row-vs-column refinement | `cdesauto.c`, `cmatauto.c` | Caches bit-packed row/column incidence masks (`ensureMatrixBitsets`) and accelerates `rowVsColRefine` intersection popcounts via AVX2 (`_mm256_sad_epu8`), ARM NEON (`vcntq_u8`), or 64-bit scalar `__builtin_popcountll`. |
| 5. Checked degree-sized refinement allocations | `storage.c`, `storage.h`, `ccent.c`, `cuprstab.c`, `orbrefn.c` | Introduces overflow-checked `allocArrayDegree(elementSize)` allocating `(degree + 2)` entries to cover sentinel indices in `isOrbReducible`. |
| 6. Storage ownership, borrowed views & leak cleanup | `compsg.c`, `cdesauto.c`, `desauto.c`, `new.c`, `new.h`, `readgrp.c`, `randschr.c` | Detaches borrowed pointers in `writePermGroupRestricted`; fixes `deletePermGroup` and `deleteRBase` double-free/pool-mismatch bugs; releases search structures, restricted groups, matrices, codes, and finite fields before exit. |
| 7. Safe input parsing & quiet-mode output | `desauto.c`, `inter.c`, `readdes.c`, `readgrp.c`, `readper.c` | Zero-initializes quiet-mode `comment` buffers; replaces `sprintf` with `snprintf`; checks `fgets` return values before `feof()` on Cayley library streams. |
| 8. Build system, standard headers & sanitizer profiles | `Makefile`, `leon_config.h`, `*.c` | Adds `<stddef.h>` includes across C sources; replaces static autotools artefacts with `leon_config.h` and parameterized `Makefile` supporting `-fno-strict-aliasing -fwrapv -fno-strict-overflow`, a `.flags.stamp` (GNU make 4.3 or later), and AddressSanitizer/UBSan builds via `scripts/build_leon.sh`, whose `.autkit-build-key` keeps rebuilds incremental on every make. |
| 9. Companion in-process solver (outside `third_party/leon`) | `src/cpp/core/desauto/in_process_desauto.hpp` | Implements a separate C++17 bitset partition-backtrack solver for small binary codes ($n \le 256$, $|V| \le 256$) so common cases avoid subprocess and file-I/O overhead altogether. |
| 10. Caller lifeline | `desauto.c`, `Makefile` | `main` watches the caller lifeline autkit's helper runner names in `AUTKIT_LIFELINE_FD` (`src/cpp/core/io/caller_lifeline.hpp`) and exits once the calling process is gone; the build links with `-pthread` (`LEON_THREAD_FLAGS`). |
| 11. Native build key | `Makefile` | `desauto` links the optional object `LEON_BUILD_KEY_OBJ`, which `scripts/build_leon.sh` compiles from the key of autkit's native sources; autkit refuses a `desauto` built from other sources. |

---

## Detailed file-by-file record of changes and rationale

### 1. Group orders, degree bounds, and prime factorization (`group.h`, `desauto.c`, `factor.c`)

* **`src/group.h`**:
  * *What changed*: Defined `LEON_MAX_DEGREE` (default `65536`, overridable at compile time) and increased `MAX_PRIME_FACTORS` from `30` to `6542` ($\pi(65536)$, the exact number of primes $\le 65536$). Set `CLK_TCK` to `CLOCKS_PER_SEC` when `ALT_TIME_HEADER` is not defined (previously hardcoded to `60`).
  * *Why*: In a permutation group of degree $n \le 65536$, every prime dividing $|G|$ is at most $n$, so `FactoredInt` arrays of length `6542` cannot overflow when accumulating orbit lengths in `FactoredInt` representation. The upstream `MAX_PRIME_FACTORS = 30` overflowed on large codes with many distinct prime factors in $|S_n|$ or subgroup orders, and `CLK_TCK = 60` misreported CPU times on modern POSIX systems where `clock()` ticks at `CLOCKS_PER_SEC`.
* **`src/desauto.c`**:
  * *What changed*: Added explicit degree validation (`C->length > LEON_MAX_DEGREE` and `C_L->length > LEON_MAX_DEGREE`) immediately after `readCode`, aborting with a clear diagnostic when exceeded.
  * *Why*: Prevents silent 16-bit `UnsignedS` truncation or `FactoredInt` overflow when a code exceeds the compiled degree bound.
* **`src/factor.c`**:
  * *What changed*: Replaced the static `primeList[]` table loop in `factorize(Unsigned n)` with direct trial division over $d = 2$ and odd $d = 3, 5, 7, \dots$ while $d \le n / d$.
  * *Why*: Upstream `factorize()` iterated over a small hardcoded prime array in `primes.c` and called `ERROR("factorize", "Prime number list overflow.")` whenever an orbit length had a prime factor larger than the last entry in `primeList[]`. Trial division factors any `Unsigned` orbit length without a static prime table.

### 2. R-base bounds, search options, and CLI flags (`cstrbas.c`, `desauto.c`, `inter.c`, `cdesauto.c`, `cmatauto.c`)

* **`src/cstrbas.c`**:
  * *What changed*: Added `if (AAA->ell > options.maxBaseSize)` check in `constructRBase` before writing `AAA->n_[AAA->ell]` and `AAA->a_[AAA->ell]`, exiting with an explicit message advising `-mb:<int>` or `AUTKIT_DESAUTO_MAX_BASE_SIZE`.
  * *Why*: `insertBasePoint` (`chbase.c`) checked `maxBaseSize`, but `constructRBase` (`cstrbas.c`) did not. On codes whose R-base length exceeded `options.maxBaseSize`, `constructRBase` wrote past the end of `allocIntArrayBaseSize` buffers (`AAA->n_`, `AAA->a_`, `AAA->omega`), corrupting the C heap (`SIGSEGV` / exit code `139`).
* **`src/desauto.c` & `src/inter.c`**:
  * *What changed*: Tracked `Boolean maxWordLengthSpecified = FALSE` when parsing `-mw:<int>` so the post-parse default `options.maxWordLength = 200 + 5 * options.maxBaseSize` only applies when `-mw` was not explicitly supplied. Enlarged `comment` buffers from `MAX_NAME_LENGTH + 30` to `2 * MAX_NAME_LENGTH + 256`. Updated the `-r` help text default comment to `35` and documented `-k:<name>` in `desauto.c`.
  * *Why*: Upstream unconditionally overwrote `options.maxWordLength` after parsing `-mw`, ignoring caller-specified word-length budgets. Larger library/object names could also truncate or overflow the fixed `MAX_NAME_LENGTH + 30` comment buffer.
* **`src/cdesauto.c` & `src/cmatauto.c`**:
  * *What changed*: Replaced the fixed `knownIrreducible[10]` bound with `LEON_KNOWN_IRREDUCIBLE_MAX` (default `10`, configurable at build time).
  * *Why*: Allows compile-time tuning of the irreducible-refinement cache capacity alongside other search bounds.

### 3. Known-subgroup (`-k`) soundness validation (`code.c`, `code.h`, `cdesauto.c`, `cmatauto.c`)

* **`src/code.c`, `src/code.h`, `src/cdesauto.c`, `src/cmatauto.c`**:
  * *What changed*: Added `validateKnownCodeSubgroup(Code *C, const PermGroup *L, Unsigned coordinateDegree, Unsigned fullDegree)` in `code.c` / `code.h` and invoked it in `designAutoGroup` (`cdesauto.c`) and `matrixAutoGroup` (`cmatauto.c`) whenever a known subgroup `L` (`-k`) is provided for a linear code search.
  * *Why*: `computeSubgroup` trusts the seed subgroup `L` without checking its generators. When the invariant row set $V$ passed to `desauto` does not span the full code $C$ (or if an external caller supplies an invalid seed), a permutation can preserve $V$ while failing to preserve $C$, which would unsoundly prune valid cosets or inject non-automorphisms into the output group. `validateKnownCodeSubgroup` verifies that every generator of `L` maps each basis row of `C` into $\operatorname{span}(C)$ via Gaussian reduction before search begins.

### 4. Bit-packed and SIMD row-vs-column incidence refinement (`cdesauto.c`, `cmatauto.c`)

* **`src/cdesauto.c` & `src/cmatauto.c`**:
  * *What changed*: Added lazy bit-packed incidence caches (`ensureMatrixBitsets`: `rowBits`, `colBits`, and scratch mask `tempMask`) for binary/monomial incidence matrices in `cdesauto.c`. For opposing cells larger than `SMALL_OPPOSING_CELL_THRESHOLD` (`16`), `rowVsColRefine` builds a bitmask of the opposing cell and computes $|\operatorname{supp}(r) \cap C_{\text{cell}}|$ (or $|\operatorname{supp}(c) \cap R_{\text{cell}}|$) via `popcountAndWords`, using AVX2 nibble-LUT popcount (`_mm256_shuffle_epi8` + `_mm256_sad_epu8`), ARM NEON byte popcount (`vcntq_u8` + `vaddvq_u8`), or 64-bit `__builtin_popcountll`. Removed unused local variable `dummySplit` in `cdesauto.c` and `cmatauto.c`.
  * *Why*: Profiling showed that `rowVsColRefine` (refinement families $\mathrm{III}_{RC}$ and $\mathrm{III}_{CR}$) dominated runtime on codes with hundreds or thousands of minimum-weight or low-weight invariant vectors. Bit-packed word intersections reduce an $O(|C_{\text{cell}}|)$ byte loop per row/column to $O(\lceil N / 64 \rceil)$ word operations with hardware popcount/SIMD.

### 5. Checked degree-sized allocations for refinement lists (`storage.c`, `storage.h`, `ccent.c`, `cuprstab.c`, `orbrefn.c`)

* **`src/storage.c`, `src/storage.h`, `src/ccent.c`, `src/cuprstab.c`, `src/orbrefn.c`**:
  * *What changed*: Added `allocArrayDegree(size_t elementSize)` in `storage.c` / `storage.h`, which checks for multiplication overflow and allocates `(options.maxDegree + 2) * elementSize` bytes. Replaced `malloc(options.maxDegree * (sizeof(RefnListEntry) + 2))` in `ccent.c`, `cuprstab.c`, and `orbrefn.c` with `allocArrayDegree(sizeof(RefnListEntry))`.
  * *Why*: `isOrbReducible` indexes `refnList[0 .. options.maxDegree]` (using `refnList[options.maxDegree]` as the free-list head sentinel), requiring at least `options.maxDegree + 1` `RefnListEntry` structs. Upstream wrote `options.maxDegree * (sizeof(RefnListEntry) + 2)` (parenthesizing `+ 2` inside the byte size rather than the element count), which under-allocated whenever `2 * options.maxDegree < sizeof(RefnListEntry)` (e.g., small codes with $n < 12$), triggering a heap buffer overflow detected by AddressSanitizer.

### 6. Storage ownership, borrowed views, and leak cleanup (`compsg.c`, `cdesauto.c`, `desauto.c`, `new.c`, `new.h`, `readgrp.c`, `randschr.c`)

* **`src/readgrp.c`**:
  * *What changed*: In `writePermGroupRestricted`, detached borrowed pointers (`GRestricted->base = NULL; GRestricted->generator = NULL;`) before calling `freePermGroup(GRestricted)`.
  * *Why*: `writePermGroupRestricted` constructs a temporary header `GRestricted` that aliases `G->base` and `G->generator` from the caller's `PermGroup *G`. Calling `freePermGroup(GRestricted)` without detaching those pointers freed the caller's live base and generator list (use-after-free / double-free).
* **`src/new.c` & `src/new.h`**:
  * *What changed*:
    * `deletePermGroup`: added `if (!G) return;`, freed `G->omega` before `G->invOmega` (upstream freed `G->invOmega` twice and leaked `G->omega`), and replaced `freePermGroup(G)` with `free(G)` at the end of `deletePermGroup`.
    * `newRBase`: initialized `newBase->invOmega = NULL` instead of pre-allocating an unused `allocIntArrayDegree()` array that was immediately overwritten during `constructRBase`.
    * `deleteRBase`: freed `AAA->alphaHat` with `freeIntArrayBaseSize` instead of `freeIntArrayDegree` (matching its `allocIntArrayBaseSize` allocation in `newRBase`), and freed `AAA->omega` and `AAA->invOmega` when non-null.
    * Added `deleteField(Field *F)` to release finite-field tables (`F->sum`, `F->dif`, `F->prod`, `F->inv`, `F->expo`, `F->log`, `F`).
  * *Why*: Fixes mismatched pool returns, double frees, and memory leaks when running under AddressSanitizer / LeakSanitizer.
* **`src/compsg.c`, `src/cdesauto.c`, `src/desauto.c`, `src/randschr.c`**:
  * *What changed*:
    * `compsg.c` (`computeSubgroup`): enabled and completed teardown of `tHatWord`, `beginRevWord`, `UpsilonStack`, `DeltaList`, `minPointOfOrbit`, `minPointKnown`, and `AAA` (`deleteRBase(AAA)`).
    * `cdesauto.c` (`designAutoGroup`, `designIsomorphism`): freed `G`, `Lambda->pointList`, `Lambda->inSet`, and `Lambda` before returning.
    * `desauto.c`: initialized `D1`, `D2`, `M1`, `M2`, `C1`, `C2`, `G1`, `G2`, `L1`, `L2`, `iso` to `NULL`, tracked distinct `Field *` pointers via `rememberOwnedField`, and freed all allocated structures before `return 0`.
    * `randschr.c`: removed unused local `factoredOrbLen`.
  * *Why*: Ensures zero leaks and clean teardown across all code/matrix/design automorphism and isomorphism execution paths.

### 7. Safe input parsing and quiet-mode output (`desauto.c`, `inter.c`, `readdes.c`, `readgrp.c`, `readper.c`)

* **`src/desauto.c` & `src/inter.c`**:
  * *What changed*: Zero-initialized `char comment[...] = ""` at declaration and replaced `sprintf` calls building `comment` with bounded `snprintf`.
  * *Why*: When `-q` (quiet mode) was passed to `desauto`, the `if (!options.quiet)` block that formatted `comment` was skipped, leaving `comment` uninitialized on the stack when passed to `writePermGroup` / `writePermGroupRestricted`. Uninitialized stack bytes were then written into the output Cayley comment header (`/* ... */`), occasionally injecting `*/` and corrupting downstream parser framing.
* **`src/readdes.c`, `src/readgrp.c`, `src/readper.c`**:
  * *What changed*: Checked `fgets(...) == NULL` before `feof(libFile)` when scanning for `LIBRARY` headers in Cayley input files.
  * *Why*: Prevents reading uninitialized stack buffers or spinning on I/O errors when a library file ends before a `LIBRARY` token.

### 8. Build system, standard headers, and sanitizer profiles (`Makefile`, `leon_config.h`, `*.c`)

* **`src/*.c` (`cdesauto.c`, `cent.c`, `chbase.c`, `cjper.c`, `cmatauto.c`, `commut.c`, `compcrep.c`, `compsg.c`, `copy.c`, `csetstab.c`, `cstrbas.c`, `cuprstab.c`, `desauto.c`, `errmesg.c`, `essent.c`, `factor.c`, `fndelt.c`, `inter.c`, `matauto.c`, `matrix.c`, `minimal.c`, `new.c`, `oldcopy.c`, `optsvec.c`, `orbit.c`, `orbrefn.c`, `partn.c`, `permgrp.c`, `permut.c`, `primes.c`, ` projects.c`, `randgrp.c`, `randschr.c`, `readdes.c`, `readgrp.c`, `readpar.c`, `readper.c`, `readpts.c`, `rprique.c`, `setstab.c`, `storage.c`, `token.c`, `util.c`)**:
  * *What changed*: Added `#include <stddef.h>` so `NULL` and `size_t` are always defined before upstream headers use them.
* **`src/leon_config.h`, `src/Makefile`, `scripts/build_leon.sh`**:
  * *What changed*: Replaced stale autotools template files (`leon_config.h.in`, `stamp-h1`, `install`, `readme`) with a clean `src/leon_config.h` (`UNSIGNED_16BITS`) and a parameterized `src/Makefile` that compiles with `LEON_SAFE_CFLAGS = -fno-strict-aliasing -fwrapv -fno-strict-overflow`, records active compile flags in `.flags.stamp` (GNU make 4.3 or later), and supports `scripts/build_leon.sh` (`--profile large|safe`, `LEON_SANITIZE=asan|ubsan|both`, a `.autkit-build-key` that forces a clean build when the profile, compiler or any effective flag changes, and post-build smoke verification before promoting `desauto.nativebin`).
  * *Why*: Legacy K&R/C89 pointer casts and signed arithmetic in Leon's codebase require `-fno-strict-aliasing -fwrapv -fno-strict-overflow` under modern Optimizing C compilers (`clang` / `gcc` at `-O3`) to prevent undefined-behavior miscompilations.

### 9. Companion in-process solver (`src/cpp/core/desauto/in_process_desauto.hpp`)

* Outside `third_party/leon/src/`, AutKit provides a self-contained C++17 bitset partition-backtrack solver (`src/cpp/core/desauto/in_process_desauto.hpp`) that implements Leon's invariant-row design model (`rowVsColRefine`, `colVsRowRefine`, and matroid check-basis span refinement) with fixed 256-bit masks (`Mask256`, with single-word fast paths) for small binary codes ($n \le 256$, $|V| \le 256$). Whenever a code exceeds those bounds, uses a known-subgroup seed (`-k`) or an explicitly selected Desauto other than the bundled build, or exceeds the in-process node budget (`kInProcessDefaultMaxNodes = 64`) or the memory budget, execution transparently falls back to the compiled `third_party/leon/desauto` binary described above.

### 10. Caller lifeline (`desauto.c`, `Makefile`)

* **`src/desauto.c`**:
  * *What changed*: `main` includes autkit's `src/cpp/core/io/caller_lifeline.hpp` and calls `autkit_watch_inherited_lifeline(NULL)` before parsing its arguments. When `AUTKIT_LIFELINE_FD` names an open pipe, a detached thread reads it and exits with status 137 at end-of-file, and the variable is removed. When it names anything else, or the thread cannot start, Desauto says so on stderr and exits with status 2 before any work.
  * *Why*: autkit runs Desauto (code isomorphism, `desauto -iso -code`) in a session of its own and holds the pipe's only write end, so the end-of-file comes as soon as the calling process dies, however it dies. A caller killed outright otherwise left an untimed Desauto running for nobody.
* **`src/Makefile`**:
  * *What changed*: `LEON_THREAD_FLAGS ?= -pthread` joins the compile and link options, and `desauto.o` depends on `caller_lifeline.hpp`.
  * *Why*: the watch runs on a POSIX thread of its own.

### 11. Native build key (`Makefile`)

* **`src/Makefile`**:
  * *What changed*: `desauto` takes one more object, `LEON_BUILD_KEY_OBJ` (empty by default, so a plain Leon build is unchanged). `scripts/build_leon.sh` compiles it from the key of autkit's native sources (`src/autkit/_native_build_key.py`), which include `src/` here and the caller-lifeline header.
  * *Why*: a checkout that moves to other sources keeps its old `desauto` until it is rebuilt. With the key linked in, autkit names the stale binary and the rebuild command instead of running it.

---

This summary does not replace the upstream license or imply that the bundled
sources are an unmodified upstream release.
