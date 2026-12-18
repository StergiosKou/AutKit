// nb_logical_group.cpp
// Nanobind bridge for the logical Clifford group kernel: exact order,
// constructive membership and element enumeration on packed symplectic
// matrices or signed tableaus, plus the conversion of automorphism
// permutations into physical and logical Clifford actions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../core/algebra/checked_math.hpp"
#include "../core/algebra/deadline_clock.hpp"
#include "../core/logical/action_order.hpp"
#include "../core/logical/automorphism_actions.hpp"
#include "../core/logical/fold_css.hpp"
#include "../core/logical/logical_group_batch.hpp"
#include "nb_aligned_array.hpp"
#include "nb_owned_array.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace logical_group;

using Matrices = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<3>, nb::c_contig>;
using Signs = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>, nb::c_contig>;
using BitRows = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>, nb::c_contig>;
using IntRows = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<2>, nb::c_contig>;

namespace {

Limits parse_limits(const nb::dict &opts) {
  Limits l;
  for (auto item : opts) {
    const std::string key = nb::cast<std::string>(item.first);
    if (key == "seconds") {
      l.seconds = nb::cast<double>(item.second);
      continue;
    }
    const auto value = nb::cast<std::uint64_t>(item.second);
    if (value > std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("limit does not fit size_t");
    if (key == "max_orbit") l.max_orbit = static_cast<std::size_t>(value);
    else if (key == "max_total_orbit") l.max_total_orbit = static_cast<std::size_t>(value);
    else if (key == "max_strong") l.max_strong = static_cast<std::size_t>(value);
    else if (key == "max_slp") l.max_slp = static_cast<std::size_t>(value);
    else if (key == "max_generators") l.max_generators = static_cast<std::size_t>(value);
    else if (key == "max_work") l.max_work = value;
    else throw std::invalid_argument("unknown resource limit " + key);
  }
  l.validate();
  return l;
}

// A tableau stack and its optional signs, copied out of Python.
struct TableauStack {
  std::size_t count = 0;
  std::vector<std::uint8_t> matrices;
  std::vector<std::uint8_t> signs;
};

struct TableauStackMessages {
  const char *cast_err;
  const char *shape_err;
  const char *sign_shape_err;
  const char *missing_signs_err;
  const char *unexpected_signs_err;
};

TableauStack copy_tableau_stack(const nb::object &array_obj,
                                const nb::object &signs,
                                std::size_t k,
                                bool exact,
                                const TableauStackMessages &msg,
                                const std::function<void()> &after_matrix_shape = {}) {
  Matrices matrices;
  try {
    matrices = nb::cast<Matrices>(array_obj);
  } catch (const std::exception &) {
    throw std::invalid_argument(msg.cast_err);
  }
  TableauStack out;
  out.count = matrices.shape(0);
  const std::size_t d = 2 * k;
  if (matrices.shape(1) != d || matrices.shape(2) != d) {
    throw std::invalid_argument(msg.shape_err);
  }
  if (after_matrix_shape) {
    after_matrix_shape();
  }
  if (!signs.is_none()) {
    Signs arr;
    try {
      arr = nb::cast<Signs>(signs);
    } catch (const std::exception &) {
      throw std::invalid_argument("signs must be a C-contiguous uint8 array of shape [rows, 2k]");
    }
    if (arr.shape(0) != out.count || arr.shape(1) != d) {
      throw std::invalid_argument(msg.sign_shape_err);
    }
    out.signs.assign(arr.data(), arr.data() + out.count * d);
  }
  if (exact && out.count && d && out.signs.empty()) {
    throw std::invalid_argument(msg.missing_signs_err);
  }
  if (!exact && !out.signs.empty()) {
    throw std::invalid_argument(msg.unexpected_signs_err);
  }
  out.matrices.assign(matrices.data(), matrices.data() + out.count * d * d);
  return out;
}

TableauStack copy_generators(const nb::object &generators, const nb::object &signs, std::size_t k, bool exact) {
  static constexpr TableauStackMessages kGenMessages{
      "generators must be a C-contiguous uint8 array of shape [r, 2k, 2k]",
      "generators must have shape [r, 2k, 2k]",
      "signs must have shape [r, 2k]",
      "signed mode requires explicit basis-image signs",
      "unsigned mode rejects signs",
  };
  return copy_tableau_stack(generators, signs, k, exact, kGenMessages);
}

// A compiled chain's statistics; a stopped compilation reports its orbits
// so far, `exact` false and no order.
nb::dict statistics_dict(const Statistics &s, std::size_t k, bool exact) {
  nb::dict out;
  if (s.complete) out["order_decimal"] = s.order;
  else out["order_decimal"] = nb::none();
  out["exact"] = s.complete;
  out["k"] = k;
  out["signed"] = exact;
  nb::list orbits;
  for (auto v : s.orbit_lengths) orbits.append(v);
  out["orbit_lengths"] = orbits;
  out["strong_generators"] = s.strong_generators;
  out["passes"] = s.passes;
  out["slp_nodes"] = s.slp_nodes;
  out["work"] = s.work;
  out["products"] = s.products;
  out["actions"] = s.actions;
  out["schreier_candidates"] = s.schreier_candidates;
  out["probes"] = s.probes;
  out["bound_levels"] = s.bound_levels;
  out["orbit_bound"] = s.orbit_bound;
  return out;
}

// Waits for the engine lock within `seconds` and returns the time left, so a
// wait counts against the call's budget; a wait that uses it all stops as a
// query that reaches its time limit does.
template <class Lock>
double lock_within(Lock &lock, double seconds) {
  using Clock = autkit_clock::Clock;
  const auto begun = Clock::now();
  const auto deadline = checked_math::clock_deadline_or_max(seconds, begun);
  if (deadline == Clock::time_point::max()) {
    lock.lock();
    return seconds;
  }
  if (!lock.try_lock_until(deadline)) {
    throw ResourceLimit("time limit reached before a verdict");
  }
  const double left = seconds - std::chrono::duration<double>(Clock::now() - begun).count();
  if (!(left > 0.0)) {
    throw ResourceLimit("time limit reached before a verdict");
  }
  return left;
}

class NativeGroup {
 public:
  NativeGroup(const nb::object &generators, const nb::object &signs, std::size_t k, bool exact, const nb::dict &limits) {
    validate_qubits(k);
    k_ = k;
    exact_ = exact;
    const TableauStack stack = copy_generators(generators, signs, k, exact);
    Limits l = parse_limits(limits);
    limits_ = l;
    if (stack.count > l.max_generators) throw ResourceLimit("input generator limit");
    {
      nb::gil_scoped_release release;
      stopped_statistics() = {};
      engine_ = create_engine(stack.matrices.empty() ? nullptr : stack.matrices.data(), stack.count, k, exact,
                              stack.signs.empty() ? nullptr : stack.signs.data(), l);
    }
  }

  // Adds generators to the compiled group (any failure but refused input leaves it unusable).
  void extend(const nb::object &generators, const nb::object &signs, const nb::dict &limits) {
    const TableauStack stack = copy_generators(generators, signs, k_, exact_);
    Limits l = parse_limits(limits);
    nb::gil_scoped_release release;
    // Exclusive: no query may use the engine while it grows or is discarded.
    // Thread-local: cleared first, so a lock timeout never reports an earlier stop's statistics.
    stopped_statistics() = {};
    std::unique_lock<std::shared_timed_mutex> lock(engine_mutex_, std::defer_lock);
    l.seconds = lock_within(lock, l.seconds);
    require_usable();
    extend_or_discard(engine_, stack.matrices.empty() ? nullptr : stack.matrices.data(), stack.count,
                      stack.signs.empty() ? nullptr : stack.signs.data(), l);
  }

  bool usable() const {
    nb::gil_scoped_release release;
    std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_);
    return engine_ != nullptr;
  }

  bool is_abelian(double seconds) const {
    Limits limits=limits_;limits.seconds=seconds;
    limits.validate();
    nb::gil_scoped_release release;
    std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_, std::defer_lock);
    limits.seconds = lock_within(lock, limits.seconds);
    require_usable();
    Budget budget(limits);
    return engine_->is_abelian(&budget);
  }

  // {element order: count} over at most `limit` elements, under the `seconds` budget.
  nb::dict element_orders(std::size_t limit,double seconds) const {
    Limits limits=limits_;limits.seconds=seconds;
    limits.validate();
    std::map<std::size_t,std::size_t> histogram;
    {
      nb::gil_scoped_release release;
      std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_, std::defer_lock);
      limits.seconds = lock_within(lock, limits.seconds);
      require_usable();
      Budget budget(limits);
      histogram=engine_->element_orders(limit,&budget);
    }
    nb::dict out;
    for(const auto& [order,count]:histogram)out[nb::int_(order)]=count;
    return out;
  }

  nb::dict statistics() const {
    Statistics stats;
    {
      nb::gil_scoped_release release;
      const std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_);
      require_usable();
      stats = engine_->stats();
    }
    return statistics_dict(stats, k_, exact_);
  }

  nb::list membership(const nb::object &target_array, const nb::object &signs, bool with_word, bool verify, std::size_t max_nodes,
                      double seconds, int threads) const {
    validate_threads(threads);
    static constexpr TableauStackMessages kTargetMessages{
        "targets must be a C-contiguous uint8 array of shape [q, 2k, 2k]",
        "targets must have shape [q, 2k, 2k]",
        "signs must have shape [q, 2k]",
        "signed mode requires target signs",
        "unsigned mode rejects target signs",
    };
    const TableauStack stack = copy_tableau_stack(
        target_array, signs, k_, exact_, kTargetMessages, [&]() {
          if (!max_nodes || max_nodes > std::numeric_limits<Id>::max()) {
            throw std::invalid_argument("invalid certificate node cap");
          }
          if (!std::isfinite(seconds) || seconds <= 0) {
            throw std::invalid_argument("invalid query timeout");
          }
        });
    const std::uint8_t *sign_ptr = stack.signs.empty() ? nullptr : stack.signs.data();
    Batch batch;
    {
      nb::gil_scoped_release release;
      Limits query_limits=limits_;
      query_limits.seconds = seconds;
      std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_, std::defer_lock);
      query_limits.seconds = lock_within(lock, query_limits.seconds);
      require_usable();
      batch = query_many(*engine_, stack.matrices.data(), stack.count, sign_ptr, with_word, verify, max_nodes, query_limits, threads);
      if (batch.error) std::rethrow_exception(batch.error);
    }
    nb::list out;
    for (const auto &ans : batch.answers) {
      nb::dict item;
      item["member"] = ans.member;
      item["word_verified"] = ans.word_verified;
      if (ans.failure_level == std::numeric_limits<std::size_t>::max()) item["failure_level"] = nb::none();
      else item["failure_level"] = ans.failure_level;
      if (ans.member && with_word) {
        nb::list nodes;
        for (const auto &n : ans.word.nodes) {
          nodes.append(nb::make_tuple(static_cast<int>(n.op), n.a, n.b));
        }
        nb::dict word;
        word["root"] = ans.word.root;
        word["nodes"] = nodes;
        item["word"] = word;
      } else {
        item["word"] = nb::none();
      }
      out.append(item);
    }
    return out;
  }

  nb::tuple elements(std::size_t limit, double seconds) const {
    Limits limits = limits_;
    limits.seconds = seconds;
    limits.validate();
    std::vector<std::uint8_t> buffer;
    std::size_t count = 0;
    {
      nb::gil_scoped_release release;
      std::shared_lock<std::shared_timed_mutex> lock(engine_mutex_, std::defer_lock);
      limits.seconds = lock_within(lock, limits.seconds);
      require_usable();
      Budget budget(limits);
      count = engine_->elements(buffer, limit, &budget);
    }
    return nb::make_tuple(count, nb::bytes(reinterpret_cast<const char *>(buffer.data()), buffer.size()));
  }

 private:
  void require_usable() const {
    if (!engine_) {
      throw std::runtime_error("LogicalGroup is unusable after a stopped extend");
    }
  }

  Limits limits_;
  std::unique_ptr<Engine> engine_;
  // Queries share the engine; extend() takes it alone. Taken after the GIL is released.
  mutable std::shared_timed_mutex engine_mutex_;
  std::size_t k_ = 0;
  bool exact_ = false;
};

automorphism_actions::Matrix bit_rows(const BitRows &a) {
  automorphism_actions::Matrix out(a.shape(0));
  for (std::size_t i = 0; i < a.shape(0); ++i) out[i].assign(a.data() + i * a.shape(1), a.data() + (i + 1) * a.shape(1));
  return out;
}

automorphism_actions::IntMatrix int_rows(const IntRows &a) {
  const std::size_t rows = a.shape(0);
  const std::size_t cols = a.shape(1);
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_a(a.data(), rows * cols);
  automorphism_actions::IntMatrix out(rows, automorphism_actions::IntRow(cols));
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const std::int64_t v = aligned_a.data()[i * cols + j];
      if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("integer entry does not fit int");
      }
      out[i][j] = static_cast<int>(v);
    }
  }
  return out;
}

nb::list symp_rows(const automorphism_actions::PackedSymp &m) {
  nb::list rows;
  for (std::size_t r = 0; r < m.rows; ++r) {
    nb::list row;
    for (std::size_t c = 0; c < 2U * m.n; ++c) row.append(automorphism_actions::symp_get(m, r, c) ? 1 : 0);
    rows.append(row);
  }
  return rows;
}

using I64Vector = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<1>, nb::c_contig>;
using I8Vector = nb::ndarray<nb::numpy, const std::int8_t, nb::ndim<1>, nb::c_contig>;
using U8Vector = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>, nb::c_contig>;

// Hand a vector to NumPy without a copy; the capsule owns the buffer.
template <class T>
nb::ndarray<nb::numpy, T> owned_array(std::vector<T> &&values, std::initializer_list<std::size_t> shape) {
  return nb_owned_array::make_owned_ndarray(std::move(values), shape);
}

using I64Rows = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<2>, nb::c_contig>;
using U8Rows = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<2>, nb::c_contig>;

template <class GetSystem>
nb::dict compress_system(GetSystem &&get_system, const I64Rows &qubits, const U8Rows &frames,
                         const I64Vector &cell_ptr) {
  if (qubits.shape(1) != 2U || frames.shape(1) != 2U || frames.shape(0) != qubits.shape(0)) {
    throw std::invalid_argument("options must be given as [options, 2] qubit and frame arrays");
  }
  if (cell_ptr.shape(0) == 0U) throw std::invalid_argument("cell_ptr must have cells + 1 entries");
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_qubits(qubits.data(), qubits.shape(0) * 2U);
  const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_ptr(cell_ptr.data(), cell_ptr.shape(0));
  fold_css::CompressedSystem result;
  {
    nb::gil_scoped_release release;
    result = fold_css::compress(get_system(), aligned_qubits.data(), frames.data(), qubits.shape(0),
                                aligned_ptr.data(), cell_ptr.shape(0) - 1U);
  }
  nb::dict out;
  out["width"] = result.width;
  const std::size_t targets = result.target.size();
  out["target"] = owned_array(std::move(result.target), {targets});
  const std::size_t options = result.option_ptr.size();
  out["option_ptr"] = owned_array(std::move(result.option_ptr), {options});
  const std::size_t bits = result.option_bits.size();
  out["option_bits"] = owned_array(std::move(result.option_bits), {bits});
  return out;
}

// The fold layer system of a dense stabilizer tableau.
class FoldSystem {
 public:
  FoldSystem(const BitRows &rows, const BitRows &class_x, const BitRows &class_z) {
    const std::size_t n = class_x.shape(0);
    if (rows.shape(1) % 2U != 0U || rows.shape(1) / 2U != n || class_z.shape(0) != n ||
        class_z.shape(1) != class_x.shape(1)) {
      throw std::invalid_argument("tableau rows must be r x 2n and the classes n x width each");
    }
    const std::size_t row_count = rows.shape(0);
    const std::uint8_t *row_data = rows.data();
    const std::size_t class_width = class_x.shape(1);
    const std::uint8_t *class_x_data = class_x.data();
    const std::uint8_t *class_z_data = class_z.data();
    nb::gil_scoped_release release;
    system_ = fold_css::dense_system(n, row_count, row_data, class_width, class_x_data, class_z_data);
  }
  nb::dict compress(const I64Rows &qubits, const U8Rows &frames, const I64Vector &cell_ptr) const {
    return compress_system([this]() -> const fold_css::System & { return system_; }, qubits, frames, cell_ptr);
  }

 private:
  fold_css::System system_;
};

// The sparse CSS evaluator of fold layers and monomial automorphisms.
class FoldCss {
 public:
  FoldCss(std::size_t n, std::size_t k, const U8Vector &row_type, const I64Vector &row_ptr, const I64Vector &row_index,
          const BitRows &lx, const BitRows &lz, const BitRows &blocks, const BitRows &phases, int threads) {
    if (row_ptr.shape(0) != row_type.shape(0) + 1U) throw std::invalid_argument("row_ptr must have m + 1 entries");
    const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_row_ptr(row_ptr.data(), row_ptr.shape(0));
    const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_row_index(row_index.data(), row_index.shape(0));
    const std::int64_t nnz = aligned_row_ptr.data()[row_type.shape(0)];
    if (aligned_row_ptr.data()[0] != 0 || nnz < 0 || static_cast<std::size_t>(nnz) != row_index.shape(0)) {
      throw std::invalid_argument("row_ptr does not match row_index");
    }
    if (lx.shape(0) != k || lz.shape(0) != k || (k != 0U && (lx.shape(1) != n || lz.shape(1) != n))) {
      throw std::invalid_argument("logical rows must be k x n");
    }
    if (blocks.shape(0) != 6U || blocks.shape(1) != 4U || phases.shape(0) != 6U || phases.shape(1) != 3U) {
      throw std::invalid_argument("local Clifford tables must be 6 x 4 and 6 x 3");
    }
    fold_css::LocalCliffords local{};
    for (std::size_t i = 0; i < 6U; ++i) {
      for (std::size_t j = 0; j < 4U; ++j) local.block[i][j] = blocks.data()[i * 4U + j];
      for (std::size_t j = 0; j < 3U; ++j) local.phase[i][j] = phases.data()[i * 3U + j];
    }
    nb::gil_scoped_release release;
    context_ = std::make_unique<fold_css::Context>(n, k, row_type.data(), row_type.shape(0), aligned_row_ptr.data(),
                                                   aligned_row_index.data(), lx.data(), lz.data(), local, threads);
  }

  bool paired() const { return context_->paired(); }
  bool monomial_exact() const {
    nb::gil_scoped_release release;
    return context_->monomial_exact();
  }

  nb::dict layer(const I64Vector &perm, const I8Vector &frames, const U8Vector &diag) const {
    const std::size_t n = context_->n();
    if (perm.shape(0) != n || frames.shape(0) != n || diag.shape(0) != n) {
      throw std::invalid_argument("layer arrays must have one entry per qubit");
    }
    const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_perm(perm.data(), n);
    fold_css::LayerResult result;
    {
      nb::gil_scoped_release release;
      result = context_->evaluate_layer(aligned_perm.data(), frames.data(), diag.data());
    }
    return pack(std::move(result));
  }

  nb::dict monomial(const I64Vector &perm, const U8Vector &labels) const {
    const std::size_t n = context_->n();
    if (perm.shape(0) != n || labels.shape(0) != n) throw std::invalid_argument("one entry per qubit is required");
    const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_perm(perm.data(), n);
    fold_css::LayerResult result;
    {
      nb::gil_scoped_release release;
      result = context_->evaluate_monomial(aligned_perm.data(), labels.data());
    }
    return pack(std::move(result));
  }

  nb::dict compress(const I64Rows &qubits, const U8Rows &frames, const I64Vector &cell_ptr) const {
    return compress_system(
        [this]() -> const fold_css::System & { return context_->system(); }, qubits, frames, cell_ptr);
  }

  nb::ndarray<nb::numpy, std::uint8_t> byproduct(const I8Vector &residual) const {
    if (residual.shape(0) != 2U * context_->k()) throw std::invalid_argument("residual must have 2k entries");
    std::vector<std::uint8_t> out;
    {
      nb::gil_scoped_release release;
      out = context_->byproduct(residual.data());
    }
    const std::size_t size = out.size();
    return owned_array(std::move(out), {size});
  }

 private:
  nb::dict pack(fold_css::LayerResult &&result) const {
    nb::dict out;
    const std::size_t m = result.stabilizer_phase.size();
    out["preserves_stabilizers"] = result.preserves_stabilizers;
    out["preserves_normalizer"] = result.preserves_normalizer;
    out["stabilizer_phase"] = owned_array(std::move(result.stabilizer_phase), {m});
    if (result.uact.rows != 0U || result.up.size() != 0U) {
      const std::size_t rows = result.uact.rows;
      const std::size_t words = result.uact.words;
      out["uact_words"] = owned_array(std::move(result.uact.data), {rows, words});
      out["logical_phase"] = owned_array(std::move(result.logical_phase), {rows});
      const std::size_t width = result.up.size();
      out["up"] = owned_array(std::move(result.up), {width});
      const std::size_t comm = result.up_logical_comm.size();
      out["up_logical_comm"] = owned_array(std::move(result.up_logical_comm), {comm});
    }
    return out;
  }

  std::unique_ptr<fold_css::Context> context_;
};

}  // namespace

NB_MODULE(_logical_group_native, m) {
  m.doc() = "Logical Clifford group kernel: exact order, constructive membership, element enumeration.";
  m.def(
      "compile_group",
      [](const nb::object &generators, const nb::object &signs, std::size_t k, bool signed_mode, const nb::dict &limits) {
        return new NativeGroup(generators, signs, k, signed_mode, limits);
      },
      "generators"_a, "signs"_a.none(), "k"_a, "signed_mode"_a, "limits"_a, nb::rv_policy::take_ownership,
      "Compile the stabilizer chain of the group generated by ``generators`` and return it.");
  m.def(
      "fold_css",
      [](std::size_t n, std::size_t k, const U8Vector &row_type, const I64Vector &row_ptr, const I64Vector &row_index,
         const BitRows &lx, const BitRows &lz, const BitRows &blocks, const BitRows &phases, int threads) {
        return new FoldCss(n, k, row_type, row_ptr, row_index, lx, lz, blocks, phases, threads);
      },
      "n"_a, "k"_a, "row_type"_a, "row_ptr"_a, "row_index"_a, "lx"_a, "lz"_a, "blocks"_a, "phases"_a, "threads"_a,
      nb::rv_policy::take_ownership,
      "Build the sparse CSS evaluator of fold layers and monomial automorphisms of one code.");
  m.def(
      "fold_system",
      [](const BitRows &rows, const BitRows &class_x, const BitRows &class_z) {
        return new FoldSystem(rows, class_x, class_z);
      },
      "rows"_a, "class_x"_a, "class_z"_a, nb::rv_policy::take_ownership,
      "Build the fold layer system of a dense tableau from its stabilizer rows and Pauli classes.");
  m.def(
      "stopped_statistics",
      []() -> nb::object {
        const auto &s = stopped_statistics();
        if (!s.set) return nb::none();
        return statistics_dict(s.stats, s.k, s.exact);
      },
      "Statistics of the last compilation or extension on this thread that a limit stopped, or None.");
  m.def(
      "logical_action_order",
      [](const BitRows &logicals, const IntRows &perms, std::size_t max_classes, std::uint64_t seed, double seconds,
         std::uint64_t max_bytes) {
        const std::size_t perm_cells =
            checked_math::checked_mul_size(perms.shape(0), perms.shape(1), "permutation array dimensions overflow");
        const nb_aligned_array::AlignedConstPtr<std::int64_t> aligned_perms(perms.data(), perm_cells);
        logical_action_order::Result result;
        bool timed_out = false;
        {
          nb::gil_scoped_release release;
          // `max_bytes` (0: unlimited) bounds the generators, the action, the classes and the chain; past it
          // the order is undecided.
          const std::uint64_t max_entries =
              max_bytes == 0U ? 0U : std::max<std::uint64_t>(1U, max_bytes / sizeof(int));
          permutation_group::GroupBudget budget(0U, max_entries, seconds);
          try {
            result = logical_action_order::bounded_logical_action_order(
                logicals.data(), logicals.shape(0), logicals.shape(1), aligned_perms.data(), perms.shape(0),
                perms.shape(1), max_classes, seed, budget);
          } catch (const permutation_group::BudgetExceeded &ex) {
            timed_out = ex.timed_out;
            if (!timed_out) throw ResourceLimit(ex.what());
          }
        }
        nb::dict out;
        out["order"] = result.order.empty() ? nb::none() : nb::cast(result.order);
        out["classes"] = result.classes;
        out["checks"] = result.checks;
        out["capped"] = result.capped;
        out["timed_out"] = timed_out;
        return out;
      },
      "logicals"_a, "permutations"_a, "max_classes"_a, "seed"_a, "seconds"_a, "max_bytes"_a = 0,
      "Order of the logical action of the group the tripled-QPCM permutations generate; past `max_bytes` "
      "(0: unlimited) of generator, action, class and chain storage it raises ResourceLimit before allocating it.");
  m.def(
      "automorphism_actions",
      [](const BitRows &s, const BitRows &l, const BitRows &tableau, const IntRows &phases, const BitRows &e,
         const BitRows &einv, const IntRows &perms, int k, int tb_mode,
         bool include_us) {
        const auto s_rows = bit_rows(s), l_rows = bit_rows(l), t_rows = bit_rows(tableau);
        const auto e_rows = bit_rows(e), einv_rows = bit_rows(einv);
        const auto perm_rows = int_rows(perms);
        const auto phase_rows = int_rows(phases);
        if (phase_rows.size() != 1U) throw std::invalid_argument("phases must have shape [1, 2n]");
        std::vector<automorphism_actions::GeneratorSummary> gens;
        {
          nb::gil_scoped_release release;
          gens = automorphism_actions::compute_actions(s_rows, l_rows, t_rows, phase_rows.front(), e_rows, einv_rows,
                                                       perm_rows, k, tb_mode, include_us);
        }
        nb::list generators;
        for (const auto &g : gens) {
          nb::dict item;
          item["index"] = g.index;
          item["qubit_permutation"] = nb::cast(g.qubit_permutation);
          item["single_qubit_cliffords"] = nb::cast(g.single_qubit_cliffords);
          if (include_us) item["us"] = symp_rows(g.us);
          item["us_is_symplectic"] = g.us_is_symplectic;
          item["uact"] = symp_rows(g.uact);
          item["up"] = symp_rows(g.up)[0];
          item["mapped_stabilizers_sign_ok"] = g.mapped_stabilizers_sign_ok;
          item["mapped_logicals_sign_ok"] = g.mapped_logicals_sign_ok;
          generators.append(item);
        }
        nb::dict out;
        out["status"] = "ok";
        out["generator_count"] = gens.size();
        out["physical_symplectic_included"] = include_us;
        out["tb_mode"] = tb_mode;
        out["k"] = k;
        out["generators"] = generators;
        return out;
      },
      "stabilizers"_a, "logicals"_a, "tableau"_a, "phases"_a, "e"_a, "einv"_a, "permutations"_a, "k"_a,
      "tb_mode"_a, "include_us"_a,
      "Convert permutation generators to exact physical/logical Clifford actions.");
  // Registers the Python exception type; constructing the temporary is the nanobind idiom.
  nb::exception<ResourceLimit>(m, "ResourceLimit");  // NOLINT(bugprone-unused-raii,bugprone-throw-keyword-missing)
  nb::class_<FoldCss>(m, "FoldCss")
      .def_prop_ro("paired", &FoldCss::paired)
      .def_prop_ro("monomial_exact", &FoldCss::monomial_exact)
      .def("layer", &FoldCss::layer, "perm"_a, "frames"_a, "diag"_a)
      .def("monomial", &FoldCss::monomial, "perm"_a, "labels"_a)
      .def("byproduct", &FoldCss::byproduct, "residual"_a)
      .def("compress", &FoldCss::compress, "qubits"_a, "frames"_a, "cell_ptr"_a);
  nb::class_<FoldSystem>(m, "FoldSystem").def("compress", &FoldSystem::compress, "qubits"_a, "frames"_a, "cell_ptr"_a);
  nb::class_<NativeGroup>(m, "LogicalGroupNative")
      .def_prop_ro("usable", &NativeGroup::usable)
      .def("is_abelian", &NativeGroup::is_abelian, "seconds"_a)
      .def("statistics", &NativeGroup::statistics)
      .def("membership", &NativeGroup::membership, "targets"_a, "signs"_a.none(), "with_word"_a, "verify"_a,
           "max_nodes"_a, "seconds"_a, "threads"_a = 1)
      .def("elements", &NativeGroup::elements, "limit"_a, "seconds"_a = 0.0)
      .def("element_orders", &NativeGroup::element_orders, "limit"_a, "seconds"_a)
      .def("extend", &NativeGroup::extend, "generators"_a, "signs"_a.none(), "limits"_a);
}
