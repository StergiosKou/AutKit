// tableau.hpp
// Packed row [X|Z] tableaus and exact Hermitian-Pauli actions.
//
// Structure:
//   §1. Bit-Packed Row Words & Symplectic Pairing (Bits, Point, zx_count)
//   §2. Packed Pauli Tableau & Symplectic Validation (Tableau, validate)
//   §3. Base-Point Movement, Hermitian Action, Composition & Inversion
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "budget.hpp"
#include "../algebra/bit_scan.hpp"
#include "../algebra/packed_words.hpp"
#include "../algebra/packed_popcount.hpp"
#include "../algebra/splitmix64.hpp"

namespace logical_group {

// ============================================================================
// §1. Bit-Packed Row Words & Symplectic Pairing (Bits, Point, zx_count)
// ============================================================================

inline unsigned popcount(U64 x) noexcept { return unsigned(packed_popcount::popcount64(x)); }
inline unsigned trailing(U64 x) noexcept { return bit_scan::ctz64(x); }  // precondition x != 0
template<std::size_t W> struct Bits {
  std::array<U64,W> words{};
  bool bit(std::size_t i) const noexcept { return (words[i/64] >> (i%64)) & 1; }
  void set(std::size_t i) noexcept { words[i/64] |= U64(1) << (i%64); }
  // Narrow/medium rows xor inline: the dispatched kernel pays off only on wide rows.
  Bits& operator^=(const Bits& b) noexcept {
    if constexpr(W<=8) { for(std::size_t w=0;w<W;++w) words[w]^=b.words[w]; }
    else packed_words::xor_words(words.data(),b.words.data(),W);
    return *this;
  }
  bool operator==(const Bits& b) const noexcept {
    for(std::size_t w=0;w<W;++w) if(words[w]!=b.words[w]) return false;
    return true;
  }
  bool operator!=(const Bits& b) const noexcept { return !(*this==b); }
  bool valid_width(std::size_t d) const noexcept {
    if (d >= 64 * W) return true;
    if ((d & 63U) != 0U && (words[d >> 6U] >> (d & 63U)) != 0U) return false;
    for (std::size_t w = (d + 63U) >> 6U; w < W; ++w) {
      if (words[w] != 0U) return false;
    }
    return true;
  }
};
template<std::size_t W> struct Point {
  Bits<W> bits; bool sign = false;
  bool operator==(const Point& p) const noexcept { return bits==p.bits && sign==p.sign; }
};
template<std::size_t W> struct PointHash {
  std::size_t operator()(const Point<W>& p) const noexcept {
    return std::size_t(splitmix64_words(p.bits.words.data(), W, U64(p.sign)));
  }
};
// Extract up to 64 consecutive bits, safely across word boundaries.
template<std::size_t W> inline U64 slice(const Bits<W>& a, std::size_t offset) noexcept {
  auto i=offset/64, r=offset%64;
  if (i>=W) return 0;
  U64 out=a.words[i]>>r;
  if (r && i+1<W) out |= a.words[i+1]<<(64-r);
  return out;
}
template<std::size_t W> inline unsigned zx_count(const Bits<W>& a,const Bits<W>& b,std::size_t k) noexcept {
  if constexpr (W == 1) {
    if (k >= 64) return 0;
    const U64 mask = (U64(1) << k) - 1;
    return popcount(((a.words[0] >> k) & b.words[0]) & mask);
  }
  unsigned n=0;
  for (std::size_t q=0;q<k;q+=64) {
    auto len=std::min<std::size_t>(64,k-q);
    U64 mask=len==64?~U64(0):(U64(1)<<len)-1;
    n+=popcount(slice(a,k+q)&b.words[q>>6U]&mask);
  }
  return n;
}
// ============================================================================
// §2. Packed Pauli Tableau & Symplectic Validation (Tableau, validate)
// ============================================================================

template<std::size_t W> struct Tableau {
  std::size_t k=0; bool signed_mode=false;
  std::vector<Bits<W>> rows;
  Bits<W> signs;
  Tableau()=default;
  Tableau(std::size_t qubits,bool exact) : k(qubits),signed_mode(exact) {
    if (k>32*W) throw std::invalid_argument("packed width is too small");
    rows.resize(2*k);
  }
  static Tableau identity(std::size_t k,bool exact) {
    Tableau a(k,exact); for(std::size_t i=0;i<2*k;++i) a.rows[i].set(i); return a;
  }
 private:
  template<std::size_t> friend struct EngineImpl;
  // Shared transports pack once; Group's public entrypoints validate once.
  static Tableau parse_bytes(const std::uint8_t* data,std::size_t k,bool exact,const std::uint8_t* s,Budget* budget) {
    Tableau a(k,exact); const auto d=2*k;
    if (d && !data) throw std::invalid_argument("null matrix buffer");
    if (exact && d && !s) throw std::invalid_argument("signed mode requires explicit basis-image signs");
    if (!exact && s) throw std::invalid_argument("unsigned mode rejects phase signs");
    for(std::size_t i=0;i<d;++i) {
      if(budget) budget->poll(i);
      for(std::size_t j=0;j<d;++j) {
        auto b=data[i*d+j]; if(b>1) throw std::invalid_argument("matrix is not strictly binary");
        if(b) a.rows[i].set(j);
      }
      if(exact) { if(s[i]>1) throw std::invalid_argument("signs are not binary"); if(s[i]) a.signs.set(i); }
    }
    return a;
  }
 public:
  void validate(Budget* budget=nullptr) const {
    auto d=2*k;
    if (d>64*W || rows.size()!=d || !signs.valid_width(d)) throw std::invalid_argument("invalid tableau shape");
    if (!signed_mode && signs!=Bits<W>{}) throw std::invalid_argument("unsigned tableau has nonzero signs");
    for(const auto& r:rows) if(!r.valid_width(d)) throw std::invalid_argument("bits beyond matrix dimension");
    const std::size_t active_w = (d + 63U) >> 6U;
    // Pre-swap [X|Z] -> [Z|X] once per row so the O(k^2) symplectic pairing
    // reduces to aligned word AND-XOR + a single parity popcount per pair.
    std::vector<Bits<W>> swapped(d);
    for (std::size_t i = 0; i < d; ++i) {
      if constexpr (W == 1) {
        const U64 mask = k == 0 ? 0ULL : ((U64(1) << k) - 1U);
        const U64 w0 = rows[i].words[0];
        swapped[i].words[0] = ((w0 >> k) & mask) | ((w0 & mask) << k);
      } else {
        for (std::size_t q = 0; q < k; q += 64U) {
          const auto len = std::min<std::size_t>(64U, k - q);
          const U64 mask = len == 64U ? ~U64(0) : ((U64(1) << len) - 1U);
          swapped[i].words[q >> 6U] |= slice(rows[i], k + q) & mask;
          const U64 x_chunk = rows[i].words[q >> 6U] & mask;
          const std::size_t dst = k + q;
          const std::size_t wi = dst >> 6U;
          const std::size_t wr = dst & 63U;
          swapped[i].words[wi] |= x_chunk << wr;
          if (wr != 0U && wi + 1U < W) {
            swapped[i].words[wi + 1U] |= x_chunk >> (64U - wr);
          }
        }
      }
    }
    for(std::size_t i=0;i<d;++i) {
      if(budget) budget->poll(i);
      // This alternating form has zero diagonal and symmetric off-diagonal
      // pairings over GF(2), so one triangle proves the full matrix identity.
      const auto& si = swapped[i].words;
      for(std::size_t j=i+1;j<d;++j) {
        unsigned p = 0U;
        if constexpr (W == 1) {
          p = popcount(si[0] & rows[j].words[0]) & 1U;
        } else {
          p = static_cast<unsigned>(packed_words::dot_parity_words(si.data(), rows[j].words.data(), active_w));
        }
        const unsigned want = unsigned(i<k && j==i+k);
        if(p!=want) throw std::invalid_argument("matrix is not symplectic in row [X|Z] convention");
      }
    }
  }
  bool operator==(const Tableau& b) const noexcept { return k==b.k && signed_mode==b.signed_mode && rows==b.rows && signs==b.signs; }
  bool operator!=(const Tableau& b) const noexcept { return !(*this==b); }
  // --------------------------------------------------------------------------
  // §3. Base-Point Movement, Hermitian Action, Composition & Inversion
  // --------------------------------------------------------------------------
  std::size_t first_moved() const noexcept {
    for(std::size_t i=0;i<2*k;++i) {
      if (signed_mode && signs.bit(i)) return i;
      const auto target_w = i / 64;
      const auto target_mask = U64(1) << (i % 64);
      if (rows[i].words[target_w] != target_mask) return i;
      if constexpr (W > 1) {
        for (std::size_t w = 0; w < W; ++w) {
          if (w != target_w && rows[i].words[w] != 0U) return i;
        }
      }
    }
    return 2*k;
  }
  bool is_identity() const noexcept { return first_moved()==2*k; }
  // Internal action: point width and phase mode have already been checked.
  Point<W> act(Point<W> p) const {
    Point<W> out;
    if (!signed_mode) {
      for(std::size_t w=0;w<W;++w) {
        U64 todo=p.bits.words[w];
        while(todo) {
          const auto i=64*w+trailing(todo); todo&=todo-1;
          out.bits^=rows[i];
        }
      }
      return out;
    }
    unsigned phase=2U*unsigned(p.sign)+zx_count(p.bits,p.bits,k);
    for(std::size_t w=0;w<W;++w) {
      U64 todo=p.bits.words[w];
      while(todo) {
        const auto i=64*w+trailing(todo); todo&=todo-1;
        phase+=2U*unsigned(signs.bit(i))+zx_count(rows[i],rows[i],k)+2U*zx_count(out.bits,rows[i],k);
        out.bits^=rows[i];
      }
    }
    phase=(phase-zx_count(out.bits,out.bits,k))&3U;
    if(phase&1U) throw std::logic_error("Hermitian Pauli acquired imaginary phase");
    out.sign=bool(phase>>1);
    return out;
  }
  // `out` = this then `b`, reusing the storage of `out`, which must be
  // neither operand.
  void then_into(const Tableau& b,Tableau& out,Budget* budget=nullptr) const {
    if(k!=b.k || signed_mode!=b.signed_mode) throw std::invalid_argument("incompatible tableaus");
    out.k=k;out.signed_mode=signed_mode;out.rows.resize(2*k);out.signs=Bits<W>{};
    for(std::size_t i=0;i<2*k;++i) {
      // Callers tick for each product. One-word tableaus finish well within
      // that polling interval; wider products also poll every 32 rows.
      if constexpr(W>1) if(budget && (i&31U)==0) budget->check_time();
      auto p=b.act({rows[i],signed_mode&&signs.bit(i)}); out.rows[i]=p.bits;
      if(p.sign) out.signs.set(i);
    }
  }
  Tableau then(const Tableau& b,Budget* budget=nullptr) const {
    Tableau out;then_into(b,out,budget);return out;
  }
  // For a certified symplectic matrix, inverse is J F^T J, no elimination.
  Tableau inverse(Budget* budget=nullptr) const {
    Tableau out(k,signed_mode);
    const auto swap=[&](std::size_t i){ return i<k?i+k:i-k; };
    for(std::size_t j=0;j<2*k;++j) {
      if constexpr(W>1) if(budget && (j&31U)==0) budget->check_time();
      const auto& src=rows[swap(j)];
      for(std::size_t w=0;w<W;++w) {
        for(U64 todo=src.words[w];todo;todo&=todo-1) {
          const auto col=64*w+trailing(todo);
          if(col<2*k) out.rows[swap(col)].set(j);
        }
      }
    }
    if(signed_mode) for(std::size_t i=0;i<2*k;++i) {
      if constexpr(W>1) if(budget && (i&31U)==0) budget->check_time();
      if(act({out.rows[i],false}).sign) out.signs.set(i);
    }
    return out;
  }
};
template<std::size_t W> struct TableauHash {
  std::size_t operator()(const Tableau<W>& a) const noexcept {
    U64 h=splitmix64(a.k)^U64(a.signed_mode);
    for(const auto& r:a.rows) h=splitmix64_words(r.words.data(),W,h);
    h=splitmix64_words(a.signs.words.data(),W,h);
    return std::size_t(h);
  }
};
}  // namespace logical_group
