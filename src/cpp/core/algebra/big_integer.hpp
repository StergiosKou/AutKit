// Non-negative arbitrary-precision integers for group orders, and the one
// order-expression grammar: a product of factors `d` or `d^e` (decimal digits,
// spaces allowed), e.g. `2^4 * 3 * 7`. The empty expression is 1.
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace big_integer {

struct BigInt {
  static constexpr std::uint32_t BASE = 1000000000U;
  // Little-endian base-1e9 limbs; zero is a single zero limb.
  std::vector<std::uint32_t> d;

  BigInt() : d(1, 0U) {}
  explicit BigInt(std::uint64_t value) {
    d.clear();
    do {
      d.push_back(static_cast<std::uint32_t>(value % BASE));
      value /= BASE;
    } while (value > 0U);
  }
  explicit BigInt(std::string_view digits) : d(1, 0U) {
    if (digits.empty()) {
      throw std::runtime_error("empty decimal integer");
    }
    for (char ch : digits) {
      if (!std::isdigit(static_cast<unsigned char>(ch))) {
        throw std::runtime_error("invalid decimal integer: " + std::string(digits));
      }
      mul_small(10U);
      add_small(static_cast<std::uint32_t>(ch - '0'));
    }
  }

  void trim() {
    while (d.size() > 1U && d.back() == 0U) {
      d.pop_back();
    }
  }

  void add_small(std::uint32_t x) {
    std::uint64_t carry = x;
    for (std::size_t i = 0; carry > 0U; ++i) {
      if (i == d.size()) {
        d.push_back(0U);
      }
      const std::uint64_t cur = static_cast<std::uint64_t>(d[i]) + carry;
      d[i] = static_cast<std::uint32_t>(cur % BASE);
      carry = cur / BASE;
    }
  }

  void mul_small(std::uint32_t x) {
    if (x == 0U) {
      d.assign(1, 0U);
      return;
    }
    std::uint64_t carry = 0U;
    for (std::uint32_t &limb : d) {
      const std::uint64_t cur = static_cast<std::uint64_t>(limb) * x + carry;
      limb = static_cast<std::uint32_t>(cur % BASE);
      carry = cur / BASE;
    }
    while (carry > 0U) {
      d.push_back(static_cast<std::uint32_t>(carry % BASE));
      carry /= BASE;
    }
  }

  static BigInt multiply(const BigInt &a, const BigInt &b) {
    BigInt out;
    out.d.assign(a.d.size() + b.d.size(), 0U);
    for (std::size_t i = 0; i < a.d.size(); ++i) {
      std::uint64_t carry = 0U;
      for (std::size_t j = 0; j < b.d.size(); ++j) {
        const std::uint64_t cur = static_cast<std::uint64_t>(out.d[i + j]) +
                                  static_cast<std::uint64_t>(a.d[i]) * b.d[j] + carry;
        out.d[i + j] = static_cast<std::uint32_t>(cur % BASE);
        carry = cur / BASE;
      }
      for (std::size_t k = i + b.d.size(); carry > 0U; ++k) {
        if (k == out.d.size()) {
          out.d.push_back(0U);
        }
        const std::uint64_t cur = static_cast<std::uint64_t>(out.d[k]) + carry;
        out.d[k] = static_cast<std::uint32_t>(cur % BASE);
        carry = cur / BASE;
      }
    }
    out.trim();
    return out;
  }

  BigInt &operator*=(const BigInt &other) {
    *this = multiply(*this, other);
    return *this;
  }

  void mul_u64(std::uint64_t x) {
    if (x < BASE) {
      mul_small(static_cast<std::uint32_t>(x));
    } else {
      *this = multiply(*this, BigInt(x));
    }
  }

  bool operator==(const BigInt &other) const { return d == other.d; }

  bool operator<(const BigInt &other) const {
    if (d.size() != other.d.size()) {
      return d.size() < other.d.size();
    }
    for (std::size_t i = d.size(); i-- > 0U;) {
      if (d[i] != other.d[i]) {
        return d[i] < other.d[i];
      }
    }
    return false;
  }

  // Number of decimal digits.
  std::size_t decimal_size() const {
    std::uint32_t top = d.back();
    std::size_t top_digits = 1U;
    while (top >= 10U) {
      top /= 10U;
      ++top_digits;
    }
    if (d.size() - 1U > (std::numeric_limits<std::size_t>::max() - top_digits) / 9U) {
      throw std::length_error("order text length overflow");
    }
    return top_digits + 9U * (d.size() - 1U);
  }

  // Writes exactly decimal_size() digits to `dst`.
  void write_decimal(char *dst) const {
    const std::size_t size = decimal_size();
    std::uint32_t top = d.back();
    const std::size_t top_digits = size - 9U * (d.size() - 1U);
    for (std::size_t i = top_digits; i-- > 0U;) {
      dst[i] = static_cast<char>('0' + top % 10U);
      top /= 10U;
    }
    std::size_t offset = top_digits;
    for (std::size_t limb = d.size() - 1U; limb-- > 0U;) {
      std::uint32_t value = d[limb];
      for (std::size_t digit = 9U; digit-- > 0U;) {
        dst[offset + digit] = static_cast<char>('0' + value % 10U);
        value /= 10U;
      }
      offset += 9U;
    }
  }

  std::string str() const {
    std::string out(decimal_size(), '0');
    write_decimal(out.data());
    return out;
  }
};

inline BigInt ipow(BigInt base, std::uint64_t exp) {
  BigInt result(1U);
  while (exp > 0U) {
    if ((exp & 1U) != 0U) {
      result *= base;
    }
    exp >>= 1U;
    if (exp > 0U) {
      base *= base;
    }
  }
  return result;
}

template <class It>
inline BigInt product_u64(It first, It last) {
  BigInt out(1U);
  for (; first != last; ++first) {
    const auto factor = static_cast<std::uint64_t>(*first);
    if (factor != 1U) {
      out.mul_u64(factor);
    }
  }
  return out;
}

// Validates an order expression and bounds the decimal digits of its value
// before any big-integer work, so a caller can admit the memory first.
inline std::uint64_t order_expression_digit_bound(std::string_view expr) {
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  const auto add = [](std::uint64_t a, std::uint64_t b) { return a > kMax - b ? kMax : a + b; };
  const auto mul = [](std::uint64_t a, std::uint64_t b) { return a != 0U && b > kMax / a ? kMax : a * b; };
  std::size_t i = 0U;
  const auto skip_space = [&]() {
    while (i < expr.size() && std::isspace(static_cast<unsigned char>(expr[i]))) {
      ++i;
    }
  };
  skip_space();
  if (i == expr.size()) {
    return 1U;
  }
  std::uint64_t digits = 1U;
  while (true) {
    skip_space();
    std::uint64_t base_digits = 0U;
    bool nonzero = false;
    while (i < expr.size() && std::isdigit(static_cast<unsigned char>(expr[i]))) {
      nonzero = nonzero || expr[i] != '0';
      base_digits = add(base_digits, 1U);
      ++i;
    }
    if (base_digits == 0U || !nonzero) {
      throw std::runtime_error("malformed order expression");
    }
    skip_space();
    std::uint64_t exponent = 1U;
    if (i < expr.size() && expr[i] == '^') {
      ++i;
      skip_space();
      exponent = 0U;
      bool saw_exponent = false;
      while (i < expr.size() && std::isdigit(static_cast<unsigned char>(expr[i]))) {
        saw_exponent = true;
        exponent = add(mul(exponent, 10U), static_cast<std::uint64_t>(expr[i] - '0'));
        ++i;
      }
      if (!saw_exponent) {
        throw std::runtime_error("malformed order expression");
      }
      if (exponent > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("order exponent exceeds the native range");
      }
      skip_space();
    }
    digits = add(digits, mul(base_digits, exponent));
    if (i == expr.size()) {
      return digits;
    }
    if (expr[i] != '*') {
      throw std::runtime_error("malformed order expression");
    }
    ++i;
    skip_space();
    if (i == expr.size()) {
      throw std::runtime_error("malformed order expression");
    }
  }
}

// The value of an order expression; validate (and admit) it with
// order_expression_digit_bound first.
inline BigInt parse_order_expression(std::string_view expr) {
  (void)order_expression_digit_bound(expr);
  std::string compact;
  compact.reserve(expr.size());
  for (char ch : expr) {
    if (!std::isspace(static_cast<unsigned char>(ch))) {
      compact.push_back(ch);
    }
  }
  BigInt value(1U);
  std::size_t i = 0U;
  while (i < compact.size()) {
    std::size_t j = compact.find('*', i);
    if (j == std::string::npos) {
      j = compact.size();
    }
    const std::string_view factor(compact.data() + i, j - i);
    const std::size_t hat = factor.find('^');
    if (hat == std::string_view::npos) {
      value *= BigInt(factor);
    } else {
      std::uint64_t exp = 0U;
      for (char ch : factor.substr(hat + 1U)) {
        exp = exp * 10U + static_cast<std::uint64_t>(ch - '0');
      }
      value *= ipow(BigInt(factor.substr(0, hat)), exp);
    }
    i = j + 1U;
  }
  return value;
}

}  // namespace big_integer
