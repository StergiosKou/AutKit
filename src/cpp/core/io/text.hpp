// Shared ASCII text parsing helpers for native command-line tools.
//
// These helpers implement only the plain token grammar used by
// matrix, permutation, and small JSON-ish CLI payload parsers: comma or ASCII
// whitespace separators, with no quoting or escaping. Keep richer parsers local
// to the format that owns those rules.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace native_common {

// Removes leading and trailing ASCII whitespace without reallocating.
static inline void trim_ascii_in_place(std::string &s) {
  std::size_t begin = 0U;
  while (begin < s.size() &&
         std::isspace(static_cast<unsigned char>(s[begin]))) {
    ++begin;
  }
  std::size_t end = s.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(s[end - 1U]))) {
    --end;
  }
  s.erase(end);
  if (begin != 0U) {
    s.erase(0U, begin);
  }
}

static inline std::string trim_ascii(std::string s) {
  trim_ascii_in_place(s);
  return s;
}

static inline std::string ascii_to_lower(std::string s) {
  for (char &ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

// Numeric tokens cross several public CLI and text-transport boundaries.  The
// standard stoi/stoul family accepts a valid prefix (for example, "2junk"),
// which can silently change a graph, permutation, or search budget.  Keep one
// locale-independent integer grammar here and require every caller to consume
// the complete token.  Leading '+' and surrounding whitespace are rejected;
// tokenizers should remove separators before calling these helpers.
static inline bool try_parse_ascii_u64(const char *first, const char *last, std::uint64_t &out) {
  if (first == last) {
    return false;
  }
  std::uint64_t value = 0ULL;
  for (const char *cursor = first; cursor != last; ++cursor) {
    const char ch = *cursor;
    if (ch < '0' || ch > '9') {
      return false;
    }
    const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
    if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
      return false;
    }
    value = value * 10ULL + digit;
  }
  out = value;
  return true;
}

static inline bool try_parse_ascii_u64(const std::string &text, std::uint64_t &out) {
  return try_parse_ascii_u64(text.data(), text.data() + text.size(), out);
}

static inline bool try_parse_ascii_i64(const std::string &text, std::int64_t &out) {
  if (text.empty() || text[0] == '+') {
    return false;
  }
  const bool negative = text[0] == '-';
  const std::size_t start = negative ? 1U : 0U;
  if (start == text.size()) {
    return false;
  }
  std::uint64_t magnitude = 0ULL;
  if (!try_parse_ascii_u64(text.data() + start, text.data() + text.size(), magnitude)) {
    return false;
  }
  const std::uint64_t negative_limit =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL;
  if (negative) {
    if (magnitude > negative_limit) {
      return false;
    }
    if (magnitude == negative_limit) {
      out = std::numeric_limits<std::int64_t>::min();
    } else {
      out = -static_cast<std::int64_t>(magnitude);
    }
    return true;
  }
  if (magnitude > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    return false;
  }
  out = static_cast<std::int64_t>(magnitude);
  return true;
}

[[noreturn]] static inline void throw_invalid_ascii_number(
    const std::string &label, const std::string &text, const char *kind) {
  throw std::runtime_error(
      "invalid " + std::string(kind) + " for " + label + ": '" + text + "'");
}

static inline std::uint64_t parse_ascii_u64(
    const std::string &text,
    std::uint64_t minimum,
    std::uint64_t maximum,
    const std::string &label) {
  std::uint64_t value = 0ULL;
  if (!try_parse_ascii_u64(text, value) || value < minimum || value > maximum) {
    throw_invalid_ascii_number(label, text, "unsigned ASCII decimal integer");
  }
  return value;
}

static inline std::int64_t parse_ascii_i64(
    const std::string &text,
    std::int64_t minimum,
    std::int64_t maximum,
    const std::string &label) {
  std::int64_t value = 0;
  if (!try_parse_ascii_i64(text, value) || value < minimum || value > maximum) {
    throw_invalid_ascii_number(label, text, "ASCII decimal integer");
  }
  return value;
}

static inline int parse_ascii_int(
    const std::string &text, int minimum, int maximum, const std::string &label) {
  return static_cast<int>(parse_ascii_i64(
      text,
      static_cast<std::int64_t>(minimum),
      static_cast<std::int64_t>(maximum),
      label));
}

static inline std::size_t parse_ascii_size(
    const std::string &text,
    std::size_t minimum,
    std::size_t maximum,
    const std::string &label) {
  const std::uint64_t host_max =
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
  const std::uint64_t requested_max = static_cast<std::uint64_t>(maximum);
  return static_cast<std::size_t>(parse_ascii_u64(
      text,
      static_cast<std::uint64_t>(minimum),
      std::min(host_max, requested_max),
      label));
}

static inline bool has_ascii_decimal_grammar(const std::string &text) {
  if (text.empty() || text[0] == '+') {
    return false;
  }
  std::size_t i = text[0] == '-' ? 1U : 0U;
  if (i == text.size()) {
    return false;
  }
  bool have_digit = false;
  while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
    have_digit = true;
    ++i;
  }
  if (i < text.size() && text[i] == '.') {
    ++i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
      have_digit = true;
      ++i;
    }
  }
  if (!have_digit) {
    return false;
  }
  if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
    ++i;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
      ++i;
    }
    const std::size_t exponent_start = i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
      ++i;
    }
    if (i == exponent_start) {
      return false;
    }
  }
  return i == text.size();
}

static inline double parse_ascii_double(
    const std::string &text, double minimum, double maximum, const std::string &label) {
  if (!has_ascii_decimal_grammar(text)) {
    throw_invalid_ascii_number(label, text, "finite ASCII decimal number");
  }
  // Floating-point std::from_chars needs macOS 26 in Apple's libc++, so a
  // classic-locale stream parses the already-validated decimal grammar.
  double value = 0.0;
  std::istringstream stream(text);
  stream.imbue(std::locale::classic());
  stream >> value;
  const bool consumed = !stream.fail() && stream.peek() == std::char_traits<char>::eof();
  if (!consumed || !std::isfinite(value) || value < minimum || value > maximum) {
    throw_invalid_ascii_number(label, text, "finite ASCII decimal number");
  }
  return value;
}

}  // namespace native_common
