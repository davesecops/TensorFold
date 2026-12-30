// Strict RFC 8259 JSON parser/validator for safetensors index and shard headers.
// Decodes string escapes (including UTF-16 surrogate pairs) to UTF-8 before key/value checks,
// rejects duplicate decoded keys at every nesting level, rejects leading-zero numbers,
// invalid escapes, unescaped control chars, invalid UTF-8, and bare NaN/Infinity.
#ifndef LANEQ_BENCH_JSON_STRICT_H
#define LANEQ_BENCH_JSON_STRICT_H

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace laneq {

class StrictJsonParser {
 public:
  static constexpr int kMaxDepth = 64;

  StrictJsonParser(const std::string& text, std::string& err)
      : s_(text), end_(text.size()), err_(err) {}

  void skip_ws() {
    while (pos_ < end_ &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }

  bool at_eof() {
    skip_ws();
    return pos_ == end_;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (pos_ >= end_ || s_[pos_] != '"') { return fail("expected '\"' starting JSON string"); }
    ++pos_;
    out.clear();
    while (pos_ < end_) {
      unsigned char uc = static_cast<unsigned char>(s_[pos_]);
      if (uc == '"') {
        ++pos_;
        return true;
      }
      if (uc < 0x20u) {
        return fail("unescaped control character in JSON string");
      }
      if (uc == '\\') {
        ++pos_;
        if (pos_ >= end_) return fail("unterminated escape sequence in JSON string");
        char esc = s_[pos_++];
        switch (esc) {
          case '"':  out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/'); break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u': {
            uint32_t u1 = 0u;
            if (!parse_hex4(u1)) return fail("invalid \\uXXXX escape in JSON string");
            uint32_t cp = u1;
            if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
              if (pos_ + 2u > end_ || s_[pos_] != '\\' || s_[pos_ + 1u] != 'u') {
                return fail("lone high UTF-16 surrogate in JSON string");
              }
              pos_ += 2u;
              uint32_t u2 = 0u;
              if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                return fail("invalid low UTF-16 surrogate in JSON string");
              }
              cp = 0x10000u + ((u1 - 0xD800u) << 10) + (u2 - 0xDC00u);
            } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
              return fail("lone low UTF-16 surrogate in JSON string");
            }
            if (!append_utf8(cp, out)) return fail("invalid Unicode scalar in JSON string");
            break;
          }
          default:
            return fail("invalid escape character in JSON string");
        }
        continue;
      }
      if (uc < 0x80u) {
        out.push_back(static_cast<char>(uc));
        ++pos_;
      } else {
        if (!copy_valid_utf8_char(out)) return false;
      }
    }
    return fail("unterminated JSON string");
  }

  bool parse_u64_strict(uint64_t& out) {
    skip_ws();
    if (pos_ >= end_ || s_[pos_] < '0' || s_[pos_] > '9') {
      return fail("expected non-negative JSON integer");
    }
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
        return fail("leading zero in JSON integer");
      }
      if (pos_ < end_ && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
        return fail("expected integer, got fractional/exponent JSON number");
      }
      out = 0ull;
      return true;
    }
    uint64_t v = 0ull;
    while (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
      uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
      if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) {
        return fail("uint64 overflow in JSON integer");
      }
      v = v * 10ull + d;
    }
    if (pos_ < end_ && (s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E')) {
      return fail("expected integer, got fractional/exponent JSON number");
    }
    out = v;
    return true;
  }

  bool parse_u64_array(std::vector<uint64_t>& out) {
    out.clear();
    skip_ws();
    if (pos_ >= end_ || s_[pos_] != '[') return fail("expected '[' starting JSON array");
    ++pos_;
    skip_ws();
    if (pos_ < end_ && s_[pos_] == ']') { ++pos_; return true; }
    while (true) {
      uint64_t v = 0ull;
      if (!parse_u64_strict(v)) return false;
      out.push_back(v);
      skip_ws();
      if (pos_ < end_ && s_[pos_] == ',') { ++pos_; continue; }
      if (pos_ < end_ && s_[pos_] == ']') { ++pos_; return true; }
      return fail("expected ',' or ']' in JSON integer array");
    }
  }

  bool parse_number() {
    skip_ws();
    if (pos_ < end_ && s_[pos_] == '-') ++pos_;
    if (pos_ >= end_ || s_[pos_] < '0' || s_[pos_] > '9') {
      return fail("invalid JSON number");
    }
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
        return fail("leading zero in JSON number");
      }
    } else {
      while (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < end_ && s_[pos_] == '.') {
      ++pos_;
      if (pos_ >= end_ || s_[pos_] < '0' || s_[pos_] > '9') {
        return fail("missing fractional digits in JSON number");
      }
      while (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < end_ && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < end_ && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= end_ || s_[pos_] < '0' || s_[pos_] > '9') {
        return fail("missing exponent digits in JSON number");
      }
      while (pos_ < end_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    return true;
  }

  template <typename Fn>
  bool parse_object(int depth, Fn&& on_entry) {
    if (depth > kMaxDepth) return fail("JSON nesting depth exceeded");
    skip_ws();
    if (pos_ >= end_ || s_[pos_] != '{') return fail("expected '{' starting JSON object");
    ++pos_;
    skip_ws();
    if (pos_ < end_ && s_[pos_] == '}') { ++pos_; return true; }
    std::unordered_set<std::string> seen;
    while (true) {
      std::string key;
      if (!parse_string(key)) return false;
      if (!seen.insert(key).second) {
        return fail("duplicate decoded JSON key: " + key);
      }
      skip_ws();
      if (pos_ >= end_ || s_[pos_] != ':') return fail("expected ':' after JSON key " + key);
      ++pos_;
      if (!on_entry(key)) return false;
      skip_ws();
      if (pos_ < end_ && s_[pos_] == ',') { ++pos_; continue; }
      if (pos_ < end_ && s_[pos_] == '}') { ++pos_; return true; }
      return fail("expected ',' or '}' in JSON object");
    }
  }

  bool parse_value(int depth) {
    if (depth > kMaxDepth) return fail("JSON nesting depth exceeded");
    skip_ws();
    if (pos_ >= end_) return fail("unexpected end of JSON input");
    char c = s_[pos_];
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{') {
      return parse_object(depth + 1, [&](const std::string&) -> bool {
        return parse_value(depth + 1);
      });
    }
    if (c == '[') {
      ++pos_;
      skip_ws();
      if (pos_ < end_ && s_[pos_] == ']') { ++pos_; return true; }
      while (true) {
        if (!parse_value(depth + 1)) return false;
        skip_ws();
        if (pos_ < end_ && s_[pos_] == ',') { ++pos_; continue; }
        if (pos_ < end_ && s_[pos_] == ']') { ++pos_; return true; }
        return fail("expected ',' or ']' in JSON array");
      }
    }
    if (c == 't') return parse_literal("true");
    if (c == 'f') return parse_literal("false");
    if (c == 'n') return parse_literal("null");
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    return fail("invalid JSON value token");
  }

  template <typename Fn>
  bool parse_root_object(Fn&& on_entry) {
    if (!parse_object(0, std::forward<Fn>(on_entry))) return false;
    if (!at_eof()) return fail("trailing tokens after root JSON object");
    return true;
  }

 private:
  bool fail(const std::string& msg) {
    if (err_.empty()) err_ = msg;
    return false;
  }

  bool parse_literal(const char* lit) {
    size_t n = 0u;
    while (lit[n] != '\0') ++n;
    if (pos_ + n > end_ || s_.compare(pos_, n, lit) != 0) {
      return fail(std::string("invalid JSON literal (expected ") + lit + ")");
    }
    pos_ += n;
    return true;
  }

  bool parse_hex4(uint32_t& out) {
    if (pos_ + 4u > end_) return false;
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      uint32_t d = 0u;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else return false;
      v = (v << 4) | d;
    }
    out = v;
    return true;
  }

  static bool append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      if (cp >= 0xD800u && cp <= 0xDFFFu) return false;
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      return false;
    }
    return true;
  }

  bool copy_valid_utf8_char(std::string& out) {
    unsigned char b0 = static_cast<unsigned char>(s_[pos_]);
    auto is_cont = [&](size_t idx) -> bool {
      return idx < end_ && (static_cast<unsigned char>(s_[idx]) & 0xC0u) == 0x80u;
    };
    size_t len = 0u;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (!is_cont(pos_ + 1u)) return fail("invalid 2-byte UTF-8 in JSON string");
      len = 2u;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (!is_cont(pos_ + 1u) || !is_cont(pos_ + 2u)) return fail("invalid 3-byte UTF-8 in JSON string");
      unsigned char b1 = static_cast<unsigned char>(s_[pos_ + 1u]);
      if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
        return fail("overlong or surrogate UTF-8 in JSON string");
      }
      len = 3u;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (!is_cont(pos_ + 1u) || !is_cont(pos_ + 2u) || !is_cont(pos_ + 3u)) {
        return fail("invalid 4-byte UTF-8 in JSON string");
      }
      unsigned char b1 = static_cast<unsigned char>(s_[pos_ + 1u]);
      if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
        return fail("overlong or out-of-range UTF-8 in JSON string");
      }
      len = 4u;
    } else {
      return fail("invalid UTF-8 lead byte in JSON string");
    }
    out.append(s_, pos_, len);
    pos_ += len;
    return true;
  }

  const std::string& s_;
  size_t pos_ = 0u;
  size_t end_ = 0u;
  std::string& err_;
};

} // namespace laneq

#endif // LANEQ_BENCH_JSON_STRICT_H
