#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace g4x::json_min {

enum class Type : uint8_t {
  Null = 0,
  Bool,
  Int,
  Float,
  String,
  Array,
  Object,
};

struct Value {
  Type type = Type::Null;
  bool bool_val = false;
  int64_t int_val = 0;
  double float_val = 0.0;
  std::string str_val;
  std::vector<Value> arr_val;
  std::vector<std::pair<std::string, Value>> obj_val;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_int() const { return type == Type::Int; }
  bool is_float() const { return type == Type::Float; }
  bool is_number() const { return type == Type::Int || type == Type::Float; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  double as_double() const { return type == Type::Int ? static_cast<double>(int_val) : float_val; }

  const Value* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj_val) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class Parser {
 public:
  explicit Parser(std::string_view src) : s_(src) {}

  bool parse(Value& out, std::string* err) {
    skip_ws();
    if (!parse_value(out, 0, err)) return false;
    skip_ws();
    if (i_ != s_.size()) {
      set_err(err, "trailing bytes after JSON value");
      return false;
    }
    return true;
  }

 private:
  std::string_view s_;
  size_t i_ = 0;

  static void set_err(std::string* err, const char* msg) {
    if (err) *err = msg;
  }

  void skip_ws() {
    while (i_ < s_.size()) {
      const char c = s_[i_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++i_;
      } else {
        break;
      }
    }
  }

  static void append_utf8(std::string& dst, uint32_t cp) {
    if (cp < 0x80u) {
      dst.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  bool parse_hex4(uint32_t& out) {
    if (i_ + 4 > s_.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char h = s_[i_++];
      v <<= 4;
      if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
      else return false;
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out, std::string* err) {
    if (i_ >= s_.size() || s_[i_] != '"') {
      set_err(err, "expected '\"'");
      return false;
    }
    ++i_;
    out.clear();
    const size_t start = i_;
    while (i_ < s_.size()) {
      const unsigned char c = static_cast<unsigned char>(s_[i_]);
      if (c == '"') {
        out.append(s_.data() + start, i_ - start);
        ++i_;
        return true;
      }
      if (c == '\\') break;
      if (c < 0x20u) {
        set_err(err, "unescaped control char in string");
        return false;
      }
      ++i_;
    }
    out.append(s_.data() + start, i_ - start);
    while (i_ < s_.size()) {
      const unsigned char c = static_cast<unsigned char>(s_[i_++]);
      if (c == '"') return true;
      if (c < 0x20u) {
        set_err(err, "unescaped control char in string");
        return false;
      }
      if (c == '\\') {
        if (i_ >= s_.size()) {
          set_err(err, "unterminated escape");
          return false;
        }
        const char e = s_[i_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(cp)) {
              set_err(err, "invalid \\u escape");
              return false;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
              if (i_ + 2 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                i_ += 2;
                uint32_t lo = 0;
                if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) {
                  set_err(err, "invalid surrogate pair");
                  return false;
                }
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
              } else {
                set_err(err, "unpaired high surrogate");
                return false;
              }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
              set_err(err, "unpaired low surrogate");
              return false;
            }
            append_utf8(out, cp);
            break;
          }
          default:
            set_err(err, "invalid escape sequence");
            return false;
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    set_err(err, "unterminated string");
    return false;
  }

  bool parse_number(Value& out, std::string* err) {
    const size_t start = i_;
    bool is_float = false;
    if (i_ < s_.size() && s_[i_] == '-') ++i_;
    if (i_ >= s_.size()) {
      set_err(err, "unexpected EOF in number");
      return false;
    }
    if (s_[i_] == '0') {
      ++i_;
    } else if (s_[i_] >= '1' && s_[i_] <= '9') {
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    } else {
      set_err(err, "invalid number");
      return false;
    }
    if (i_ < s_.size() && s_[i_] == '.') {
      is_float = true;
      ++i_;
      if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') {
        set_err(err, "invalid fraction");
        return false;
      }
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      is_float = true;
      ++i_;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') {
        set_err(err, "invalid exponent");
        return false;
      }
      while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
    }
    const std::string_view tok = s_.substr(start, i_ - start);
    if (!is_float) {
      int64_t v = 0;
      auto res = std::from_chars(tok.data(), tok.data() + tok.size(), v);
      if (res.ec == std::errc{}) {
        out.type = Type::Int;
        out.int_val = v;
        return true;
      }
    }
    // Fall back to double (fits all FITQ float metadata and large unsigned ints)
    char buf[128];
    if (tok.size() < sizeof(buf)) {
      std::memcpy(buf, tok.data(), tok.size());
      buf[tok.size()] = '\0';
      char* end = nullptr;
      out.type = Type::Float;
      out.float_val = std::strtod(buf, &end);
      if (end == buf + tok.size()) return true;
    } else {
      std::string tmp(tok);
      char* end = nullptr;
      out.type = Type::Float;
      out.float_val = std::strtod(tmp.c_str(), &end);
      if (end == tmp.c_str() + tmp.size()) return true;
    }
    set_err(err, "failed to parse number");
    return false;
  }

  bool parse_array(Value& out, int depth, std::string* err) {
    if (depth > 64) {
      set_err(err, "JSON nesting too deep");
      return false;
    }
    out.type = Type::Array;
    ++i_;
    skip_ws();
    if (i_ < s_.size() && s_[i_] == ']') {
      ++i_;
      return true;
    }
    for (;;) {
      skip_ws();
      Value elem;
      if (!parse_value(elem, depth + 1, err)) return false;
      out.arr_val.push_back(std::move(elem));
      skip_ws();
      if (i_ >= s_.size()) {
        set_err(err, "unterminated array");
        return false;
      }
      if (s_[i_] == ']') {
        ++i_;
        return true;
      }
      if (s_[i_] != ',') {
        set_err(err, "expected ',' or ']'");
        return false;
      }
      ++i_;
    }
  }

  bool parse_object(Value& out, int depth, std::string* err) {
    if (depth > 64) {
      set_err(err, "JSON nesting too deep");
      return false;
    }
    out.type = Type::Object;
    ++i_;
    skip_ws();
    if (i_ < s_.size() && s_[i_] == '}') {
      ++i_;
      return true;
    }
    for (;;) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (i_ >= s_.size() || s_[i_] != ':') {
        set_err(err, "expected ':'");
        return false;
      }
      ++i_;
      skip_ws();
      Value val;
      if (!parse_value(val, depth + 1, err)) return false;
      out.obj_val.emplace_back(std::move(key), std::move(val));
      skip_ws();
      if (i_ >= s_.size()) {
        set_err(err, "unterminated object");
        return false;
      }
      if (s_[i_] == '}') {
        ++i_;
        return true;
      }
      if (s_[i_] != ',') {
        set_err(err, "expected ',' or '}'");
        return false;
      }
      ++i_;
    }
  }

  bool parse_value(Value& out, int depth, std::string* err) {
    if (i_ >= s_.size()) {
      set_err(err, "unexpected EOF");
      return false;
    }
    const char c = s_[i_];
    if (c == '{') return parse_object(out, depth, err);
    if (c == '[') return parse_array(out, depth, err);
    if (c == '"') {
      out.type = Type::String;
      return parse_string(out.str_val, err);
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
    if (s_.substr(i_, 4) == "true") {
      i_ += 4;
      out.type = Type::Bool;
      out.bool_val = true;
      return true;
    }
    if (s_.substr(i_, 5) == "false") {
      i_ += 5;
      out.type = Type::Bool;
      out.bool_val = false;
      return true;
    }
    if (s_.substr(i_, 4) == "null") {
      i_ += 4;
      out.type = Type::Null;
      return true;
    }
    set_err(err, "unexpected JSON token");
    return false;
  }
};

inline bool parse(std::string_view src, Value& out, std::string* err = nullptr) {
  Parser p(src);
  return p.parse(out, err);
}

}  // namespace g4x::json_min
