// Minimal self-contained JSON parser (enough for glTF 2.0 JSON chunks).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mj {

struct Value {
    enum Type : uint8_t { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;

    bool is_null() const { return type == Null; }
    bool is_obj() const { return type == Object; }
    bool is_arr() const { return type == Array; }
    bool is_num() const { return type == Number; }
    bool is_str() const { return type == String; }
    size_t size() const { return type == Array ? arr.size() : type == Object ? obj.size() : 0; }

    // Object lookup; returns a static null value when missing (never throws).
    const Value& operator[](const char* key) const {
        static const Value kNull;
        if (type != Object) return kNull;
        for (const auto& kv : obj)
            if (kv.first == key) return kv.second;
        return kNull;
    }
    const Value& operator[](size_t i) const {
        static const Value kNull;
        if (type != Array || i >= arr.size()) return kNull;
        return arr[i];
    }
    bool has(const char* key) const { return !(*this)[key].is_null(); }
    double as_num(double def = 0.0) const { return type == Number ? num : (type == Bool ? (b ? 1.0 : 0.0) : def); }
    int64_t as_int(int64_t def = -1) const { return type == Number ? (int64_t)num : def; }
    const std::string& as_str() const {
        static const std::string kEmpty;
        return type == String ? str : kEmpty;
    }
};

class Parser {
public:
    Parser(const char* s, size_t n) : p_(s), end_(s + n) {}
    Value parse() {
        Value v = value();
        ws();
        if (p_ != end_ && *p_ != '\0') fail("trailing characters");
        return v;
    }

private:
    const char* p_;
    const char* end_;

    [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("json: ") + msg); }
    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    char peek() { return p_ < end_ ? *p_ : '\0'; }
    void expect(char c) {
        ws();
        if (peek() != c) fail("unexpected character");
        ++p_;
    }
    bool lit(const char* s) {
        size_t n = strlen(s);
        if ((size_t)(end_ - p_) >= n && memcmp(p_, s, n) == 0) {
            p_ += n;
            return true;
        }
        return false;
    }
    static void utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (end_ - p_ < 4) fail("bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }
    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            if (p_ >= end_) fail("unterminated string");
            char c = *p_++;
            if (c == '"') break;
            if (c != '\\') { out += c; continue; }
            if (p_ >= end_) fail("bad escape");
            char e = *p_++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }
    Value value() {
        ws();
        Value v;
        char c = peek();
        if (c == '{') {
            ++p_;
            v.type = Value::Object;
            ws();
            if (peek() == '}') { ++p_; return v; }
            for (;;) {
                std::string k = string();
                expect(':');
                v.obj.emplace_back(std::move(k), value());
                ws();
                if (peek() == ',') { ++p_; continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++p_;
            v.type = Value::Array;
            ws();
            if (peek() == ']') { ++p_; return v; }
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (peek() == ',') { ++p_; continue; }
                expect(']');
                break;
            }
        } else if (c == '"') {
            v.type = Value::String;
            v.str = string();
        } else if (lit("true")) { v.type = Value::Bool; v.b = true; }
        else if (lit("false")) { v.type = Value::Bool; v.b = false; }
        else if (lit("null")) { v.type = Value::Null; }
        else {
            // strtod needs a NUL-terminated buffer: copy the number token.
            const char* s = p_;
            while (p_ < end_ && (strchr("+-0123456789.eE", *p_) != nullptr)) ++p_;
            if (p_ == s) fail("unexpected token");
            std::string tok(s, p_);
            char* e = nullptr;
            v.type = Value::Number;
            v.num = strtod(tok.c_str(), &e);
            if (e != tok.c_str() + tok.size()) fail("bad number");
        }
        return v;
    }
};

inline Value parse(const char* s, size_t n) { return Parser(s, n).parse(); }

}  // namespace mj
