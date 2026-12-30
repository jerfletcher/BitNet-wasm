#!/usr/bin/env python3
# Idempotent: replace std::wstring_convert/codecvt_utf8<char32_t> filename decode
# in vendored llama.cpp common.cpp with manual UTF-8 decode (Emscripten libc++ lacks it).
import pathlib, sys
p = pathlib.Path("3rdparty/BitNet/3rdparty/llama.cpp/common/common.cpp")
t = p.read_text()
if "Manual UTF-8 decode" in t:
    print("patch-common-utf8: already applied"); sys.exit(0)
old = """    std::u32string filename_utf32;
    try {
        std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> converter;
        filename_utf32 = converter.from_bytes(filename);

        // If the reverse conversion mismatches, it means overlong UTF-8 sequences were used,
        // or invalid encodings were encountered. Reject such attempts
        std::string filename_reencoded = converter.to_bytes(filename_utf32);
        if (filename_reencoded != filename) {
            return false;
        }
    } catch (const std::exception &) {
        return false;
    }"""
new = """    std::u32string filename_utf32;
    // Manual UTF-8 decode (std::wstring_convert/codecvt_utf8<char32_t> unavailable in Emscripten libc++).
    // Reject invalid, overlong, surrogate, or out-of-range sequences.
    {
        const auto *s = reinterpret_cast<const unsigned char *>(filename.data());
        size_t i = 0;
        while (i < filename.size()) {
            unsigned char c = s[i];
            char32_t cp = 0; size_t len = 0;
            if (c < 0x80) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; if (cp < 2) return false; }
            else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
            else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; if (cp > 4) return false; }
            else return false;
            if (i + len > filename.size()) return false;
            for (size_t j = 1; j < len; j++) {
                if ((s[i+j] & 0xC0) != 0x80) return false;
                cp = (cp << 6) | (s[i+j] & 0x3F);
            }
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            filename_utf32.push_back(cp);
            i += len;
        }
    }"""
if old not in t:
    print("patch-common-utf8: pattern not found", file=sys.stderr); sys.exit(1)
p.write_text(t.replace(old, new))
print("patch-common-utf8: applied")
