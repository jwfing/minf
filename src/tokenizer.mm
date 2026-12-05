#import <Foundation/Foundation.h>
#if !__has_feature(objc_arc)
#error "compile with -fobjc-arc"
#endif

#include "tokenizer.h"

#include "json.h"
#include "log.h"

#include <climits>

namespace {

std::vector<std::string> byte_to_unicode() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; b++) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool found = false;
        for (int x : bs) found |= x == b;
        if (!found) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    std::vector<std::string> out(256);
    for (size_t k = 0; k < bs.size(); k++) {
        int cp = cs[k];
        std::string s;
        if (cp < 0x80) s += (char)cp;
        else {
            s += (char)(0xC0 | (cp >> 6));
            s += (char)(0x80 | (cp & 0x3F));
        }
        out[bs[k]] = s;
    }
    return out;
}

const std::vector<std::string> &b2u() {
    static const std::vector<std::string> t = byte_to_unicode();
    return t;
}

const std::unordered_map<std::string, uint8_t> &u2b() {
    static const std::unordered_map<std::string, uint8_t> m = [] {
        std::unordered_map<std::string, uint8_t> r;
        for (int b = 0; b < 256; b++) r[b2u()[b]] = (uint8_t)b;
        return r;
    }();
    return m;
}

std::vector<unichar> utf8_to_utf16(const std::string &s) {
    std::vector<unichar> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) MINF_FAIL("tokenizer: invalid UTF-8 at byte %zu", i);
        uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1));
        for (size_t k = 1; k < n; k++) {
            unsigned char t = (unsigned char)s[i + k];
            if ((t >> 6) != 2) MINF_FAIL("tokenizer: invalid UTF-8 at byte %zu", i + k);
            cp = cp << 6 | (t & 0x3F);
        }
        static const uint32_t min_cp[5] = {0, 0, 0x80, 0x800, 0x10000};
        if (cp < min_cp[n] || cp > 0x10FFFF || (cp >= 0xD800 && cp < 0xE000))
            MINF_FAIL("tokenizer: invalid UTF-8 at byte %zu", i);
        if (cp >= 0x10000) {
            out.push_back((unichar)(0xD800 + ((cp - 0x10000) >> 10)));
            out.push_back((unichar)(0xDC00 + ((cp - 0x10000) & 0x3FF)));
        } else {
            out.push_back((unichar)cp);
        }
        i += n;
    }
    return out;
}

size_t utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) return 2;
    if ((c >> 4) == 14) return 3;
    return 4;
}

}

Tokenizer::Tokenizer(const std::string &path) {
    MINF_LOG("load tokenizer %s", path.c_str());
    Json j = json_parse_file(path);
    const Json &norm = j.at("normalizer");
    if (norm.kind == Json::Object) {
        if (norm.at("type").as_string() != "NFC") MINF_FAIL("tokenizer: unsupported normalizer %s", norm.at("type").as_string().c_str());
        nfc = true;
    }
    const Json &pre = j.at("pre_tokenizer");
    if (pre.at("type").as_string() != "Sequence" || pre.at("pretokenizers").arr.size() != 2)
        MINF_FAIL("tokenizer: expected Sequence[Split, ByteLevel] pre_tokenizer");
    const Json &split = pre.at("pretokenizers").arr[0], &bl = pre.at("pretokenizers").arr[1];
    if (split.at("type").as_string() != "Split" || split.at("behavior").as_string() != "Isolated" ||
        split.at("invert").b || bl.at("type").as_string() != "ByteLevel" || bl.at("use_regex").b || bl.at("add_prefix_space").b)
        MINF_FAIL("tokenizer: unsupported pre_tokenizer configuration");
    const std::string &pattern = split.at("pattern").at("Regex").as_string();
    NSError *err = nil;
    NSRegularExpression *re = [NSRegularExpression regularExpressionWithPattern:@(pattern.c_str()) options:0 error:&err];
    if (!re) MINF_FAIL("tokenizer: regex compile failed: %s", err.localizedDescription.UTF8String);
    regex = (__bridge_retained void *)re;

    const Json &model = j.at("model");
    if (model.at("type").as_string() != "BPE" || model.at("byte_fallback").b) MINF_FAIL("tokenizer: unsupported BPE model options");
    ignore_merges = model.at("ignore_merges").b;
    for (const auto &kv : model.at("vocab").obj) {
        int32_t id = (int32_t)kv.second.as_int();
        if (id >= (int32_t)id_to_token.size()) id_to_token.resize(id + 1);
        id_to_token[id] = kv.first;
        token_to_id[kv.first] = id;
    }
    int32_t rank = 0;
    for (const auto &m : model.at("merges").arr) {
        if (m.kind == Json::Array && m.arr.size() == 2) merge_rank[m.arr[0].as_string() + " " + m.arr[1].as_string()] = rank++;
        else merge_rank[m.as_string()] = rank++;
    }
    for (const auto &a : j.at("added_tokens").arr) {
        if (a.at("lstrip").b || a.at("rstrip").b || a.at("single_word").b || a.at("normalized").b)
            MINF_FAIL("tokenizer: unsupported added token flags for %s", a.at("content").as_string().c_str());
        int32_t id = (int32_t)a.at("id").as_int();
        const std::string &c = a.at("content").as_string();
        if (id >= (int32_t)id_to_token.size()) id_to_token.resize(id + 1);
        id_to_token[id] = c;
        token_to_id[c] = id;
        added.emplace_back(c, id);
    }
    MINF_LOG("tokenizer: %zu tokens, %zu merges, %zu added", id_to_token.size(), merge_rank.size(), added.size());
}

Tokenizer::~Tokenizer() { CFRelease(regex); }

void Tokenizer::bpe(const std::string &word, std::vector<int32_t> &out) const {
    if (ignore_merges) {
        auto it = token_to_id.find(word);
        if (it != token_to_id.end()) {
            out.push_back(it->second);
            return;
        }
    }
    std::vector<std::string> parts;
    for (size_t i = 0; i < word.size();) {
        size_t n = utf8_len((unsigned char)word[i]);
        parts.push_back(word.substr(i, n));
        i += n;
    }
    while (parts.size() > 1) {
        int32_t best = INT32_MAX;
        size_t at = 0;
        for (size_t k = 0; k + 1 < parts.size(); k++) {
            auto it = merge_rank.find(parts[k] + " " + parts[k + 1]);
            if (it != merge_rank.end() && it->second < best) {
                best = it->second;
                at = k;
            }
        }
        if (best == INT32_MAX) break;
        parts[at] += parts[at + 1];
        parts.erase(parts.begin() + (long)at + 1);
    }
    for (const auto &p : parts) {
        auto it = token_to_id.find(p);
        if (it == token_to_id.end()) MINF_FAIL("tokenizer: BPE piece not in vocabulary");
        out.push_back(it->second);
    }
}

void Tokenizer::encode_segment(const std::string &text, std::vector<int32_t> &out) const {
    if (text.empty()) return;
    std::vector<unichar> u16 = utf8_to_utf16(text);
    NSString *s = [[NSString alloc] initWithCharacters:u16.data() length:u16.size()];
    if (nfc) s = s.precomposedStringWithCanonicalMapping;
    NSRegularExpression *re = (__bridge NSRegularExpression *)regex;
    NSArray<NSTextCheckingResult *> *ms = [re matchesInString:s options:0 range:NSMakeRange(0, s.length)];
    NSUInteger last = 0;
    std::vector<NSRange> pieces;
    for (NSTextCheckingResult *m : ms) {
        if (m.range.location > last) pieces.push_back(NSMakeRange(last, m.range.location - last));
        if (m.range.length) pieces.push_back(m.range);
        last = m.range.location + m.range.length;
    }
    if (last < s.length) pieces.push_back(NSMakeRange(last, s.length - last));
    for (NSRange r : pieces) {
        NSData *d = [[s substringWithRange:r] dataUsingEncoding:NSUTF8StringEncoding];
        const unsigned char *p = (const unsigned char *)d.bytes;
        std::string word;
        for (NSUInteger k = 0; k < d.length; k++) word += b2u()[p[k]];
        bpe(word, out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
    std::vector<int32_t> out;
    size_t start = 0, i = 0;
    while (i < text.size()) {
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto &a : added)
            if (a.first.size() > best_len && text.compare(i, a.first.size(), a.first) == 0) {
                best_len = a.first.size();
                best_id = a.second;
            }
        if (best_len) {
            encode_segment(text.substr(start, i - start), out);
            out.push_back(best_id);
            i += best_len;
            start = i;
        } else {
            i++;
        }
    }
    encode_segment(text.substr(start), out);
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids) decode_append(id, out);
    return out;
}

void Tokenizer::decode_append(int32_t id, std::string &out) const {
    if (id < 0 || id >= (int32_t)id_to_token.size()) MINF_FAIL("tokenizer: id %d out of range", id);
    const std::string &t = id_to_token[id];
    for (const auto &a : added)
        if (a.second == id) {
            out += t;
            return;
        }
    for (size_t i = 0; i < t.size();) {
        size_t n = utf8_len((unsigned char)t[i]);
        auto it = u2b().find(t.substr(i, n));
        if (it == u2b().end()) MINF_FAIL("tokenizer: token %d has a non byte-level character", id);
        out += (char)it->second;
        i += n;
    }
}

size_t complete_utf8(const std::string &s) {
    size_t n = s.size(), i = n;
    while (i > 0 && n - i < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) return n;
    unsigned char c = (unsigned char)s[i - 1];
    size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
    return n - (i - 1) >= need ? n : i - 1;
}
