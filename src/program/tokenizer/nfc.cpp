// Canonical decomposition, ordering and composition. Data from the Unicode Character Database.
// Hangul syllables use the algorithmic decomposition from UAX #15.
#include "basalt/program/tokenizer.hpp"
#include "unicode_flags.hpp"
#include <algorithm>
#include <iterator>

namespace basalt::program::tokenizer {
namespace {
struct Entry { uint32_t cp, a, b; };
struct Pair { uint64_t key; uint32_t cp; };
struct Combining { uint32_t cp; unsigned value; };
#include "nfc_data.inc"

constexpr uint32_t L = 0x1100, V = 0x1161, T = 0x11a7, S = 0xac00;
constexpr uint32_t nv = 21, nt = 28, ns = 19 * nv * nt;
struct Unit { uint32_t cp; unsigned cc; };

void expand(std::vector<Unit>& result, uint32_t cp) {
    if (cp < 128) { result.push_back({cp, 0}); return; }
    if (cp >= S && cp < S + ns) {
        uint32_t s = cp - S;
        result.push_back({L + s / (nv * nt), 0});
        result.push_back({V + (s / nt) % nv, 0});
        if (s % nt) result.push_back({T + s % nt, 0});
        return;
    }
    auto less = [](const auto& a, uint32_t b) { return a.cp < b; };
    auto p = std::lower_bound(std::begin(decomp), std::end(decomp), cp, less);
    if (p != std::end(decomp) && p->cp == cp) {
        expand(result, p->a);
        if (p->b) expand(result, p->b);
        return;
    }
    auto c = std::lower_bound(std::begin(combining), std::end(combining), cp, less);
    result.push_back({cp, c != std::end(combining) && c->cp == cp ? c->value : 0});
}

uint32_t pair_of(uint32_t a, uint32_t b) {
    if (a < 128 && b < 128) return 0;
    if (a >= L && a < L + 19 && b >= V && b < V + nv)
        return S + ((a - L) * nv + b - V) * nt;
    if (a >= S && a < S + ns && (a - S) % nt == 0 && b > T && b < T + nt)
        return a + b - T;
    uint64_t key = (uint64_t(a) << 21) | b;
    auto p = std::lower_bound(std::begin(pairs), std::end(pairs), key,
                              [](const Pair& p0, uint64_t k) { return p0.key < k; });
    return p != std::end(pairs) && p->key == key ? p->cp : 0;
}

void put(std::string& s, uint32_t c) {
    if (c < 128) { s += char(c); return; }
    const int follow = c < 2048 ? 1 : c < 65536 ? 2 : 3;
    s += char((follow == 1 ? 192 : follow == 2 ? 224 : 240) | (c >> (6 * follow)));
    for (int i = follow - 1; i >= 0; --i) s += char(128 | ((c >> (6 * i)) & 63));
}
} // namespace

std::string nfc(std::string_view input) {
    std::vector<Unit> units;
    units.reserve(input.size());
    for (size_t i = 0; i < input.size();) {
        size_t len = 0;
        uint32_t cp = decode_cp(reinterpret_cast<const uint8_t*>(input.data()), input.size(), i, len);
        expand(units, cp);
        i += len;
    }
    for (size_t i = 0; i < units.size();) {
        if (!units[i].cc) { ++i; continue; }
        size_t begin = i++;
        while (i < units.size() && units[i].cc) ++i;
        std::stable_sort(units.begin()+begin, units.begin()+i, [](Unit a, Unit b) { return a.cc < b.cc; });
    }
    size_t n = 0, base = units.size();
    unsigned last = 0;
    for (Unit c : units) {
        if (base < n && (!last || last < c.cc)) {
            if (uint32_t joined = pair_of(units[base].cp, c.cp)) {
                units[base].cp = joined;
                continue;
            }
        }
        if (!c.cc) base = n;
        units[n++] = c;
        last = c.cc;
    }
    std::string result;
    result.reserve(input.size());
    for (size_t i = 0; i < n; ++i) put(result, units[i].cp);
    return result;
}
} // namespace basalt::program::tokenizer
