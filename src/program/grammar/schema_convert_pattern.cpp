// src/program/grammar/schema_convert_pattern.cpp - regex pattern to GBNF rule, excluded-string tries, $ref resolution.
#include "schema_convert_internal.hpp"

namespace basalt::program::grammar {

std::string SchemaConverter::Impl::pattern_to_rule(const std::string& pattern, const std::string& name) {
    // A JSON Schema pattern is a search, not a full match: a missing '^' or '$' anchor is a char-star on
    // that side of the rule built below. A trailing '$' preceded by an odd number of backslashes is a
    // literal, not an anchor.
    const bool anchored_start = !pattern.empty() && pattern.front() == '^';
    bool anchored_end = false;
    if (!pattern.empty() && pattern.back() == '$') {
        size_t slashes = 0;
        for (size_t k = pattern.size() - 1; k > 0 && pattern[k - 1] == '\\'; --k) slashes++;
        anchored_end = slashes % 2 == 0;
    }
    const size_t begin = anchored_start ? 1 : 0;
    const size_t end = anchored_end ? pattern.size() - 1 : pattern.size();
    std::string sub_pattern = end > begin ? pattern.substr(begin, end - begin) : "";
    // Anchors bind per top-level alternative (`^a|b` anchors only the first), so a partially anchored
    // pattern with a top-level alternation has no whole-pattern equivalent: keep the string fallback.
    if (anchored_start != anchored_end) {
        int depth = 0;
        bool in_class = false, top_alternation = false;
        for (size_t k = 0; k < sub_pattern.size() && !top_alternation; ++k) {
            char ch = sub_pattern[k];
            if (ch == '\\') { ++k; continue; }
            if (in_class) { if (ch == ']') in_class = false; continue; }
            if (ch == '[') in_class = true;
            else if (ch == '(') depth++;
            else if (ch == ')') depth--;
            else if (ch == '|' && depth == 0) top_alternation = true;
        }
        if (top_alternation) throw unsupported_pattern("partially anchored top-level alternation");
    }
    // A bare regex dot matches a raw quote, so a newly admitted (not fully anchored) pattern that uses
    // one keeps the string fallback; fully anchored patterns keep the dot they have always had.
    if (!(anchored_start && anchored_end)) {
        bool in_class = false;
        for (size_t k = 0; k < sub_pattern.size(); ++k) {
            char ch = sub_pattern[k];
            if (ch == '\\') { ++k; continue; }
            if (in_class) { if (ch == ']') in_class = false; continue; }
            if (ch == '[') in_class = true;
            else if (ch == '.') throw unsupported_pattern("dot in partially anchored pattern");
        }
    }
    std::unordered_map<std::string, std::string> sub_rule_ids;

    size_t i = 0;
    size_t length = sub_pattern.length();
    int paren_depth = 0;

    using literal_or_rule = std::pair<std::string, bool>;
    auto to_rule = [&](const literal_or_rule& ls) {
        auto is_literal = ls.second;
        auto s = ls.first;
        return is_literal ? "\"" + s + "\"" : s;
    };
    auto dot_rule = [&]() { return add_rule("dot", dotall ? "[\\U00000000-\\U0010FFFF]" : "[^\\x0A\\x0D]"); };
    // The ECMA-262 \s set's raw characters: space, U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029,
    // U+202F, U+205F, U+3000 and U+FEFF (the ASCII whitespace controls ride their JSON escapes below).
    const std::string unicode_spaces =
        " " "\xC2\xA0" "\xE1\x9A\x80" "\xE2\x80\x80-\xE2\x80\x8A" "\xE2\x80\xA8" "\xE2\x80\xA9"
        "\xE2\x80\xAF" "\xE2\x81\x9F" "\xE3\x80\x80" "\xEF\xBB\xBF";
    const std::string space_class = "[" + unicode_spaces + "]";
    // A \s atom as JSON string content: the raw space separators, or the escape spelling of a control.
    const std::string space_atom =
        "(" + space_class + " | \"\\\\t\" | \"\\\\n\" | \"\\\\r\" | \"\\\\f\" | \"\\\\u000B\")";

    std::function<literal_or_rule()> transform = [&]() -> literal_or_rule {
        std::vector<literal_or_rule> seq;

        auto get_dot = [&]() { return dot_rule(); };

        // Joins the sequence, merging consecutive literals together.
        auto join_seq = [&]() {
            std::vector<literal_or_rule> ret;

            std::string literal;
            auto flush_literal = [&]() {
                if (literal.empty()) return false;
                ret.emplace_back(literal, true);
                literal.clear();
                return true;
            };

            for (const auto& item : seq) {
                auto is_literal = item.second;
                if (is_literal) {
                    literal += item.first;
                } else {
                    flush_literal();
                    ret.push_back(item);
                }
            }
            flush_literal();

            std::vector<std::string> results;
            results.reserve(ret.size());
            for (const auto& item : ret) results.push_back(to_rule(item));
            return std::make_pair(join(results, " "), false);
        };

        bool last_quantified = false;
        auto parse_nonneg_int = [](const std::string& s, int& out) -> bool {
            if (s.empty()) return false;
            for (char ch : s) {
                if (ch < '0' || ch > '9') return false;
            }
            try {
                size_t pos = 0;
                int v = std::stoi(s, &pos);
                if (pos != s.size() || v < 0) return false;
                out = v;
                return true;
            } catch (const std::logic_error&) {
                return false;
            }
        };

        while (i < length) {
            char c = sub_pattern[i];
            if (c == '.') {
                seq.emplace_back(get_dot(), false);
                last_quantified = false;
                i++;
            } else if (c == '(') {
                i++;
                if (i < length && sub_pattern[i] == '?') {
                    if (i + 1 < length && sub_pattern[i + 1] == ':') {
                        i += 2;   // skip "?:" for non-capturing group, treat as regular group
                    } else {
                        // lookaround, named group, inline flags, ...
                        throw unsupported_pattern("unsupported group syntax");
                    }
                }
                paren_depth++;
                if (paren_depth > kMaxPatternDepth) throw unsupported_pattern("pattern nesting too deep");
                seq.emplace_back("(" + to_rule(transform()) + ")", false);
                last_quantified = false;
            } else if (c == ')') {
                i++;
                if (paren_depth == 0) throw invalid_pattern("unbalanced parentheses");
                paren_depth--;
                return join_seq();
            } else if (c == '^' || c == '$') {
                throw unsupported_pattern("anchor inside the pattern");
            } else if (c == '[') {
                std::string square_brackets = std::string(1, c);
                i++;
                const bool negated_class = i < length && sub_pattern[i] == '^';
                // In a positive class \s and \b ride JSON escape alternatives beside the raw class,
                // as space_atom does; a negated class keeps the raw expansion like an explicit [^...].
                std::vector<std::string> class_alts;
                bool expanded_shorthand = false;
                while (i < length && sub_pattern[i] != ']') {
                    if (sub_pattern[i] == '\\') {
                        if (i + 1 < length && sub_pattern[i + 1] == 's' && !negated_class) {
                            class_alts.push_back(space_atom);
                            i += 2;
                            continue;
                        }
                        if (i + 1 < length && sub_pattern[i + 1] == 'b' && !negated_class) {
                            class_alts.push_back("(\"\\\\b\" | \"\\\\u0008\")");
                            i += 2;
                            continue;
                        }
                        // Positive shorthands expand into the class (\b is the backspace inside a class);
                        // the negated ones cannot join a union, so they stay unsupported and degrade.
                        std::string shorthand;
                        if (i + 1 < length) {
                            switch (sub_pattern[i + 1]) {
                                case 'd': shorthand = "0-9"; break;
                                case 'w': shorthand = "A-Za-z0-9_"; break;
                                case 's': shorthand = "\\x20\\t\\r\\n\\x0B\\x0C" + unicode_spaces; break;
                                case 'b': shorthand = "\\x08"; break;
                                default: break;
                            }
                        }
                        if (!shorthand.empty()) {
                            square_brackets += shorthand;
                            expanded_shorthand = true;
                            i += 2;
                            continue;
                        }
                        auto escape_length = gbnf_escape_length(sub_pattern, i);
                        if (escape_length == 0) {
                            throw unsupported_pattern("unsupported escape in character class: " + sub_pattern.substr(i, 2));
                        }
                        square_brackets += sub_pattern.substr(i, escape_length);
                        i += escape_length;
                    } else if (!negated_class && square_brackets == "[" && sub_pattern[i] == '^') {
                        // A literal caret must not land first in the emitted class, where the parser
                        // would read it as negation (after a \s or \b extraction it can end up first).
                        square_brackets += "\\x5e";
                        i++;
                    } else {
                        square_brackets += gbnf_escape_ctl(std::string(1, sub_pattern[i]));
                        i++;
                    }
                }
                if (i >= length) throw invalid_pattern("unterminated character class");
                if (negated_class && expanded_shorthand) {
                    // A shorthand-expanded complement stays JSON-safe: no bare quote, backslash or control.
                    square_brackets.insert(2, "\"\\\\\\x00-\\x1F\\x7F");
                }
                square_brackets += ']';
                i++;
                std::vector<std::string> branches;
                if (square_brackets.size() > (negated_class ? 3u : 2u) || class_alts.empty())
                    branches.push_back(square_brackets);
                branches.insert(branches.end(), class_alts.begin(), class_alts.end());
                if (!(anchored_start && anchored_end) && branches.size() == 1 && branches[0] == "[0-9]")
                    branches.push_back(gbnf_format_literal("\\u003") + " [0-9]");
                seq.emplace_back(branches.size() == 1 ? branches[0] : "(" + join(branches, " | ") + ")", false);
                last_quantified = false;
            } else if (c == '|') {
                seq.emplace_back("|", false);
                last_quantified = false;
                i++;
            } else if (c == '*' || c == '+' || c == '?') {
                if (seq.empty() || (!seq.back().second && seq.back().first == "|") || last_quantified) {
                    throw invalid_pattern("nothing to repeat");
                }
                seq.back() = std::make_pair(to_rule(seq.back()) + c, false);
                i++;
                // Full-string language is identical for lazy quantifiers (*?, +?, ??); consume the modifier.
                if (i < length && sub_pattern[i] == '?') i++;
                last_quantified = true;
            } else if (c == '{') {
                std::string curly_brackets = std::string(1, c);
                i++;
                while (i < length && sub_pattern[i] != '}') {
                    curly_brackets += sub_pattern[i];
                    i++;
                }
                if (i >= length) throw unsupported_pattern("unterminated curly brackets");
                curly_brackets += '}';
                i++;
                auto nums = split(curly_brackets.substr(1, curly_brackets.length() - 2), ",");
                int min_times = 0;
                int max_times = (std::numeric_limits<int>::max)();
                if (nums.size() != 1 && nums.size() != 2) {
                    throw unsupported_pattern("wrong number of values in curly brackets");
                }
                if (nums.size() == 1) {
                    if (!parse_nonneg_int(nums[0], min_times)) {
                        throw unsupported_pattern("invalid number in curly brackets");
                    }
                    max_times = min_times;
                } else {
                    if (!parse_nonneg_int(nums[0], min_times)) {
                        throw unsupported_pattern("invalid number in curly brackets");
                    }
                    if (!nums[1].empty() && !parse_nonneg_int(nums[1], max_times)) {
                        throw unsupported_pattern("invalid number in curly brackets");
                    }
                }
                if (min_times > max_times) {
                    throw invalid_pattern("repetition minimum exceeds maximum");
                }
                if (seq.empty() || (!seq.back().second && seq.back().first == "|") || last_quantified) {
                    throw invalid_pattern("nothing to repeat");
                }
                auto& last = seq.back();
                auto& sub = last.first;
                auto sub_is_literal = last.second;

                if (!sub_is_literal) {
                    std::string& sub_id = sub_rule_ids[sub];
                    if (sub_id.empty()) {
                        sub_id = add_rule(name + "-" + std::to_string(sub_rule_ids.size()), sub);
                    }
                    sub = sub_id;
                }
                seq.back().first = build_repetition(sub_is_literal ? "\"" + sub + "\"" : sub, min_times, max_times, "");
                seq.back().second = false;
                if (i < length && sub_pattern[i] == '?') i++;
                last_quantified = true;
            } else if (c == '\\' && i + 1 < length &&
                       (sub_pattern[i + 1] == 'd' || sub_pattern[i + 1] == 'w' || sub_pattern[i + 1] == 's' ||
                        sub_pattern[i + 1] == 'D' || sub_pattern[i + 1] == 'W' || sub_pattern[i + 1] == 'S')) {
                // A shorthand escape is a character class, not a literal, matched as JSON string
                // content: the complements exclude the unescaped quote, backslash and controls, and
                // \s rides its escape spellings (space_atom).
                std::string shorthand;
                const std::string quote_spellings =
                    gbnf_format_literal("\\\"") + " | " + gbnf_format_literal("\\\\");
                switch (sub_pattern[i + 1]) {
                    case 'd':
                        shorthand = (anchored_start && anchored_end)
                                        ? "[0-9]"
                                        : "([0-9] | " + gbnf_format_literal("\\u003") + " [0-9])";
                        break;
                    case 'w': shorthand = "[A-Za-z0-9_]"; break;
                    case 's': shorthand = space_atom; break;
                    case 'D': shorthand = "([^0-9\"\\\\\\x00-\\x1F\\x7F] | " + quote_spellings + ")"; break;
                    case 'W': shorthand = "([^A-Za-z0-9_\"\\\\\\x00-\\x1F\\x7F] | " + quote_spellings + ")"; break;
                    case 'S':
                        shorthand = "([^\"\\\\\\x00-\\x1F\\x7F" + unicode_spaces + "] | " + quote_spellings + ")";
                        break;
                    default: break;
                }
                seq.emplace_back(shorthand, false);
                last_quantified = false;
                i += 2;
            } else {
                // Emit one complete atom (escape, quote, or UTF-8 code point) per entry so any following
                // quantifier binds only to it; join_seq() merges consecutive unquantified literals.
                std::string atom;
                if (c == '\\') {
                    if (i == length - 1) throw invalid_pattern("trailing backslash");
                    char next = sub_pattern[i + 1];
                    if (escaped_in_regexps_but_not_in_literals(next)) {
                        atom += next;
                        i += 2;
                    } else {
                        auto escape_length = gbnf_escape_length(sub_pattern, i);
                        if (escape_length == 0) {
                            throw unsupported_pattern("unsupported escape: " + sub_pattern.substr(i, 2));
                        }
                        atom = sub_pattern.substr(i, escape_length);
                        i += escape_length;
                    }
                } else if (c == '"') {
                    atom = "\\\"";
                    i++;
                } else if (non_literal(c)) {
                    throw unsupported_pattern(std::string("unsupported character: ") + c);
                } else {
                    unsigned char uc = (unsigned char) c;
                    size_t clen = uc < 0x80 ? 1 : (uc >> 5) == 6 ? 2 : (uc >> 4) == 14 ? 3 : (uc >> 3) == 30 ? 4 : 0;
                    if (clen == 0 || i + clen > length) throw invalid_pattern("invalid UTF-8 in pattern");
                    uint32_t cp = clen == 1 ? uc : uc & (0xFFu >> (clen + 1));
                    for (size_t k = 1; k < clen; ++k) {
                        unsigned char d = (unsigned char) sub_pattern[i + k];
                        if ((d & 0xC0) != 0x80) throw invalid_pattern("invalid UTF-8 in pattern");
                        cp = (cp << 6) | (d & 0x3F);
                    }
                    static constexpr uint32_t kMinCp[5] = {0, 0, 0x80, 0x800, 0x10000};
                    if (cp < kMinCp[clen] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                        throw invalid_pattern("invalid UTF-8 in pattern");
                    }
                    atom = clen == 1 ? gbnf_escape_ctl(std::string(1, c)) : sub_pattern.substr(i, clen);
                    i += clen;
                }
                seq.emplace_back(std::move(atom), true);
                last_quantified = false;
            }
        }
        return join_seq();
    };

    auto rule = to_rule(transform());
    if (paren_depth != 0) throw invalid_pattern("unbalanced parentheses");

    std::string body;
    if (!anchored_start || !anchored_end) {
        // The search span is JSON string content, so it consumes `char`s (raw or escaped), never a
        // bare quote or backslash; the regex dot inside the pattern keeps its own rule.
        const std::string span = prim("char");
        if (!anchored_start) body += span + "* ";
        body += rule.empty() ? std::string() : "(" + rule + ")";
        if (!anchored_end) body += (body.empty() ? std::string() : " ") + span + "*";
    } else {
        body = rule;
    }
    return add_rule(name, "\"\\\"\" (" + body + ") \"\\\"\"");
}

// A rule that matches a JSON string that is none of the provided strings.
std::string SchemaConverter::Impl::not_strings(const std::vector<std::string>& strings) {
    std::vector<std::string> encoded;
    encoded.reserve(strings.size());
    for (const auto& s : strings) {
        std::string q = JsonValue::quote(s);
        encoded.push_back(q.substr(1, q.size() - 2));
    }
    Trie trie(encoded);

    auto class_char = [](uint32_t cp) -> std::string {
        switch (cp) {
            case '\\': return "\\\\";
            case '"': return "\\\"";
            case '[': return "\\[";
            case ']': return "\\]";
            case '-': return "\\-";
            case '^': return "\\x5e";
            default: return gbnf_escape_ctl(cpt_to_utf8(cp));
        }
    };

    std::string char_rule = prim("char");
    std::ostringstream out;
    if (trie.nodes[0].children.empty()) {
        out << "[\"] " << char_rule << (trie.nodes[0].pattern >= 0 ? "+" : "*") << " [\"]";
        return out.str();
    }

    out << "[\"] ( ";
    std::function<void(size_t, bool, int)> walk = [&](size_t idx, bool after_bs, int hex_rem) {
        const auto& node = trie.nodes[idx];
        std::string rejects;
        bool has_backslash_child = false;
        bool first = true;
        for (const auto& kv : node.children) {
            const uint32_t cp = kv.first;
            const size_t child = kv.second;
            const std::string c = class_char(cp);
            if (!after_bs && hex_rem == 0) {
                if (cp == '\\') has_backslash_child = true;
                else if (cp != '"' && cp >= 0x20 && cp != 0x7F) rejects += c;
            }
            if (first) first = false;
            else out << " | ";
            out << "[" << c << "]";
            if (!after_bs && hex_rem == 0 && cp == '\\') {
                out << " (";
                walk(child, true, 0);
                out << ")";
            } else if (after_bs && cp == 'u') {
                out << " (";
                walk(child, false, 4);
                out << ")";
            } else if (hex_rem > 1) {
                out << " (";
                walk(child, false, hex_rem - 1);
                out << ")";
            } else if (!trie.nodes[child].children.empty()) {
                out << " (";
                walk(child, false, 0);
                out << ")";
                if (trie.nodes[child].pattern < 0) out << "?";
            } else {
                out << " " << char_rule << "+";
            }
        }
        if (after_bs) {
            std::string rem_esc;
            for (char ec : std::string_view("\"\\bfnrt")) {
                if (node.children.find((uint32_t) (unsigned char) ec) == node.children.end()) {
                    rem_esc += class_char((uint32_t) (unsigned char) ec);
                }
            }
            if (!rem_esc.empty()) out << " | [" << rem_esc << "] " << char_rule << "*";
            if (node.children.find((uint32_t) 'u') == node.children.end()) {
                out << " | \"u\" [0-9a-fA-F]{4} " << char_rule << "*";
            }
        } else if (hex_rem > 0) {
            std::string rem_hex;
            for (char hc : std::string_view("0123456789abcdefABCDEF")) {
                if (node.children.find((uint32_t) (unsigned char) hc) == node.children.end()) {
                    rem_hex += hc;
                }
            }
            if (!rem_hex.empty()) {
                out << " | [" << rem_hex << "]";
                if (hex_rem > 1) out << " [0-9a-fA-F]{" << (hex_rem - 1) << "}";
                out << " " << char_rule << "*";
            }
        } else if (!node.children.empty()) {
            if (has_backslash_child) {
                out << " | [^\"\\\\\\x7F\\x00-\\x1F" << rejects << "] " << char_rule << "*";
            } else {
                out << " | ([^\"\\\\\\x7F\\x00-\\x1F" << rejects << "] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})) "
                    << char_rule << "*";
            }
        }
    };
    walk(0, false, 0);

    out << " )";
    if (trie.nodes[0].pattern < 0) out << "?";
    out << " [\"]";
    return out.str();
}

std::string SchemaConverter::Impl::resolve_ref(const SchemaNode& schema) {
    if (!schema.target) {
        errors.push_back("Unresolved $ref " + schema.ref);
        return "";
    }
    auto existing = ref_rule_names.find(schema.target);
    if (existing != ref_rule_names.end()) return existing->second;

    auto it = schema.ref.find('#');
    std::string ref_fragment = it != std::string::npos ? schema.ref.substr(it + 1) : schema.ref;
    std::string base = "ref" + sanitize(ref_fragment);
    std::string chosen = base;
    if (rules.find(chosen) != rules.end() || reserved_ref_names.count(chosen)) {
        int suffix = 0;
        while (rules.find(base + std::to_string(suffix)) != rules.end() ||
               reserved_ref_names.count(base + std::to_string(suffix))) {
            ++suffix;
        }
        chosen = base + std::to_string(suffix);
    }
    ref_rule_names[schema.target] = chosen;
    reserved_ref_names.insert(chosen);
    std::string actual = visit(*schema.target, chosen);
    ref_rule_names[schema.target] = actual;
    if (actual != chosen) reserved_ref_names.erase(chosen);
    return actual;
}

}  // namespace basalt::program::grammar
