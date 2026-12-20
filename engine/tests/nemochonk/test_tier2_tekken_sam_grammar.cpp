// =============================================================================
// engine/tests/nemochonk/test_tier2_tekken_sam_grammar.cpp
//
// Standalone C++20 verification suite for Tier 2 Strata NemoChonk components:
//   A. `TekkenTokenizer` (dynamic 2048 / 131K / 262K vocabs, tekken.json +
//      Section-0 JSON + binary STKN loading, O(N log N) BPE + byte fallback),
//      `Utf8StreamDetokenizer` (split emoji/CJK streaming without U+FFFD), and
//      `TekkenChatFormatter` (chat turns, tools, reasoning, tool-call parsing).
//   B. `JsonSchemaGrammarMask` (262,144-token scale check = 4096 uint64 words,
//      <= 128 B cloneable state, exact bitset vs brute-force parity) and
//      `BitplaneGrammarEvaluator` (Stage-1 grammar pre-filtering with 0 illegal
//      Stage-2 rows, 100% legal-argmax parity, and full JSON tool-call decode).
// =============================================================================

#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_grammar_mask.hpp"
#include "strata/nemochonk/nemochonk_tekken.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

std::string base64_encode(const std::string& raw) {
    static constexpr char kTbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((raw.size() + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i + 3u <= raw.size()) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 1u])) << 8) |
                            static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 2u]));
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6)  & 0x3Fu]);
        out.push_back(kTbl[v         & 0x3Fu]);
        i += 3u;
    }
    const size_t rem = raw.size() - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16;
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<uint8_t>(raw[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(raw[i + 1u])) << 8);
        out.push_back(kTbl[(v >> 18) & 0x3Fu]);
        out.push_back(kTbl[(v >> 12) & 0x3Fu]);
        out.push_back(kTbl[(v >> 6)  & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

std::string build_minimal_tekken_json(uint32_t vocab_size, uint32_t num_special) {
    std::string j = "{\"config\":{\"default_vocab_size\":";
    j += std::to_string(vocab_size);
    j += ",\"default_num_special_tokens\":";
    j += std::to_string(num_special);
    j += ",\"version\":\"v7\",\"pattern\":\"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\"},";
    j += "\"special_tokens\":[";
    j += "{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},";
    j += "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},";
    j += "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true},";
    j += "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true},";
    j += "{\"rank\":4,\"token_str\":\"[/INST]\",\"is_control\":true},";
    j += "{\"rank\":9,\"token_str\":\"[TOOL_CALLS]\",\"is_control\":true},";
    j += "{\"rank\":17,\"token_str\":\"[SYSTEM_PROMPT]\",\"is_control\":true},";
    j += "{\"rank\":18,\"token_str\":\"[/SYSTEM_PROMPT]\",\"is_control\":true},";
    j += "{\"rank\":20,\"token_str\":\"[THINK]\",\"is_control\":true},";
    j += "{\"rank\":21,\"token_str\":\"[/THINK]\",\"is_control\":true}";
    j += "],\"vocab\":[";

    uint32_t rank = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (rank > 0u) j.push_back(',');
        std::string raw(1u, static_cast<char>(b));
        j += "{\"rank\":";
        j += std::to_string(rank++);
        j += ",\"token_bytes\":\"";
        j += base64_encode(raw);
        j += "\"}";
    }
    static constexpr const char* kExtra[] = {"he", "ll", "lo", "hello", "JSON", "true", "false"};
    for (const char* w : kExtra) {
        if (num_special + rank >= vocab_size) break;
        j += ",{\"rank\":";
        j += std::to_string(rank++);
        j += ",\"token_bytes\":\"";
        j += base64_encode(w);
        j += "\"}";
    }
    j += "]}";
    return j;
}

void test_tekken_tokenizer_and_utf8_stream_and_chat() {
    // 1. Dynamic vocabulary sizing (`2048`, `131,072`, `262,144`)
    TekkenTokenizer tok_small = TekkenTokenizer::make_synthetic_tekken(2048u);
    CHECK(tok_small.ready());
    CHECK(tok_small.vocab_size() == 2048u);
    CHECK(tok_small.num_special_tokens() == 1000u);
    CHECK(tok_small.special_ids().unk == 0);
    CHECK(tok_small.special_ids().bos == 1);
    CHECK(tok_small.special_ids().eos == 2);
    CHECK(tok_small.special_ids().inst_open == 3);
    CHECK(tok_small.special_ids().inst_close == 4);
    CHECK(tok_small.special_ids().avail_tools_open == 5);
    CHECK(tok_small.special_ids().avail_tools_close == 6);
    CHECK(tok_small.special_ids().tool_results_open == 7);
    CHECK(tok_small.special_ids().tool_results_close == 8);
    CHECK(tok_small.special_ids().tool_calls == 9);
    CHECK(tok_small.special_ids().sys_open == 17);
    CHECK(tok_small.special_ids().sys_close == 18);
    CHECK(tok_small.special_ids().think_open == 20);
    CHECK(tok_small.special_ids().think_close == 21);

    TekkenTokenizer tok_131k = TekkenTokenizer::make_synthetic_tekken(131072u);
    CHECK(tok_131k.ready() && tok_131k.vocab_size() == 131072u);

    TekkenTokenizer tok_262k = TekkenTokenizer::make_synthetic_tekken(262144u);
    CHECK(tok_262k.ready() && tok_262k.vocab_size() == 262144u);

    // 2. Lossless round-trip across ASCII, code, JSON, CJK, Cyrillic, Emoji, and raw 256 bytes
    const std::string mixed_text =
        "def compute(x):\n"
        "    # \xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C | \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 | \xF0\x9F\x9A\x80\xF0\x9F\x94\xA5\n"
        "    return {\"name\": \"celsius\", \"ok\": true}\n";
    const auto ids_small = tok_small.encode(mixed_text, false, false, true);
    CHECK(!ids_small.empty() && ids_small.size() < mixed_text.size()); // BPE compression works!
    CHECK(tok_small.decode(ids_small, false) == mixed_text);

    const auto ids_262k = tok_262k.encode(mixed_text, true, true, true);
    CHECK(ids_262k.front() == 1 && ids_262k.back() == 2);
    CHECK(tok_262k.decode(ids_262k, true) == mixed_text);

    // All 256 raw byte values round-trip cleanly via byte fallback
    std::string all_bytes(256u, '\0');
    for (size_t i = 0u; i < 256u; ++i) all_bytes[i] = static_cast<char>(i);
    const auto all_b_ids = tok_small.encode(all_bytes, false, false, false);
    CHECK(tok_small.decode(all_b_ids, false) == all_bytes);

    // Special token splitting check
    const auto sp_ids = tok_small.encode("[INST]hello world[/INST]", true, true, true);
    CHECK(sp_ids.size() >= 5u);
    CHECK(sp_ids[0] == 1 && sp_ids[1] == 3);
    CHECK(sp_ids[sp_ids.size() - 2u] == 4 && sp_ids.back() == 2);
    CHECK(tok_small.decode(sp_ids, true) == "hello world");

    // 3. Load from Mistral `tekken.json`, `.strata` Section-0 wrapper JSON, and STKN binary
    const std::string tj = build_minimal_tekken_json(2048u, 1000u);
    TekkenTokenizer tok_json;
    std::string err;
    CHECK(tok_json.load_from_json_str(tj, &err));
    CHECK(tok_json.vocab_size() == 2048u);
    CHECK(tok_json.encode("hello", false, false, false).size() == 1u);
    CHECK(tok_json.decode(tok_json.encode(mixed_text, false, false, true)) == mixed_text);

    // Wrapped inside a `.strata` Section-0 manifest JSON
    std::string escaped_tj;
    for (char c : tj) {
        if (c == '"' || c == '\\') escaped_tj.push_back('\\');
        escaped_tj.push_back(c);
    }
    const std::string sec0_manifest =
        "{\"arch\":\"nemochonk_nano_v31\",\"tekken_json\":\"" + escaped_tj + "\"}";
    TekkenTokenizer tok_sec0;
    CHECK(tok_sec0.load_from_json_bytes(
        reinterpret_cast<const uint8_t*>(sec0_manifest.data()), sec0_manifest.size(), &err));
    CHECK(tok_sec0.vocab_size() == 2048u);
    CHECK(tok_sec0.decode(tok_sec0.encode(mixed_text)) == mixed_text);

    // Binary STKN serialization + `load_from_json_bytes` auto-detection
    const std::vector<uint8_t> bin_blob = tok_small.serialize_binary();
    TekkenTokenizer tok_bin;
    CHECK(tok_bin.load_from_json_bytes(bin_blob.data(), bin_blob.size(), &err));
    CHECK(tok_bin.vocab_size() == tok_small.vocab_size());
    CHECK(tok_bin.encode(mixed_text) == ids_small);

    // 4. `Utf8StreamDetokenizer`: multi-byte emoji/CJK split across byte tokens (ZERO U+FFFD!)
    Utf8StreamDetokenizer stream;
    const std::string rocket = "\xF0\x9F\x9A\x80"; // U+1F680 🚀
    const std::string cjk    = "\xE4\xB8\xAD\xE6\x96\x87"; // 中文
    std::vector<int32_t> split_tokens = {
        tok_small.byte_token_id(0xF0u),
        tok_small.byte_token_id(0x9Fu),
        tok_small.byte_token_id(0x9Au),
        tok_small.byte_token_id(0x80u),
        tok_small.byte_token_id(0xE4u),
        tok_small.byte_token_id(0xB8u),
        tok_small.byte_token_id(0xADu),
        tok_small.byte_token_id(0xE6u),
        tok_small.byte_token_id(0x96u),
        tok_small.byte_token_id(0x87u),
    };
    std::string streamed;
    CHECK(stream.push_token(split_tokens[0], tok_small) == "");
    CHECK(stream.pending_byte_count() == 1u);
    CHECK(stream.push_token(split_tokens[1], tok_small) == "");
    CHECK(stream.pending_byte_count() == 2u);
    CHECK(stream.push_token(split_tokens[2], tok_small) == "");
    CHECK(stream.pending_byte_count() == 3u);
    std::string c3 = stream.push_token(split_tokens[3], tok_small);
    CHECK(c3 == rocket);
    CHECK(stream.pending_byte_count() == 0u);
    streamed += c3;

    // Cross-character boundary token `[0xAD, 0xE6]` (completes 中, holds lead byte of 文)
    CHECK(stream.push_token(split_tokens[4], tok_small) == "");
    CHECK(stream.push_token(split_tokens[5], tok_small) == "");
    std::string mid = stream.push_bytes(
        std::string(1, '\xAD') + std::string(1, '\xE6')
    );
    CHECK(mid == "\xE4\xB8\xAD");
    CHECK(stream.pending_byte_count() == 1u);
    streamed += mid;
    CHECK(stream.push_token(split_tokens[8], tok_small) == "");
    std::string end_cjk = stream.push_token(split_tokens[9], tok_small);
    CHECK(end_cjk == "\xE6\x96\x87");
    streamed += end_cjk;
    CHECK(stream.flush().empty());
    CHECK(streamed == rocket + cjk);
    CHECK(streamed.find("\xEF\xBF\xBD") == std::string::npos);

    // 5. `TekkenChatFormatter` formatting & assistant parsing
    std::vector<ToolDefinition> tools = {
        ToolDefinition{
            "get_weather",
            "Fetch weather forecast",
            "{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]}},\"required\":[\"location\"]}"
        }
    };
    std::vector<ChatMessage> msgs = {
        ChatMessage{"system", "You are a precise assistant.", "", {}, "", ""},
        ChatMessage{"user", "Weather in Tokyo? Literal [INST] test.", "", {}, "", ""},
        ChatMessage{
            "assistant",
            "",
            "Need weather tool.",
            {ChatToolCall{"call_1", "function", "get_weather", "{\"location\":\"Tokyo\",\"unit\":\"celsius\"}"}},
            "",
            ""
        },
        ChatMessage{"tool", "{\"temp_c\":22}", "", {}, "call_1", "get_weather"},
        ChatMessage{"user", "Summarize.", "", {}, "", ""}
    };

    const auto chat_ids = TekkenChatFormatter::format_prompt_tokens(tok_small, msgs, tools);
    CHECK(!chat_ids.empty());
    CHECK(chat_ids[0] == 1 && chat_ids[1] == 17); // <s>[SYSTEM_PROMPT]
    // Verify literal "[INST]" inside user text was NOT turned into special token ID 3!
    size_t inst_count = 0u;
    for (int32_t id : chat_ids) {
        if (id == tok_small.special_ids().inst_open) ++inst_count;
    }
    CHECK(inst_count == 2u); // Exactly 2 user turns, NOT 3!

    const std::string raw_assistant =
        "[THINK]Analyze request first.[/THINK]"
        "Checking forecast now. "
        "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\",\"unit\":\"celsius\"},\"id\":\"c_0\"}]</s>";
    const auto parsed_a = TekkenChatFormatter::parse_assistant_output(raw_assistant);
    CHECK(parsed_a.has_reasoning && parsed_a.reasoning_content == "Analyze request first.");
    CHECK(parsed_a.content == "Checking forecast now.");
    CHECK(parsed_a.has_tool_calls && parsed_a.tool_calls.size() == 1u);
    CHECK(parsed_a.tool_calls[0].name == "get_weather");
    CHECK(parsed_a.tool_calls[0].arguments_json.find("Paris") != std::string::npos);
    CHECK(parsed_a.tool_calls[0].id == "c_0");

    // Also test Format B (`[TOOL_CALLS]fn{...}`)
    const auto parsed_b = TekkenChatFormatter::parse_assistant_output(
        "[TOOL_CALLS]get_weather{\"location\":\"Tokyo\"}"
    );
    CHECK(parsed_b.has_tool_calls && parsed_b.tool_calls.size() == 1u);
    CHECK(parsed_b.tool_calls[0].name == "get_weather");
}

JsonSchemaSpec make_weather_tool_schema() {
    JsonSchemaSpec spec{};
    spec.ordered = true;
    spec.properties = {
        JsonSchemaProperty{"location", JsonPropType::String, true, JsonPropType::String, {}, {}},
        JsonSchemaProperty{"unit", JsonPropType::Enum, false, JsonPropType::String, {"celsius", "fahrenheit"}, {}},
        JsonSchemaProperty{"days", JsonPropType::Integer, true, JsonPropType::String, {}, {}},
        JsonSchemaProperty{"include_hourly", JsonPropType::Boolean, true, JsonPropType::String, {}, {}},
        JsonSchemaProperty{"tags", JsonPropType::Array, false, JsonPropType::String, {}, {}},
    };
    return spec;
}

void test_grammar_262k_scale_and_bitmask_parity() {
    static_assert(sizeof(JsonGrammarState) <= 128u, "JsonGrammarState must be <= 128 B");
    static_assert(std::is_trivially_copyable_v<JsonGrammarState>, "JsonGrammarState must be POD/trivially copyable");

    // 262,144-token scale capability check
    TekkenTokenizer tok_262k = TekkenTokenizer::make_synthetic_tekken(262144u);
    JsonSchemaGrammarMask grammar;
    std::string err;
    CHECK(grammar.compile(tok_262k, GrammarMode::JsonSchema, make_weather_tool_schema(), &err));
    CHECK(grammar.ready());
    CHECK(grammar.vocab_size() == 262144u);
    CHECK(grammar.bitset_words() == 4096u); // ceil(262144 / 64) == 4096!

    JsonGrammarState st = grammar.initial_state();
    std::vector<uint64_t> bitset;

    auto verify_bitset_vs_bruteforce = [&](const JsonGrammarState& s, const char* label) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t cnt = grammar.compute_allowed_bitset(s, bitset);
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        size_t brute_cnt = 0u;
        for (uint32_t v = 0u; v < tok_262k.vocab_size(); ++v) {
            const bool bf  = grammar.is_token_allowed(s, static_cast<int32_t>(v));
            const bool bit = JsonSchemaGrammarMask::is_bit_set(bitset.data(), 262144u, static_cast<int32_t>(v));
            if (bf != bit) {
                std::fprintf(stderr, "Bitset mismatch (%s) at token %u ('%.*s'): bf=%d bit=%d\n",
                             label, v,
                             static_cast<int>(tok_262k.token_bytes(static_cast<int32_t>(v)).size()),
                             tok_262k.token_bytes(static_cast<int32_t>(v)).data(),
                             static_cast<int>(bf), static_cast<int>(bit));
                std::exit(1);
            }
            if (bf) ++brute_cnt;
        }
        CHECK(cnt == brute_cnt);
        std::printf("  [262K Grammar State '%s']: legal=%zu / 262144, bitset_time=%.1f us\n",
                    label, cnt, us);
    };

    verify_bitset_vs_bruteforce(st, "ExpectRootOpen");

    // Step through prefix `{"location": "`
    CHECK(grammar.step_bytes(st, "{\"location\": \""));
    verify_bitset_vs_bruteforce(st, "InString(location)");

    // Test rollback / cloning (`O(1)` 112 B copy)
    const JsonGrammarState saved = st;
    CHECK(grammar.step_bytes(st, "San Francisco\", \"unit\": \""));
    verify_bitset_vs_bruteforce(st, "InEnumString(unit)");

    // Only "celsius..." or "fahrenheit..." prefixes are legal in Enum state!
    CHECK(grammar.is_token_allowed(st, tok_262k.find_token("celsius")));
    CHECK(grammar.is_token_allowed(st, tok_262k.find_token("fahrenheit")));
    CHECK(!grammar.is_token_allowed(st, tok_262k.find_token("kelvin")));
    CHECK(!grammar.is_token_allowed(st, tok_262k.find_token("\""))); // not yet terminal!

    // Rollback to `saved` and take alternate valid path skipping optional `unit`
    st = saved;
    CHECK(grammar.step_bytes(st, "Tokyo\", \"days\": "));
    verify_bitset_vs_bruteforce(st, "ExpectInteger(days)");

    // Integer forbids '.' and 'e'
    CHECK(grammar.step_bytes(st, "3"));
    CHECK(!grammar.is_token_allowed(st, tok_262k.find_token(".")));
    CHECK(grammar.step_bytes(st, ", \"include_hourly\": "));
    verify_bitset_vs_bruteforce(st, "ExpectBoolean(include_hourly)");
    CHECK(grammar.is_token_allowed(st, tok_262k.find_token("true")));
    CHECK(grammar.is_token_allowed(st, tok_262k.find_token("false")));
    CHECK(!grammar.is_token_allowed(st, tok_262k.find_token("null")));

    CHECK(grammar.step_bytes(st, "true}"));
    CHECK(st.is_complete());
    verify_bitset_vs_bruteforce(st, "Complete");
    CHECK(grammar.is_token_allowed(st, tok_262k.special_ids().eos));
    CHECK(!grammar.is_token_allowed(st, tok_262k.find_token("{")));
}

void test_bitplane_grammar_parity_and_tool_call_decode() {
    constexpr uint32_t V = 2048u;
    constexpr uint32_t K = 256u; // 1 superblock / 4 sub-groups
    const size_t row_s8k_bytes = (K / kSuperblockWeights) * 262u;

    TekkenTokenizer tok = TekkenTokenizer::make_synthetic_tekken(V);
    JsonSchemaGrammarMask grammar;
    const std::string schema_str =
        "{\"type\":\"object\","
        "\"properties\":{"
        "\"location\":{\"type\":\"string\"},"
        "\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]},"
        "\"days\":{\"type\":\"integer\"},"
        "\"include_hourly\":{\"type\":\"boolean\"}"
        "},"
        "\"required\":[\"location\",\"days\",\"include_hourly\"]}";
    std::string err;
    CHECK(grammar.compile_from_json_schema_str(tok, schema_str, true, &err));

    std::mt19937 rng(20261218u);
    std::normal_distribution<float> w_dist(0.0f, 0.35f);
    std::vector<float> w_fp32(V * K);
    for (uint32_t v = 0u; v < V; ++v) {
        float* row = w_fp32.data() + static_cast<size_t>(v) * K;
        float sq = 0.0f;
        for (uint32_t j = 0u; j < K; ++j) {
            row[j] = w_dist(rng);
            sq += row[j] * row[j];
        }
        const float inv = (sq > 1e-8f) ? (4.0f / std::sqrt(sq)) : 1.0f;
        for (uint32_t j = 0u; j < K; ++j) row[j] *= inv;
    }

    std::vector<uint8_t> s8k_raw(V * row_s8k_bytes);
    for (uint32_t v = 0u; v < V; ++v) {
        pack_s8k_row_from_fp32(w_fp32.data() + static_cast<size_t>(v) * K, K,
                               s8k_raw.data() + static_cast<size_t>(v) * row_s8k_bytes);
    }

    ProgressiveBitplaneLmHead head;
    CHECK(head.init_from_s8k_bytes(s8k_raw.data(), V, K));

    // Helper: create a hidden vector `h` aligned with a desired target token row
    // PLUS strong orthogonalized distractor aligned with an illegal token row!
    auto make_guided_hidden = [&](int32_t desired_tok, int32_t illegal_distractor_tok) -> std::vector<float> {
        std::vector<float> h(K, 0.0f);
        std::vector<float> row_des(K, 0.0f);
        CHECK(head.extract_exact_vocab_row_fp32(static_cast<uint32_t>(desired_tok), row_des.data()));
        double norm_des_sq = 0.0;
        for (uint32_t j = 0u; j < K; ++j) {
            norm_des_sq += static_cast<double>(row_des[j]) * row_des[j];
            h[j] = 16.0f * row_des[j];
        }
        if (illegal_distractor_tok >= 0 && norm_des_sq > 1e-8) {
            std::vector<float> row_bad(K, 0.0f);
            CHECK(head.extract_exact_vocab_row_fp32(static_cast<uint32_t>(illegal_distractor_tok), row_bad.data()));
            double dot_db = 0.0;
            for (uint32_t j = 0u; j < K; ++j) {
                dot_db += static_cast<double>(row_des[j]) * row_bad[j];
            }
            const float proj = static_cast<float>(dot_db / norm_des_sq);
            for (uint32_t j = 0u; j < K; ++j) {
                const float orth = row_bad[j] - proj * row_des[j];
                h[j] += 24.0f * orth; // Huge unconstrained distractor logit orthogonal to desired!
            }
        }
        return h;
    };

    // 1. Exact legal-argmax parity across Mode 1 (4b+4b) & Mode 2 (6b+2b)
    //    even when an illegal token has huge unconstrained logit!
    {
        JsonGrammarState st = grammar.initial_state();
        CHECK(grammar.step_bytes(st, "{\"location\":\"Tokyo\",\"unit\":\""));
        std::vector<uint64_t> bitset;
        CHECK(grammar.compute_allowed_bitset(st, bitset) > 0u);

        const int32_t celsius_tok = tok.find_token("celsius");
        const int32_t bad_tok     = tok.find_token("return ");
        CHECK(celsius_tok >= 0 && bad_tok >= 0);

        const std::vector<float> h = make_guided_hidden(celsius_tok, bad_tok);

        GrammarBitplaneEvalStats st1{}, st2{};
        CHECK(BitplaneGrammarEvaluator::verify_legal_argmax_parity(
            head, s8k_raw.data(), h.data(), bitset.data(), bitset.size(),
            0.005f, 0.70f, BitplaneMode::Mode1_4b4b, &st1
        ));
        CHECK(st1.stage2_evaluated_illegal == 0u);
        CHECK(st1.stage1_skipped_illegal_rows == V - st1.grammar_legal_rows);

        CHECK(BitplaneGrammarEvaluator::verify_legal_argmax_parity(
            head, s8k_raw.data(), h.data(), bitset.data(), bitset.size(),
            0.005f, 0.70f, BitplaneMode::Mode2_6b2b, &st2
        ));
        CHECK(st2.stage2_evaluated_illegal == 0u);
        CHECK(st2.stage2_evaluated_rows <= st1.stage2_evaluated_rows);
    }

    // 2. Full multi-step autoregressive JSON tool-call generation loop!
    const std::string target_json =
        "{\"location\":\"San Francisco\",\"unit\":\"fahrenheit\",\"days\":3,\"include_hourly\":true}";
    const std::vector<int32_t> plan_tokens = tok.encode(target_json, false, false, false);

    JsonGrammarState state = grammar.initial_state();
    std::vector<uint64_t> scratch_bitset;
    std::vector<float>    logits(V);
    std::vector<uint8_t>  pass2_mask;
    std::vector<int32_t>  generated_tokens;

    const int32_t bad_distractor = tok.byte_token_id(0x01u); // Unescaped control byte: illegal in ALL JSON states!
    size_t byte_cursor = 0u;
    for (size_t step = 0u; step < plan_tokens.size() + 32u; ++step) {
        int32_t desired_tok = tok.special_ids().eos;
        if (!state.is_complete()) {
            CHECK(byte_cursor < target_json.size());
            const std::string_view rem(target_json.data() + byte_cursor,
                                       target_json.size() - byte_cursor);
            CHECK(!rem.empty());
            size_t best_len = 0u;
            for (size_t len = std::min<size_t>(rem.size(), 16u); len >= 1u; --len) {
                const int32_t cand = tok.find_token(rem.substr(0u, len));
                if (cand >= 0 && grammar.is_token_allowed(state, cand)) {
                    desired_tok = cand;
                    best_len = len;
                    break;
                }
            }
            CHECK(best_len > 0u);
        }

        const std::vector<float> h = make_guided_hidden(desired_tok, bad_distractor);

        const BitplaneMode mode = (step % 2u == 0u)
            ? BitplaneMode::Mode1_4b4b
            : BitplaneMode::Mode2_6b2b;
        const GrammarBitplaneEvalStats eval_st = BitplaneGrammarEvaluator::evaluate_with_state(
            head, h.data(), grammar, state, logits.data(), pass2_mask,
            scratch_bitset, 0.005f, 0.65f, mode
        );
        CHECK(eval_st.stage2_evaluated_illegal == 0u);
        CHECK(eval_st.grammar_legal_rows >= 1u);
        CHECK(eval_st.legal_argmax_token >= 0);

        // Also confirm 100% parity against exact S8_K legal argmax at every decode step!
        CHECK(BitplaneGrammarEvaluator::verify_legal_argmax_parity(
            head, s8k_raw.data(), h.data(), scratch_bitset.data(), scratch_bitset.size(),
            0.005f, 0.65f, mode
        ));

        const int32_t chosen = eval_st.legal_argmax_token;
        CHECK(JsonSchemaGrammarMask::is_bit_set(scratch_bitset.data(), V, chosen));
        CHECK(grammar.step_token(state, chosen));
        generated_tokens.push_back(chosen);
        if (chosen == tok.special_ids().eos) break;
        byte_cursor += tok.token_bytes(chosen).size();
    }

    CHECK(state.is_complete());
    CHECK(!generated_tokens.empty() && generated_tokens.back() == tok.special_ids().eos);

    // Wrap with [TOOL_CALLS] and parse via TekkenChatFormatter -> 100% valid schema JSON!
    const std::string generated_json = tok.decode(generated_tokens, true);
    CHECK(generated_json == target_json);

    const std::string tool_payload =
        "[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":" + generated_json + "}]";
    const ParsedAssistantResponse parsed = TekkenChatFormatter::parse_assistant_output(tool_payload);
    CHECK(parsed.has_tool_calls && parsed.tool_calls.size() == 1u);
    CHECK(parsed.tool_calls[0].name == "get_weather");
    CHECK(parsed.tool_calls[0].arguments_json == target_json);

    // Double check generic JsonObject mode accepts arbitrary valid nested JSON
    JsonSchemaGrammarMask generic_mask;
    CHECK(generic_mask.compile(tok, GrammarMode::JsonObject));
    JsonGrammarState gst = generic_mask.initial_state();
    CHECK(generic_mask.step_bytes(gst, "{\"arr\":[1, 2.5e-3, false, null, {\"k\":\"v\\n\"}]}"));
    CHECK(gst.is_complete());
    CHECK(generic_mask.is_token_allowed(gst, tok.special_ids().eos));
    CHECK(!generic_mask.is_token_allowed(gst, tok.find_token(",")));
}

} // namespace

int main() {
    test_tekken_tokenizer_and_utf8_stream_and_chat();
    test_grammar_262k_scale_and_bitmask_parity();
    test_bitplane_grammar_parity_and_tool_call_decode();
    std::printf("PASS: test_tier2_tekken_sam_grammar (Tekken 262K BPE & streaming UTF-8, Stage-1 JSON Schema Bitplane)\n");
    return 0;
}
