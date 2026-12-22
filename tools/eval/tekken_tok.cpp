// Read-only standalone wrapper around the native Tekken v15 tokenizer
// (engine/src/nemochonk/nc_tekken.hpp) for Stage 3.3 corpus construction.
#include "nc_tekken.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>
using namespace strata::nemochonk;
int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: tekken_tok TEKKEN_JSON plain|special\n"); return 2; }
    TekkenTokenizer tok;
    std::string err;
    if (!tok.load(argv[1], err)) { std::fprintf(stderr, "load error: %s\n", err.c_str()); return 1; }
    std::string mode = argv[2];
    std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::vector<int> ids;
    if (mode == "plain") {
        ids = tok.encode_plain(text);
    } else if (mode == "special") {
        std::vector<std::pair<std::string, int>> sp;
        for (auto& kv : tok.special_to_id) sp.push_back(kv);
        std::sort(sp.begin(), sp.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
        std::string plain;
        size_t i = 0;
        while (i < text.size()) {
            bool hit = false;
            for (auto& kv : sp) {
                if (!kv.first.empty() && text.compare(i, kv.first.size(), kv.first) == 0) {
                    if (!plain.empty()) { auto p = tok.encode_plain(plain); ids.insert(ids.end(), p.begin(), p.end()); plain.clear(); }
                    ids.push_back(kv.second);
                    i += kv.first.size();
                    hit = true;
                    break;
                }
            }
            if (!hit) plain.push_back(text[i++]);
        }
        if (!plain.empty()) { auto p = tok.encode_plain(plain); ids.insert(ids.end(), p.begin(), p.end()); }
    } else { std::fprintf(stderr, "unknown mode\n"); return 2; }
    std::printf("[");
    for (size_t k = 0; k < ids.size(); ++k) std::printf("%s%d", k ? "," : "", ids[k]);
    std::printf("]\n");
    return 0;
}
