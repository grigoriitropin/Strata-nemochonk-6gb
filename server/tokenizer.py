"""NemoChonk .strata tokenizer: Tekken v15 byte-level BPE and control tokens."""
from __future__ import annotations

import bisect
import codecs
import json
import re
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Iterable

PRE = "nemochonk"
REQUIRED_FILES = ("vocab.json", "merges.txt", "token_type.json")


class TokenizerError(ValueError):
    """The tokenizer directory is missing, malformed, or not a NemoChonk tokenizer."""


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte alphabet: every byte maps to one printable Unicode code point."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_TO_UNICODE = _bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

_CATEGORY_CODEPOINTS: dict[str, list[int]] | None = None
_CLASS_CACHE: dict[tuple[frozenset[str], bool], str] = {}


def _class_text(categories: Iterable[str], bracketed: bool = True) -> str:
    """Build a Python re character class equivalent to \\p{...} category groups."""
    global _CATEGORY_CODEPOINTS
    if _CATEGORY_CODEPOINTS is None:
        cats: dict[str, list[int]] = {}
        for cp in range(sys.maxunicode + 1):
            cats.setdefault(unicodedata.category(chr(cp)), []).append(cp)
        _CATEGORY_CODEPOINTS = cats
    key = (frozenset(categories), bracketed)
    cached = _CLASS_CACHE.get(key)
    if cached is not None:
        return cached
    points: list[int] = []
    for cat in key[0]:
        points.extend(_CATEGORY_CODEPOINTS.get(cat, ()))
    points.sort()
    if not points:
        raise TokenizerError("empty Unicode category class")
    ranges: list[tuple[int, int]] = []
    start = prev = points[0]
    for cp in points[1:]:
        if cp != prev + 1:
            ranges.append((start, prev))
            start = cp
        prev = cp
    ranges.append((start, prev))

    def esc(cp: int) -> str:
        ch = chr(cp)
        if ch in "\\^-][]":
            return "\\" + ch
        if cp < 0x20:
            return f"\\x{cp:02x}"
        return ch

    body = "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in ranges)
    out = f"[{body}]" if bracketed else body
    _CLASS_CACHE[key] = out
    return out


# regex.py's \s is the Unicode White_Space set (Python re also treats \x1c-\x1f as
# whitespace since 3.14, which changes pre-tokenizer splitting on C0 control bytes).
_WS_INNER = r"\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
_WS_CLASS = "[" + _WS_INNER + "]"
_NON_WS_CLASS = "[^" + _WS_INNER + "]"


def _compile_nemochonk_split() -> re.Pattern[str]:
    letter = _class_text(("Lu", "Ll", "Lt", "Lm", "Lo"), False)
    number = _class_text(("Nd", "Nl", "No"), False)
    mark = _class_text(("Mn", "Mc", "Me"), False)
    upper = _class_text(("Lu",), False)
    title = _class_text(("Lt",), False)
    modifier = _class_text(("Lm",), False)
    other = _class_text(("Lo",), False)
    lower = _class_text(("Ll",), False)
    pattern = (
        rf"[^\r\n{letter}{number}]?[{upper}{title}{modifier}{other}{mark}]*[{lower}{modifier}{other}{mark}]+"
        rf"|[^\r\n{letter}{number}]?[{upper}{title}{modifier}{other}{mark}]+[{lower}{modifier}{other}{mark}]*"
        rf"|[{number}]{{1,3}}(?=(?:[{number}]{{3}})*(?![{number}]))"
        rf"|[{number}]{{1,2}}"
        rf"| ?[^{_WS_INNER}{letter}{number}]+[\r\n/]*"
        rf"|{_WS_CLASS}*[\r\n]+"
        rf"|{_WS_CLASS}+(?!{_NON_WS_CLASS})"
        rf"|{_WS_CLASS}+"
    )
    return re.compile(pattern)


_SPLIT_RE = _compile_nemochonk_split()


def _alt_literals(literals: list[str]) -> re.Pattern[str] | None:
    if not literals:
        return None
    return re.compile("|".join(re.escape(s) for s in sorted(literals, key=len, reverse=True)))


class Tokenizer:
    """Text <-> token ids for a NemoChonk tokenizer directory (vocab/merges/token types)."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise TokenizerError(f"tokenizer directory does not exist: {self.directory}")
        for name in REQUIRED_FILES:
            if not (self.directory / name).is_file():
                raise TokenizerError(
                    f"tokenizer directory {self.directory} is missing {name}; "
                    "pass --tokenizer with a tokenizer-serve directory"
                )
        cfg_path = self.directory / "tokenizer.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise TokenizerError(f"cannot read {cfg_path}: {exc}") from exc
            pre = cfg.get("pre", PRE)
            if pre != PRE:
                raise TokenizerError(
                    f"unsupported tokenizer pre-tokenizer {pre!r}; this server supports NemoChonk .strata packs only"
                )
        else:
            cfg = {}

        try:
            vocab = json.loads((self.directory / "vocab.json").read_text(encoding="utf-8"))
            merges = (self.directory / "merges.txt").read_text(encoding="utf-8").splitlines()
            types = json.loads((self.directory / "token_type.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise TokenizerError(f"cannot read tokenizer files in {self.directory}: {exc}") from exc
        if not isinstance(vocab, dict) or not vocab:
            raise TokenizerError("vocab.json must be a non-empty object")
        if not isinstance(types, list) or len(types) != len(vocab):
            raise TokenizerError("token_type.json must have one entry per vocabulary token")
        self.ids: dict[str, int] = {}
        max_id = -1
        for token, idx in vocab.items():
            if not isinstance(token, str) or not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise TokenizerError("vocab.json must map strings to non-negative integer ids")
            if idx > max_id:
                max_id = idx
            self.ids[token] = idx
        self.tokens: list[str] = [""] * (max_id + 1)
        seen_ids: set[int] = set()
        for token, idx in self.ids.items():
            if idx in seen_ids:
                raise TokenizerError(f"vocab.json assigns id {idx} to more than one token")
            seen_ids.add(idx)
            self.tokens[idx] = token
        if any(tok == "" for tok in self.tokens):
            raise TokenizerError("vocab.json has gaps in token ids")
        if len(merges) != int(cfg.get("n_merges", len(merges))):
            raise TokenizerError(
                f"merges.txt has {len(merges)} lines, tokenizer.json expects {cfg.get('n_merges')}"
            )
        self.merges = [line for line in merges if line]
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, line in enumerate(self.merges):
            parts = line.split(" ")
            if len(parts) != 2:
                raise TokenizerError(f"merge {rank} is not a token pair: {line!r}")
            left, right = parts
            if left not in self.ids or right not in self.ids:
                raise TokenizerError(f"merge {rank} names a token outside the vocabulary")
            self.ranks[(left, right)] = rank
        self.token_types = [int(t) for t in types]
        self.special_tokens = {
            self.tokens[i]: i
            for i, ty in enumerate(self.token_types)
            if ty in (3, 4) and 0 <= i < len(self.tokens)
        }
        always = [t for t, i in self.special_tokens.items() if self.token_types[i] == 4]
        self._always_re = _alt_literals(always)
        self._special_re = _alt_literals(list(self.special_tokens))
        self.max_special_len = max((len(token) for token in self.special_tokens), default=1)
        self._piece_cache: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}

    def _bpe(self, word: str) -> list[str]:
        if len(word) > 64:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best: int | None = None
            best_rank: int | None = None
            for i in range(len(parts) - 1):
                rank = ranks_get((parts[i], parts[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best = i
                    best_rank = rank
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _bpe_heap(self, word: str) -> list[str]:
        import heapq

        parts: list[str | None] = list(word)
        n = len(parts)
        if n < 2:
            return list(word)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        heap: list[tuple[int, int, str, str]] = []
        for i in range(n - 1):
            left = parts[i]
            right = parts[i + 1]
            assert left is not None and right is not None
            rank = self.ranks.get((left, right))
            if rank is not None:
                heap.append((rank, i, left, right))
        heapq.heapify(heap)
        while heap:
            rank, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue
            parts[i] = left + right
            parts[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                merged = parts[i]
                nxt_symbol = parts[k]
                if merged is not None and nxt_symbol is not None:
                    r2 = self.ranks.get((merged, nxt_symbol))
                    if r2 is not None:
                        heapq.heappush(heap, (r2, i, merged, nxt_symbol))
            p = prv[i]
            if p >= 0:
                prev_symbol = parts[p]
                merged = parts[i]
                if prev_symbol is not None and merged is not None:
                    r2 = self.ranks.get((prev_symbol, merged))
                    if r2 is not None:
                        heapq.heappush(heap, (r2, p, prev_symbol, merged))
        return [s for s in parts if s is not None]

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in _SPLIT_RE.findall(text):
            got = self._piece_cache.get(piece)
            if got is None:
                mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                symbols = self._bpe(mapped)
                got = []
                for symbol in symbols:
                    idx = self.ids.get(symbol)
                    if idx is None:
                        raise TokenizerError(f"BPE produced a token outside the vocabulary: {symbol!r}")
                    got.append(idx)
                if len(piece) <= 256 and len(self._piece_cache) < 200_000:
                    self._piece_cache[piece] = got
            out.extend(got)
        return out

    def _encode_matching(
        self,
        text: str,
        pattern: re.Pattern[str] | None,
        plain: Iterable[tuple[int, int]] = (),
        marks: list[tuple[int, int]] | None = None,
    ) -> list[int]:
        if pattern is None:
            return self._encode_plain(text)
        spans = sorted(plain)
        span_i = 0
        out: list[int] = []
        pos = 0
        for match in pattern.finditer(text):
            start = match.start()
            while span_i < len(spans) and spans[span_i][1] <= start:
                span_i += 1
            if span_i < len(spans) and spans[span_i][0] <= start < spans[span_i][1]:
                continue
            if start > pos:
                out.extend(self._encode_plain(text[pos:start]))
            token = match.group(0)
            out.append(self.special_tokens[token])
            pos = match.end()
            if marks is not None:
                marks.append((pos, len(out)))
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False, plain: Iterable[tuple[int, int]] = ()) -> list[int]:
        if not isinstance(text, str):
            raise TokenizerError("encode() expects text")
        return self._encode_matching(text, self._special_re if parse_special else self._always_re, plain)

    def encode_marked(self, text: str, parse_special: bool = False,
                      plain: Iterable[tuple[int, int]] = ()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() plus (end offset in text, ids so far) after every special-token match."""
        if not isinstance(text, str):
            raise TokenizerError("encode() expects text")
        marks: list[tuple[int, int]] = []
        ids = self._encode_matching(text, self._special_re if parse_special else self._always_re, plain, marks)
        return ids, marks

    def special_token_text(self, token_id: int) -> str | None:
        """The literal text of a CONTROL/USER_DEFINED token id, or None for a byte token."""
        if 0 <= token_id < len(self.token_types) and self.token_types[token_id] in (3, 4):
            return self.tokens[token_id]
        return None

    def token_bytes(self, token_id: int) -> bytes:
        cached = self._bytes_cache.get(token_id)
        if cached is not None:
            return cached
        if token_id < 0 or token_id >= len(self.tokens):
            raise TokenizerError(f"token id {token_id} outside vocabulary (size {len(self.tokens)})")
        token = self.tokens[token_id]
        if self.token_types[token_id] in (3, 4):
            raw = token.encode("utf-8")
        else:
            raw_bytes = bytearray()
            for ch in token:
                value = UNICODE_TO_BYTE.get(ch)
                if value is None:
                    raise TokenizerError(
                        f"token {token_id} ({token!r}) contains a character outside the byte alphabet"
                    )
                raw_bytes.append(value)
            raw = bytes(raw_bytes)
        self._bytes_cache[token_id] = raw
        return raw

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(int(i)) for i in ids).decode("utf-8", errors=errors)

    def detokenizer(self) -> "TokenStreamDecoder":
        return TokenStreamDecoder(self)


class TokenStreamDecoder:
    """Incremental UTF-8 decoder for generated token streams."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, token_id: int) -> str:
        return self._decoder.decode(self.tokenizer.token_bytes(token_id), final=False)

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)


def common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix, by slices (C speed) rather than a per-character loop."""
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def plain_agree_until(a, b, limit: int) -> int:
    """First position below `limit` where two plain-span sequences differ, or `limit`.

    Spans are (start, end), sorted and disjoint.  A position inside a span in one text and not the
    other is a difference, because it changes whether a literal special token is matched there.
    """
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit


class PromptEncoder:
    """`tokenizer.encode(text, parse_special=True, plain=...)` reusing the ids of earlier prompts.

    A chat client resends the whole conversation each turn.  The rendered prompt of turn n+1 shares
    a long prefix with turn n, so the ids up to a special-token boundary whose surrounding text and
    plain spans agree are reused and only the tail is encoded.  The tokenizer's encode splits text
    at special-token matches and BPE-encodes each stretch between matches independently, so reusing
    past the last boundary where the shared prefix may still change a match is exact.
    """

    def __init__(self, tokenizer: Tokenizer, keep: int = 4):
        self.tok = tokenizer
        self.keep = max(1, int(keep))
        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0

    def encode(self, text: str, plain: Iterable[tuple[int, int]] = (), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for entry in entries:
            same = plain_agree_until(entry[1], plain, common_prefix_len(entry[0], text))
            k = bisect.bisect_right(entry[3], same - margin) - 1
            if k >= 0 and (src is None or entry[3][k] > src[3][cut_k]):
                src, cut_k = entry, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids
        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [
                entry for entry in self.entries if entry is not old
            ][:self.keep - 1]
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        """Drop a prompt that was refused, so it is not kept as a reuse source."""
        with self.lock:
            self.entries = [entry for entry in self.entries if entry[2] != ids]
