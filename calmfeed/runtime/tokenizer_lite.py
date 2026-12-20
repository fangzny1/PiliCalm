"""Zero-heavy-dependency deterministic BERT WordPiece tokenizer for CalmFeed.

Matches HuggingFace `BertTokenizer(do_lower_case=True)` for Chinese/English mix,
punctuation, numbers, and unknown/Emoji characters using only Python stdlib + `vocab.txt`.
Designed to be trivially ported to Dart/Kotlin/Rust for Android/PiliNara deployment.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch) in ("Cc", "Cf")


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _strip_accents(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


class LiteBertTokenizer:
    def __init__(self, vocab_path: str | Path, do_lower_case: bool = True) -> None:
        self.do_lower_case = do_lower_case
        self.vocab: dict[str, int] = {}
        with Path(vocab_path).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                token = line.rstrip("\r\n")
                self.vocab[token] = idx
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.max_input_chars_per_word = 100

    def _clean_and_tokenize_cjk(self, text: str) -> list[str]:
        out: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                out.append(" ")
            elif _is_chinese_char(cp):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        return "".join(out).split()

    def _split_punctuation(self, token: str) -> list[str]:
        chars = list(token)
        output: list[list[str]] = []
        start_new = True
        for ch in chars:
            if _is_punctuation(ch):
                output.append([ch])
                start_new = True
            else:
                if start_new:
                    output.append([])
                start_new = False
                output[-1].append(ch)
        return ["".join(x) for x in output if x]

    def _wordpiece(self, token: str) -> list[str]:
        if len(token) > self.max_input_chars_per_word:
            return ["[UNK]"]
        sub_tokens: list[str] = []
        start = 0
        while start < len(token):
            end = len(token)
            cur_substr = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                return ["[UNK]"]
            sub_tokens.append(cur_substr)
            start = end
        return sub_tokens

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for tok in self._clean_and_tokenize_cjk(text):
            if self.do_lower_case:
                tok = _strip_accents(tok.lower())
            for piece in self._split_punctuation(tok):
                tokens.extend(self._wordpiece(piece))
        return tokens

    def encode(self, text: str, max_length: int = 64) -> tuple[list[int], list[int]]:
        pieces = self.tokenize(text)[: max(0, max_length - 2)]
        ids = [self.cls_id] + [self.vocab.get(p, self.unk_id) for p in pieces] + [self.sep_id]
        mask = [1] * len(ids)
        pad_len = max_length - len(ids)
        if pad_len > 0:
            ids.extend([self.pad_id] * pad_len)
            mask.extend([0] * pad_len)
        return ids, mask
