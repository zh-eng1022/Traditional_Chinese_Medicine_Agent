import re


_LATIN_WORD = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese without an external segmenter.

    Single characters preserve recall while character bigrams retain phrases such
    as 舌苔、齿痕 and 脾胃. ASCII words are kept as normal tokens.
    """

    normalized = text.lower().strip()
    chinese_chars = [char for char in normalized if "\u4e00" <= char <= "\u9fff"]
    chinese_bigrams = [
        chinese_chars[index] + chinese_chars[index + 1]
        for index in range(len(chinese_chars) - 1)
    ]
    return chinese_chars + chinese_bigrams + _LATIN_WORD.findall(normalized)
