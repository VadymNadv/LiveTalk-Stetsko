"""Чисті текстові утиліти: розбиття на речення, перевірка мови. Без важких залежностей."""

from __future__ import annotations

import re

# Кінець речення: . ! ? … (можливо кілька) + опційні лапки/дужки, далі пробіл або кінець
_SENTENCE_END = re.compile(r"""([.!?…]+["»”')\]]*)(\s+|$)""")

# Короткі "речення" (ініціали, "т. д.") не синтезуємо окремо — клеїмо до наступного
MIN_SENTENCE_CHARS = 12


_ABBREVIATIONS = {"т", "д", "п", "ін", "тис", "рр", "р", "ст", "с", "див", "напр", "проф", "акад", "св"}


def _is_abbreviation(text: str, m: re.Match) -> bool:
    """Крапка після ініціала ("Т.") або скорочення ("т. д.", "1814 р.") — не кінець речення."""
    if m.group(1) != ".":
        return False
    word = re.search(r"(\w+)$", text[: m.start(1)])
    if not word:
        return False
    w = word.group(1)
    return (len(w) == 1 and w.isupper()) or w.lower() in _ABBREVIATIONS


class SentenceBuffer:
    """Накопичує потік токенів від LLM і віддає завершені речення."""

    def __init__(self, min_chars: int = MIN_SENTENCE_CHARS):
        self._buf = ""
        self._min = min_chars

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        out = []
        while True:
            # шукаємо перший кінець речення, після якого вже є пробіл (тобто речення точно закінчилось)
            match = None
            for m in _SENTENCE_END.finditer(self._buf):
                if m.group(2) and m.end(1) >= self._min and not _is_abbreviation(self._buf, m):
                    match = m
                    break
            if match is None:
                break
            sentence = self._buf[: match.end(1)].strip()
            self._buf = self._buf[match.end() :]
            if sentence:
                out.append(sentence)
        return out

    def flush(self, complete: bool = True) -> str | None:
        """Залишок буфера. complete=False — відповідь обрізана лімітом токенів:
        незакінчене речення відкидаємо, щоб TTS не читав обрубок."""
        rest = self._buf.strip()
        self._buf = ""
        if not rest:
            return None
        if complete or _SENTENCE_END.search(rest + " "):
            return rest
        return None


def split_sentences(text: str) -> list[str]:
    buf = SentenceBuffer()
    sentences = buf.feed(text + " ")
    tail = buf.flush()
    if tail:
        sentences.append(tail)
    return sentences


def trim_incomplete(text: str) -> str:
    """Обрізає хвіст після останнього завершеного речення (якщо такий є)."""
    text = text.strip()
    if not text or text[-1] in ".!?…»\"”)":
        return text
    last = None
    for m in _SENTENCE_END.finditer(text):
        last = m
    return text[: last.end(1)].strip() if last else text


_RU_ONLY = set("ыэъё")
_UK_ONLY = set("іїєґ")
_RU_WORDS = {"что", "это", "как", "его", "она", "они", "был", "была", "если", "только", "очень", "меня", "тебя", "мне", "нет"}


def looks_russian(text: str) -> bool:
    """Груба евристика: чи відповіла модель російською замість української."""
    lower = text.lower()
    ru = sum(ch in _RU_ONLY for ch in lower)
    uk = sum(ch in _UK_ONLY for ch in lower)
    words = re.findall(r"[а-яёіїєґ']+", lower)
    ru_words = sum(w in _RU_WORDS for w in words)
    if uk == 0 and (ru > 0 or ru_words >= 2):
        return True
    return ru + ru_words > uk + 2


def looks_non_cyrillic(text: str) -> bool:
    """Відповідь переважно латиницею (модель перейшла на англійську)."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 10:
        return False
    latin = sum("a" <= ch.lower() <= "z" for ch in letters)
    return latin / len(letters) > 0.5
