"""Пошук по матеріалах музею (RAG) без важких залежностей.

Матеріали постаті лежать у backend/knowledge/<persona_id>/:
  bio.md        — ключові факти біографії; додаються до КОЖНОГО запиту
  texts/*.txt   — повні тексти джерел (книги, документи); з них шукаються
                  найближчі до питання фрагменти (BM25 по основах слів)

Індекс будується один раз при першому зверненні до постаті (~кілька секунд на
кілька МБ тексту) і тримається в пам'яті.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"

CHUNK_CHARS = 900          # розмір фрагмента
CHUNK_OVERLAP = 150
STEM_LEN = 6               # «основа» слова = перші N літер (грубо, але для укр. працює)
MIN_TOKEN_LEN = 3
BM25_K1, BM25_B = 1.4, 0.75

_WORD_RE = re.compile(r"[a-zа-яіїєґ']+", re.I)
_HYPHEN_BREAK_RE = re.compile(r"(\w)[­-]\s*\n\s*(\w)")   # пере-\nнос
_PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$", re.M)

# Службові слова, які не допомагають пошуку
STOPWORDS = {
    "або", "але", "без", "біля", "був", "була", "були", "було", "бути", "вам", "вас", "весь", "вже", "все",
    "всі", "від", "він", "вона", "вони", "воно", "ваш", "де", "для", "до", "ще", "його", "їх",
    "й", "коли", "кого", "котрі", "котрий", "лише", "мене", "мені", "ми", "між", "мій", "мого", "моя",
    "на", "навіть", "над", "нам", "нас", "наш", "не", "неї", "нею", "ні", "ним", "них", "ніж", "нього",
    "та", "так", "така", "також", "там", "те", "тим", "тих", "то", "тобі", "того", "той", "тому", "треба",
    "ту", "ти", "тут", "у", "уже", "чи", "через", "що", "щоб", "як", "яка", "які", "який", "якщо",
    "the", "and", "of", "to", "in", "a", "is", "for", "that", "on", "with", "as", "by",
    "ви", "про", "при", "під", "після", "із", "зі", "з", "в", "і", "а", "я", "це", "цей", "ця", "ці",
    "розкажіть", "розкажи", "скажіть", "скажи", "чому", "навіщо", "хто", "яким", "якою", "якого",
}


def normalize_text(text: str) -> str:
    """Прибирає артефакти OCR: перенос слів, номери сторінок, зайві пробіли."""
    text = text.replace("\r", "")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _PAGE_NUM_RE.sub("", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    out = []
    for w in _WORD_RE.findall(text.lower().replace("’", "'").replace("ʼ", "'")):
        w = w.strip("'")
        if len(w) < MIN_TOKEN_LEN or w in STOPWORDS:
            continue
        out.append(w[:STEM_LEN])
    return out


def split_chunks(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Ріже текст на фрагменти ~size символів, намагаючись різати по абзацу/реченню."""
    chunks = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("! "), window.rfind("? "))
            if cut > size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if len(piece) > 80:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


@dataclass
class Chunk:
    source: str
    text: str


class KnowledgeBase:
    def __init__(self, bio: str, chunks: list[Chunk]):
        self.bio = bio
        self.chunks = chunks
        self._tf: list[Counter] = []
        self._len: list[int] = []
        df: Counter = Counter()
        for c in chunks:
            tf = Counter(tokenize(c.text))
            self._tf.append(tf)
            self._len.append(sum(tf.values()))
            df.update(tf.keys())
        n = max(len(chunks), 1)
        self._avg_len = (sum(self._len) / n) if chunks else 1.0
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def load(cls, folder: Path) -> KnowledgeBase:
        bio_path = folder / "bio.md"
        bio = bio_path.read_text(encoding="utf-8").strip() if bio_path.is_file() else ""
        chunks = []
        for p in sorted((folder / "texts").glob("*.txt")):
            text = normalize_text(p.read_text(encoding="utf-8", errors="ignore"))
            chunks += [Chunk(p.stem, c) for c in split_chunks(text)]
        return cls(bio, chunks)

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        q = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        if k <= 0 or not q or not self.chunks:
            return []
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = BM25_K1 * (1 - BM25_B + BM25_B * self._len[i] / self._avg_len)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self._idf[t] * f * (BM25_K1 + 1) / (f + norm)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        result, seen_text = [], set()
        for s, i in scored:
            c = self.chunks[i]
            key = c.text[:120]
            if key in seen_text:
                continue
            seen_text.add(key)
            result.append((s, c))
            if len(result) >= k:
                break
        return result


_cache: dict[str, KnowledgeBase | None] = {}
_lock = threading.Lock()


def get_kb(persona_id: str) -> KnowledgeBase | None:
    with _lock:
        if persona_id not in _cache:
            folder = KNOWLEDGE_DIR / persona_id
            _cache[persona_id] = KnowledgeBase.load(folder) if folder.is_dir() else None
        return _cache[persona_id]


def build_context(persona_id: str, query: str, k: int = 3, max_chars: int = 2600) -> str:
    """Текст, який дописується до системного промпту: біографія + знайдені фрагменти."""
    kb = get_kb(persona_id)
    if kb is None:
        return ""
    parts = []
    if kb.bio:
        parts.append("КЛЮЧОВІ ФАКТИ БІОГРАФІЇ (з матеріалів музею):\n" + kb.bio)
    found = kb.search(query, k=k)
    if found:
        budget = max_chars
        frags = []
        for _, c in found:
            t = c.text[:budget]
            if not t:
                break
            frags.append(f"[{c.source}]\n{t}")
            budget -= len(t)
        parts.append(
            "ФРАГМЕНТИ МАТЕРІАЛІВ МУЗЕЮ (можуть містити помилки розпізнавання; "
            "використовуй лише те, що стосується питання):\n\n" + "\n\n---\n\n".join(frags)
        )
    return "\n\n".join(parts)
