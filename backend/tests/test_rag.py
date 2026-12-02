import rag


def make_kb(tmp_path, monkeypatch, bio="Народився 19 січня 1912 року в Тернополі."):
    folder = tmp_path / "knowledge" / "test"
    (folder / "texts").mkdir(parents=True)
    (folder / "bio.md").write_text(bio, encoding="utf-8")
    (folder / "texts" / "book.txt").write_text(
        "Розділ про концтабір Заксенгаузен, де автор перебував до вересня 1944 року.\n\n"
        + "Інший текст про погоду і сільське господарство. " * 40
        + "\n\nАкт відновлення Української Держави проголошено у Львові 30 червня 1941 року.",
        encoding="utf-8",
    )
    monkeypatch.setattr(rag, "KNOWLEDGE_DIR", tmp_path / "knowledge")
    rag._cache.clear()


def test_tokenize_drops_stopwords_and_stems():
    assert rag.tokenize("Що ви робили у Заксенгаузені?") == ["робили", "заксен"]


def test_normalize_joins_hyphenated_words():
    assert rag.normalize_text("незалеж-\nність\n\n12\n") == "незалежність"


def test_split_chunks_covers_text():
    text = "Речення номер один. " * 200
    chunks = rag.split_chunks(text, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)


def test_search_finds_relevant_chunk(tmp_path, monkeypatch):
    make_kb(tmp_path, monkeypatch)
    kb = rag.get_kb("test")
    top = kb.search("Розкажіть про Заксенгаузен", k=1)
    assert top and "Заксенгаузен" in top[0][1].text


def test_context_always_has_bio(tmp_path, monkeypatch):
    make_kb(tmp_path, monkeypatch)
    ctx = rag.build_context("test", "Як справи?")
    assert "Тернополі" in ctx
    assert "ФРАГМЕНТИ" not in ctx  # нічого релевантного — фрагментів нема


def test_context_k_zero_gives_only_bio(tmp_path, monkeypatch):
    make_kb(tmp_path, monkeypatch)
    ctx = rag.build_context("test", "Акт відновлення Української Держави", k=0)
    assert "Тернополі" in ctx and "ФРАГМЕНТИ" not in ctx


def test_unknown_persona_gives_empty_context(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "KNOWLEDGE_DIR", tmp_path)
    rag._cache.clear()
    assert rag.build_context("nobody", "питання") == ""
