import pytest

from text_utils import SentenceBuffer, looks_non_cyrillic, looks_russian, split_sentences, trim_incomplete


def feed_tokens(text: str) -> tuple[list[str], SentenceBuffer]:
    buf = SentenceBuffer()
    out = []
    for tok in text.split(" "):
        out += buf.feed(tok + " ")
    return out, buf


def test_streaming_split_by_sentences():
    out, buf = feed_tokens("Слава Богу, друже мій! Як ти сьогодні живеш? Розкажи мені все")
    assert out == ["Слава Богу, друже мій!", "Як ти сьогодні живеш?"]
    assert buf.flush() == "Розкажи мені все"


def test_initials_and_abbreviations_do_not_split():
    out, _ = feed_tokens("Мене звуть Т. Г. Шевченко, я поет. Народився у 1814 р. в Моринцях. ")
    assert out == ["Мене звуть Т. Г. Шевченко, я поет.", "Народився у 1814 р. в Моринцях."]


def test_short_sentences_are_merged():
    assert split_sentences("Так. Я знаю це добре.") == ["Так. Я знаю це добре."]


def test_flush_drops_truncated_tail():
    buf = SentenceBuffer()
    buf.feed("Перше речення готове. А друге обрива")
    assert buf.flush(complete=False) is None


def test_flush_keeps_finished_tail_when_truncated():
    buf = SentenceBuffer()
    buf.feed("Все сказано до кінця.")
    assert buf.flush(complete=False) == "Все сказано до кінця."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Перше речення. А друге обрива", "Перше речення."),
        ("Ціле речення!", "Ціле речення!"),
        ("Без жодної крапки", "Без жодної крапки"),
        ("", ""),
    ],
)
def test_trim_incomplete(text, expected):
    assert trim_incomplete(text) == expected


@pytest.mark.parametrize(
    ("text", "ru"),
    [
        ("Привет, что ты хочешь знать?", True),
        ("Это было очень давно, мне жаль.", True),
        ("Привіт, що ти хочеш знати?", False),
        ("Слава Богу, є кому говорити! Я Тарас.", False),
        ("Це було дуже давно, мені шкода.", False),
    ],
)
def test_looks_russian(text, ru):
    assert looks_russian(text) is ru


def test_looks_non_cyrillic():
    assert looks_non_cyrillic("Hello my friend, I am Taras Shevchenko")
    assert not looks_non_cyrillic("Привіт, я Тарас Шевченко")
    assert not looks_non_cyrillic("OK")
