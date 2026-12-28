"""Offline tests: a fake client stands in for the OpenAI API."""

from types import SimpleNamespace as NS

import pytest
from openai import OpenAIError

from gradway_rag.chatbot import ERROR_MESSAGE, AdmissionChatbot
from gradway_rag.config import PROJECT_ROOT, Settings
from gradway_rag.index import ROUND1_PATTERN, split_words

WORDS = ["วิศวกรรม", "แพทย์", "ค่าเทอม"]


class FakeClient:
    def __init__(self, broken_models=()):
        self.embedded = 0
        self.broken = broken_models
        self.last_input = None
        self.embeddings = NS(create=self._embed)
        self.responses = NS(create=self._respond)

    def _embed(self, model, input):
        self.embedded += len(input)
        rows = [[1.0] + [float(t.count(w)) * 5 for w in WORDS] for t in input]
        # Reversed on purpose: the code must restore the order by index
        return NS(data=[NS(index=i, embedding=r) for i, r in enumerate(rows)][::-1])

    def _respond(self, model, input):
        if model in self.broken:
            raise OpenAIError(f"{model} is down")
        self.last_input = input
        return NS(output_text=f"answer from {model}")

    @property
    def context(self):
        return self.last_input[1]["content"]


@pytest.fixture
def settings(tmp_path):
    files = {
        "มหาวิทยาลัยเชียงใหม่/a.txt": "วิศวกรรม รอบ 1 รับ 40 คน",
        "มหาวิทยาลัยเชียงใหม่/b.txt": "แพทย์ รอบ 3 รับ 20 คน",
        "มหาวิทยาลัยขอนแก่น/a.txt": "วิศวกรรม รอบ 2 รับ 99 คน",
    }
    for name, text in files.items():
        path = tmp_path / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return Settings(docs_folder=tmp_path / "data", cache_folder=tmp_path / "cache")


def test_split_words_overlaps_without_repeating_the_tail():
    assert split_words("a b c d e", 3, 2) == ["a b c", "c d e"]
    assert split_words("a b", 3, 2) == ["a b"]
    assert split_words("", 3, 2) == []


def test_round1_pattern():
    assert ROUND1_PATTERN.search("รอบ 1 รับกี่คน")
    assert ROUND1_PATTERN.search("รอบที่ 1")
    assert not ROUND1_PATTERN.search("รอบ 10")


def test_answer_uses_only_the_named_university_and_round(settings):
    client = FakeClient()
    assert AdmissionChatbot(client, settings).answer("มหาวิทยาลัยเชียงใหม่ วิศวกรรม รอบ 1") == "answer from gpt-5"
    assert "40 คน" in client.context
    assert "99 คน" not in client.context and "20 คน" not in client.context


def test_round1_miss_stays_inside_the_named_university(settings):
    client = FakeClient()
    AdmissionChatbot(client, settings).answer("มหาวิทยาลัยขอนแก่น รอบ 1")
    assert "99 คน" in client.context
    assert "เชียงใหม่" not in client.context


def test_ranking_without_filters(settings):
    client = FakeClient()
    AdmissionChatbot(client, settings).answer("แพทย์")
    assert client.context.split("\n")[1].endswith("แพทย์ รอบ 3 รับ 20 คน")


def test_cache_is_reused_and_refreshed_when_a_document_changes(settings):
    first, second, third = FakeClient(), FakeClient(), FakeClient()
    AdmissionChatbot(first, settings)
    AdmissionChatbot(second, settings)
    assert (first.embedded, second.embedded) == (3, 0)
    (settings.docs_folder / "มหาวิทยาลัยขอนแก่น/a.txt").write_text("ใหม่", encoding="utf-8")
    AdmissionChatbot(third, settings)
    assert third.embedded == 3


def test_falls_back_to_the_next_model(settings):
    bot = AdmissionChatbot(FakeClient(broken_models=("gpt-5",)), settings)
    assert bot.answer("แพทย์") == "answer from gpt-5-mini"
    bot = AdmissionChatbot(FakeClient(broken_models=settings.chat_models), settings)
    assert bot.answer("แพทย์") == ERROR_MESSAGE


def test_default_paths_are_inside_the_project(monkeypatch):
    for name in ("DOCS_FOLDER", "CACHE_FOLDER", "EMBED_MODEL", "CHAT_MODELS"):
        monkeypatch.delenv(name, raising=False)
    assert Settings.from_env().docs_folder == PROJECT_ROOT / "data"


def test_missing_documents_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/<university name>"):
        AdmissionChatbot(FakeClient(), Settings(docs_folder=tmp_path))
