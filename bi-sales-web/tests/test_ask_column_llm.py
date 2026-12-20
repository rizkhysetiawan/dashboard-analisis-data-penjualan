import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as bi_app


class SyncASGITestClient:
    def __init__(self, asgi_app):
        self._app = asgi_app

    def post(self, url: str, json: dict | None = None):
        async def _request():
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.post(url, json=json)

        return asyncio.run(_request())


@pytest.fixture
def client():
    return SyncASGITestClient(bi_app.app)


def _assert_contract(payload: dict):
    assert set(payload.keys()) >= {
        "mode",
        "referenced_columns",
        "short_answer",
        "suggested_followups",
    }
    assert isinstance(payload["referenced_columns"], list)
    assert all(col in bi_app.COLUMN_GLOSSARY for col in payload["referenced_columns"])
    assert isinstance(payload["short_answer"], str) and payload["short_answer"].strip()
    assert isinstance(payload["suggested_followups"], list)
    assert len(payload["suggested_followups"]) <= 3


def test_fallback_when_api_key_missing(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    res = client.post(
        "/api/ask-column-llm",
        json={"question": "profit itu maksudnya apa?", "region": "ALL"},
    )

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "fallback_tfidf"
    assert "Profit" in body["referenced_columns"]
    _assert_contract(body)


def test_valid_llm_response_filters_invalid_columns(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")

    mock_payload = {
        "referenced_columns": ["Profit", "Sales", "KolomPalsu"],
        "short_answer": "Profit adalah laba/rugi bersih; nilai negatif menandakan rugi.",
        "suggested_followups": [
            "Sub-kategori mana yang paling rugi?",
            "Bagaimana tren Sales per bulan?",
            "Region mana dengan margin tertinggi?",
            "Pertanyaan keempat yang harus terpotong",
        ],
    }

    class DummyModels:
        def generate_content(self, model, contents, config):
            assert model == bi_app.GEMINI_MODEL
            assert config.response_mime_type == "application/json"
            return SimpleNamespace(text=json.dumps(mock_payload))

    class DummyGenAI:
        def __init__(self, api_key):
            assert api_key == "test-dummy-key"
            self.models = DummyModels()

    monkeypatch.setattr(bi_app.genai, "Client", DummyGenAI)

    res = client.post(
        "/api/ask-column-llm",
        json={"question": "kenapa profit bisa minus?", "region": "ALL"},
    )

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "llm_grounded"
    assert body["referenced_columns"] == ["Profit", "Sales"]
    assert len(body["suggested_followups"]) == 3
    _assert_contract(body)


def test_fallback_when_llm_raises_exception(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")

    class FailingModels:
        def generate_content(self, model, contents, config):
            raise RuntimeError("API quota exceeded")

    class FailingGenAI:
        def __init__(self, api_key):
            self.models = FailingModels()

    monkeypatch.setattr(bi_app.genai, "Client", FailingGenAI)

    res = client.post(
        "/api/ask-column-llm",
        json={"question": "region isinya apa saja?", "region": "ALL"},
    )

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "fallback_tfidf"
    assert "warning" in body
    assert "Region" in body["referenced_columns"]
    _assert_contract(body)


def test_validation_on_empty_question(client):
    res = client.post("/api/ask-column-llm", json={"question": "   ", "region": "ALL"})

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "validation"
    assert body["referenced_columns"] == []
    _assert_contract(body)