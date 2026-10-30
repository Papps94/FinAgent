from __future__ import annotations

import builtins
import importlib

import pytest

from app.chunking import TokenCounter


def test_chunking_module_does_not_import_tiktoken_at_startup(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise AssertionError("startup imported native tokenizer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    import app.chunking as chunking

    importlib.reload(chunking)


def test_auto_backend_falls_back_when_windows_blocks_native_module(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("application control blocked native DLL")
        return real_import(name, *args, **kwargs)

    monkeypatch.delenv("FINAGENT_TOKENIZER_BACKEND", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    counter = TokenCounter("cl100k_base")
    assert counter.backend == "utf8_bytes"
    assert counter.count("Aé") == 3
    pieces = counter.split_tokens("AéBC", 3)
    assert pieces == ["Aé", "BC"]
    assert all(counter.count(piece) <= 3 for piece in pieces)


def test_required_native_backend_fails_with_safe_actionable_error(monkeypatch):
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise OSError("sensitive local policy detail")
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv("FINAGENT_TOKENIZER_BACKEND", "tiktoken")
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError, match="native extension") as error:
        TokenCounter("cl100k_base")
    assert "sensitive local policy detail" not in str(error.value)


def test_explicit_portable_backend_does_not_attempt_native_import(monkeypatch):
    monkeypatch.setenv("FINAGENT_TOKENIZER_BACKEND", "utf8_bytes")
    counter = TokenCounter("cl100k_base")
    assert counter.backend == "utf8_bytes"
    assert counter.count("Revenue 100") == len("Revenue 100".encode("utf-8"))
