# ===--------------------------------------------------------------------------------------===#
#
# Part of the CodeEvolve Project, under the Apache License v2.0.
# See https://github.com/inter-co/science-codeevolve/blob/main/LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0
#
# ===--------------------------------------------------------------------------------------===#
#
# This file implements unit tests for the subscription-backed CLI LM wrappers.
#
# ===--------------------------------------------------------------------------------------===#

import io
import json
import subprocess
from typing import Any, Dict, List, Optional

import pytest

from codeevolve.lm.cli_backends import (
    CodexAppServerLM,
    CodexAuthError,
    GeminiAuthError,
    GeminiCLILM,
    _extract_gemini_usage,
    format_messages_for_cli,
)
from codeevolve.lm.openai import (
    MockOpenAILM,
    OpenAIEnsemble,
    OpenAILM,
    _create_lm_from_config,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakePipe(io.StringIO):
    """Writable string pipe that records everything written even after close()."""

    def __init__(self) -> None:
        super().__init__()
        self.written: List[str] = []

    def write(self, s: str) -> int:
        self.written.append(s)
        return len(s)

    def flush(self) -> None:
        pass


class _FakeCodexProc:
    """Fake ``codex app-server`` subprocess driven by a scripted JSON-RPC responder."""

    def __init__(
        self,
        account_result: Optional[Dict[str, Any]] = None,
        notifications: Optional[List[Dict[str, Any]]] = None,
        pre_account_notifications: Optional[List[Dict[str, Any]]] = None,
        turn_status: str = "completed",
        stderr_text: str = "",
        thread_id: str = "thr_123",
    ) -> None:
        self.stdin: _FakePipe = _FakePipe()
        self.stderr: io.StringIO = io.StringIO(stderr_text)
        self.requests: List[Dict[str, Any]] = []
        self._terminated: bool = False
        self._account_result: Dict[str, Any] = (
            account_result
            if account_result is not None
            else {"account": {"type": "chatgpt", "planType": "plus"}}
        )
        self._pre_account_notifications: List[Dict[str, Any]] = pre_account_notifications or []
        self._notifications: List[Dict[str, Any]] = (
            notifications
            if notifications is not None
            else [
                {
                    "method": "item/completed",
                    "params": {
                        "item": {
                            "type": "agentMessage",
                            "text": "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE",
                        }
                    },
                },
                {
                    "method": "thread/tokenUsage/updated",
                    "params": {
                        "tokenUsage": {
                            "total": {
                                "inputTokens": 42,
                                "outputTokens": 17,
                                "cachedInputTokens": 0,
                                "reasoningOutputTokens": 0,
                                "totalTokens": 59,
                            }
                        }
                    },
                },
                {"method": "turn/completed", "params": {"turn": {"status": turn_status}}},
            ]
        )
        self._thread_id: str = thread_id
        self._responses_q: List[str] = []
        self.stdout: _FakeStdout = _FakeStdout(self)

    def _handle_written(self, line: str) -> None:
        msg: Dict[str, Any] = json.loads(line)
        self.requests.append(msg)
        req_id: Any = msg.get("id")
        method: str = msg.get("method", "")

        if req_id is None:
            return
        if method == "initialize":
            self._responses_q.append(json.dumps({"id": req_id, "result": {"userAgent": "fake"}}))
        elif method == "account/read":
            for note in self._pre_account_notifications:
                self._responses_q.append(json.dumps(note))
            self._responses_q.append(json.dumps({"id": req_id, "result": self._account_result}))
        elif method == "thread/start":
            self._responses_q.append(
                json.dumps({"id": req_id, "result": {"thread": {"id": self._thread_id}}})
            )
        elif method == "turn/start":
            self._responses_q.append(json.dumps({"id": req_id, "result": {"turn": {"id": "t_1"}}}))
            for note in self._notifications:
                self._responses_q.append(json.dumps(note))

    def terminate(self) -> None:
        self._terminated = True

    def kill(self) -> None:
        self._terminated = True

    def wait(self, timeout: Optional[float] = None) -> int:
        return 0


class _FakeStdout:
    """Line iterator backed by ``_FakeCodexProc``'s dynamic JSON-RPC responses."""

    def __init__(self, proc: _FakeCodexProc) -> None:
        self._proc: _FakeCodexProc = proc
        self._closed: bool = False

    def __iter__(self) -> "_FakeStdout":
        return self

    def __next__(self) -> str:
        import time

        while not self._closed:
            while self._proc.stdin.written:
                raw: str = self._proc.stdin.written.pop(0)
                for part in raw.splitlines():
                    if part.strip():
                        self._proc._handle_written(part)
            if self._proc._responses_q:
                return self._proc._responses_q.pop(0) + "\n"
            if self._proc._terminated:
                raise StopIteration
            time.sleep(0.002)
        raise StopIteration

    def close(self) -> None:
        self._closed = True


class _FakeGeminiProc:
    """Fake ``gemini`` CLI subprocess returning scripted stdout/stderr/returncode."""

    def __init__(
        self,
        stdout: str = "",
        stderr: str = "",
        returncode: int = 0,
        timeout_exc: bool = False,
    ) -> None:
        self.stdout_text: str = stdout
        self.stderr_text: str = stderr
        self.returncode: int = returncode
        self.timeout_exc: bool = timeout_exc
        self.received_input: Optional[str] = None
        self.terminated: bool = False

    def communicate(self, input: Optional[str] = None, timeout: Optional[float] = None):
        self.received_input = input
        if self.timeout_exc:
            raise subprocess.TimeoutExpired(cmd="gemini", timeout=timeout or 1)
        return self.stdout_text, self.stderr_text

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: Optional[float] = None) -> int:
        return self.returncode


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------


class TestFormatMessagesForCLI:
    """Test suite for format_messages_for_cli."""

    def test_single_turn_system_and_user(self):
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Optimize foo()."},
        ]
        system_text, prompt_text = format_messages_for_cli(messages)
        assert system_text == "Be concise."
        assert prompt_text == "Optimize foo()."

    def test_multi_turn_preserves_assistant_history(self):
        messages = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Initial code"},
            {"role": "assistant", "content": "Previous diff"},
            {"role": "user", "content": "Next code"},
        ]
        system_text, prompt_text = format_messages_for_cli(messages)
        assert system_text == "SYS"
        assert "### USER\nInitial code" in prompt_text
        assert "### ASSISTANT\nPrevious diff" in prompt_text
        assert "### USER\nNext code" in prompt_text

    def test_user_only(self):
        system_text, prompt_text = format_messages_for_cli([{"role": "user", "content": "Hello"}])
        assert system_text == ""
        assert prompt_text == "Hello"


# ---------------------------------------------------------------------------
# CodexAppServerLM
# ---------------------------------------------------------------------------


class TestCodexAppServerLM:
    """Test suite for CodexAppServerLM."""

    def test_invalid_reasoning_effort(self):
        with pytest.raises(ValueError, match="reasoning_effort"):
            CodexAppServerLM(reasoning_effort="ultra")

    @pytest.mark.asyncio
    async def test_generate_happy_path_with_usage_and_parked_notifications(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        created: List[_FakeCodexProc] = []
        captured_cwds: List[Optional[str]] = []

        def fake_popen(cmd, **kwargs):
            assert cmd == ["codex", "app-server"]
            captured_cwds.append(kwargs.get("cwd"))
            proc = _FakeCodexProc(
                pre_account_notifications=[
                    {"method": "account/updated", "params": {"authMode": "chatgpt"}}
                ]
            )
            created.append(proc)
            return proc

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = CodexAppServerLM(model_name="gpt-5.3-codex", reasoning_effort="medium", retries=0)
        text, prompt_tok, completion_tok = await lm.generate(
            [
                {"role": "system", "content": "System instructions"},
                {"role": "user", "content": "User prompt"},
            ]
        )

        assert "<<<<<<< SEARCH" in text
        assert prompt_tok == 42
        assert completion_tok == 17
        assert len(created) == 1
        assert captured_cwds[0] is not None

        methods = [r["method"] for r in created[0].requests]
        assert methods == [
            "initialize",
            "initialized",
            "account/read",
            "thread/start",
            "turn/start",
        ]

        thread_params = created[0].requests[3]["params"]
        assert thread_params["approvalPolicy"] == "never"
        assert thread_params["sandbox"] == "read-only"
        assert thread_params["developerInstructions"] == "System instructions"
        assert thread_params["model"] == "gpt-5.3-codex"

        turn_params = created[0].requests[4]["params"]
        assert turn_params["effort"] == "medium"
        assert turn_params["sandboxPolicy"] == {"type": "readOnly", "networkAccess": False}
        assert turn_params["input"] == [{"type": "text", "text": "User prompt"}]

    @pytest.mark.asyncio
    async def test_unauthenticated_fails_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            return _FakeCodexProc(account_result={"account": None})

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = CodexAppServerLM(retries=3, retry_delay=0.01)
        with pytest.raises(ConnectionError) as exc_info:
            await lm.generate([{"role": "user", "content": "hi"}])

        assert isinstance(exc_info.value.__cause__, CodexAuthError)
        assert "codex login" in str(exc_info.value)
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_api_key_auth_rejected_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            return _FakeCodexProc(account_result={"account": {"type": "apiKey"}})

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = CodexAppServerLM(retries=2, retry_delay=0.01)
        with pytest.raises(ConnectionError) as exc_info:
            await lm.generate([{"role": "user", "content": "hi"}])

        assert isinstance(exc_info.value.__cause__, CodexAuthError)
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_missing_binary_fails_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            raise FileNotFoundError("codex not found")

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = CodexAppServerLM(retries=3, retry_delay=0.01)
        with pytest.raises(ConnectionError, match="was not found"):
            await lm.generate([{"role": "user", "content": "hi"}])

        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_retries_on_transient_turn_failure(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            status = "failed" if calls["n"] == 1 else "completed"
            return _FakeCodexProc(turn_status=status)

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = CodexAppServerLM(retries=2, retry_delay=0.001)
        text, _, _ = await lm.generate([{"role": "user", "content": "hi"}])
        assert "<<<<<<< SEARCH" in text
        assert calls["n"] == 2

    @pytest.mark.asyncio
    async def test_no_usage_notification_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        def fake_popen(cmd, **kwargs):
            return _FakeCodexProc(
                notifications=[
                    {
                        "method": "item/completed",
                        "params": {"item": {"type": "agentMessage", "text": "ok"}},
                    },
                    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
                ]
            )

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)
        lm = CodexAppServerLM(retries=0)
        text, prompt_tok, completion_tok = await lm.generate([{"role": "user", "content": "hi"}])
        assert text == "ok"
        assert prompt_tok is None
        assert completion_tok is None

    @pytest.mark.asyncio
    async def test_model_not_found_fails_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            return _FakeCodexProc(
                notifications=[
                    {
                        "method": "error",
                        "params": {
                            "error": {
                                "message": "Model not supported.",
                                "codexErrorInfo": "modelNotFound",
                            },
                            "willRetry": False,
                        },
                    }
                ]
            )

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)
        lm = CodexAppServerLM(model_name="bad-model", retries=3, retry_delay=0.001)
        with pytest.raises(ConnectionError, match="Model not supported"):
            await lm.generate([{"role": "user", "content": "hi"}])
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_will_retry_error_notification_ignored(self, monkeypatch: pytest.MonkeyPatch):
        def fake_popen(cmd, **kwargs):
            return _FakeCodexProc(
                notifications=[
                    {
                        "method": "error",
                        "params": {
                            "error": {"message": "reconnecting"},
                            "willRetry": True,
                        },
                    },
                    {
                        "method": "item/completed",
                        "params": {"item": {"type": "agentMessage", "text": "ok"}},
                    },
                    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
                ]
            )

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)
        lm = CodexAppServerLM(retries=0)
        text, _, _ = await lm.generate([{"role": "user", "content": "hi"}])
        assert text == "ok"


# ---------------------------------------------------------------------------
# GeminiCLILM
# ---------------------------------------------------------------------------


class TestGeminiCLILM:
    """Test suite for GeminiCLILM."""

    def test_extract_gemini_usage_sums_models(self):
        payload = {
            "stats": {
                "models": {
                    "gemini-2.5-flash": {"tokens": {"prompt": 100, "candidates": 25}},
                    "gemini-2.5-pro": {"tokens": {"input": 50, "candidates": 10}},
                }
            }
        }
        assert _extract_gemini_usage(payload) == (150, 35)

    def test_extract_gemini_usage_missing_stats(self):
        assert _extract_gemini_usage({"response": "ok"}) == (None, None)

    @pytest.mark.asyncio
    async def test_generate_happy_path(self, monkeypatch: pytest.MonkeyPatch):
        captured: Dict[str, Any] = {}
        payload = {
            "response": "<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE",
            "stats": {"models": {"gemini-2.5-flash": {"tokens": {"prompt": 33, "candidates": 12}}}},
        }

        def fake_popen(cmd, **kwargs):
            proc = _FakeGeminiProc(stdout=json.dumps(payload), returncode=0)
            captured["cmd"] = cmd
            captured["proc"] = proc
            return proc

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(model_name="gemini-2.5-flash", retries=0)
        text, prompt_tok, completion_tok = await lm.generate(
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "USER"},
            ]
        )

        assert "<<<<<<< SEARCH" in text
        assert prompt_tok == 33
        assert completion_tok == 12
        assert captured["cmd"] == [
            "gemini",
            "--output-format",
            "json",
            "--approval-mode",
            "plan",
            "-m",
            "gemini-2.5-flash",
            "-p",
            "",
        ]
        assert captured["proc"].received_input == "SYS\n\nUSER"

    @pytest.mark.asyncio
    async def test_generate_omits_model_flag_when_none(self, monkeypatch: pytest.MonkeyPatch):
        captured: Dict[str, Any] = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            return _FakeGeminiProc(stdout=json.dumps({"response": "ok"}), returncode=0)

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(model_name=None, retries=0)
        text, prompt_tok, completion_tok = await lm.generate([{"role": "user", "content": "hi"}])

        assert text == "ok"
        assert prompt_tok is None
        assert completion_tok is None
        assert "-m" not in captured["cmd"]

    @pytest.mark.asyncio
    async def test_auth_error_fails_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            return _FakeGeminiProc(
                stdout=json.dumps({"error": {"message": "Not authenticated. Please sign in."}}),
                returncode=1,
            )

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(retries=3, retry_delay=0.001)
        with pytest.raises(ConnectionError) as exc_info:
            await lm.generate([{"role": "user", "content": "hi"}])

        assert isinstance(exc_info.value.__cause__, GeminiAuthError)
        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_missing_binary_fails_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            raise FileNotFoundError("gemini not found")

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(retries=3, retry_delay=0.001)
        with pytest.raises(ConnectionError, match="was not found"):
            await lm.generate([{"role": "user", "content": "hi"}])

        assert calls["n"] == 1

    @pytest.mark.asyncio
    async def test_retries_on_transient_failure(self, monkeypatch: pytest.MonkeyPatch):
        calls = {"n": 0}

        def fake_popen(cmd, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeGeminiProc(stdout="", stderr="temporary error", returncode=1)
            return _FakeGeminiProc(stdout=json.dumps({"response": "recovered"}), returncode=0)

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(retries=2, retry_delay=0.001)
        text, _, _ = await lm.generate([{"role": "user", "content": "hi"}])
        assert text == "recovered"
        assert calls["n"] == 2

    @pytest.mark.asyncio
    async def test_timeout_terminates_process(self, monkeypatch: pytest.MonkeyPatch):
        proc = _FakeGeminiProc(timeout_exc=True)

        def fake_popen(cmd, **kwargs):
            return proc

        monkeypatch.setattr("codeevolve.lm.cli_backends.subprocess.Popen", fake_popen)

        lm = GeminiCLILM(retries=0, timeout=1)
        with pytest.raises(ConnectionError, match="timed out"):
            await lm.generate([{"role": "user", "content": "hi"}])

        assert proc.terminated is True


# ---------------------------------------------------------------------------
# Factory dispatch & ensemble integration
# ---------------------------------------------------------------------------


class TestProviderDispatch:
    """Test suite for provider dispatch in _create_lm_from_config and OpenAIEnsemble."""

    @pytest.mark.parametrize("provider", ["codex", "codex_app_server"])
    def test_creates_codex_lm(self, provider: str):
        lm = _create_lm_from_config(
            {
                "provider": provider,
                "model_name": "gpt-5.3-codex",
                "reasoning_effort": "high",
                "temp": 0.5,
            }
        )
        assert isinstance(lm, CodexAppServerLM)
        assert lm.model_name == "gpt-5.3-codex"
        assert lm.reasoning_effort == "high"

    @pytest.mark.parametrize("provider", ["gemini", "gemini_cli"])
    def test_creates_gemini_cli_lm(self, provider: str):
        lm = _create_lm_from_config(
            {"provider": provider, "model_name": "gemini-2.5-pro", "temp": 0.5}
        )
        assert isinstance(lm, GeminiCLILM)
        assert lm.model_name == "gemini-2.5-pro"

    def test_creates_openai_lm_by_default(self):
        lm = _create_lm_from_config({"model_name": "gpt-4"}, api_key="k", api_base="http://x")
        assert isinstance(lm, OpenAILM)

    def test_creates_openai_lm_explicit(self):
        lm = _create_lm_from_config(
            {"provider": "openai", "model_name": "gpt-4"}, api_key="k", api_base="http://x"
        )
        assert isinstance(lm, OpenAILM)

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported LM provider"):
            _create_lm_from_config({"provider": "unknown_cli", "model_name": "foo"})

    def test_mixed_ensemble_without_api_credentials(self):
        ensemble = OpenAIEnsemble(
            models_cfg=[
                {"provider": "codex", "model_name": "gpt-5.3-codex", "weight": 0.5},
                {"provider": "gemini_cli", "model_name": "gemini-2.5-flash", "weight": 0.3},
                {"model_name": "MOCK", "weight": 0.2},
            ],
            api_key=None,
            api_base=None,
        )
        assert isinstance(ensemble.models[0], CodexAppServerLM)
        assert isinstance(ensemble.models[1], GeminiCLILM)
        assert isinstance(ensemble.models[2], MockOpenAILM)
