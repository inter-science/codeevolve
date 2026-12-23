# ===--------------------------------------------------------------------------------------===#
#
# Part of the CodeEvolve Project, under the Apache License v2.0.
# See https://github.com/inter-co/science-codeevolve/blob/main/LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0
#
# ===--------------------------------------------------------------------------------------===#
#
# This file implements subscription-backed CLI language model wrappers (Codex app-server
# and Gemini CLI) so CodeEvolve can run without direct API keys.
#
# ===--------------------------------------------------------------------------------------===#

import asyncio
import json
import logging
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

from codeevolve.lm.base import BaseLM
from codeevolve.utils.constants import (
    CODEX_CLIENT_INFO,
    DEFAULT_CLI_RETRY_DELAY_S,
    DEFAULT_CLI_TIMEOUT_S,
    DEFAULT_CODEX_BIN,
    DEFAULT_CODEX_MODEL,
    DEFAULT_GEMINI_APPROVAL_MODE,
    DEFAULT_GEMINI_BIN,
    VALID_CODEX_REASONING_EFFORTS,
)

logger: logging.Logger = logging.getLogger(__name__)

# Patterns in Gemini CLI error output that indicate a missing/expired login.
_GEMINI_AUTH_ERROR_MARKERS: Tuple[str, ...] = (
    "not authenticated",
    "unauthenticated",
    "login required",
    "please sign in",
    "please log in",
    "oauth",
    "invalid credentials",
    "api key not found",
    "no authentication",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class _NonRetryableCLIError(RuntimeError):
    """Raised for CLI errors that will fail identically on retry (e.g. bad model)."""


class CodexAuthError(RuntimeError):
    """Raised when the Codex app-server reports no usable ChatGPT login."""

    def __init__(self, message: str):
        """Initializes the error with actionable Codex login instructions.

        Args:
            message: Short description of the authentication problem.
        """
        super().__init__(
            f"{message} Run `codex login` (browser flow) or `codex login --device-code` "
            "to authenticate with your ChatGPT account first."
        )


class GeminiAuthError(RuntimeError):
    """Raised when the Gemini CLI reports missing or invalid authentication."""

    def __init__(self, message: str):
        """Initializes the error with actionable Gemini login instructions.

        Args:
            message: Short description of the authentication problem.
        """
        super().__init__(
            f"{message} Run `gemini` interactively to sign in with your Google account first."
        )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def format_messages_for_cli(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    """Converts OpenAI-style chat messages into ``(system_text, prompt_text)``.

    Preserves multi-turn lineage conversations (user/assistant pairs) produced
    by :class:`codeevolve.prompt.sampler.PromptSampler` during exploitation.

    Args:
        messages: List of message dictionaries with ``role`` and ``content`` keys.

    Returns:
        Tuple of ``(system_text, prompt_text)``. ``system_text`` is empty when no
        system messages are present.
    """
    system_parts: List[str] = []
    conversation: List[Tuple[str, str]] = []

    for msg in messages:
        role: str = (msg.get("role") or "user").strip().lower()
        content: str = msg.get("content") or ""
        if role == "system":
            if content:
                system_parts.append(content)
        else:
            conversation.append((role, content))

    system_text: str = "\n\n".join(system_parts)

    if not conversation:
        return system_text, ""

    if len(conversation) == 1 and conversation[0][0] == "user":
        return system_text, conversation[0][1]

    formatted_turns: List[str] = ["Conversation history (respond to the final USER turn):"]
    for role, content in conversation:
        formatted_turns.append(f"### {role.upper()}\n{content}")

    return system_text, "\n\n".join(formatted_turns)


def _terminate_process(proc: "subprocess.Popen[str]") -> None:
    """Terminates and reaps a subprocess, falling back to SIGKILL if needed.

    Args:
        proc: Subprocess handle to stop.
    """
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def _is_gemini_auth_error(text: str) -> bool:
    """Returns True if Gemini CLI output indicates an authentication failure."""
    lowered: str = text.lower()
    return any(marker in lowered for marker in _GEMINI_AUTH_ERROR_MARKERS)


def _extract_gemini_usage(payload: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Extracts aggregated prompt and completion token counts from Gemini JSON output.

    Matches the ``SessionMetrics`` schema emitted by ``gemini --output-format json``,
    where per-model counts live under ``stats.models.<model>.tokens``.

    Args:
        payload: Parsed JSON dictionary printed by the Gemini CLI.

    Returns:
        Tuple of ``(prompt_tokens, completion_tokens)``, with ``None`` when unavailable.
    """
    stats: Any = payload.get("stats")
    if not isinstance(stats, dict):
        return None, None

    models: Any = stats.get("models")
    if not isinstance(models, dict) or not models:
        return None, None

    prompt_total: int = 0
    completion_total: int = 0
    saw_prompt: bool = False
    saw_completion: bool = False

    for model_metrics in models.values():
        if not isinstance(model_metrics, dict):
            continue
        tokens: Any = model_metrics.get("tokens")
        if not isinstance(tokens, dict):
            continue

        prompt_val: Any = tokens.get("prompt")
        if not isinstance(prompt_val, int):
            prompt_val = tokens.get("input")
        if isinstance(prompt_val, int):
            prompt_total += prompt_val
            saw_prompt = True

        completion_val: Any = tokens.get("candidates")
        if not isinstance(completion_val, int):
            completion_val = tokens.get("output")
        if isinstance(completion_val, int):
            completion_total += completion_val
            saw_completion = True

    return (
        prompt_total if saw_prompt else None,
        completion_total if saw_completion else None,
    )


# ---------------------------------------------------------------------------
# Codex app-server session & LM wrapper
# ---------------------------------------------------------------------------


class _CodexAppServerSession:
    """JSONL JSON-RPC client for a single ``codex app-server`` subprocess."""

    def __init__(self, proc: "subprocess.Popen[str]", stderr_tail: int = 500):
        """Starts a background reader thread for stdout JSON-RPC messages.

        Args:
            proc: Spawned ``codex app-server`` subprocess with text pipes.
            stderr_tail: Maximum number of trailing stderr characters to keep in errors.
        """
        self.proc: "subprocess.Popen[str]" = proc
        self._next_id: int = 0
        self._messages: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._pending: Deque[Dict[str, Any]] = deque()
        self._stderr_tail: int = stderr_tail
        self._reader: threading.Thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        """Continuously parses newline-delimited JSON objects from stdout."""
        try:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                stripped: str = line.strip()
                if not stripped:
                    continue
                try:
                    self._messages.put(json.loads(stripped))
                except json.JSONDecodeError:
                    logger.debug("Non-JSON line from codex app-server: %s", stripped[:200])
        except (ValueError, OSError):
            pass
        finally:
            self._messages.put(None)

    def stderr_summary(self) -> str:
        """Returns the trailing portion of stderr output for error diagnostics."""
        try:
            raw: str = (self.proc.stderr.read() or "") if self.proc.stderr else ""
        except (ValueError, OSError):
            raw = ""
        return raw.strip()[-self._stderr_tail :]

    def request(self, method: str, params: Optional[Dict[str, Any]], deadline: float) -> Any:
        """Sends a JSON-RPC request and waits for its matching response.

        Notifications or unrelated messages arriving before the response are
        parked in ``self._pending`` so :meth:`next_message` still observes them.

        Args:
            method: JSON-RPC method name.
            params: Optional request parameter dictionary.
            deadline: Monotonic timestamp after which waiting times out.

        Returns:
            The ``result`` field of the matching JSON-RPC response.

        Raises:
            RuntimeError: If the server returns an error or exits early.
            asyncio.TimeoutError: If the deadline expires before a response arrives.
        """
        self._next_id += 1
        request_id: int = self._next_id
        self._send({"id": request_id, "method": method, "params": params or {}})

        while True:
            message: Dict[str, Any] = self._read_message(deadline)
            if message.get("id") != request_id:
                self._pending.append(message)
                continue
            if "error" in message:
                error: Dict[str, Any] = message.get("error") or {}
                raise RuntimeError(
                    f"codex app-server rejected {method}: "
                    f"{error.get('code')}: {error.get('message')}"
                )
            return message.get("result")

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        """Sends a JSON-RPC notification (no response expected)."""
        self._send({"method": method, "params": params or {}})

    def next_message(self, deadline: float) -> Dict[str, Any]:
        """Returns the next parked or newly read JSON-RPC message."""
        if self._pending:
            return self._pending.popleft()
        return self._read_message(deadline)

    def _read_message(self, deadline: float) -> Dict[str, Any]:
        """Reads a fresh message from the stdout queue before ``deadline``."""
        remaining: float = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError("codex app-server did not respond in time")
        try:
            message: Optional[Dict[str, Any]] = self._messages.get(timeout=remaining)
        except queue.Empty as err:
            raise asyncio.TimeoutError("codex app-server did not respond in time") from err
        if message is None:
            raise RuntimeError(
                f"codex app-server exited unexpectedly. stderr: {self.stderr_summary()}"
            )
        return message

    def _send(self, payload: Dict[str, Any]) -> None:
        """Writes a single JSON-RPC object line to stdin."""
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
        except (ValueError, OSError, BrokenPipeError) as err:
            raise RuntimeError(
                f"Failed to write to codex app-server: {err}. {self.stderr_summary()}"
            ) from err

    def close(self) -> None:
        """Closes stdin, stops and reaps the subprocess, and closes read pipes."""
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        _terminate_process(self.proc)
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream:
                    stream.close()
            except (OSError, ValueError):
                pass


@dataclass
class CodexAppServerLM(BaseLM):
    """Language model wrapper backed by the Codex CLI's ``codex app-server``.

    Reuses the user's managed ChatGPT (Codex) subscription login without requiring
    an OpenAI API key. Before every turn, verifies via ``account/read`` that a
    ChatGPT-plan account is authenticated and fails fast with :class:`CodexAuthError`
    otherwise.

    Each generation spawns a short-lived ``codex app-server`` subprocess with
    ``approvalPolicy="never"`` and a read-only sandbox with network access disabled.
    When ``cwd`` is omitted, an isolated empty temporary directory is used so the
    agent does not inspect workspace files during generation.

    Attributes:
        model_name: Codex model identifier (e.g., ``"gpt-5.3-codex"``).
        reasoning_effort: Optional reasoning effort (none/minimal/low/medium/high/xhigh).
        timeout: Wall-clock timeout in seconds per generation attempt.
        weight: Ensemble selection weight.
        retries: Number of retry attempts for transient failures.
        retry_delay: Initial delay in seconds between retries (exponential backoff).
        codex_bin: Executable name or path for the Codex CLI.
        cwd: Optional working directory for the app-server process.
    """

    model_name: Optional[str] = DEFAULT_CODEX_MODEL
    reasoning_effort: Optional[str] = None
    timeout: int = DEFAULT_CLI_TIMEOUT_S
    weight: float = 1.0
    retries: int = 3
    retry_delay: float = DEFAULT_CLI_RETRY_DELAY_S
    codex_bin: str = DEFAULT_CODEX_BIN
    cwd: Optional[str] = None

    # Accepted for YAML compatibility with OpenAILM configs (ignored by Codex CLI).
    temp: float = 0.7
    top_p: float = 0.95
    max_tok: Optional[int] = None
    seed: Optional[int] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    verify_ssl: Optional[bool] = None

    def __post_init__(self) -> None:
        """Validates reasoning_effort configuration."""
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in VALID_CODEX_REASONING_EFFORTS
        ):
            raise ValueError(
                f"Invalid reasoning_effort: {self.reasoning_effort!r}. "
                f"Expected one of {', '.join(VALID_CODEX_REASONING_EFFORTS)}."
            )

    def __repr__(self) -> str:
        """Returns a concise string representation of the CodexAppServerLM instance."""
        return (
            f"{self.__class__.__name__}"
            f"(model_name={self.model_name},"
            f"reasoning_effort={self.reasoning_effort},"
            f"weight={self.weight})"
        )

    def _build_command(self) -> List[str]:
        """Builds the command line for launching ``codex app-server``."""
        return [self.codex_bin, "app-server"]

    def _start_session(self, cwd: str) -> _CodexAppServerSession:
        """Spawns the ``codex app-server`` subprocess and returns a session wrapper."""
        proc: subprocess.Popen[str] = subprocess.Popen(
            self._build_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
        )
        return _CodexAppServerSession(proc)

    def _ensure_authenticated(self, session: _CodexAppServerSession, deadline: float) -> None:
        """Verifies the app-server has an active ChatGPT subscription login."""
        result: Dict[str, Any] = session.request("account/read", {}, deadline) or {}
        account: Optional[Dict[str, Any]] = result.get("account")
        if account is None:
            raise CodexAuthError("Codex app-server reports the account is not authenticated.")
        if account.get("type") != "chatgpt":
            raise CodexAuthError(
                "Codex app-server is not signed in with a ChatGPT account "
                f"(found auth type {account.get('type')!r}). The codex provider bills "
                "a ChatGPT subscription; use provider='openai' for API-key billing."
            )

    def _collect_response(
        self, session: _CodexAppServerSession, deadline: float
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Streams notifications until ``turn/completed`` and extracts text and usage."""
        text: Optional[str] = None
        prompt_tokens: Optional[int] = None
        completion_tokens: Optional[int] = None

        while True:
            message: Dict[str, Any] = session.next_message(deadline)
            if message.get("id") is not None:
                continue
            method: Optional[str] = message.get("method")
            params: Dict[str, Any] = message.get("params") or {}

            if method == "item/completed":
                item: Dict[str, Any] = params.get("item") or {}
                if item.get("type") == "agentMessage":
                    text = item.get("text") or ""
            elif method == "thread/tokenUsage/updated":
                token_usage: Dict[str, Any] = params.get("tokenUsage") or {}
                total: Dict[str, Any] = token_usage.get("total") or {}
                in_tok: Any = total.get("inputTokens")
                out_tok: Any = total.get("outputTokens")
                if isinstance(in_tok, int):
                    prompt_tokens = in_tok
                if isinstance(out_tok, int):
                    completion_tokens = out_tok
            elif method == "turn/completed":
                status: Optional[str] = (params.get("turn") or {}).get("status")
                if status and status != "completed":
                    raise RuntimeError(f"codex app-server turn did not complete: {status}")
                break
            elif method == "error":
                if params.get("willRetry") is True:
                    logger.warning("codex app-server transient error (will retry): %s", params)
                    continue
                err_info: Dict[str, Any] = params.get("error") or {}
                err_msg: str = str(err_info.get("message") or params)
                if err_info.get("codexErrorInfo") == "modelNotFound":
                    raise _NonRetryableCLIError(f"codex app-server model error: {err_msg}")
                raise RuntimeError(f"codex app-server reported an error: {err_msg}")

        if not text or not text.strip():
            raise RuntimeError(
                f"Empty response from codex app-server. stderr: {session.stderr_summary()}"
            )
        return text, prompt_tokens, completion_tokens

    def _run_once(
        self, system_text: str, prompt_text: str, cwd: str
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Executes one complete app-server handshake and turn."""
        deadline: float = time.monotonic() + self.timeout
        session: _CodexAppServerSession = self._start_session(cwd)
        try:
            session.request("initialize", {"clientInfo": CODEX_CLIENT_INFO}, deadline)
            session.notify("initialized")
            self._ensure_authenticated(session, deadline)

            thread_params: Dict[str, Any] = {
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "cwd": cwd,
            }
            if self.model_name:
                thread_params["model"] = self.model_name
            if system_text:
                thread_params["developerInstructions"] = system_text

            thread_result: Dict[str, Any] = (
                session.request("thread/start", thread_params, deadline) or {}
            )
            thread_id: Optional[str] = (thread_result.get("thread") or {}).get("id")
            if not thread_id:
                raise RuntimeError(f"codex app-server returned no thread id: {thread_result}")

            turn_params: Dict[str, Any] = {
                "threadId": thread_id,
                "input": [{"type": "text", "text": prompt_text}],
                "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
            }
            if self.reasoning_effort is not None:
                turn_params["effort"] = self.reasoning_effort

            session.request("turn/start", turn_params, deadline)
            return self._collect_response(session, deadline)
        finally:
            session.close()

    def _run_with_cwd(
        self, system_text: str, prompt_text: str
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Runs a turn in the configured cwd or an isolated temporary directory."""
        if self.cwd is not None:
            return self._run_once(system_text, prompt_text, self.cwd)
        with tempfile.TemporaryDirectory(prefix="codeevolve_codex_") as tmp_dir:
            return self._run_once(system_text, prompt_text, tmp_dir)

    async def generate(
        self, messages: List[Dict[str, str]]
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Generates a response through the Codex CLI app-server.

        Args:
            messages: List of message dictionaries with ``role`` and ``content`` keys.

        Returns:
            Tuple of ``(response_text, prompt_tokens, completion_tokens)``.

        Raises:
            ConnectionError: If the CLI is missing, unauthenticated, or all retries fail.
        """
        system_text, prompt_text = format_messages_for_cli(messages)
        if not prompt_text and system_text:
            prompt_text = system_text
            system_text = ""

        loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        delay: float = self.retry_delay

        for attempt in range(self.retries + 1):
            try:
                return await asyncio.wait_for(
                    loop.run_in_executor(None, self._run_with_cwd, system_text, prompt_text),
                    timeout=self.timeout + 30,
                )
            except (CodexAuthError, _NonRetryableCLIError, FileNotFoundError) as err:
                if isinstance(err, FileNotFoundError):
                    msg = (
                        f"The `{self.codex_bin}` CLI was not found. "
                        "Install Codex CLI and run `codex login` first."
                    )
                else:
                    msg = str(err)
                raise ConnectionError(f"Failed to fetch Codex CLI response ({msg}).") from err
            except Exception as err:
                if attempt < self.retries:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                raise ConnectionError(
                    f"Failed to fetch Codex CLI response after {self.retries + 1} attempts "
                    f"(Error: {err})."
                ) from err

        raise ConnectionError("Failed to fetch Codex CLI response.")  # pragma: no cover


# ---------------------------------------------------------------------------
# Gemini CLI LM wrapper
# ---------------------------------------------------------------------------


@dataclass
class GeminiCLILM(BaseLM):
    """Language model wrapper backed by the headless Gemini CLI.

    Reuses the user's Google account OAuth session managed by the ``gemini`` CLI
    without requiring a direct API key. Passes the prompt over stdin to avoid OS
    command-line length limits and requests structured JSON output with
    ``--output-format json``.

    Runs in read-only ``--approval-mode plan`` by default and inside an isolated
    empty temporary directory when ``cwd`` is omitted.

    Attributes:
        model_name: Optional Gemini model name (passed via ``-m``; omitted if None).
        approval_mode: Gemini CLI approval mode (defaults to ``"plan"`` for read-only).
        timeout: Wall-clock timeout in seconds per generation attempt.
        weight: Ensemble selection weight.
        retries: Number of retry attempts for transient failures.
        retry_delay: Initial delay in seconds between retries (exponential backoff).
        gemini_bin: Executable name or path for the Gemini CLI.
        cwd: Optional working directory for the CLI subprocess.
    """

    model_name: Optional[str] = None
    approval_mode: str = DEFAULT_GEMINI_APPROVAL_MODE
    timeout: int = DEFAULT_CLI_TIMEOUT_S
    weight: float = 1.0
    retries: int = 3
    retry_delay: float = DEFAULT_CLI_RETRY_DELAY_S
    gemini_bin: str = DEFAULT_GEMINI_BIN
    cwd: Optional[str] = None

    # Accepted for YAML compatibility with OpenAILM configs (ignored by Gemini CLI).
    temp: float = 0.7
    top_p: float = 0.95
    max_tok: Optional[int] = None
    seed: Optional[int] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    verify_ssl: Optional[bool] = None

    def __repr__(self) -> str:
        """Returns a concise string representation of the GeminiCLILM instance."""
        return (
            f"{self.__class__.__name__}"
            f"(model_name={self.model_name},"
            f"approval_mode={self.approval_mode},"
            f"weight={self.weight})"
        )

    def _build_command(self) -> List[str]:
        """Builds the headless ``gemini`` command line."""
        cmd: List[str] = [
            self.gemini_bin,
            "--output-format",
            "json",
            "--approval-mode",
            self.approval_mode,
        ]
        if self.model_name and self.model_name.lower() != "default":
            cmd.extend(["-m", self.model_name])
        # Prompt content is supplied via stdin; empty -p forces headless mode.
        cmd.extend(["-p", ""])
        return cmd

    def _parse_output(
        self, stdout: str, stderr: str, returncode: int
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Parses Gemini CLI stdout/stderr JSON output into response and token counts."""
        payload: Optional[Dict[str, Any]] = None
        stripped_out: str = stdout.strip()
        if stripped_out:
            try:
                parsed: Any = json.loads(stripped_out)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = None

        if returncode != 0:
            err_detail: str = ""
            if payload and isinstance(payload.get("error"), dict):
                err_detail = str(payload["error"].get("message") or payload["error"])
            elif payload and payload.get("error"):
                err_detail = str(payload["error"])
            else:
                err_detail = (stderr.strip() or stripped_out)[-500:]

            if _is_gemini_auth_error(err_detail) or _is_gemini_auth_error(stderr):
                raise GeminiAuthError(f"Gemini CLI authentication failed: {err_detail}")
            raise RuntimeError(f"Gemini CLI exited with status {returncode}: {err_detail}")

        if payload is None:
            raise RuntimeError(f"Gemini CLI returned invalid JSON output: {stripped_out[-500:]!r}")

        if payload.get("error"):
            err_obj: Any = payload["error"]
            err_msg: str = (
                str(err_obj.get("message") or err_obj)
                if isinstance(err_obj, dict)
                else str(err_obj)
            )
            if _is_gemini_auth_error(err_msg):
                raise GeminiAuthError(f"Gemini CLI authentication failed: {err_msg}")
            raise RuntimeError(f"Gemini CLI returned an error: {err_msg}")

        response_text: Any = payload.get("response")
        if not isinstance(response_text, str) or not response_text.strip():
            raise RuntimeError(f"Empty response from Gemini CLI. stderr: {stderr.strip()[-500:]}")

        prompt_tok, completion_tok = _extract_gemini_usage(payload)
        return response_text, prompt_tok, completion_tok

    def _run_once(self, full_prompt: str, cwd: str) -> Tuple[str, Optional[int], Optional[int]]:
        """Executes a single headless Gemini CLI subprocess call."""
        proc: subprocess.Popen[str] = subprocess.Popen(
            self._build_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
        )
        try:
            stdout, stderr = proc.communicate(input=full_prompt, timeout=self.timeout)
        except subprocess.TimeoutExpired as err:
            _terminate_process(proc)
            raise asyncio.TimeoutError(f"Gemini CLI timed out after {self.timeout}s.") from err
        return self._parse_output(stdout or "", stderr or "", proc.returncode)

    def _run_with_cwd(self, full_prompt: str) -> Tuple[str, Optional[int], Optional[int]]:
        """Runs Gemini CLI in the configured cwd or an isolated temporary directory."""
        if self.cwd is not None:
            return self._run_once(full_prompt, self.cwd)
        with tempfile.TemporaryDirectory(prefix="codeevolve_gemini_") as tmp_dir:
            return self._run_once(full_prompt, tmp_dir)

    async def generate(
        self, messages: List[Dict[str, str]]
    ) -> Tuple[str, Optional[int], Optional[int]]:
        """Generates a response through the headless Gemini CLI.

        Args:
            messages: List of message dictionaries with ``role`` and ``content`` keys.

        Returns:
            Tuple of ``(response_text, prompt_tokens, completion_tokens)``.

        Raises:
            ConnectionError: If the CLI is missing, unauthenticated, or all retries fail.
        """
        system_text, prompt_text = format_messages_for_cli(messages)
        if system_text and prompt_text:
            full_prompt: str = f"{system_text}\n\n{prompt_text}"
        else:
            full_prompt = system_text or prompt_text

        loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        delay: float = self.retry_delay

        for attempt in range(self.retries + 1):
            try:
                return await asyncio.wait_for(
                    loop.run_in_executor(None, self._run_with_cwd, full_prompt),
                    timeout=self.timeout + 30,
                )
            except (GeminiAuthError, FileNotFoundError) as err:
                if isinstance(err, FileNotFoundError):
                    msg = (
                        f"The `{self.gemini_bin}` CLI was not found. "
                        "Install Gemini CLI (`npm install -g @google/gemini-cli`) "
                        "and run `gemini` to sign in first."
                    )
                else:
                    msg = str(err)
                raise ConnectionError(f"Failed to fetch Gemini CLI response ({msg}).") from err
            except Exception as err:
                if attempt < self.retries:
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
                raise ConnectionError(
                    f"Failed to fetch Gemini CLI response after {self.retries + 1} attempts "
                    f"(Error: {err})."
                ) from err

        raise ConnectionError("Failed to fetch Gemini CLI response.")  # pragma: no cover
