"""
Free Hybrid & Autonomous GUI Bridge Dev Assistant for VISION.

Supports two modes:
- `hybrid` (default): Gemini free-tier Planner/Reviewer (`gemini-3.5-flash-lite`)
  + VS Code Antigravity Executor (`actions/dev_relay.py`).
- `gui_bridge`: Open Gemini Chat <-> VS Code Antigravity <-> Silent Terminal
  autonomous loop using structured `[[VISION_TASK]] ... [[/VISION_TASK]]` blocks
  with PoliteFocusContext multitasking safety.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional

from actions.dev_relay import (
    capture_gemini_busy_or_done,
    capture_vscode_terminal_output,
    check_antigravity_limit_banner,
    is_destructive_command,
    read_latest_gemini_response,
    send_message_to_gemini,
    submit_prompt_to_antigravity,
)
from memory.config_manager import get_assistant_name, get_gemini_key, get_owner_name
from memory.task_history import record_task

MODEL_NAME = "gemini-3.5-flash-lite"
DEFAULT_NUM_PHASES = 5
MIN_PHASES = 1
MAX_PHASES = 10
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_CYCLES = 12
DEFAULT_REPORT_MAX_CHARS = 12000
DEFAULT_DAILY_REQUEST_CAP = 100
DEFAULT_WARN_RATIO = 0.80
DEFAULT_RPM_CAP = 10
DEFAULT_POLL_INTERVAL_S = 2.0
DEFAULT_STALL_TIMEOUT_S = 900.0
DEFAULT_TOAST_FLUSH_WAIT_S = 20.0
DEFAULT_GEMINI_WAIT_POLL_S = 5.0
DEFAULT_GEMINI_STALL_TIMEOUT_S = 180.0

_BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_STATE_PATH = _BASE_DIR / "memory" / "dev_assistant_state.json"
_CONFIG_KEYS_PATH = _BASE_DIR / "config" / "api_keys.json"

_FENCE_JSON_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_STATUS_LINE_RE = re.compile(r"^\s*STATUS\s*:\s*(DONE|BLOCKED|NEEDS_USER)\b", re.IGNORECASE | re.MULTILINE)
_RETRY_AFTER_RE = re.compile(
    r"(?:retry(?:\s+in|\s+after)?|try again in)\s+([0-9]+(?:\.[0-9]+)?\s*(?:s|sec|seconds|m|min|minutes|h|hr|hours))",
    re.IGNORECASE,
)
_VISION_TASK_RE = re.compile(
    r"\[\[VISION_TASK\]\]\s*(.*?)\s*\[\[/VISION_TASK\]\]",
    re.DOTALL | re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bghp_[0-9A-Za-z]{20,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(
            r"(?i)\b(API_KEY|GEMINI_API_KEY|PASSWORD|PASSWD|SECRET|ACCESS_TOKEN|AUTH_TOKEN|TOKEN)\s*([:=])\s*['\"]?[^\s'\"]{6,}['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
)

_SECRET_FILE_CMD_RE = re.compile(
    r"(?i)(?:^|[\s/\\'\"])(?:\.env|api_keys\.json|[^\s/\\'\"]+\.(?:pem|key))(?:\b|$)"
)


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_api_key() -> str:
    """Resolve Gemini API key with env var -> dedicated config key -> main key."""
    env_key = os.environ.get("DEV_ASSISTANT_GEMINI_KEY", "").strip()
    if env_key:
        return env_key
    try:
        if _CONFIG_KEYS_PATH.is_file():
            raw = json.loads(_CONFIG_KEYS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                dedicated = str(raw.get("dev_assistant_gemini_key", "") or "").strip()
                if dedicated:
                    return dedicated
    except Exception:
        pass
    try:
        return str(get_gemini_key() or "").strip()
    except Exception:
        return ""


def redact_sensitive_text(text: str) -> str:
    """Mask API keys, tokens, passwords, and secrets before sending text to Gemini."""
    cleaned = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def _strip_json_fences(raw: str) -> str:
    text = str(raw or "").strip()
    m = _FENCE_JSON_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def _is_rate_limit_error(exc: BaseException) -> bool:
    msg = str(exc or "").upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "QUOTA" in msg


def _extract_retry_hint(exc: BaseException) -> str:
    m = _RETRY_AFTER_RE.search(str(exc or ""))
    return m.group(1) if m else ""


def parse_vision_task_block(text: str) -> Optional[dict[str, Any]]:
    """Parse the last structured `[[VISION_TASK]] ... [[/VISION_TASK]]` block.

    Supports both `---`-separated headers and header-only transitions where the
    first non-header line starts `body`.
    """
    norm = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_VISION_TASK_RE.finditer(norm))
    if not matches:
        return None

    inner = matches[-1].group(1).strip()
    if not inner:
        return None

    header_re = re.compile(r"^(TYPE|ROOT_DIR|PHASE|TITLE|SUMMARY|REASON)\s*:\s*(.*)$", re.IGNORECASE)
    meta: dict[str, str] = {}
    body_lines: list[str] = []

    if "\n---\n" in inner:
        header_raw, body_raw = inner.split("\n---\n", 1)
        for line in header_raw.splitlines():
            hm = header_re.match(line.strip())
            if hm:
                meta[hm.group(1).upper()] = hm.group(2).strip()
        body = body_raw.strip()
    elif "\n---" in inner and inner.rstrip().endswith("---"):
        header_raw, body_raw = inner.split("\n---", 1)
        for line in header_raw.splitlines():
            hm = header_re.match(line.strip())
            if hm:
                meta[hm.group(1).upper()] = hm.group(2).strip()
        body = body_raw.strip()
    else:
        in_body = False
        for line in inner.splitlines():
            if not in_body:
                stripped = line.strip()
                if not stripped:
                    continue
                hm = header_re.match(stripped)
                if hm:
                    meta[hm.group(1).upper()] = hm.group(2).strip()
                    continue
                in_body = True
            body_lines.append(line)
        body = "\n".join(body_lines).strip()

    task_type = meta.get("TYPE", "").upper()
    if task_type not in ("PROMPT", "COMMAND", "DONE", "NEED_USER"):
        return None

    # Ignore protocol template placeholder/example blocks
    root_dir_val = meta.get("ROOT_DIR", "").strip().strip('"').strip("'")
    title_val = meta.get("TITLE", "").strip()
    reason_val = meta.get("REASON", "").strip()
    summary_val = meta.get("SUMMARY", "").strip()
    if (
        "d:\\your\\project\\path" in root_dir_val.lower()
        or title_val.lower() == "short phase title"
        or reason_val.lower() == "short reason why you need my input"
        or summary_val.lower() == "brief summary of what was completed"
        or "<exact prompt for vs code antigravity>" in body.lower()
        or "<single safe shell command" in body.lower()
    ):
        return None

    digest = hashlib.sha256(inner.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return {
        "type": task_type,
        "root_dir": root_dir_val,
        "phase": meta.get("PHASE", "").strip(),
        "title": title_val,
        "summary": summary_val,
        "reason": reason_val,
        "body": body,
        "hash": digest,
    }


def format_command_result(result: dict[str, Any], max_chars: int = DEFAULT_REPORT_MAX_CHARS) -> str:
    """Format and redact a command execution result for Gemini or logs."""
    cmd = redact_sensitive_text(str(result.get("command", "") or ""))
    exit_code = result.get("exit_code")
    ok = bool(result.get("ok"))
    stdout = redact_sensitive_text(str(result.get("stdout", "") or ""))
    stderr = redact_sensitive_text(str(result.get("stderr", "") or ""))
    parts = [
        f"COMMAND: {cmd}" if cmd else "COMMAND: (captured terminal)",
        f"OK: {ok}",
        f"EXIT_CODE: {exit_code}",
    ]
    if stdout.strip():
        parts.append("STDOUT:\n" + stdout.strip())
    if stderr.strip():
        parts.append("STDERR:\n" + stderr.strip())
    joined = "\n".join(parts)
    if len(joined) > max_chars:
        return joined[:max_chars] + "\n...[truncated]"
    return joined


class QuotaExceededError(RuntimeError):
    """Raised when local soft budget or Gemini free-tier quota is hit."""

    def __init__(self, message: str, retry_hint: str = ""):
        super().__init__(message)
        self.retry_hint = retry_hint


class QuotaTracker:
    """Rolling daily & per-minute soft budget tracker for free-tier Gemini calls."""

    def __init__(
        self,
        daily_request_cap: int = DEFAULT_DAILY_REQUEST_CAP,
        warn_ratio: float = DEFAULT_WARN_RATIO,
        rpm_cap: int = DEFAULT_RPM_CAP,
        state: Optional[dict[str, Any]] = None,
    ):
        self.daily_request_cap = max(1, int(daily_request_cap))
        self.warn_ratio = max(0.1, min(0.99, float(warn_ratio)))
        self.rpm_cap = max(1, int(rpm_cap))
        self.date = _utc_today()
        self.requests_today = 0
        self.warned_today = False
        self._minute_timestamps: list[float] = []
        if isinstance(state, dict):
            self.load_dict(state)

    def _roll_day(self) -> None:
        today = _utc_today()
        if self.date != today:
            self.date = today
            self.requests_today = 0
            self.warned_today = False

    def load_dict(self, data: dict[str, Any]) -> None:
        self.date = str(data.get("date") or _utc_today())
        self.requests_today = max(0, int(data.get("requests_today") or 0))
        self.warned_today = bool(data.get("warned_today", False))
        self._roll_day()

    def to_dict(self) -> dict[str, Any]:
        self._roll_day()
        return {
            "date": self.date,
            "requests_today": self.requests_today,
            "daily_request_cap": self.daily_request_cap,
            "warn_ratio": self.warn_ratio,
            "rpm_cap": self.rpm_cap,
            "warned_today": self.warned_today,
        }

    def check_before_call(self) -> tuple[str, str]:
        """Return `(status, message)` where status is `'ok' | 'warning' | 'limit_hit'`."""
        self._roll_day()
        now_m = time.monotonic()
        self._minute_timestamps = [t for t in self._minute_timestamps if (now_m - t) < 60.0]

        if self.requests_today >= self.daily_request_cap:
            return (
                "limit_hit",
                f"Daily free-tier soft limit reached ({self.requests_today}/{self.daily_request_cap} requests).",
            )
        if len(self._minute_timestamps) >= self.rpm_cap:
            return (
                "limit_hit",
                f"Per-minute free-tier rate limit reached ({len(self._minute_timestamps)}/{self.rpm_cap} rpm).",
            )

        warn_threshold = int(self.daily_request_cap * self.warn_ratio)
        if not self.warned_today and self.requests_today >= warn_threshold:
            self.warned_today = True
            return (
                "warning",
                f"Usage limit almost reached ({self.requests_today}/{self.daily_request_cap} daily requests used). "
                "Continuing carefully — say 'pause dev assistant' if you want to stop.",
            )
        return ("ok", "")

    def record_call(self) -> None:
        self._roll_day()
        self.requests_today += 1
        self._minute_timestamps.append(time.monotonic())


def build_phase_prompt(
    root_dir: str,
    phase: dict[str, Any],
    total_phases: int,
    attempt: int = 1,
    feedback: str = "",
) -> str:
    """Build the executor prompt with mandatory `.vision_relay/phase_<N>_report.md` footer."""
    phase_id = int(phase.get("id", 1))
    title = str(phase.get("title", f"Phase {phase_id}") or f"Phase {phase_id}").strip()
    body = str(phase.get("prompt", "") or "").strip()
    checks = [str(c).strip() for c in (phase.get("checks") or []) if str(c).strip()]
    report_rel = f".vision_relay/phase_{phase_id}_report.md"

    parts = [
        f"Working directory: {root_dir}",
        f"Phase {phase_id}/{total_phases}: {title} (Attempt {attempt})",
        "",
        body,
    ]
    if checks:
        parts.append("")
        parts.append("Verification checks to consider:")
        parts.extend(f"- {c}" for c in checks)

    if attempt > 1 and feedback.strip():
        parts.append("")
        parts.append("Previous review feedback (fix these issues):")
        parts.append(feedback.strip())

    parts.extend(
        [
            "",
            "---",
            "MANDATORY COMPLETION REPORT:",
            f"When you finish, write `{root_dir}\\{report_rel.replace('/', os.sep)}` with this exact structure:",
            "STATUS: DONE | BLOCKED | NEEDS_USER",
            "SUMMARY:",
            "- concise bullet(s)",
            "FILES_CHANGED:",
            "- file path(s)",
            "TESTS_RUN:",
            "- exact command and pass/fail output",
            "BLOCKERS:",
            "none",
            "SUGGESTED_COMMANDS:",
            "- optional verification command(s)",
        ]
    )
    return "\n".join(parts).strip()


def parse_phase_report(path: Path, max_chars: int = DEFAULT_REPORT_MAX_CHARS) -> dict[str, Any]:
    """Safely read and redact a phase report markdown file."""
    target = Path(path)
    if not target.is_file():
        return {"exists": False, "status": "UNKNOWN", "text": "", "path": str(target)}
    try:
        raw = target.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {
            "exists": False,
            "status": "UNKNOWN",
            "text": f"Failed to read report: {exc}",
            "path": str(target),
        }
    truncated = raw[:max_chars]
    m = _STATUS_LINE_RE.search(truncated)
    status = m.group(1).upper() if m else "UNKNOWN"
    return {
        "exists": True,
        "status": status,
        "text": redact_sensitive_text(truncated),
        "raw_len": len(raw),
        "path": str(target),
    }


def _is_sensitive_file_command(command: str) -> bool:
    return bool(_SECRET_FILE_CMD_RE.search(str(command or "")))


def run_command_in_root(
    root_dir: str,
    command: str,
    timeout_s: int = 120,
    allow_destructive: bool = False,
) -> dict[str, Any]:
    """Run a verification command inside validated `cwd=root_dir` with safety gates."""
    root = str(root_dir or "").strip().strip('"').strip("'")
    cmd = str(command or "").strip()
    if not root or not os.path.isdir(root):
        return {
            "ok": False,
            "blocked": False,
            "exit_code": None,
            "stdout": "",
            "stderr": f"Invalid root_dir: {root!r} does not exist or is not a directory.",
        }
    if not cmd:
        return {
            "ok": False,
            "blocked": False,
            "exit_code": None,
            "stdout": "",
            "stderr": "Empty command.",
        }
    if _is_sensitive_file_command(cmd):
        return {
            "ok": False,
            "blocked": True,
            "exit_code": None,
            "stdout": "",
            "stderr": "Blocked command referencing a sensitive file (.env, api_keys.json, *.pem, *.key).",
        }
    if not allow_destructive and is_destructive_command(cmd):
        return {
            "ok": False,
            "blocked": True,
            "exit_code": None,
            "stdout": "",
            "stderr": "Blocked destructive command — requires manual approval.",
        }

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=max(1, int(timeout_s)),
            creationflags=creationflags,
        )
        return {
            "ok": proc.returncode == 0,
            "blocked": False,
            "exit_code": int(proc.returncode),
            "command": cmd,
            "stdout": redact_sensitive_text((proc.stdout or "")[-4000:]),
            "stderr": redact_sensitive_text((proc.stderr or "")[-4000:]),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "blocked": False,
            "exit_code": None,
            "command": cmd,
            "stdout": "",
            "stderr": f"Command timed out after {timeout_s}s.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "blocked": False,
            "exit_code": None,
            "command": cmd,
            "stdout": "",
            "stderr": redact_sensitive_text(str(exc)),
        }


def _list_antigravity_toasts() -> list[dict[str, Any]]:
    """Best-effort WinRT `UserNotificationListener` snapshot of Antigravity/VS Code toasts."""
    if sys.platform != "win32":
        return []
    try:
        import asyncio
        from winsdk.windows.ui.notifications import NotificationKinds  # type: ignore
        from winsdk.windows.ui.notifications.management import (  # type: ignore
            UserNotificationListener,
            UserNotificationListenerAccessStatus,
        )

        async def _probe() -> list[dict[str, Any]]:
            listener = UserNotificationListener.current
            access = await listener.request_access_async()
            if access != UserNotificationListenerAccessStatus.ALLOWED:
                return []
            out: list[dict[str, Any]] = []
            notifs = await listener.get_notifications_async(NotificationKinds.TOAST)
            for n in notifs or []:
                app_info = getattr(n, "app_info", None)
                disp = str(
                    getattr(getattr(app_info, "display_info", None), "display_name", "") or ""
                ).lower()
                if "antigravity" not in disp and "code" not in disp:
                    continue
                visual = getattr(getattr(n, "notification", None), "visual", None)
                if visual is None:
                    continue
                binding = visual.get_binding("ToastGeneric")
                if binding is None:
                    continue
                texts = " ".join(str(t.text or "") for t in binding.get_text_elements()).strip()
                nid = int(getattr(n, "id", 0) or 0)
                out.append({"id": nid, "app": disp, "text": texts})
            return out

        return asyncio.run(_probe())
    except Exception:
        return []


def snapshot_toast_ids() -> set[tuple[int, str]]:
    """Snapshot existing Antigravity/VS Code toast signatures before dispatching a prompt."""
    return {(int(t.get("id", 0)), str(t.get("text", ""))) for t in _list_antigravity_toasts()}


def _default_gemini_call(prompt: str, api_key: str) -> str:
    from google import genai

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return str(getattr(resp, "text", "") or "").strip()


class DevAssistantController:
    """Thread-safe controller for Hybrid & Autonomous GUI Bridge Dev Assistant."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        *,
        gemini_fn: Optional[Callable[[str, str], str]] = None,
        submit_fn: Optional[Callable[..., dict[str, Any]]] = None,
        toast_list_fn: Optional[Callable[[], list[dict[str, Any]]]] = None,
        banner_check_fn: Optional[Callable[[], dict[str, str]]] = None,
        command_runner: Optional[Callable[..., dict[str, Any]]] = None,
        api_key_fn: Optional[Callable[[], str]] = None,
        read_gemini_fn: Optional[Callable[..., dict[str, Any]]] = None,
        send_gemini_fn: Optional[Callable[..., dict[str, Any]]] = None,
        gemini_busy_fn: Optional[Callable[..., dict[str, Any]]] = None,
        terminal_capture_fn: Optional[Callable[..., str]] = None,
        status_callback: Optional[Callable[[str, str, int], None]] = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S,
        toast_flush_wait_s: float = DEFAULT_TOAST_FLUSH_WAIT_S,
        gemini_wait_poll_s: float = DEFAULT_GEMINI_WAIT_POLL_S,
        gemini_stall_timeout_s: float = DEFAULT_GEMINI_STALL_TIMEOUT_S,
        gemini_reply_settle_s: float = 8.0,
        daily_request_cap: int = DEFAULT_DAILY_REQUEST_CAP,
        warn_ratio: float = DEFAULT_WARN_RATIO,
        rpm_cap: int = DEFAULT_RPM_CAP,
    ):
        self._lock = threading.RLock()
        self._state_path = Path(state_path) if state_path else _DEFAULT_STATE_PATH
        self._gemini_fn = gemini_fn or _default_gemini_call
        self._submit_fn = submit_fn or submit_prompt_to_antigravity
        self._toast_list_fn = toast_list_fn or _list_antigravity_toasts
        self._banner_check_fn = banner_check_fn or check_antigravity_limit_banner
        self._command_runner = command_runner or run_command_in_root
        self._api_key_fn = api_key_fn or _get_api_key
        self._read_gemini_fn = read_gemini_fn or read_latest_gemini_response
        self._send_gemini_fn = send_gemini_fn or send_message_to_gemini
        self._gemini_busy_fn = gemini_busy_fn or capture_gemini_busy_or_done
        self._terminal_capture_fn = terminal_capture_fn or capture_vscode_terminal_output
        self._status_callback = status_callback

        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._stall_timeout_s = max(1.0, float(stall_timeout_s))
        self._toast_flush_wait_s = max(0.0, float(toast_flush_wait_s))
        self._gemini_wait_poll_s = max(0.05, float(gemini_wait_poll_s))
        self._gemini_stall_timeout_s = max(0.5, float(gemini_stall_timeout_s))
        self._gemini_reply_settle_s = max(0.0, float(gemini_reply_settle_s))

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._player: Any = None
        self._phase_started_m: Optional[float] = None

        self._state = self._load_state()
        self.quota = QuotaTracker(
            daily_request_cap=daily_request_cap,
            warn_ratio=warn_ratio,
            rpm_cap=rpm_cap,
            state=self._state.get("quota"),
        )
        self._state["quota"] = self.quota.to_dict()

    def set_player(self, player: Any) -> None:
        self._player = player

    def set_status_callback(self, cb: Optional[Callable[[str, str, int], None]]) -> None:
        self._status_callback = cb

    def _emit_status(self, state: str, detail: str = "", elapsed_s: Optional[int] = None) -> None:
        if elapsed_s is None:
            if self._phase_started_m is not None:
                elapsed_s = max(0, int(time.monotonic() - self._phase_started_m))
            else:
                elapsed_s = 0
        cb = self._status_callback
        if callable(cb):
            try:
                cb(str(state), str(detail), int(elapsed_s))
            except Exception:
                pass

    def _empty_state(self) -> dict[str, Any]:
        return {
            "mode": "hybrid",
            "project_name": "",
            "root_dir": "",
            "idea": "",
            "status": "idle",
            "current_phase": 0,
            "total_phases": 0,
            "retry_count": 0,
            "max_retries": DEFAULT_MAX_RETRIES,
            "max_cycles": DEFAULT_MAX_CYCLES,
            "phases": [],
            "pending_command": "",
            "last_command_result": "",
            "last_seen_task_hash": "",
            "unchanged_resume_count": 0,
            "last_paused_text_hash": "",
            "last_paused_frame_hash": "",
            "last_event": "Idle.",
            "updated_at": _now_iso(),
            "quota": {},
        }

    def _load_state(self) -> dict[str, Any]:
        if not self._state_path.is_file():
            return self._empty_state()
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                base = self._empty_state()
                base.update(data)
                return base
        except Exception:
            pass
        return self._empty_state()

    def _save_state(self) -> None:
        with self._lock:
            self._state["updated_at"] = _now_iso()
            self._state["quota"] = self.quota.to_dict()
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix="dev_assistant_", suffix=".tmp", dir=str(self._state_path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._state, fh, indent=2)
                os.replace(tmp_name, self._state_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except Exception:
                    pass

    def _persist_terminal_output(self, root_dir: str, formatted: str) -> None:
        safe = redact_sensitive_text(formatted)
        with self._lock:
            self._state["last_command_result"] = safe
            self._save_state()
        if root_dir and os.path.isdir(root_dir):
            try:
                out_path = Path(root_dir) / ".vision_relay" / "last_terminal_output.md"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(safe, encoding="utf-8")
            except Exception:
                pass

    def _append_session_log(self, message: str) -> None:
        root = str(self._state.get("root_dir", "") or "").strip()
        if not root or not os.path.isdir(root):
            return
        try:
            relay_dir = Path(root) / ".vision_relay"
            relay_dir.mkdir(parents=True, exist_ok=True)
            log_file = relay_dir / "session.log"
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            safe_msg = redact_sensitive_text(message).replace("\r", " ").replace("\n", " ")
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] {safe_msg}\n")
        except Exception:
            pass

    def _notify(
        self,
        player: Any,
        message: str,
        speak: bool = True,
        level: str = "info",
        record_milestone: bool = False,
    ) -> None:
        active_player = player if player is not None else self._player
        safe_msg = redact_sensitive_text(str(message or "")).strip()
        with self._lock:
            self._state["last_event"] = safe_msg[:240]
            self._save_state()
        print(f"[DEV_ASSISTANT] [{level.upper()}] {safe_msg}")
        self._append_session_log(f"[{level.upper()}] {safe_msg}")
        if record_milestone:
            try:
                record_task(
                    "dev_assistant",
                    status="Complete" if level not in ("error", "blocked", "limit_hit") else "Not Complete",
                    detail=safe_msg[:120],
                )
            except Exception:
                pass
        if active_player is not None:
            try:
                toast_fn = getattr(active_player, "show_island_toast", None)
                if callable(toast_fn):
                    toast_fn(safe_msg[:56])
            except Exception:
                pass
            try:
                log_fn = getattr(active_player, "write_log", None)
                if callable(log_fn):
                    log_fn(f"SYS: [DEV_ASSISTANT] {safe_msg}")
            except Exception:
                pass
            if speak:
                try:
                    say_fn = getattr(active_player, "request_say", None)
                    if callable(say_fn):
                        say_fn(f"{safe_msg} (do not call any tool)")
                except Exception:
                    pass

    def _call_gemini_guarded(self, prompt: str, player: Any = None) -> str:
        api_key = self._api_key_fn()
        if not api_key:
            raise RuntimeError("Gemini API key is not configured for Dev Assistant.")

        status, msg = self.quota.check_before_call()
        if status == "warning":
            self._emit_status("limit_warn", msg)
            self._notify(player, f"LIMIT_WARNING: {msg}", speak=True, level="warning")
        elif status == "limit_hit":
            with self._lock:
                self._state["status"] = "paused_limit"
                self._save_state()
            self._emit_status("quota_hit", msg)
            self._notify(
                player,
                f"LIMIT_HIT: {msg} Progress saved at checkpoint.",
                speak=True,
                level="limit_hit",
                record_milestone=True,
            )
            raise QuotaExceededError(msg)

        safe_prompt = redact_sensitive_text(prompt)
        try:
            self.quota.record_call()
            self._save_state()
            return self._gemini_fn(safe_prompt, api_key)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                hint = _extract_retry_hint(exc)
                detail = f"Gemini free-tier quota hit ({exc})."
                if hint:
                    detail += f" Retry after {hint}."
                with self._lock:
                    self._state["status"] = "paused_limit"
                    self._save_state()
                self._emit_status("quota_hit", detail)
                self._notify(
                    player,
                    f"LIMIT_HIT: {detail} Checkpoint saved.",
                    speak=True,
                    level="limit_hit",
                    record_milestone=True,
                )
                raise QuotaExceededError(detail, retry_hint=hint) from exc
            raise

    def plan_phases(
        self,
        idea: str,
        root_dir: str,
        num_phases: int = DEFAULT_NUM_PHASES,
        player: Any = None,
    ) -> dict[str, Any]:
        root = str(root_dir or "").strip().strip('"').strip("'")
        if not root or not os.path.isdir(root):
            raise ValueError(f"Invalid root_dir: {root!r} does not exist or is not a directory.")
        n = max(MIN_PHASES, min(MAX_PHASES, int(num_phases or DEFAULT_NUM_PHASES)))
        clean_idea = str(idea or "").strip()
        if not clean_idea:
            raise ValueError("Project idea cannot be empty.")

        self._emit_status("planning", f"Planning {n} phases")
        planner_prompt = (
            f"Break the following software project idea into EXACTLY {n} sequential implementation phases "
            f"for a VS Code coding agent working inside `{root}`.\n"
            "Return STRICT JSON ONLY matching:\n"
            '{"project_name": "short name", "phases": [{"id": 1, "title": "short title", '
            '"prompt": "clear implementation instructions", "checks": ["safe verification command"]}]}\n\n'
            f"Project idea:\n{clean_idea}"
        )
        raw = self._call_gemini_guarded(planner_prompt, player=player)
        parsed = json.loads(_strip_json_fences(raw))
        raw_phases = parsed.get("phases") or []
        if not isinstance(raw_phases, list) or not raw_phases:
            raise ValueError("Planner returned no phases.")

        phases: list[dict[str, Any]] = []
        for idx, p in enumerate(raw_phases[:n], start=1):
            if not isinstance(p, dict):
                continue
            phases.append(
                {
                    "id": int(p.get("id") or idx),
                    "title": str(p.get("title") or f"Phase {idx}").strip(),
                    "prompt": str(p.get("prompt") or "").strip(),
                    "checks": [str(c).strip() for c in (p.get("checks") or []) if str(c).strip()],
                    "status": "pending",
                    "attempts": 0,
                    "report_path": str(Path(root) / ".vision_relay" / f"phase_{idx}_report.md"),
                    "last_summary": "",
                }
            )
        if not phases:
            raise ValueError("Planner returned no valid phase objects.")

        with self._lock:
            self._state.update(
                {
                    "mode": "hybrid",
                    "project_name": str(parsed.get("project_name") or Path(root).name).strip(),
                    "root_dir": root,
                    "idea": clean_idea,
                    "status": "awaiting_approval",
                    "current_phase": 1,
                    "total_phases": len(phases),
                    "retry_count": 0,
                    "phases": phases,
                    "pending_command": "",
                }
            )
            self._save_state()
        self._emit_status("awaiting_approval", f"{len(phases)} phases ready")
        return self._state

    def review_phase_result(
        self,
        phase: dict[str, Any],
        report: dict[str, Any],
        check_results: list[dict[str, Any]],
        player: Any = None,
    ) -> dict[str, Any]:
        review_prompt = (
            "Review the completed coding phase report and verification command results.\n"
            "Return STRICT JSON ONLY:\n"
            '{"decision": "PASS" | "FIX_RETRY" | "BLOCKED" | "ALL_DONE", '
            '"summary": "short verdict", "fix_prompt": "fixes if FIX_RETRY else empty", "next_note": ""}\n\n'
            f"Phase {phase.get('id')}: {phase.get('title')}\n"
            f"Report STATUS: {report.get('status')}\n"
            f"Report text (redacted):\n{redact_sensitive_text(str(report.get('text', '')))}\n\n"
            f"Check results:\n{json.dumps(check_results, indent=2)}"
        )
        raw = self._call_gemini_guarded(review_prompt, player=player)
        parsed = json.loads(_strip_json_fences(raw))
        decision = str(parsed.get("decision") or "BLOCKED").strip().upper()
        if decision not in ("PASS", "FIX_RETRY", "BLOCKED", "ALL_DONE"):
            decision = "BLOCKED"
        return {
            "decision": decision,
            "summary": str(parsed.get("summary") or "").strip(),
            "fix_prompt": str(parsed.get("fix_prompt") or "").strip(),
            "next_note": str(parsed.get("next_note") or "").strip(),
        }

    def _snapshot_toasts(self) -> set[tuple[int, str]]:
        try:
            items = self._toast_list_fn() or []
            return {(int(t.get("id", 0)), str(t.get("text", ""))) for t in items}
        except Exception:
            return set()

    def _find_new_antigravity_toast(
        self, baseline: set[tuple[int, str]]
    ) -> Optional[dict[str, Any]]:
        try:
            items = self._toast_list_fn() or []
        except Exception:
            return None
        for t in items:
            app = str(t.get("app", "") or "").lower()
            text = str(t.get("text", "") or "")
            low = text.lower()
            if app and ("antigravity" not in app and "code" not in app):
                continue
            sig = (int(t.get("id", 0)), text)
            if sig in baseline:
                continue
            if "agent finished" in low or "task completed" in low:
                return t
        return None

    def _wait_for_phase_report(
        self,
        report_path: Path,
        dispatched_at: float,
        player: Any,
        *,
        baseline_toasts: Optional[set[tuple[int, str]]] = None,
        phase_label: str = "Phase",
    ) -> tuple[str, dict[str, Any]]:
        """Wait for report stability (primary or root fallback) or brand-new Antigravity toast."""
        baseline = baseline_toasts if baseline_toasts is not None else set()
        alt_report_path = report_path.parent.parent / report_path.name
        start_m = time.monotonic()
        last_sig: Optional[tuple[str, int, float]] = None
        stable_hits = 0
        toast_seen_at: Optional[float] = None

        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                return ("paused", {"exists": False, "status": "UNKNOWN", "text": ""})

            for candidate in (report_path, alt_report_path):
                if candidate.is_file():
                    try:
                        st = candidate.stat()
                        if st.st_size > 0 and st.st_mtime >= (dispatched_at - 1.0):
                            sig = (str(candidate), int(st.st_size), float(st.st_mtime))
                            if sig == last_sig:
                                stable_hits += 1
                                if stable_hits >= 2:
                                    return ("ready", parse_phase_report(candidate))
                            else:
                                last_sig = sig
                                stable_hits = 1
                            break
                    except Exception:
                        pass

            if toast_seen_at is None:
                matched = self._find_new_antigravity_toast(baseline)
                if matched is not None:
                    toast_seen_at = time.monotonic()
                    print(
                        f"[DEV_ASSISTANT] New Antigravity toast matched id={matched.get('id')} "
                        f"text={str(matched.get('text', ''))[:80]!r} expecting={report_path}"
                    )
                    self._notify(
                        player,
                        "New Antigravity finish notification detected — waiting briefly for report file.",
                        speak=False,
                    )
            elif (time.monotonic() - toast_seen_at) >= self._toast_flush_wait_s:
                banner = self._banner_check_fn() or {"status": "ok", "detail": ""}
                if banner.get("status") in ("limit_hit", "warning"):
                    return (
                        "limit_hit",
                        {"exists": False, "status": "BLOCKED", "text": banner.get("detail", "")},
                    )
                return (
                    "toast_no_report",
                    {
                        "exists": False,
                        "status": "BLOCKED",
                        "text": f"Stopped waiting — NOT retrying automatically. Check {report_path}.",
                    },
                )

            if (time.monotonic() - start_m) >= self._stall_timeout_s:
                banner = self._banner_check_fn() or {"status": "ok", "detail": ""}
                if banner.get("status") in ("limit_hit", "warning"):
                    return (
                        "limit_hit",
                        {"exists": False, "status": "BLOCKED", "text": banner.get("detail", "")},
                    )
                return (
                    "timeout",
                    {
                        "exists": False,
                        "status": "BLOCKED",
                        "text": f"Timed out waiting for {phase_label} report at {report_path}.",
                    },
                )

            self._stop_event.wait(self._poll_interval_s)

        return ("stopped", {"exists": False, "status": "UNKNOWN", "text": ""})

    def _run_hybrid_loop(self, player: Any) -> None:
        self._stop_event.clear()
        self._pause_event.clear()

        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    with self._lock:
                        self._state["status"] = "paused"
                        self._save_state()
                    self._emit_status("paused", "Checkpoint saved")
                    self._notify(player, "Dev Assistant paused at checkpoint.", speak=True)
                    return

                with self._lock:
                    phases = self._state.get("phases") or []
                    cur_idx = int(self._state.get("current_phase") or 1) - 1
                    root_dir = str(self._state.get("root_dir") or "")
                    max_retries = int(self._state.get("max_retries") or DEFAULT_MAX_RETRIES)

                if cur_idx < 0 or cur_idx >= len(phases):
                    with self._lock:
                        self._state["status"] = "completed"
                        self._save_state()
                    self._emit_status("completed", f"All {len(phases)} phases done")
                    self._notify(
                        player,
                        f"All {len(phases)} phases completed for {self._state.get('project_name') or root_dir}.",
                        speak=True,
                        record_milestone=True,
                    )
                    return

                phase = phases[cur_idx]
                phase_id = int(phase.get("id") or (cur_idx + 1))
                phase_title = str(phase.get("title") or f"Phase {phase_id}")
                attempt = int(phase.get("attempts") or 0) + 1
                feedback = str(phase.get("last_feedback") or "")

                with self._lock:
                    phase["status"] = "running"
                    phase["attempts"] = attempt
                    self._state["status"] = "running"
                    self._save_state()

                self._phase_started_m = time.monotonic()
                prompt_text = build_phase_prompt(root_dir, phase, len(phases), attempt=attempt, feedback=feedback)
                report_path = Path(root_dir) / ".vision_relay" / f"phase_{phase_id}_report.md"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                baseline_toasts = self._snapshot_toasts()
                dispatched_at = time.time()

                self._emit_status("ag_working", f"Phase {phase_id}/{len(phases)}")
                self._notify(
                    player,
                    f"Dispatching Phase {phase_id}/{len(phases)}: {phase_title} (attempt {attempt}).",
                    speak=True,
                )
                sub = self._submit_fn(prompt_text, auto_submit=True, player=player)
                if not sub.get("ok"):
                    with self._lock:
                        self._state["status"] = "blocked"
                        phase["status"] = "blocked"
                        self._save_state()
                    self._emit_status("blocked", f"Phase {phase_id} dispatch failed")
                    self._notify(
                        player,
                        f"Phase {phase_id} dispatch blocked: {sub.get('message', 'submit failed')}",
                        speak=True,
                        level="blocked",
                        record_milestone=True,
                    )
                    return

                with self._lock:
                    self._state["status"] = "waiting_antigravity"
                    self._save_state()
                self._emit_status("ag_working", f"Phase {phase_id}/{len(phases)}")
                self._notify(player, f"Waiting for Antigravity report on Phase {phase_id}.", speak=False)

                wait_state, report = self._wait_for_phase_report(
                    report_path,
                    dispatched_at,
                    player,
                    baseline_toasts=baseline_toasts,
                    phase_label=f"Phase {phase_id}",
                )
                if wait_state == "stopped":
                    with self._lock:
                        self._state["status"] = "stopped"
                        self._save_state()
                    self._emit_status("idle", "")
                    return
                if wait_state == "paused":
                    with self._lock:
                        self._state["status"] = "paused"
                        self._save_state()
                    self._emit_status("paused", f"Phase {phase_id} paused")
                    self._notify(player, f"Paused while waiting on Phase {phase_id}.", speak=True)
                    return
                if wait_state == "limit_hit":
                    with self._lock:
                        self._state["status"] = "paused_limit"
                        self._save_state()
                    self._emit_status("quota_hit", f"Phase {phase_id} limit hit")
                    self._notify(
                        player,
                        f"LIMIT_HIT in Antigravity on Phase {phase_id}: {report.get('text', '')}",
                        speak=True,
                        level="limit_hit",
                        record_milestone=True,
                    )
                    return
                if wait_state in ("toast_no_report", "timeout"):
                    with self._lock:
                        self._state["status"] = "paused"
                        self._save_state()
                    self._emit_status("paused", wait_state)
                    self._notify(
                        player,
                        f"Phase {phase_id} paused ({wait_state}): Stopped waiting — NOT retrying automatically. "
                        f"Say 'resume dev assistant' or check {report_path}.",
                        speak=True,
                        level="warning",
                        record_milestone=True,
                    )
                    return

                self._notify(
                    player,
                    f"Report detected for Phase {phase_id} (STATUS={report.get('status')}). Running checks.",
                    speak=False,
                )
                check_results: list[dict[str, Any]] = []
                for cmd in phase.get("checks") or []:
                    res = self._command_runner(root_dir, cmd)
                    check_results.append({"command": cmd, **res})
                    if res.get("blocked"):
                        with self._lock:
                            self._state["status"] = "awaiting_command_approval"
                            self._state["pending_command"] = cmd
                            self._save_state()
                        self._emit_status("awaiting_command_approval", cmd[:32])
                        self._notify(
                            player,
                            f"Phase {phase_id} check requires approval: {cmd}",
                            speak=True,
                            level="warning",
                        )
                        return

                with self._lock:
                    self._state["status"] = "reviewing"
                    self._save_state()
                self._emit_status("reviewing", f"Phase {phase_id}/{len(phases)}")
                self._notify(player, f"Reviewing Phase {phase_id} with {MODEL_NAME}.", speak=False)

                verdict = self.review_phase_result(phase, report, check_results, player=player)
                decision = verdict.get("decision", "BLOCKED")
                summary = verdict.get("summary", "")

                with self._lock:
                    phase["last_summary"] = summary
                    if decision == "PASS":
                        phase["status"] = "completed"
                        self._state["retry_count"] = 0
                        self._state["current_phase"] = cur_idx + 2
                        self._save_state()
                    elif decision == "ALL_DONE":
                        phase["status"] = "completed"
                        self._state["status"] = "completed"
                        self._state["retry_count"] = 0
                        self._save_state()
                    elif decision == "FIX_RETRY":
                        retries = int(self._state.get("retry_count") or 0) + 1
                        self._state["retry_count"] = retries
                        phase["last_feedback"] = verdict.get("fix_prompt", "") or summary
                        if retries > max_retries:
                            phase["status"] = "blocked"
                            self._state["status"] = "blocked"
                        self._save_state()
                    else:
                        phase["status"] = "blocked"
                        self._state["status"] = "blocked"
                        self._save_state()

                if decision == "PASS":
                    self._notify(player, f"Phase {phase_id} PASSED: {summary}", speak=True, record_milestone=True)
                    continue
                if decision == "ALL_DONE":
                    self._emit_status("completed", summary[:36])
                    self._notify(player, f"ALL_DONE — Phase {phase_id}: {summary}", speak=True, record_milestone=True)
                    return
                if decision == "FIX_RETRY":
                    if int(self._state.get("retry_count") or 0) > max_retries:
                        self._emit_status("blocked", f"Max retries ({max_retries})")
                        self._notify(
                            player,
                            f"Phase {phase_id} reached max retries ({max_retries}). Stopped for review: {summary}",
                            speak=True,
                            level="blocked",
                            record_milestone=True,
                        )
                        return
                    self._notify(
                        player,
                        f"Phase {phase_id} needs fix — retrying ({self._state['retry_count']}/{max_retries}): {summary}",
                        speak=True,
                    )
                    continue

                self._emit_status("blocked", summary[:36])
                self._notify(
                    player,
                    f"Phase {phase_id} BLOCKED: {summary}",
                    speak=True,
                    level="blocked",
                    record_milestone=True,
                )
                return

        except QuotaExceededError:
            return
        except Exception as exc:
            with self._lock:
                self._state["status"] = "blocked"
                self._save_state()
            self._emit_status("error", str(exc)[:36])
            self._notify(
                player,
                f"Dev Assistant error: {exc}",
                speak=True,
                level="error",
                record_milestone=True,
            )

    def _run_gui_bridge_loop(self, player: Any) -> None:
        self._stop_event.clear()
        self._pause_event.clear()
        cycles = 0
        max_cycles = int(self._state.get("max_cycles") or DEFAULT_MAX_CYCLES)
        root_dir = str(self._state.get("root_dir") or "").strip()
        last_gemini_frame_hash = ""
        last_raw_text_hash = ""
        no_task_polls = 0
        awaiting_gemini_reply = False
        last_sent_snippet = ""

        class _AbortFlag:
            def __init__(self, stop_ev: threading.Event, pause_ev: threading.Event):
                self._stop_ev = stop_ev
                self._pause_ev = pause_ev

            def is_set(self) -> bool:
                return self._stop_ev.is_set() or self._pause_ev.is_set()

        abort_flag = _AbortFlag(self._stop_event, self._pause_event)

        try:
            while not self._stop_event.is_set() and cycles < max_cycles:
                if self._pause_event.is_set():
                    with self._lock:
                        self._state["status"] = "paused"
                        self._save_state()
                    self._emit_status("paused", "Bridge paused")
                    self._notify(player, "GUI bridge paused at checkpoint.", speak=True)
                    return

                self._emit_status("watching_gemini", f"Cycle {cycles + 1}/{max_cycles}")
                with self._lock:
                    self._state["status"] = "watching_gemini"
                    self._save_state()

                # Wait until Gemini returns a new non-duplicate [[VISION_TASK]] block
                if awaiting_gemini_reply and self._gemini_reply_settle_s > 0:
                    self._emit_status("watching_gemini", "Waiting for Gemini reply")
                    self._stop_event.wait(self._gemini_reply_settle_s)
                task: Optional[dict[str, Any]] = None
                wait_start = time.monotonic()
                poll_n = 0
                max_no_task_polls = 3 if awaiting_gemini_reply else 2
                max_wait_s = min(self._gemini_stall_timeout_s, 120.0) if awaiting_gemini_reply else self._gemini_stall_timeout_s
                while not self._stop_event.is_set():
                    if self._pause_event.is_set():
                        with self._lock:
                            self._state["status"] = "paused"
                            self._save_state()
                        self._emit_status("paused", "Bridge paused")
                        return
                    busy_info = self._gemini_busy_fn("gemini") or {"busy": False}
                    if not busy_info.get("busy"):
                        poll_n += 1
                        try:
                            res = self._read_gemini_fn(
                                source="gemini",
                                restore_clipboard=True,
                                player=player,
                                last_frame_hash=last_gemini_frame_hash,
                                abort_event=abort_flag,
                            )
                        except TypeError:
                            res = self._read_gemini_fn(
                                source="gemini",
                                restore_clipboard=True,
                                player=player,
                            )
                        elapsed_wait = int(time.monotonic() - wait_start)
                        is_unchanged = bool(res.get("unchanged"))
                        self._emit_status("watching_gemini", f"Waiting reply ({elapsed_wait}s)")
                        print(
                            f"[DEV_ASSISTANT] Waiting for Gemini reply "
                            f"(poll {poll_n}, elapsed {elapsed_wait}s, unchanged={is_unchanged})"
                        )
                        if res.get("aborted"):
                            with self._lock:
                                self._state["status"] = "paused" if self._pause_event.is_set() else "stopped"
                                self._save_state()
                            self._emit_status("paused" if self._pause_event.is_set() else "idle", "Aborted")
                            return
                        if res.get("frame_hash"):
                            last_gemini_frame_hash = str(res["frame_hash"])
                        if res.get("unchanged"):
                            self._stop_event.wait(self._gemini_wait_poll_s)
                            continue
                        if res.get("ok"):
                            raw_txt = str(res.get("text", "") or "")
                            parsed = parse_vision_task_block(raw_txt)
                            if parsed is not None:
                                last_hash = str(self._state.get("last_seen_task_hash") or "")
                                if parsed["hash"] != last_hash:
                                    no_task_polls = 0
                                    last_raw_text_hash = ""
                                    awaiting_gemini_reply = False
                                    with self._lock:
                                        self._state["unchanged_resume_count"] = 0
                                        self._state["last_paused_text_hash"] = ""
                                        self._state["last_paused_frame_hash"] = ""
                                        self._save_state()
                                    task = parsed
                                    break
                            else:
                                # When waiting for a post-report reply, ignore echoed report or partial streaming marker
                                is_streaming = "[[VISION_TASK]]" in raw_txt and "[[/VISION_TASK]]" not in raw_txt
                                is_echo = bool(
                                    awaiting_gemini_reply
                                    and (
                                        "STATUS: DONE" in raw_txt.upper()
                                        or (last_sent_snippet and last_sent_snippet in raw_txt)
                                    )
                                )
                                if is_streaming or is_echo:
                                    print(
                                        f"[DEV_ASSISTANT] Ignoring {'streaming partial' if is_streaming else 'echoed report'} "
                                        f"while waiting for Gemini reply (elapsed {elapsed_wait}s)."
                                    )
                                    self._stop_event.wait(self._gemini_wait_poll_s)
                                    continue

                                raw_hash = hashlib.sha256(raw_txt.encode("utf-8", errors="ignore")).hexdigest()[:16]
                                repeated = bool(not awaiting_gemini_reply and raw_hash and raw_hash == last_raw_text_hash)
                                last_raw_text_hash = raw_hash
                                no_task_polls += 1
                                print(
                                    f"[DEV_ASSISTANT] No [[VISION_TASK]] block found in Gemini "
                                    f"(poll {no_task_polls}/{max_no_task_polls}) — skipping."
                                )
                                if no_task_polls >= max_no_task_polls or repeated:
                                    with self._lock:
                                        prev_p_hash = str(self._state.get("last_paused_text_hash") or "")
                                        same_as_prev_pause = bool(raw_hash and raw_hash == prev_p_hash)
                                        urc = int(self._state.get("unchanged_resume_count") or 0)
                                        if same_as_prev_pause:
                                            urc += 1
                                        else:
                                            urc = 1
                                        self._state["last_paused_text_hash"] = raw_hash
                                        self._state["last_paused_frame_hash"] = last_gemini_frame_hash
                                        self._state["unchanged_resume_count"] = urc
                                        if urc >= 2:
                                            self._state["status"] = "stopped"
                                            self._state["unchanged_resume_count"] = 0
                                        else:
                                            self._state["status"] = "paused"
                                        self._save_state()

                                    if urc >= 2:
                                        self._pause_event.clear()
                                        self._emit_status("idle", "Stopped (no task)")
                                        self._notify(
                                            player,
                                            "Dev Assistant stopped after repeated resumes with no new [[VISION_TASK]] in Gemini. "
                                            "Prepare a task in Gemini and start a fresh bridge when ready.",
                                            speak=True,
                                            level="warning",
                                        )
                                        return

                                    self._emit_status("paused", "Paused: No [[VISION_TASK]] in Gemini")
                                    self._notify(
                                        player,
                                        "Dev Assistant paused: no active [[VISION_TASK]] block found in Gemini. "
                                        "Waiting for manual user action.",
                                        speak=True,
                                        level="warning",
                                    )
                                    return
                    if (time.monotonic() - wait_start) >= max_wait_s:
                        with self._lock:
                            self._state["status"] = "paused"
                            self._save_state()
                        self._emit_status("paused", "No new Gemini task")
                        self._notify(
                            player,
                            "GUI bridge paused (gemini_timeout): Stopped waiting — NOT retrying automatically.",
                            speak=True,
                            level="warning",
                        )
                        return
                    self._stop_event.wait(self._gemini_wait_poll_s)

                if task is None:
                    return

                with self._lock:
                    self._state["last_seen_task_hash"] = task["hash"]
                    if task.get("root_dir"):
                        root_dir = task["root_dir"]
                        self._state["root_dir"] = root_dir
                    self._save_state()

                t_type = task["type"]
                cycles += 1

                if t_type == "DONE":
                    with self._lock:
                        self._state["status"] = "completed"
                        self._save_state()
                    summary = task.get("summary") or "Gemini marked task complete."
                    self._emit_status("completed", summary[:36])
                    self._notify(player, f"GUI bridge DONE: {summary}", speak=True, record_milestone=True)
                    return

                if t_type == "NEED_USER":
                    reason = task.get("reason") or task.get("summary") or "User input required."
                    with self._lock:
                        self._state["status"] = "blocked"
                        self._save_state()
                    self._emit_status("paused", reason[:36])
                    self._notify(
                        player,
                        f"GUI bridge paused (NEED_USER): {reason}",
                        speak=True,
                        level="warning",
                        record_milestone=True,
                    )
                    return

                if t_type == "COMMAND":
                    cmd = task.get("body", "").strip()
                    if not cmd:
                        with self._lock:
                            self._state["status"] = "paused"
                            self._save_state()
                        self._emit_status("paused", "Empty task body")
                        self._notify(
                            player,
                            "Paused: Empty task body in Gemini's [[VISION_TASK]] block.",
                            speak=True,
                            level="warning",
                        )
                        return
                    target_root = task.get("root_dir") or root_dir
                    self._emit_status("running", cmd[:32])
                    res = self._command_runner(target_root, cmd)
                    if res.get("blocked"):
                        with self._lock:
                            self._state["status"] = "awaiting_command_approval"
                            self._state["pending_command"] = cmd
                            self._save_state()
                        self._emit_status("awaiting_command_approval", cmd[:32])
                        self._notify(
                            player,
                            f"GUI bridge paused: command requires approval ({cmd}).",
                            speak=True,
                            level="warning",
                        )
                        return
                    formatted = format_command_result(res)
                    self._persist_terminal_output(target_root, formatted)
                    self._send_gemini_fn(formatted, auto_submit=True, source="gemini", player=player)
                    last_gemini_frame_hash = ""
                    awaiting_gemini_reply = True
                    last_sent_snippet = formatted[:60]
                    self._notify(player, f"Ran command silently and sent result back to Gemini.", speak=False)
                    continue

                if t_type == "PROMPT":
                    body_txt = task.get("body", "").strip()
                    if not body_txt:
                        with self._lock:
                            self._state["status"] = "paused"
                            self._save_state()
                        self._emit_status("paused", "Empty task body")
                        self._notify(
                            player,
                            "Paused: Empty task body in Gemini's [[VISION_TASK]] block.",
                            speak=True,
                            level="warning",
                        )
                        return
                    target_root = task.get("root_dir") or root_dir
                    phase_num = int(task["phase"]) if str(task.get("phase", "")).isdigit() else cycles
                    phase_obj = {
                        "id": phase_num,
                        "title": task.get("title") or f"Bridge Phase {phase_num}",
                        "prompt": task.get("body", ""),
                        "checks": [],
                    }
                    prompt_text = build_phase_prompt(target_root, phase_obj, max_cycles, attempt=1)
                    report_path = Path(target_root) / ".vision_relay" / f"phase_{phase_num}_report.md"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    baseline_toasts = self._snapshot_toasts()
                    dispatched_at = time.time()
                    self._phase_started_m = time.monotonic()

                    self._emit_status("ag_working", f"Phase {phase_num}")
                    sub = self._submit_fn(prompt_text, auto_submit=True, player=player)
                    if not sub.get("ok"):
                        with self._lock:
                            self._state["status"] = "blocked"
                            self._save_state()
                        self._emit_status("blocked", "Antigravity dispatch failed")
                        self._notify(
                            player,
                            f"GUI bridge dispatch blocked: {sub.get('message', '')}",
                            speak=True,
                            level="blocked",
                        )
                        return

                    wait_state, report = self._wait_for_phase_report(
                        report_path,
                        dispatched_at,
                        player,
                        baseline_toasts=baseline_toasts,
                        phase_label=f"Phase {phase_num}",
                    )
                    if wait_state != "ready":
                        status_key = "paused_limit" if wait_state == "limit_hit" else "paused"
                        with self._lock:
                            self._state["status"] = status_key
                            self._save_state()
                        self._emit_status("quota_hit" if wait_state == "limit_hit" else "paused", wait_state)
                        self._notify(
                            player,
                            f"Phase {phase_num} paused ({wait_state}): Stopped waiting — NOT retrying automatically. "
                            f"Say 'resume dev assistant' or check {report_path}.",
                            speak=True,
                            level="warning",
                        )
                        return

                    reply = redact_sensitive_text(str(report.get("text", "")))
                    send_res = self._send_gemini_fn(reply, auto_submit=True, source="gemini", player=player)
                    if not isinstance(send_res, dict) or not send_res.get("ok"):
                        try:
                            fb_path = Path(target_root) / ".vision_relay" / "last_report_for_gemini.md"
                            fb_path.parent.mkdir(parents=True, exist_ok=True)
                            fb_path.write_text(reply, encoding="utf-8")
                        except Exception:
                            pass
                        try:
                            from actions.dev_relay import _safe_write_clipboard

                            _safe_write_clipboard(reply)
                        except Exception:
                            pass
                        with self._lock:
                            self._state["status"] = "paused"
                            self._save_state()
                        self._emit_status("paused", "Report not sent")
                        self._notify(
                            player,
                            "Report NOT sent to Gemini — saved & copied to clipboard. Paused waiting for user.",
                            speak=True,
                            level="blocked",
                        )
                        return
                    last_gemini_frame_hash = ""
                    awaiting_gemini_reply = True
                    last_sent_snippet = reply[:60]
                    self._notify(player, f"Sent Phase {phase_num} report back to Gemini.", speak=False)

            with self._lock:
                self._state["status"] = "paused"
                self._save_state()
            self._emit_status("paused", f"Max cycles ({max_cycles})")
            self._notify(
                player,
                f"GUI bridge reached max_cycles ({max_cycles}) and paused cleanly.",
                speak=True,
                level="warning",
            )
        except Exception as exc:
            with self._lock:
                self._state["status"] = "blocked"
                self._save_state()
            self._emit_status("error", str(exc)[:36])
            self._notify(player, f"GUI bridge error: {exc}", speak=True, level="error")

    def stop(self) -> str:
        self._stop_event.set()
        self._pause_event.clear()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)
        with self._lock:
            if self._state.get("status") in (
                "running",
                "waiting_antigravity",
                "watching_gemini",
                "reviewing",
                "planning",
            ):
                self._state["status"] = "stopped"
                self._save_state()
        self._emit_status("idle", "")
        return "Dev Assistant stopped cleanly."

    def status_summary(self) -> str:
        with self._lock:
            s = dict(self._state)
            q = self.quota.to_dict()
        owner = get_owner_name() or "Owner"
        assistant = get_assistant_name() or "VISION"
        return (
            f"{assistant} Dev Assistant for {owner}: mode={s.get('mode')}, "
            f"status={s.get('status')}, phase={s.get('current_phase')}/{s.get('total_phases')}, "
            f"quota={q['requests_today']}/{q['daily_request_cap']} today, "
            f"last_event={s.get('last_event')}"
        )

    def dispatch(
        self,
        action: str,
        *,
        idea: str = "",
        root_dir: str = "",
        num_phases: int = DEFAULT_NUM_PHASES,
        command: str = "",
        auto_start: bool = False,
        mode: str = "",
        terminal_source: str = "auto",
        copy_output: bool = False,
        analyze: bool = False,
        question: str = "",
        player: Any = None,
    ) -> str:
        if player is not None:
            self._player = player
        act = str(action or "status").strip().lower()

        if act == "dry_run":
            root = str(root_dir or self._state.get("root_dir") or "").strip().strip('"').strip("'")
            exists = bool(root and os.path.isdir(root))
            n = max(MIN_PHASES, min(MAX_PHASES, int(num_phases or DEFAULT_NUM_PHASES)))
            eff_mode = (mode or self._state.get("mode") or "hybrid").strip().lower()
            return (
                f"[DEV_ASSISTANT DRY RUN] mode={eff_mode}, root_dir={root!r} (exists={exists}), "
                f"num_phases={n}, model={MODEL_NAME}, side_effects=none."
            )

        if act == "status":
            return self.status_summary()

        if act == "pause":
            self._pause_event.set()
            with self._lock:
                self._state["status"] = "paused"
                self._save_state()
            self._emit_status("paused", "Pause requested")
            self._notify(player, "Pause requested — holding after current step.", speak=False)
            return "Dev Assistant pause requested."

        if act == "stop":
            return self.stop()

        if act == "copy_terminal_result":
            src = (terminal_source or "auto").strip().lower()
            if src == "stored":
                text = str(self._state.get("last_command_result") or "")
            else:
                text = self._terminal_capture_fn(max_chars=DEFAULT_REPORT_MAX_CHARS, player=player)
                if not text.strip():
                    text = str(self._state.get("last_command_result") or "")
            safe = redact_sensitive_text(text)
            if not safe.strip():
                return "No terminal output available to copy."
            self._persist_terminal_output(root_dir or str(self._state.get("root_dir") or ""), safe)
            if copy_output:
                try:
                    from actions.clipboard_transform import _write_clipboard_text

                    _write_clipboard_text(safe)
                except Exception:
                    pass
            if analyze:
                return self.dispatch("analyze_terminal", question=question, player=player)
            return f"Captured {len(safe)} chars of terminal output (redacted)."

        if act == "analyze_terminal":
            text = str(self._state.get("last_command_result") or "").strip()
            if not text:
                text = redact_sensitive_text(
                    self._terminal_capture_fn(max_chars=DEFAULT_REPORT_MAX_CHARS, player=player)
                )
            if not text:
                return "No terminal output available to analyze."
            q = (question or "Summarize any errors, root cause, and next fix.").strip()
            try:
                return self._call_gemini_guarded(f"{q}\n\nTerminal output:\n{text}", player=player)
            except Exception as exc:
                return f"Terminal analysis failed: {exc}"

        if act == "skip_phase":
            with self._lock:
                phases = self._state.get("phases") or []
                cur = int(self._state.get("current_phase") or 1)
                if 1 <= cur <= len(phases):
                    phases[cur - 1]["status"] = "skipped"
                    self._state["current_phase"] = cur + 1
                    self._state["retry_count"] = 0
                    self._save_state()
                    return f"Skipped Phase {cur}. Next phase is {cur + 1}/{len(phases)}."
            return "No active phase to skip."

        if act == "run_command":
            root = str(root_dir or self._state.get("root_dir") or "").strip()
            res = self._command_runner(root, command)
            if res.get("blocked"):
                with self._lock:
                    self._state["pending_command"] = command
                    self._state["status"] = "awaiting_command_approval"
                    self._save_state()
                self._emit_status("awaiting_command_approval", command[:32])
                self._notify(player, f"Command blocked for approval: {command}", speak=True, level="warning")
                return res["stderr"]
            formatted = format_command_result(res)
            self._persist_terminal_output(root, formatted)
            return formatted

        if act == "approve_command":
            with self._lock:
                pending = str(self._state.get("pending_command") or "").strip()
                root = str(root_dir or self._state.get("root_dir") or "").strip()
                self._state["pending_command"] = ""
                self._save_state()
            if not pending:
                return "No pending command awaiting approval."
            res = self._command_runner(root, pending, allow_destructive=True)
            formatted = format_command_result(res)
            self._persist_terminal_output(root, formatted)
            return formatted

        if act == "plan":
            try:
                state = self.plan_phases(idea=idea, root_dir=root_dir, num_phases=num_phases, player=player)
                msg = f"Planned {state['total_phases']} phases for '{state['project_name']}' in {state['root_dir']}."
                self._notify(player, msg, speak=True, record_milestone=True)
                if auto_start:
                    return self.dispatch("start", player=player)
                return msg + " Say 'resume dev assistant' or 'start dev assistant' to begin Phase 1."
            except QuotaExceededError as exc:
                return f"Planning paused due to quota limit: {exc}"
            except Exception as exc:
                return f"Planning failed: {exc}"

        if act in ("start_bridge", "start", "resume"):
            if self._worker is not None and self._worker.is_alive():
                return "Dev Assistant worker is already running."

            if act == "resume" and self._state.get("mode") == "gui_bridge":
                if self._state.get("status") == "stopped":
                    return "Dev Assistant is stopped — start a fresh bridge once a [[VISION_TASK]] is ready in Gemini."
                self._pause_event.clear()
                with self._lock:
                    self._state["status"] = "watching_gemini"
                    self._save_state()
                self._emit_status("watching_gemini", "Resumed bridge")
                self._worker = threading.Thread(
                    target=self._run_gui_bridge_loop,
                    args=(player,),
                    daemon=True,
                    name="vision-dev-bridge",
                )
                self._worker.start()
                return "Resumed Dev Assistant GUI bridge — checking Gemini for the next task."

            use_bridge = act == "start_bridge" or (mode or "").strip().lower() == "gui_bridge"
            if use_bridge:
                with self._lock:
                    self._state["mode"] = "gui_bridge"
                    self._state["status"] = "watching_gemini"
                    self._state["phases"] = []
                    self._state["current_phase"] = 0
                    self._state["total_phases"] = 0
                    self._state["project_name"] = "gui_bridge"
                    self._state["pending_command"] = ""
                    self._state["unchanged_resume_count"] = 0
                    self._state["last_paused_text_hash"] = ""
                    self._state["last_paused_frame_hash"] = ""
                    self._state["last_event"] = "Started GUI bridge"
                    if root_dir.strip():
                        self._state["root_dir"] = root_dir.strip().strip('"').strip("'")
                    self._save_state()
                self._worker = threading.Thread(
                    target=self._run_gui_bridge_loop,
                    args=(player,),
                    daemon=True,
                    name="vision-dev-bridge",
                )
                self._worker.start()
                return "Started Dev Assistant GUI bridge (watching Gemini -> Antigravity -> Terminal)."

            if act == "start" and idea.strip() and root_dir.strip():
                try:
                    self.plan_phases(idea=idea, root_dir=root_dir, num_phases=num_phases, player=player)
                except QuotaExceededError as exc:
                    return f"Dev Assistant paused before start (quota limit): {exc}"
                except Exception as exc:
                    return f"Dev Assistant could not plan project: {exc}"
            elif not (self._state.get("phases") or []):
                return "No saved plan found — provide an idea and root_dir first."

            self._worker = threading.Thread(
                target=self._run_hybrid_loop,
                args=(player,),
                daemon=True,
                name="vision-dev-assistant",
            )
            self._worker.start()
            return (
                f"Launched Dev Assistant worker at phase "
                f"{self._state.get('current_phase')}/{self._state.get('total_phases')} "
                f"in {self._state.get('root_dir')}."
            )

        return f"Unknown dev_assistant action: {act!r}"


dev_assistant = DevAssistantController()
