"""Submit a native background request once and retrieve it by ID over short HTTP calls."""
from __future__ import annotations

import json
import math
import time
from typing import Any, Callable
from urllib.parse import quote
from uuid import uuid4

from src.cache import ResultCache, make_cache_key
from src.http_client import ProviderApiError, _parse_retry_after_header, _raise_for_json_error, get_json

_NAMESPACE = "background"
_PENDING = {"queued", "in_progress"}
_FAILED = {"failed", "incomplete", "cancelled", "canceled", "requires_action"}


class BackgroundPendingError(RuntimeError):
    """Submission or retrieval is unresolved; starting a fallback could duplicate a paid job."""


def is_background_unsupported(error: ProviderApiError) -> bool:
    text = f"{error.code} {error.message}".lower()
    return (
        error.http_status in (400, 404, 405, 422, 501)
        and "background" in text
        and any(word in text for word in (
            "unsupported", "not supported", "unknown", "unrecognized", "not allowed", "not available", "not implemented",
        ))
    )


def _job_error(response: dict[str, Any], provider: str) -> ProviderApiError:
    errors = response.get("errors")
    first_error = errors[0] if isinstance(errors, list) and errors else None
    error = response.get("error") or first_error or response.get("incomplete_details") or {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    status = response["status"]
    code = error.get("status") or error.get("code") or error.get("reason") or f"background_{status}"
    error_type = str(error.get("type") or "")
    retry_after = _parse_retry_after_header(error.get("headers"))
    http_status = {
        "INVALID_ARGUMENT": 400, "3": 400,
        "NOT_FOUND": 404, "5": 404,
        "RESOURCE_EXHAUSTED": 429, "8": 429, "RATE_LIMIT_EXCEEDED": 429,
        "UNIMPLEMENTED": 501, "12": 501,
        "INTERNAL": 500, "13": 500, "SERVER_ERROR": 500,
        "UNAVAILABLE": 503, "14": 503, "SERVER_IS_OVERLOADED": 503, "SERVICE_UNAVAILABLE_ERROR": 503,
        "DEADLINE_EXCEEDED": 504, "4": 504,
    }.get(str(code).upper()) or {
        "SERVICE_UNAVAILABLE_ERROR": 503,
        "SERVER_ERROR": 500,
        "RATE_LIMIT_EXCEEDED": 429,
    }.get(error_type.upper())
    message = error.get("message") or f"后台任务状态为 {status}：{response.get('id', '未知 ID')}"
    return ProviderApiError(
        str(code),
        str(message),
        http_status=http_status,
        provider=provider,
        retry_after=retry_after,
        error_type=error_type,
    )


def _poll_get_json(url: str, **kwargs: Any) -> dict[str, Any]:
    return get_json(url, raise_for_json_error=False, **kwargs)


class BackgroundRequests:
    def __init__(
        self,
        *,
        wait_seconds: int = 3600,
        poll_interval_seconds: int = 5,
        cache: ResultCache | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        progress_fn: Callable[[str], None] | None = None,
        get_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.wait_seconds = wait_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.cache = cache
        self.sleep = sleep_fn
        self.emit = progress_fn or (lambda _message: None)
        self.get = get_fn or _poll_get_json
        self._jobs: dict[str, dict[str, Any]] = {}

    def _change(self, key: str, previous: dict | None, current: dict | None) -> bool:
        if key in self._jobs:
            if self._jobs[key] != previous:
                return False
        elif self.cache is not None:
            changed = self.cache.compare_and_set(_NAMESPACE, key, previous, current)
            if changed is not None:
                return changed
        if current is None:
            self._jobs.pop(key, None)
        else:
            self._jobs[key] = current
        return True

    def _reserve(self, key: str, deadline: float, request_timeout: int) -> dict[str, Any]:
        while time.monotonic() < deadline:
            previous = self._jobs.get(key)
            if previous is None and self.cache is not None:
                previous = self.cache.get(_NAMESPACE, key)
            if previous and previous.get("id"):
                return previous
            if not previous or previous["until"] <= time.time():
                claim = {"claim": uuid4().hex, "until": time.time() + request_timeout + 30}
                if self._change(key, previous, claim):
                    return claim
            self._pause(deadline)
        raise BackgroundPendingError("另一个进程正在提交同一后台任务；请稍后用同样参数重跑。")

    def _pause(self, deadline: float, retry_after: float | None = None) -> None:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            interval = max(self.poll_interval_seconds, retry_after or 0)
            self.sleep(min(remaining, interval))

    def run(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        post_fn: Callable[..., dict[str, Any]],
        headers: dict[str, str],
        proxy: str,
        timeout: int,
        provider_name: str,
    ) -> dict[str, Any]:
        payload = {**payload, "background": True, "store": True}
        key = make_cache_key(_NAMESPACE, [url, headers, payload])
        deadline = time.monotonic() + self.wait_seconds
        request_timeout = max(1, min(timeout, 30, self.wait_seconds))
        opts = {"headers": headers, "proxy": proxy, "provider_name": provider_name}
        record = self._reserve(key, deadline, request_timeout)
        job_id = record.get("id")
        if job_id:
            self.emit(f"  [{provider_name}] 恢复查询后台任务 {job_id}")
        else:
            try:
                response = post_fn(url, payload, timeout=request_timeout, **opts)
            except ProviderApiError as error:
                if error.code in ("network_error", "invalid_response"):
                    raise BackgroundPendingError(
                        f"{provider_name} 后台提交未返回任务 ID，服务器接收状态未知，已停止自动重试。"
                    ) from error
                self._change(key, record, None)
                raise
            except ValueError as error:
                raise BackgroundPendingError(
                    f"{provider_name} 后台提交返回了无效响应，服务器接收状态未知，已停止自动重试。"
                ) from error
            status = response.get("status")
            if status in _FAILED:
                self._change(key, record, None)
                raise _job_error(response, provider_name)
            if status == "completed" or (
                not status and any(response.get(field) for field in ("output", "output_text", "steps"))
            ):
                self._change(key, record, None)
                return response
            job_id = response.get("id")
            if not isinstance(job_id, str) or not job_id.strip() or job_id in (".", ".."):
                raise BackgroundPendingError(f"{provider_name} 未返回有效的后台任务 ID，已停止自动重试。")
            pending = {"id": job_id}
            self._change(key, record, pending)
            record = pending
            self.emit(f"  [{provider_name}] 已提交后台任务 {job_id}")
        status_url = f"{url}/{quote(job_id, safe='')}"
        detail = "仍在运行"
        missing_polls = 0
        resume_hint = (
            "请用同样参数重跑以继续查询。"
            if self.cache is not None and key not in self._jobs
            else "本轮没有保存任务 ID，重启后无法自动续查。"
        )
        while time.monotonic() < deadline:
            poll_timeout = min(request_timeout, math.ceil(deadline - time.monotonic()))
            if poll_timeout < 1:
                break
            try:
                response = self.get(status_url, timeout=poll_timeout, **opts)
                if not response.get("status") and response.get("error") is not None:
                    _raise_for_json_error(response, provider_name=provider_name)
            except ProviderApiError as error:
                if error.http_status == 404:
                    missing_polls += 1
                    if missing_polls < 3:
                        detail = "暂未查到任务"
                        self._pause(deadline)
                        continue
                    self._change(key, record, None)
                    raise ProviderApiError(
                        "background_not_found", f"后台任务 {job_id} 不存在或已过期。", provider=provider_name
                    ) from error
                if not (error.is_503_transient or error.is_429_rate_limit):
                    raise BackgroundPendingError(
                        f"{provider_name} 无法查询后台任务 {job_id}：{error}。{resume_hint}"
                    ) from error
                detail = str(error)
                self._pause(deadline, error.retry_after_seconds)
                continue
            except json.JSONDecodeError:
                detail = "查询返回了无效 JSON"
                self._pause(deadline)
                continue
            missing_polls = 0
            status = response.get("status")
            if status == "completed":
                self._change(key, record, None)
                return response
            if status in _FAILED:
                self._change(key, record, None)
                raise _job_error(response, provider_name)
            if status not in _PENDING:
                raise BackgroundPendingError(
                    f"{provider_name} 后台任务 {job_id} 返回未知状态 {status!r}，已停止自动重试。"
                )
            detail = "仍在运行"
            self._pause(deadline)
        raise BackgroundPendingError(
            f"{provider_name} 后台任务 {job_id} 在 {self.wait_seconds} 秒内未取得结果（{detail}）。"
            f"{resume_hint}"
        )
