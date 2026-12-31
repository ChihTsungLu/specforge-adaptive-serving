"""A streaming SGLang client that keeps one raw record per request.

SpecForge's client sends non-streaming requests and keeps no timing, so TTFT
cannot be measured through it. This subclass streams and records; SpecForge's
``TaskRunner`` still schedules the requests.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from typing import Any

import requests
from specforge.benchmarks.client import Generation, SGLangClient

from adaptive_serving.workload import RequestIndex


class RequestFailed(requests.RequestException):
    """The server answered, but did not complete the request.

    A ``RequestException`` so that SpecForge's runner counts the sample as
    failed instead of aborting the run.
    """


class RecordingClient(SGLangClient):
    def __init__(self, base_url: str, timeout_seconds: float, index: RequestIndex):
        super().__init__(base_url, timeout_seconds)
        self._index = index
        self._lock = threading.Lock()
        self._phase = "warmup"
        self.records: list[dict[str, Any]] = []
        #: Called once the cache is flushed, right before timing starts.
        self.on_timed: Callable[[], None] = lambda: None

    def flush_cache(self) -> bool:
        """Flush the prefix cache; the runner calls this between warmup and timing.

        Upstream warns and continues when a flush fails. Here that would leave
        warmup prompts cached in the timed phase, so it is an error.
        """
        response = requests.post(f"{self.base_url}/flush_cache", params={"timeout": 60}, timeout=90)
        response.raise_for_status()
        self._phase = "timed"
        self.on_timed()
        return True

    def server_info(self) -> dict[str, Any]:
        response = requests.get(f"{self.base_url}/server_info", timeout=60)
        response.raise_for_status()
        return response.json()

    def generate(
        self, prompt: str, sampling_params: dict[str, Any], image_path: str | None = None
    ) -> Generation:
        sample_id, turn = self._index.lookup(prompt)
        record: dict[str, Any] = {
            "phase": self._phase,
            "sample_id": sample_id,
            "turn": turn,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "ok": False,
            "error": None,
        }
        try:
            payload = self._stream(prompt, sampling_params, record)
            record["ok"] = True
            return Generation.from_response(payload)
        except requests.RequestException as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:500]
            raise
        finally:
            record["end_unix"] = time.time()
            with self._lock:
                self.records.append(record)

    def _stream(
        self, prompt: str, sampling_params: dict[str, Any], record: dict[str, Any]
    ) -> dict[str, Any]:
        body = {"text": prompt, "sampling_params": sampling_params, "stream": True}
        last: dict[str, Any] | None = None
        num_chunks = 0
        start = time.perf_counter()
        record["start_unix"] = time.time()
        with requests.post(
            f"{self.base_url}/generate", json=body, stream=True, timeout=self.timeout_seconds
        ) as response:
            response.raise_for_status()
            # chunk_size=1 would be slow and the default 512 can hold an event
            # back; None yields bytes as they arrive.
            for line in response.iter_lines(chunk_size=None):
                now = time.perf_counter()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RequestFailed(f"stream error: {event['error']}")
                meta = event.get("meta_info") or {}
                # Count tokens, not text: the detokenizer holds back incomplete
                # UTF-8, which is common at the start of Chinese output.
                if meta.get("completion_tokens", 0) > 0:
                    record.setdefault("ttft_s", now - start)
                    record["latency_s"] = now - start
                num_chunks += 1
                last = event
        if last is None:
            raise RequestFailed("stream had no events")
        meta = last.get("meta_info") or {}
        finish = meta.get("finish_reason")
        finish_type = finish.get("type") if isinstance(finish, dict) else finish
        record.update(
            finish_reason=finish_type,
            num_chunks=num_chunks,
            prompt_tokens=meta.get("prompt_tokens"),
            cached_tokens=meta.get("cached_tokens"),
            completion_tokens=meta.get("completion_tokens"),
            output_sha256=hashlib.sha256(last.get("text", "").encode()).hexdigest(),
            output_text=last.get("text", ""),
            spec={key: value for key, value in meta.items() if key.startswith("spec_")},
        )
        if finish_type not in ("stop", "length"):
            raise RequestFailed(f"finish_reason {finish_type!r}")
        return last
