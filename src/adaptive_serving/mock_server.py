"""A fake SGLang server for tests and the synthetic example. It measures nothing.

It speaks the few endpoints the benchmark uses, in the wire format of SGLang
v1.0.1, and derives every number from a hash of the prompt. A prompt can ask for
a failure with one of the ``[[...]]`` markers below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROUND_SECONDS = 0.0005


def switch(old: int, new: int, ema: float) -> None:
    """The two lines SGLang logs when the policy changes and the runtime follows."""
    print(f"Adaptive spec params updated: steps {old} -> {new} (ema_accept_len={ema})", flush=True)
    print(
        f"Switch adaptive runtime state: steps {old} -> {new}, draft_tokens {old + 1} -> {new + 1}",
        flush=True,
    )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    args: argparse.Namespace
    switch_pending = False

    def log_message(self, *_: object) -> None:
        pass

    def _reply(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _event(self, payload: object) -> None:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        chunk = f"data: {data}\n\n".encode()
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._reply(200, {})
        elif self.path == "/server_info":
            a = self.args
            info = {key: value for key, value in vars(a).items() if key != "unknown"}
            info |= {"version": "mock", "launch_command": "mock"}
            info["internal_states"] = [{"memory_usage": {"token_capacity": 110000}}]
            self._reply(200, info)
        else:
            self._reply(404, {})

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.startswith("/flush_cache"):
            self._reply(200, {})
            Handler.switch_pending = self.args.speculative_adaptive
            return
        if Handler.switch_pending:  # once, on the first request after the flush
            Handler.switch_pending = False
            switch(1, 3, 0.95)
        request = json.loads(body)
        prompt = request["text"]
        if "[[http500]]" in prompt:
            self._reply(500, {"error": {"message": "mock failure"}})
            return
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._generate(prompt, request["sampling_params"]["max_new_tokens"])
        self.wfile.write(b"0\r\n\r\n")

    def _generate(self, prompt: str, limit: int) -> None:
        digest = hashlib.sha256(prompt.encode()).digest()
        total = 1 if "[[onetoken]]" in prompt else min(limit, 24 + digest[0] % 40)
        steps = self.args.speculative_num_steps if self.args.speculative_algorithm else 0
        meta = {
            "prompt_tokens": max(1, len(prompt) // 4),
            "cached_tokens": 0,
            "completion_tokens": 1,
            "finish_reason": None,
        }
        histogram = [0] * (steps + 1)
        emitted, verify = 1, 0
        time.sleep(ROUND_SECONDS)
        while emitted < total:
            self._event(
                {"text": "x" * emitted, "meta_info": {**meta, "completion_tokens": emitted}}
            )
            time.sleep(ROUND_SECONDS)
            accepted = min(digest[verify % 32] % (steps + 1), total - emitted - 1)
            emitted += accepted + 1
            verify += 1
            histogram[accepted] += 1
        if "[[streamerror]]" in prompt:
            self._event({"error": {"message": "mock stream error"}})
            self._event("[DONE]")
            return
        meta["completion_tokens"] = total
        meta["finish_reason"] = {"type": "length" if total == limit else "stop"}
        if "[[abort]]" in prompt:
            meta["finish_reason"] = {"type": "abort", "message": "mock abort"}
        # SGLang omits these keys for a request that ran no verify round.
        if steps and verify and "[[nospec]]" not in prompt:
            correct = sum(k * n for k, n in enumerate(histogram))
            meta |= {
                "spec_accept_rate": correct / (verify * steps),
                "spec_accept_length": total / verify,
                "spec_num_correct_drafts": correct,
                "spec_num_proposed_drafts": verify * steps,
                "spec_verify_ct": verify,
                "spec_correct_drafts_histogram": histogram,
            }
        self._event({"text": "x" * total, "meta_info": meta})
        self._event("[DONE]")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--speculative-algorithm")
    parser.add_argument("--speculative-num-steps", type=int)
    parser.add_argument("--speculative-eagle-topk", type=int)
    parser.add_argument("--speculative-num-draft-tokens", type=int)
    parser.add_argument("--speculative-adaptive", action="store_true")
    Handler.args, unknown = parser.parse_known_args()
    print("mock server, ignoring:", unknown, flush=True)
    if Handler.args.speculative_adaptive:
        for steps in (0, 1, 5, 7):  # the starting step count gets no line
            print(f"Built adaptive runtime state steps={steps}: elapsed=0.00s, mem=0.00GB")
        switch(3, 1, 0.70)
    ThreadingHTTPServer((Handler.args.host, Handler.args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
