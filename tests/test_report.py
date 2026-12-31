import pytest

from adaptive_serving.report import (
    achieved_concurrency,
    aggregate,
    compare,
    percentile,
    percentile_is_reliable,
    tpot,
)


def record(
    tokens=10, verify=None, ok=True, sample="s", turn=0, phase="timed", output="same", **extra
):
    base = {"phase": phase, "sample_id": sample, "turn": turn, "ok": ok, "error": None}
    if not ok:
        return {**base, "error": "boom", "start_unix": 0.0, "end_unix": 1.0}
    spec = {} if verify is None else {"spec_verify_ct": verify}
    return {
        **base, "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": tokens,
        "latency_s": 1.0, "ttft_s": 0.1, "finish_reason": "stop", "output_sha256": output,
        "output_text": output, "start_unix": 0.0, "end_unix": 1.0,
        "spec": spec, **extra,
    }  # fmt: skip


def test_macro_and_micro_weight_requests_differently():
    metrics = aggregate([record(40, 10), record(30, 30)], 2.0, True)
    assert metrics["accept_length_macro"] == pytest.approx((4 + 1) / 2)
    assert metrics["accept_length_micro"] == pytest.approx(70 / 40)
    assert metrics["output_tokens_per_s"] == pytest.approx(35)


def test_missing_spec_is_neither_a_failure_nor_zero_acceptance():
    records = [record(40, 10), record(40, None), record(40, 0), record(1, None), record(ok=False)]
    metrics = aggregate(records, 1.0, True)
    assert metrics["num_failed"] == 1
    assert metrics["num_missing_spec"] == 2  # not the one-token reply
    assert metrics["accept_length_macro"] == metrics["accept_length_micro"] == 4
    assert metrics["output_tokens"] == 121


def test_vanilla_reports_no_acceptance_at_all():
    metrics = aggregate([record(40)], 1.0, False)
    assert metrics["accept_length_macro"] is None
    assert metrics["verify_ct"] is None
    assert metrics["num_missing_spec"] is None


def test_warmup_is_ignored_and_all_failed_does_not_crash():
    metrics = aggregate([record(40, 10, phase="warmup"), record(ok=False)], 1.0, True)
    assert (metrics["num_requests"], metrics["num_failed"]) == (1, 1)
    assert metrics["output_tokens_per_s"] is None
    assert metrics["latency_s"]["p50"] is None


def test_achieved_concurrency_counts_overlap_not_back_to_back_turns():
    spans = [(0, 2), (2, 4), (1, 3)]
    result = achieved_concurrency([{"start_unix": a, "end_unix": b} for a, b in spans])
    assert result == {"peak": 2, "mean": 1.5}


def test_truncated_thinking_is_visible():
    records = [
        record(output="<think>\nshort</think>\n4"),
        record(output="<think>\nstill going", finish_reason="length"),
        record(output="no thinking"),
    ]
    metrics = aggregate(records, 1.0, False)
    assert (metrics["num_thinking"], metrics["num_thinking_closed"]) == (2, 1)
    assert metrics["num_truncated"] == 1


def test_accepted_drafts_exclude_prefill_and_bonus_tokens():
    # Two rounds accepted 3 and 1 drafts: 4 drafts + 2 bonus + 1 prefill token.
    spec = {"spec_verify_ct": 2, "spec_correct_drafts_histogram": [0, 1, 0, 1]}
    metrics = aggregate([record(7, spec=spec)], 1.0, True)
    assert metrics["accept_length_micro"] == pytest.approx(3.5)
    assert metrics["accepted_drafts_per_round"] == pytest.approx(2)


def test_tpot_excludes_the_first_token():
    assert tpot(record(10)) == pytest.approx(0.1)
    assert tpot(record(1)) is None


def test_percentiles():
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile([7], 99) == 7
    assert percentile([], 50) is None
    assert percentile_is_reliable(20, 50)
    assert not percentile_is_reliable(60, 95)
    assert percentile_is_reliable(100, 95)
    assert not percentile_is_reliable(100, 99)


def test_speedup_needs_matching_successful_requests():
    def cell(records, wall):
        return records, aggregate(records, wall, True)

    base = cell([record(10), record(10, turn=1)], 2.0)
    fast = cell([record(10, 5), record(10, 5, turn=1, output="other")], 1.0)
    result = compare(*fast, *base)
    assert result["throughput_speedup"] == pytest.approx(2)
    assert result["identical_outputs"] == 0.5
    assert "failed" in compare(*cell([record(10, 5), record(ok=False)], 1.0), *base)["speedup_note"]
    assert "different" in compare(*cell([record(10, 5)], 1.0), *base)["speedup_note"]
