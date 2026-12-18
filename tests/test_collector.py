import asyncio
import contextlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import collector
from stats import ClusterStats, SparkUnitStats


class VllmMetricsTests(unittest.TestCase):
    def test_generation_tokens_counter_is_parsed(self):
        stats = collector._parse_engine_metrics('vllm:generation_tokens{model_name="a"} 123.0\n')

        self.assertEqual(stats.generation_tokens_total, 123.0)

    def test_generation_tokens_counter_sums_multiple_series(self):
        stats = collector._parse_engine_metrics(
            'vllm:generation_tokens{model_name="a"} 100.0\n'
            'vllm:generation_tokens{model_name="b"} 23.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 123.0)

    def test_request_generation_tokens_sum_is_fallback(self):
        stats = collector._parse_engine_metrics(
            'vllm:request_generation_tokens_sum{model_name="a"} 456.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 456.0)
        self.assertTrue(stats.model_hosted)

    def test_zero_request_generation_tokens_fallback_marks_model_hosted(self):
        stats = collector._parse_engine_metrics(
            'vllm:request_generation_tokens_sum{model_name="a"} 0.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 0.0)
        self.assertTrue(stats.model_hosted)

    def test_generation_tokens_counter_is_preferred_over_fallback(self):
        stats = collector._parse_engine_metrics(
            'vllm:generation_tokens{model_name="a"} 123.0\n'
            'vllm:request_generation_tokens_sum{model_name="a"} 456.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 123.0)

    def test_zero_generation_tokens_counter_is_preferred_over_fallback(self):
        stats = collector._parse_engine_metrics(
            'vllm:generation_tokens{model_name="a"} 0.0\n'
            'vllm:request_generation_tokens_sum{model_name="a"} 456.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 0.0)

    def test_model_hosted_set_by_vllm_metrics_parser(self):
        stats = collector._parse_engine_metrics('vllm:generation_tokens{model_name="a"} 123.0\n')

        self.assertTrue(stats.model_hosted)

    def test_model_hosted_false_when_metrics_empty(self):
        stats = collector._parse_engine_metrics("")

        self.assertFalse(stats.model_hosted)

    def test_kv_cache_usage_perc_is_parsed(self):
        stats = collector._parse_engine_metrics('vllm:kv_cache_usage_perc{model_name="a"} 0.45\n')

        self.assertAlmostEqual(stats.kv_cache_pct, 45.0)

    def test_kv_cache_config_parses_blocks_and_block_size(self):
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="1234"} 1.0\n'
        )

        self.assertEqual(stats.kv_total_blocks, 1234)
        self.assertEqual(stats.kv_block_size, 16)
        self.assertEqual(stats.kv_total_tokens, 1234 * 16)

    def test_kv_cache_derives_block_and_token_counts_from_usage(self):
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="10000"} 1.0\n'
            'vllm:kv_cache_usage_perc{model_name="a"} 0.32\n'
        )

        self.assertAlmostEqual(stats.kv_cache_pct, 32.0)
        self.assertEqual(stats.kv_total_blocks, 10000)
        # usage_pct accounts for null block; derive free blocks from total * (1-usage)
        self.assertEqual(stats.kv_cache_free_blocks, int(10000 * (1 - 0.32)))
        self.assertEqual(stats.kv_total_tokens, 10000 * 16)
        self.assertEqual(stats.kv_cache_used_tokens, int(10000 * 16 * 0.32))

    def test_kv_cache_no_token_derivation_without_block_size(self):
        stats = collector._parse_engine_metrics('vllm:kv_cache_usage_perc{model_name="a"} 0.5\n')

        self.assertAlmostEqual(stats.kv_cache_pct, 50.0)
        self.assertEqual(stats.kv_total_tokens, 0)
        self.assertEqual(stats.kv_cache_used_tokens, 0)

    def test_kv_cache_size_tokens_is_authoritative(self):
        # MLA packs several tokens per block: prefer kv_cache_size_tokens over
        # num_gpu_blocks * block_size.
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="4",num_gpu_blocks="16677",'
            'kv_cache_size_tokens="1489151"} 1.0\n'
            'vllm:kv_cache_usage_perc{model_name="a"} 0.5\n'
        )

        self.assertEqual(stats.kv_total_tokens, 1489151)
        self.assertEqual(stats.kv_cache_used_tokens, int(1489151 * 0.5))

    def test_prefix_cache_counters_are_parsed(self):
        stats = collector._parse_engine_metrics(
            'vllm:prefix_cache_hits_total{model_name="a"} 700.0\n'
            'vllm:prefix_cache_queries_total{model_name="a"} 1000.0\n'
        )

        self.assertEqual(stats.prefix_hits_total, 700.0)
        self.assertEqual(stats.prefix_queries_total, 1000.0)

    def test_prefix_created_series_do_not_pollute_counters(self):
        stats = collector._parse_engine_metrics(
            'vllm:prefix_cache_hits_created{model_name="a"} 1.7e9\n'
            'vllm:external_prefix_cache_hits_total{model_name="a"} 5.0\n'
        )

        self.assertEqual(stats.prefix_hits_total, 0.0)
        self.assertEqual(stats.prefix_queries_total, 0.0)

    def test_prefix_hit_rate_cumulative_then_windowed(self):
        collector._prev_prefix.clear()
        s = SparkUnitStats(model_hosted=True)
        s.prefix_hits_total, s.prefix_queries_total = 700.0, 1000.0
        collector._update_prefix_hit_rate(0, s)
        self.assertAlmostEqual(s.kv_prefix_hit_rate, 70.0)  # first poll: cumulative

        s2 = SparkUnitStats(model_hosted=True)
        s2.prefix_hits_total, s2.prefix_queries_total = 790.0, 1100.0
        collector._update_prefix_hit_rate(0, s2)
        self.assertAlmostEqual(s2.kv_prefix_hit_rate, 90.0)  # windowed: 90/100

        s3 = SparkUnitStats(model_hosted=True)
        s3.prefix_hits_total, s3.prefix_queries_total = 790.0, 1100.0
        collector._update_prefix_hit_rate(0, s3)  # idle window → cumulative fallback
        self.assertAlmostEqual(s3.kv_prefix_hit_rate, 790 / 1100 * 100)

    def test_prefix_hit_rate_survives_counter_reset(self):
        collector._prev_prefix.clear()
        s = SparkUnitStats(model_hosted=True)
        s.prefix_hits_total, s.prefix_queries_total = 700.0, 1000.0
        collector._update_prefix_hit_rate(0, s)
        # vLLM restarted: counters dropped → windowed skipped, cumulative used.
        s2 = SparkUnitStats(model_hosted=True)
        s2.prefix_hits_total, s2.prefix_queries_total = 8.0, 10.0
        collector._update_prefix_hit_rate(0, s2)
        self.assertAlmostEqual(s2.kv_prefix_hit_rate, 80.0)

    def test_prefix_hit_rate_unavailable_without_queries(self):
        collector._prev_prefix.clear()
        s = SparkUnitStats(model_hosted=True)
        collector._update_prefix_hit_rate(0, s)
        self.assertEqual(s.kv_prefix_hit_rate, -1.0)

    def test_ttft_histogram_estimates_p50_and_p95(self):
        """The UI renders a p50—p95 range (§7.5); the tail must separate from
        the typical when the histogram is bimodal."""

        text = (
            'vllm:time_to_first_token_seconds_bucket{model_name="a",le="0.5"} 0\n'
            'vllm:time_to_first_token_seconds_bucket{model_name="a",le="1"} 50\n'
            'vllm:time_to_first_token_seconds_bucket{model_name="a",le="20"} 100\n'
            'vllm:time_to_first_token_seconds_bucket{model_name="a",le="+Inf"} 100\n'
            'vllm:time_to_first_token_seconds_count{model_name="a"} 100\n'
        )

        stats = collector._parse_engine_metrics(text)

        # p50 lands in the fast population (~1s); p95 tracks the slow tail.
        self.assertAlmostEqual(stats.ttft_p50_ms, 1000.0, delta=100.0)
        self.assertAlmostEqual(stats.ttft_p95_ms, 18100.0, delta=200.0)
        self.assertGreater(stats.ttft_p95_ms, stats.ttft_p50_ms)

    def test_model_hosted_true_when_kv_blocks_exist(self):
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="5000"} 1.0\n'
        )

        self.assertTrue(stats.model_hosted)
        self.assertEqual(stats.kv_total_blocks, 5000)


class NonFiniteVllmMetricsTests(unittest.TestCase):
    """Non-finite vLLM metrics (NaN/Inf) must be dropped, never reach the UI.

    A NaN/Inf in the chart history crashes the Textual Sparkline renderer and
    exits the whole app, so the parser has to keep them out.
    """

    def test_nan_kv_usage_perc_is_ignored(self):
        stats = collector._parse_engine_metrics('vllm:kv_cache_usage_perc{model_name="a"} NaN\n')

        # Dropped, and left as the no-reading sentinel: an unusable sample is
        # not the same reading as an empty pool.
        self.assertEqual(stats.kv_cache_pct, -1.0)

    def test_overflowing_kv_usage_is_ignored(self):
        # 1e308 * 100 overflows to inf even though the raw value is finite.
        stats = collector._parse_engine_metrics('vllm:kv_cache_usage_perc{model_name="a"} 1e308\n')

        self.assertEqual(stats.kv_cache_pct, -1.0)

    def test_nan_kv_usage_does_not_derive_block_counts(self):
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="10000"} 1.0\n'
            'vllm:kv_cache_usage_perc{model_name="a"} NaN\n'
        )

        self.assertEqual(stats.kv_cache_pct, -1.0)
        self.assertEqual(stats.kv_cache_free_blocks, 0)
        self.assertEqual(stats.kv_cache_used_tokens, 0)
        self.assertEqual(stats.kv_total_tokens, 10000 * 16)

    def test_out_of_band_kv_usage_does_not_derive_block_counts(self):
        # A finite but out-of-contract sample must not leave the derived
        # figures claiming a known pool: free = total × (1 - usage) would read
        # as "every block free" — a confident empty pool — if the rejected
        # value leaked past the band.
        stats = collector._parse_engine_metrics(
            'vllm:cache_config_info{block_size="16",num_gpu_blocks="10000"} 1.0\n'
            'vllm:kv_cache_usage_perc{model_name="a"} 42\n'
        )

        self.assertEqual(stats.kv_cache_pct, -1.0)
        self.assertEqual(stats.kv_cache_free_blocks, 0)
        self.assertEqual(stats.kv_cache_used_tokens, 0)

    def test_inf_generation_tokens_are_ignored(self):
        stats = collector._parse_engine_metrics('vllm:generation_tokens{model_name="a"} +Inf\n')

        self.assertEqual(stats.generation_tokens_total, 0.0)
        self.assertFalse(stats.model_hosted)

    def test_finite_generation_tokens_survive_a_bad_series(self):
        stats = collector._parse_engine_metrics(
            'vllm:generation_tokens{model_name="a"} NaN\n'
            'vllm:generation_tokens{model_name="b"} 100.0\n'
        )

        self.assertEqual(stats.generation_tokens_total, 100.0)
        self.assertTrue(stats.model_hosted)

    def test_inf_requests_running_does_not_break_parse(self):
        stats = collector._parse_engine_metrics(
            'vllm:num_requests_running{model_name="a"} +Inf\n'
            'vllm:generation_tokens{model_name="b"} 5.0\n'
        )

        self.assertEqual(stats.requests_running, 0)
        self.assertTrue(stats.model_hosted)

    def test_inf_requests_waiting_does_not_break_parse(self):
        stats = collector._parse_engine_metrics(
            'vllm:num_requests_waiting{model_name="a"} +Inf\n'
            'vllm:generation_tokens{model_name="b"} 5.0\n'
        )

        self.assertEqual(stats.requests_waiting, 0)
        self.assertTrue(stats.model_hosted)

    def test_inf_request_generation_tokens_sum_is_ignored(self):
        stats = collector._parse_engine_metrics(
            'vllm:request_generation_tokens_sum{model_name="a"} +Inf\n'
        )

        self.assertEqual(stats.generation_tokens_total, 0.0)
        self.assertFalse(stats.model_hosted)

    def test_nan_prefix_counters_are_ignored(self):
        stats = collector._parse_engine_metrics(
            'vllm:prefix_cache_hits_total{model_name="a"} NaN\n'
            'vllm:prefix_cache_queries_total{model_name="a"} NaN\n'
        )

        self.assertEqual(stats.prefix_hits_total, 0.0)
        self.assertEqual(stats.prefix_queries_total, 0.0)

    def test_nan_prompt_tokens_are_ignored(self):
        stats = collector._parse_engine_metrics('vllm:prompt_tokens{model_name="a"} NaN\n')

        self.assertEqual(stats.prompt_tokens_total, 0.0)


class LabelConflationTests(unittest.TestCase):
    """Sibling Prometheus series (``*_created``, ``*_by_reason``,
    ``*_by_source``) and per-engine label sets must never bleed into the
    parent counter — exact-name matching is the whole defence."""

    def test_created_pseudo_counter_is_not_summed(self):
        # *_created values are Unix epoch timestamps; summing one into the
        # counter poisons the throughput delta with ~1/s wall-clock drift.
        stats = collector._parse_engine_metrics(
            'vllm:generation_tokens_total{engine="0",model_name="a"} 264348.0\n'
            'vllm:generation_tokens_created{engine="0",model_name="a"} 1788733924.32\n'
        )
        self.assertEqual(stats.generation_tokens_total, 264348.0)

    def test_prompt_tokens_use_local_compute_source_not_cache_hits(self):
        # prompt_tokens_total counts prefix-cache hits at admission alongside
        # real prefill; only the local_compute source is actual prefill work.
        stats = collector._parse_engine_metrics(
            'vllm:prompt_tokens_total{model_name="a"} 3.6e+07\n'
            'vllm:prompt_tokens_created{model_name="a"} 1.7887e+09\n'
            'vllm:prompt_tokens_by_source_total{model_name="a",source="local_compute"} 2.5e+06\n'
            'vllm:prompt_tokens_by_source_total{model_name="a",source="local_cache_hit"} 3.3e+07\n'
            'vllm:prompt_tokens_cached_total{model_name="a"} 3.3e+07\n'
        )
        self.assertEqual(stats.prompt_tokens_total, 2.5e6)
        # No source split (older vLLM): fall back to the total counter.
        fallback = collector._parse_engine_metrics(
            'vllm:prompt_tokens_total{model_name="a"} 3.6e+07\n'
        )
        self.assertEqual(fallback.prompt_tokens_total, 3.6e7)

    def test_waiting_by_reason_does_not_override_the_gauge(self):
        # The old prefix match let the last by_reason line overwrite the
        # real waiting count.
        stats = collector._parse_engine_metrics(
            'vllm:num_requests_waiting{model_name="a"} 5.0\n'
            'vllm:num_requests_waiting_by_reason{model_name="a",reason="capacity"} 3.0\n'
            'vllm:num_requests_waiting_by_reason{model_name="a",reason="deferred"} 0.0\n'
        )
        self.assertEqual(stats.requests_waiting, 5)

    def test_multi_engine_label_sets_are_summed(self):
        stats = collector._parse_engine_metrics(
            'vllm:num_requests_running{engine="0",model_name="a"} 2.0\n'
            'vllm:num_requests_running{engine="1",model_name="a"} 3.0\n'
            'vllm:generation_tokens_total{engine="0",model_name="a"} 100.0\n'
            'vllm:generation_tokens_total{engine="1",model_name="a"} 50.0\n'
        )
        self.assertEqual(stats.requests_running, 5)
        self.assertEqual(stats.generation_tokens_total, 150.0)

    def test_multi_engine_histograms_accumulate(self):
        # Engine 0 finishes ≤0.5s, engine 1 ≤1s: the merged p50 sits at the
        # boundary (0.5s); last-engine-wins would report 1.0s.
        stats = collector._parse_engine_metrics(
            'vllm:time_to_first_token_seconds_bucket{engine="0",le="0.5"} 5\n'
            'vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf"} 5\n'
            'vllm:time_to_first_token_seconds_count{engine="0"} 5\n'
            'vllm:time_to_first_token_seconds_bucket{engine="1",le="0.5"} 0\n'
            'vllm:time_to_first_token_seconds_bucket{engine="1",le="1"} 5\n'
            'vllm:time_to_first_token_seconds_bucket{engine="1",le="+Inf"} 5\n'
            'vllm:time_to_first_token_seconds_count{engine="1"} 5\n'
        )
        self.assertAlmostEqual(stats.ttft_p50_ms, 500.0)


class ShortModelNameTests(unittest.TestCase):
    def test_hf_cache_snapshot_path(self):
        self.assertEqual(
            collector._short_model_name(
                "/root/.cache/huggingface/hub/models--nvidia--Nemotron-3.5/snapshots/cc84af2"
            ),
            "Nemotron-3.5",
        )

    def test_org_model_path_takes_the_name(self):
        self.assertEqual(collector._short_model_name("Qwen/Qwen3.6-27B"), "Qwen3.6-27B")

    def test_bare_name_is_unchanged(self):
        self.assertEqual(collector._short_model_name("qwen3.8-flash-next"), "qwen3.8-flash-next")


def _patch_http(routes: dict[str, object]):
    """Patch ``collector.httpx.AsyncClient`` with a client that serves canned
    JSON keyed by request path; a path not in ``routes`` raises, as a real
    404 does. Returns (patcher, requested_urls)."""
    requested: list[str] = []

    class FakeResp:
        def __init__(self, payload: object):
            self._payload = payload

        def raise_for_status(self):
            if isinstance(self._payload, Exception):
                raise self._payload

        def json(self):
            return self._payload

        async def aiter_bytes(self):
            if isinstance(self._payload, Exception):
                return
            if isinstance(self._payload, str):
                yield self._payload.encode()
            else:
                yield json.dumps(self._payload).encode()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str):
            requested.append(url)
            for path, payload in routes.items():
                if url.endswith(path):
                    return FakeResp(payload)
            return FakeResp(RuntimeError(f"404 Not Found for url '{url}'"))

        @contextlib.asynccontextmanager
        async def stream(self, method: str, url: str):
            yield await self.get(url)

    return patch.object(collector.httpx, "AsyncClient", FakeClient), requested


class SglangMetricsTests(unittest.TestCase):
    """SGLang's ``--enable-metrics`` exposition is NOT the vLLM shape under a
    different namespace: only the token counters and the TTFT histogram
    match. Every semantic is read through the engine's own profile."""

    LABELS = (
        '{model_name="qwen3.6-27b",engine_type="unified",tp_rank="0",pp_rank="0",moe_ep_rank="0"}'
    )

    def _payload(self) -> str:
        lbl = self.LABELS
        return (
            "# HELP sglang:num_running_reqs The number of running requests.\n"
            "# TYPE sglang:num_running_reqs gauge\n"
            f"sglang:num_running_reqs{lbl} 2.0\n"
            f"sglang:num_queue_reqs{lbl} 1.0\n"
            f"sglang:token_usage{lbl} 0.45\n"
            f"sglang:num_used_tokens{lbl} 450000\n"
            f"sglang:max_total_num_tokens{lbl} 1000000\n"
            f"sglang:cache_hit_rate{lbl} 0.62\n"
            f"sglang:prompt_tokens_total{lbl} 4000\n"
            f"sglang:generation_tokens_total{lbl} 9000\n"
            f'sglang:time_to_first_token_seconds_bucket{lbl[:-1]},le="1.0"}} 10\n'
            f'sglang:time_to_first_token_seconds_bucket{lbl[:-1]},le="+Inf"}} 10\n'
            f"sglang:time_to_first_token_seconds_count{lbl} 10\n"
            f'sglang:inter_token_latency_seconds_bucket{lbl[:-1]},le="0.5"}} 10\n'
            f'sglang:inter_token_latency_seconds_bucket{lbl[:-1]},le="+Inf"}} 10\n'
            f"sglang:inter_token_latency_seconds_count{lbl} 10\n"
        )

    def test_sglang_payload_populates_every_semantic(self):
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual(s.model_source, "sglang")
        self.assertTrue(s.model_hosted)
        self.assertEqual((s.requests_running, s.requests_waiting), (2, 1))
        self.assertAlmostEqual(s.kv_cache_pct, 45.0)
        self.assertEqual(s.kv_total_tokens, 1_000_000)
        self.assertEqual(s.kv_cache_used_tokens, 450_000)
        self.assertAlmostEqual(s.kv_prefix_hit_rate, 62.0)
        self.assertAlmostEqual(s.itl_p50_ms, 250.0)
        self.assertAlmostEqual(s.ttft_p50_ms, 500.0)
        self.assertEqual(s.generation_tokens_total, 9000.0)
        self.assertEqual(s.prompt_tokens_total, 4000.0)
        # SGLang exposes no block concept at all.
        self.assertEqual(s.kv_total_blocks, 0)
        # A metrics-enabled SGLang poll has token counters to rate: this flag
        # is what tells its row apart from a load-only node's, and nothing
        # else pins it.
        self.assertTrue(s.model_metrics)

    def test_sglang_out_of_range_usage_gauge_is_rejected_not_scaled(self):
        # token_usage is a 0-1 fraction and the ×100 happens in the collector,
        # so a hostile or mis-scaled sample must be rejected rather than
        # clamped into a fake 4200% (or -50%) KV meter. The rejected fraction
        # does not leave the no-reading sentinel when the raw token gauges
        # state the pool honestly: the fill is then derived from
        # num_used_tokens / max_total_num_tokens (45%), the same source the
        # used count always came from.
        payload = self._payload()
        line = f"sglang:token_usage{self.LABELS} 0.45\n"
        for value in ("42", "-0.5", "1.0000001", "NaN", "+Inf", "garbage"):
            s = collector._parse_engine_metrics(
                payload.replace(line, f"sglang:token_usage{self.LABELS} {value}\n")
            )
            self.assertAlmostEqual(s.kv_cache_pct, 45.0, msg=value)
            # The used count comes from its own gauge, never from the fraction.
            self.assertEqual(s.kv_cache_used_tokens, 450_000, value)
        for value, expected in (("0.0", 0.0), ("1.0", 100.0)):
            s = collector._parse_engine_metrics(
                payload.replace(line, f"sglang:token_usage{self.LABELS} {value}\n")
            )
            self.assertAlmostEqual(s.kv_cache_pct, expected, msg=value)

    def test_sglang_prefix_rate_is_a_gauge_not_a_counter_pair(self):
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual(s.prefix_hits_total, 0.0)
        self.assertEqual(s.prefix_queries_total, 0.0)
        # The counter-only delta machinery must leave the gauge value alone.
        collector._prev_prefix.pop(77, None)
        collector._update_prefix_hit_rate(77, s)
        self.assertAlmostEqual(s.kv_prefix_hit_rate, 62.0)

    def test_sglang_out_of_range_prefix_gauge_leaves_the_sentinel(self):
        # cache_hit_rate is a 0-1 fraction. A hostile/never-valid sample must
        # not become "-200%" in the UI.
        for value in ("-2.0", "3.5", "NaN", "+Inf", "garbage"):
            s = collector._parse_engine_metrics(
                f'sglang:cache_hit_rate{{model_name="m"}} {value}\n'
            )
            self.assertEqual(s.kv_prefix_hit_rate, -1.0, value)
        s = collector._parse_engine_metrics('sglang:cache_hit_rate{model_name="m"} 1.0\n')
        self.assertEqual(s.kv_prefix_hit_rate, 100.0)

    def test_sglang_poisoned_gauge_sums_do_not_raise(self):
        # Two 1e308 gauges sum to inf, and int(inf) raises — which would
        # discard the node's whole metrics parse. Overflow degrades to 0.
        s = collector._parse_engine_metrics(
            'sglang:token_usage{a="1"} 0.5\n'
            'sglang:max_total_num_tokens{a="1"} 1e308\n'
            'sglang:max_total_num_tokens{a="2"} 1e308\n'
        )
        self.assertEqual(s.kv_total_tokens, 0)
        self.assertAlmostEqual(s.kv_cache_pct, 50.0)

        s = collector._parse_engine_metrics(
            'sglang:token_usage{a="1"} 0.5\n'
            'sglang:max_total_num_tokens{a="1"} 1000\n'
            'sglang:num_used_tokens{a="1"} 1e308\n'
            'sglang:num_used_tokens{a="2"} 1e308\n'
        )
        self.assertEqual(s.kv_cache_used_tokens, 0)
        self.assertEqual(s.kv_total_tokens, 1000)

    def test_sglang_token_usage_pairs_by_label_not_line_order(self):
        # The two families are listed in opposite rank order: pairing by line
        # order would weight each usage by the other rank's capacity.
        s = collector._parse_engine_metrics(
            'sglang:max_total_num_tokens{model_name="m",tp_rank="0",dp_rank="1"} 3000\n'
            'sglang:max_total_num_tokens{model_name="m",tp_rank="0",dp_rank="0"} 1000\n'
            'sglang:token_usage{model_name="m",tp_rank="0",dp_rank="0"} 0.2\n'
            'sglang:token_usage{model_name="m",tp_rank="0",dp_rank="1"} 0.6\n'
        )

        self.assertEqual(s.kv_total_tokens, 4000)
        self.assertAlmostEqual(s.kv_cache_pct, 50.0)  # (0.2·1000 + 0.6·3000)/4000

    def test_sglang_inter_token_latency_accepts_both_generations_of_name(self):
        modern = collector._parse_engine_metrics(
            'sglang:inter_token_latency_seconds_bucket{le="0.5"} 10\n'
            'sglang:inter_token_latency_seconds_bucket{le="+Inf"} 10\n'
            "sglang:inter_token_latency_seconds_count 10\n"
        )
        legacy = collector._parse_engine_metrics(
            'sglang:time_per_output_token_seconds_bucket{le="0.5"} 10\n'
            'sglang:time_per_output_token_seconds_bucket{le="+Inf"} 10\n'
            "sglang:time_per_output_token_seconds_count 10\n"
        )

        self.assertAlmostEqual(modern.itl_p50_ms, 250.0)
        self.assertAlmostEqual(legacy.itl_p50_ms, 250.0)

        # A transitional SGLang may expose BOTH names. The modern one leads
        # the ladder, so it must win: taking the last match or reversing the
        # order would report the legacy value here (250 vs 750 ms).
        both = collector._parse_engine_metrics(
            'sglang:inter_token_latency_seconds_bucket{le="0.5"} 10\n'
            'sglang:inter_token_latency_seconds_bucket{le="+Inf"} 10\n'
            "sglang:inter_token_latency_seconds_count 10\n"
            'sglang:time_per_output_token_seconds_bucket{le="1.5"} 10\n'
            'sglang:time_per_output_token_seconds_bucket{le="+Inf"} 10\n'
            "sglang:time_per_output_token_seconds_count 10\n"
        )
        self.assertAlmostEqual(both.itl_p50_ms, 250.0)

    def test_sglang_dead_metric_names_are_not_read_by_the_vllm_profile(self):
        # The false premise was "one parser, both namespaces". These are
        # SGLang's names; a vLLM payload must never be read through them, and
        # vice versa (their series would be silently dead, not shared).
        s = collector._parse_engine_metrics(
            "vllm:num_running_reqs 5\n"
            "vllm:num_queue_reqs 3\n"
            "vllm:token_usage 0.5\n"
            "vllm:max_total_num_tokens 100\n"
            "vllm:cache_hit_rate 0.9\n"
            # Positive control: the parse DID read this payload — otherwise
            # the sentinel/zero assertions below would also pass on an empty
            # stats object and would pin nothing.
            "vllm:generation_tokens_total 9000\n"
        )
        self.assertEqual(s.generation_tokens_total, 9000.0)
        self.assertEqual(s.requests_running, 0)
        self.assertEqual(s.requests_waiting, 0)
        # No vLLM usage series in the payload: unknown, so the sentinel (not
        # the dataclass default, which would read as a 0% pool).
        self.assertEqual(s.kv_cache_pct, -1.0)
        self.assertEqual(s.kv_total_tokens, 0)
        self.assertEqual(s.kv_prefix_hit_rate, -1.0)

    def test_sglang_capacity_is_summed_across_dp_ranks(self):
        s = collector._parse_engine_metrics(
            'sglang:max_total_num_tokens{model_name="m",dp_rank="0"} 1000\n'
            'sglang:max_total_num_tokens{model_name="m",dp_rank="1"} 3000\n'
        )
        self.assertEqual(s.kv_total_tokens, 4000)

    def test_sglang_capacity_collapses_ranks_of_one_replica(self):
        # max_total_num_tokens is published by EVERY rank (emit_metrics_constants
        # runs in each rank's __init__), and the ranks of a replica share one
        # pool — summing them would report TP/PP × the real capacity while the
        # stats-rank-only usage gauges stay at 1×.
        s = collector._parse_engine_metrics(
            'sglang:max_total_num_tokens{model_name="m",tp_rank="0",pp_rank="0"} 3200\n'
            'sglang:max_total_num_tokens{model_name="m",tp_rank="1",pp_rank="0"} 3200\n'
            'sglang:num_used_tokens{model_name="m",tp_rank="0",pp_rank="0"} 1600\n'
            'sglang:token_usage{model_name="m",tp_rank="0",pp_rank="0"} 0.5\n'
        )

        self.assertEqual(s.kv_total_tokens, 3200)
        self.assertEqual(s.kv_cache_used_tokens, 1600)
        self.assertAlmostEqual(s.kv_cache_pct, 50.0)

        # …but each DP replica owns its own pool: two replicas × two ranks
        # still sum to two pools, not four.
        s = collector._parse_engine_metrics(
            "".join(
                f'sglang:max_total_num_tokens{{model_name="m",tp_rank="{t}",dp_rank="{d}"}} 3200\n'
                for d in (0, 1)
                for t in (0, 1)
            )
            + "".join(
                f'sglang:num_used_tokens{{model_name="m",tp_rank="0",dp_rank="{d}"}} 1600\n'
                for d in (0, 1)
            )
            + "".join(
                f'sglang:token_usage{{model_name="m",tp_rank="0",dp_rank="{d}"}} 0.5\n'
                for d in (0, 1)
            )
        )

        self.assertEqual(s.kv_total_tokens, 6400)
        self.assertEqual(s.kv_cache_used_tokens, 3200)
        self.assertAlmostEqual(s.kv_cache_pct, 50.0)

    def test_sglang_used_tokens_survive_a_missing_usage_gauge(self):
        # num_used_tokens is the authoritative figure; it must not be gated on
        # token_usage being present in the same exposition.
        s = collector._parse_engine_metrics(
            'sglang:max_total_num_tokens{model_name="m"} 1000\n'
            'sglang:num_used_tokens{model_name="m"} 400\n'
        )

        self.assertEqual(s.kv_cache_used_tokens, 400)

    def test_sglang_used_tokens_collapse_replicas_like_capacity(self):
        # num_used_tokens is the same shared-pool figure the capacity gauge
        # is: when BOTH ranks of a replica report it, summing the ranks
        # would multiply the pool's fill by tp_size.
        s = collector._parse_engine_metrics(
            'sglang:max_total_num_tokens{model_name="m",tp_rank="0",pp_rank="0"} 3200\n'
            'sglang:max_total_num_tokens{model_name="m",tp_rank="1",pp_rank="0"} 3200\n'
            'sglang:num_used_tokens{model_name="m",tp_rank="0",pp_rank="0"} 1600\n'
            'sglang:num_used_tokens{model_name="m",tp_rank="1",pp_rank="0"} 1600\n'
            'sglang:token_usage{model_name="m",tp_rank="0",pp_rank="0"} 0.5\n'
        )

        self.assertEqual(s.kv_total_tokens, 3200)
        self.assertEqual(s.kv_cache_used_tokens, 1600)

    def test_hostile_vllm_cache_config_degrades_not_raises(self):
        # A 309-digit integer literal survives int() and then raises
        # OverflowError from float(); the parse must stay total (HEAD raised
        # here).
        huge = "1" + "0" * 308
        s = collector._parse_engine_metrics(
            f'vllm:cache_config_info{{engine="0",num_gpu_blocks="{huge}",block_size="16"}} 1\n'
            'vllm:kv_cache_usage_perc{engine="0"} 1e308\n'
            'vllm:kv_cache_usage_perc{engine="1"} -1e308\n'
        )
        self.assertEqual((s.kv_total_blocks, s.kv_total_tokens), (0, 0))
        # Both samples are outside the 0-1 contract: pairwise they would
        # average to a confident 0% pool, so they are rejected sample by
        # sample and the no-reading sentinel stands.
        self.assertEqual(s.kv_cache_pct, -1.0)


class TensorFoldMetricsTests(unittest.TestCase):
    """TensorFold's exposition is vLLM's metric names behind the
    ``tensorfold:`` namespace: every reading is repeated under both the
    engine's own alias and a vLLM-compatible name with identical values, so
    the profile reads only the vLLM names — an alias listed beside them
    would double every count."""

    def _payload(self) -> str:
        return (
            "tensorfold:requests_running 2\n"
            "tensorfold:requests_waiting 1\n"
            "tensorfold:num_requests_running 2\n"
            "tensorfold:num_requests_waiting 1\n"
            "tensorfold:prompt_tokens_total 4000\n"
            "tensorfold:generation_tokens_total 9000\n"
            'tensorfold:kv_cache_usage_ratio{pool="0"} 0.45\n'
            'tensorfold:kv_cache_usage_perc{stream="0"} 0.45\n'
            'tensorfold:time_to_first_token_seconds_bucket{le="1.0"} 10\n'
            'tensorfold:time_to_first_token_seconds_bucket{le="+Inf"} 10\n'
            "tensorfold:time_to_first_token_seconds_count 10\n"
        )

    def test_tensorfold_payload_populates_every_stated_semantic(self):
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual(s.model_source, "tensorfold")
        self.assertTrue(s.model_hosted)
        self.assertEqual((s.requests_running, s.requests_waiting), (2, 1))
        self.assertAlmostEqual(s.kv_cache_pct, 45.0)
        self.assertAlmostEqual(s.ttft_p50_ms, 500.0)
        self.assertEqual(s.generation_tokens_total, 9000.0)
        self.assertEqual(s.prompt_tokens_total, 4000.0)
        self.assertTrue(s.model_metrics)

    def test_tensorfold_aliases_are_never_summed_beside_the_vllm_names(self):
        # requests_running mirrors num_requests_running and
        # kv_cache_usage_ratio mirrors kv_cache_usage_perc; counting both
        # would report 4 running requests and a 90% pool.
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual((s.requests_running, s.requests_waiting), (2, 1))
        self.assertAlmostEqual(s.kv_cache_pct, 45.0)

    def test_tensorfold_unstated_semantics_keep_their_sentinels(self):
        # No block pool, no capacity gauge, no used-token count, no
        # prefix-cache series, no ITL histogram: unknown, not zero.
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual(s.kv_total_blocks, 0)
        self.assertEqual(s.kv_total_tokens, 0)
        self.assertEqual(s.kv_cache_used_tokens, 0)
        self.assertEqual(s.kv_prefix_hit_rate, -1.0)
        self.assertEqual(s.itl_p50_ms, 0.0)

    def test_tensorfold_usage_is_the_mean_of_its_streams(self):
        # Each stream's fraction is of its OWN context window: two
        # half-full streams are 50% occupancy, not a summed 100%.
        s = collector._parse_engine_metrics(
            'tensorfold:kv_cache_usage_perc{stream="0"} 0.5\n'
            'tensorfold:kv_cache_usage_perc{stream="1"} 0.5\n'
        )

        self.assertAlmostEqual(s.kv_cache_pct, 50.0)

    def test_tensorfold_out_of_range_usage_gauge_is_rejected_not_scaled(self):
        # kv_cache_usage_perc is a 0-1 fraction; a mis-scaled or hostile
        # sample must leave the no-reading sentinel, as on the other engines.
        s = collector._parse_engine_metrics('tensorfold:kv_cache_usage_perc{stream="0"} 42\n')

        self.assertEqual(s.kv_cache_pct, -1.0)

    def test_tensorfold_majority_wins_detection(self):
        mixed = (
            "vllm:generation_tokens_total 5.0\n"
            "tensorfold:generation_tokens_total 9.0\n"
            "tensorfold:num_requests_running 2.0\n"
        )
        s = collector._parse_engine_metrics(mixed)

        self.assertEqual(s.model_source, "tensorfold")
        self.assertEqual(s.generation_tokens_total, 9.0)
        self.assertEqual(s.requests_running, 2)

    def test_tensorfold_namespace_is_detected_on_its_own(self):
        self.assertEqual(collector.metrics_engine(self._payload()), "tensorfold")
        # A stray foreign sample must not flip a TensorFold-majority payload.
        self.assertEqual(
            collector.metrics_engine(self._payload() + "vllm:prompt_tokens_total 1\n"),
            "tensorfold",
        )


class RexlMetricsTests(unittest.TestCase):
    """REXL's exposition differs from every other engine twice over: the
    namespace is an underscored versioned prefix (``rexl3_``, not
    ``rexl3:``), and its KV pool is stated as two raw token gauges — capacity
    and used — with no 0-1 usage fraction at all. Every semantic is read
    through the engine's own profile; the fill percentage is derived."""

    def _payload(self) -> str:
        return (
            "# HELP rexl3_kv_pool_tokens Token capacity of the KV pool.\n"
            "# TYPE rexl3_kv_pool_tokens gauge\n"
            "rexl3_kv_pool_tokens 1179648\n"
            "# TYPE rexl3_kv_pool_tokens_used gauge\n"
            "rexl3_kv_pool_tokens_used 529536\n"
            "# TYPE rexl3_active_sequences gauge\n"
            "rexl3_active_sequences 2\n"
            "# TYPE rexl3_queue_depth gauge\n"
            "rexl3_queue_depth 1\n"
            "# TYPE rexl3_prompt_tokens_total counter\n"
            "rexl3_prompt_tokens_total 556443\n"
            "# TYPE rexl3_completion_tokens_total counter\n"
            "rexl3_completion_tokens_total 5361\n"
            "# TYPE rexl3_prefix_cache_hits_total counter\n"
            "rexl3_prefix_cache_hits_total 26\n"
            "# TYPE rexl3_prefix_cache_lookups_total counter\n"
            "rexl3_prefix_cache_lookups_total 31\n"
            "# TYPE rexl3_request_ttft_seconds histogram\n"
            'rexl3_request_ttft_seconds_bucket{le="0.512"} 4\n'
            'rexl3_request_ttft_seconds_bucket{le="1.024"} 8\n'
            'rexl3_request_ttft_seconds_bucket{le="2.048"} 16\n'
            'rexl3_request_ttft_seconds_bucket{le="+Inf"} 30\n'
            "rexl3_request_ttft_seconds_count 30\n"
            "# TYPE rexl3_token_batch_itl_seconds histogram\n"
            'rexl3_token_batch_itl_seconds_bucket{le="0.25"} 10\n'
            'rexl3_token_batch_itl_seconds_bucket{le="+Inf"} 20\n'
            "rexl3_token_batch_itl_seconds_count 20\n"
            "# TYPE rexl3_build_info gauge\n"
            'rexl3_build_info{version="0.1.0",commit="49cbd0461a71"} 1\n'
        )

    def test_rexl_payload_populates_every_stated_semantic(self):
        s = collector._parse_engine_metrics(self._payload())

        self.assertEqual(s.model_source, "rexl")
        self.assertTrue(s.model_hosted)
        self.assertEqual((s.requests_running, s.requests_waiting), (2, 1))
        # 529536 / 1179648 — derived from the two raw token gauges, not read
        # from any fraction series (REXL states none).
        self.assertAlmostEqual(s.kv_cache_pct, 529536 / 1179648 * 100)
        self.assertEqual(s.kv_total_tokens, 1_179_648)
        self.assertEqual(s.kv_cache_used_tokens, 529_536)
        self.assertAlmostEqual(s.ttft_p50_ms, 1920.0)
        self.assertAlmostEqual(s.itl_p50_ms, 250.0)
        self.assertEqual(s.generation_tokens_total, 5361.0)
        self.assertEqual(s.prompt_tokens_total, 556443.0)
        self.assertTrue(s.model_metrics)

    def test_rexl_prefix_hit_rate_is_derived_from_the_counter_pair(self):
        s = collector._parse_engine_metrics(self._payload())

        # 26 hits / 31 lookups: the parser stores the cumulative counters and
        # the poll-time delta machinery derives the rate (no rate gauge exists).
        collector._update_prefix_hit_rate(1, s)
        self.assertAlmostEqual(s.kv_prefix_hit_rate, 26 / 31 * 100)

    def test_rexl_live_prefill_work_and_prefilling_concurrency(self):
        # prompt_tokens_total counts full prompts at admission and stays
        # frozen during a long prefill; the live backend counter is the
        # prefill work. Running requests include both prefilling and decoding
        # sequences (disjoint gauges).
        payload = self._payload().replace(
            "rexl3_active_sequences 2\n",
            "rexl3_active_sequences 2\n"
            "rexl3_prefilling_sequences 1\n"
            "rexl3_prefill_tokens_processed_total 800000\n",
        )
        s = collector._parse_engine_metrics(payload)

        self.assertEqual(s.requests_running, 3)
        self.assertEqual(s.prompt_tokens_total, 800000.0)
        collector._update_prompt_throughput(1, s, 10.0)
        s.prompt_tokens_total = 801000.0
        collector._update_prompt_throughput(1, s, 11.0)
        self.assertEqual(s.prompt_throughput_tok_s, 1000.0)

    def test_rexl_zero_used_gauge_is_a_real_empty_pool_not_a_missing_reading(self):
        payload = self._payload().replace(
            "rexl3_kv_pool_tokens_used 529536", "rexl3_kv_pool_tokens_used 0"
        )

        s = collector._parse_engine_metrics(payload)

        self.assertAlmostEqual(s.kv_cache_pct, 0.0)
        self.assertEqual(s.kv_cache_used_tokens, 0)

    def test_rexl_used_gauge_absent_leaves_the_no_reading_sentinel(self):
        lines = [
            l for l in self._payload().splitlines() if not l.startswith("rexl3_kv_pool_tokens_used")
        ]

        s = collector._parse_engine_metrics("\n".join(lines))

        self.assertEqual(s.kv_cache_pct, -1.0)
        self.assertEqual(s.kv_cache_used_tokens, 0)

    def test_rexl_majority_wins_detection(self):
        # A stray vllm: sample must not flip the parse away from the rexl3
        # namespace that carries the actual evidence.
        text = self._payload() + "vllm:generation_tokens_total 1\n"

        self.assertEqual(collector.metrics_engine(text), "rexl")

    def test_rexl_dead_metric_names_are_not_read_by_the_vllm_profile(self):
        # The rexl3 namespace must never satisfy a vllm: lookup (the
        # underscore separator keeps the namespaces disjoint).
        self.assertEqual(collector.metrics_engine(self._payload()), "rexl")
        s = collector._parse_engine_metrics(self._payload())
        self.assertEqual(s.model_source, "rexl")


class EngineLoadTests(unittest.IsolatedAsyncioTestCase):
    """SGLang's load API is the only signal source when ``--enable-metrics``
    is off, so both its routes and every malformed-field path matter."""

    async def test_v1_loads_sums_dp_ranks_and_carries_kv(self):
        envelope = {
            "timestamp": "2026-09-12T00:00:00Z",
            "version": "0.5.0",
            "accelerator": "cuda",
            "num_accelerators": 2,
            "loads": [
                {
                    "dp_rank": 0,
                    "num_running_reqs": 3,
                    "num_waiting_reqs": 2,
                    "num_used_tokens": 100,
                    "max_total_num_tokens": 1000,
                    "token_usage": 0.1,
                    "cache_hit_rate": 0.5,
                },
                {
                    "dp_rank": 1,
                    "num_running_reqs": 1,
                    "num_waiting_reqs": 0,
                    "num_used_tokens": 300,
                    "max_total_num_tokens": 1000,
                    "token_usage": 0.3,
                    "cache_hit_rate": 0.7,
                },
            ],
        }
        patcher, requested = _patch_http({"/v1/loads": envelope})
        with patcher:
            load = await collector.fetch_engine_load("http://spark.test:8888")

        self.assertEqual(requested, ["http://spark.test:8888/v1/loads"])
        self.assertEqual((load.running, load.waiting), (4, 2))
        self.assertEqual((load.used_tokens, load.total_tokens), (400, 2000))
        self.assertAlmostEqual(load.kv_pct, 20.0)
        # The payload's cache_hit_rate is deliberately not carried: the same
        # producer writes it only under current_scheduler_metrics_enabled, so
        # on the metrics-disabled server this route exists for it is a
        # constant 0 — a schema field, not a reading. AC1 pins that at the
        # poll_unit seam, where it is observable.

    async def test_v1_loads_capacity_weights_the_stated_gauge(self):
        # Each rank states the fill of its OWN pool, so the aggregate is the
        # capacity-weighted mean of those gauges: a small pool must not weigh
        # as much as a large one, and a stated gauge is not recomputed from
        # the token counts (they answer a different question — what is
        # resident now, not how full the pool is).
        envelope = {
            "loads": [
                {
                    "num_running_reqs": 2,
                    "num_waiting_reqs": 1,
                    "num_used_tokens": 100,
                    "max_total_num_tokens": 1000,
                    "token_usage": 0.1,
                },
                {
                    "num_running_reqs": 1,
                    "num_waiting_reqs": 0,
                    "num_used_tokens": 200,
                    "max_total_num_tokens": 3000,
                    "token_usage": 0.2,
                },
            ]
        }
        patcher, _ = _patch_http({"/v1/loads": envelope})
        with patcher:
            load = await collector.fetch_engine_load("http://spark.test:8888")

        self.assertEqual((load.running, load.waiting), (3, 1))
        self.assertEqual((load.used_tokens, load.total_tokens), (300, 4000))
        self.assertAlmostEqual(load.kv_pct, 17.5)  # (0.1*1000 + 0.2*3000) / 4000

    async def test_v1_loads_derived_pct_is_banded(self):
        # ``used`` sums entries that stated a count while ``total`` only
        # accumulates stated capacities: a partial payload can push the
        # derived ratio far past the pool's 0-100 envelope, and that is not
        # a reading — it is the -1 sentinel.
        envelope = {
            "loads": [
                {"dp_rank": 0, "num_running_reqs": 1, "num_used_tokens": 500},
                {
                    "dp_rank": 1,
                    "num_running_reqs": 1,
                    "num_used_tokens": 10,
                    "max_total_num_tokens": 100,
                },
            ]
        }
        patcher, _ = _patch_http({"/v1/loads": envelope})
        with patcher:
            load = await collector.fetch_engine_load("http://spark.test:8888")

        self.assertEqual(load.used_tokens, 510)
        self.assertEqual(load.total_tokens, 100)
        self.assertEqual(load.kv_pct, -1.0)

    async def test_v1_loads_derived_pct_boundary_values_survive(self):
        for used, expect in ((0, 0.0), (100, 100.0)):
            envelope = {
                "loads": [
                    {
                        "dp_rank": 0,
                        "num_running_reqs": 1,
                        "num_used_tokens": used,
                        "max_total_num_tokens": 100,
                    }
                ]
            }
            patcher, _ = _patch_http({"/v1/loads": envelope})
            with patcher:
                load = await collector.fetch_engine_load("http://spark.test:8888")

            self.assertAlmostEqual(load.kv_pct, expect, msg=used)

    async def test_get_load_recovers_running_by_subtraction(self):
        # num_reqs is num_running_reqs + num_waiting_reqs — treating it as
        # running inflates the count by every waiting request.
        legacy = [
            {"dp_rank": 0, "num_reqs": 5, "num_waiting_reqs": 2},
            {"dp_rank": 1, "num_reqs": 9, "num_waiting_reqs": 4},
        ]
        patcher, requested = _patch_http({"/get_load": legacy})
        with patcher:
            load = await collector.fetch_engine_load("http://spark.test:8888")

        self.assertEqual(
            requested, ["http://spark.test:8888/v1/loads", "http://spark.test:8888/get_load"]
        )
        self.assertEqual((load.running, load.waiting), (8, 6))

    async def test_get_load_clamps_a_waiting_count_above_num_reqs(self):
        patcher, _ = _patch_http({"/get_load": [{"num_reqs": 1, "num_waiting_reqs": 4}]})
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertEqual((load.running, load.waiting), (0, 4))

    async def test_get_load_yields_used_tokens_but_no_capacity(self):
        # num_tokens is in-flight tokens, not the pool: upstream computes it
        # as used + queued, and the releases that serve this field report no
        # max_total_num_tokens at all. Deriving capacity from it made a
        # near-idle server read as a saturated pool (used == total).
        patcher, _ = _patch_http(
            {
                "/get_load": [
                    {
                        "num_reqs": 2,
                        "num_waiting_reqs": 0,
                        "num_tokens": 1000,
                        "num_pending_tokens": 700,
                    }
                ]
            }
        )
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertEqual((load.used_tokens, load.total_tokens), (300, 0))
        self.assertEqual(load.kv_pct, -1.0)

    async def test_get_load_without_pending_tokens_does_not_saturate(self):
        # The pre-/v1/loads shape serves num_tokens with no num_pending_tokens:
        # read as the pool, that made used == total — KV 100% on an idle node.
        # It is a bare used count.
        patcher, _ = _patch_http(
            {
                "/get_load": [
                    {"dp_rank": 0, "num_reqs": 3, "num_waiting_reqs": 1, "num_tokens": 4096}
                ]
            }
        )
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertEqual((load.running, load.waiting), (2, 1))
        self.assertEqual((load.used_tokens, load.total_tokens), (4096, 0))
        self.assertEqual(load.kv_pct, -1.0)

    async def test_foreign_endpoint_yields_none(self):
        patcher, _ = _patch_http(
            {"/v1/loads": {"detail": "Not Found"}, "/get_load": {"detail": "Not Found"}}
        )
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertIsNone(load)

    async def test_malformed_load_fields_degrade_not_raise(self):
        # a poll_unit that raises propagates out of poll_cluster, so a non-numeric
        # field (or JSON 1e999 -> inf) must degrade to 0, never escape.
        legacy = [
            {"num_reqs": {"a": 1}, "num_waiting_reqs": [2]},
            {"num_reqs": "3", "num_waiting_reqs": None},
            {"num_reqs": 4, "num_waiting_reqs": 1},
            {"num_reqs": 1e999, "num_waiting_reqs": 0},
        ]
        patcher, _ = _patch_http({"/get_load": legacy})
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertEqual((load.running, load.waiting), (6, 1))

    async def test_huge_integer_load_fields_degrade_not_raise(self):
        # A JSON integer literal with hundreds of digits is an exact Python
        # int: int() accepts it and every later float()/division raises
        # OverflowError, which would escape poll_unit and kill the tick.
        huge = int("9" * 309)
        envelope = {
            "loads": [
                {
                    "num_running_reqs": 1,
                    "num_waiting_reqs": 0,
                    "num_used_tokens": 5,
                    "max_total_num_tokens": huge,
                    "token_usage": 0.5,
                }
            ]
        }
        patcher, _ = _patch_http({"/v1/loads": envelope})
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")
        self.assertEqual((load.running, load.total_tokens), (1, 0))
        self.assertAlmostEqual(load.kv_pct, 50.0)  # falls back to the usage gauge

        patcher, _ = _patch_http(
            {"/get_load": [{"num_reqs": 3, "num_waiting_reqs": 1, "num_tokens": huge}]}
        )
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")
        self.assertEqual((load.running, load.waiting), (2, 1))
        self.assertEqual((load.used_tokens, load.total_tokens), (0, 0))

    async def test_out_of_range_load_gauges_are_rejected_not_scaled(self):
        # token_usage is a 0-1 fraction; rendering a broken 42 as "4200%" KV
        # is worse than leaving the honest fallback. cache_hit_rate is not
        # consumed from this route at all (EngineLoad), out-of-band or not.
        envelope = {
            "loads": [
                {
                    "num_running_reqs": 1,
                    "num_waiting_reqs": 0,
                    "num_used_tokens": 5,
                    "max_total_num_tokens": 100,
                    "token_usage": 42.0,
                    "cache_hit_rate": -1.0,
                }
            ]
        }
        patcher, _ = _patch_http({"/v1/loads": envelope})
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")
        self.assertAlmostEqual(load.kv_pct, 5.0)  # used/total, not 4200

    async def test_v1_loads_ignores_entries_without_load_fields(self):
        patcher, _ = _patch_http(
            {"/v1/loads": {"loads": ["garbage", {"dp_rank": 0}, {"num_running_reqs": "x"}]}}
        )
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertEqual((load.running, load.waiting), (0, 0))
        self.assertEqual(load.kv_pct, -1.0)

    async def test_v1_loads_without_a_single_load_field_is_not_the_protocol(self):
        # A dict envelope whose entries carry no load field at all is a
        # foreign/404-ish body: returning a zero load would mark the node
        # hosted with fabricated figures.
        patcher, _ = _patch_http({"/v1/loads": {"loads": ["garbage", {"dp_rank": 0}]}})
        with patcher:
            load = await collector.fetch_engine_load("http://x:1")

        self.assertIsNone(load)

    async def test_non_json_load_body_is_swallowed(self):
        # A proxy or port-forward can answer 200 with HTML on SGLang's route;
        # resp.json() raising must not escape into poll_unit.
        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                raise ValueError("Expecting value: line 1 column 1 (char 0)")

            async def aiter_bytes(self):
                yield b"not json"

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url):
                return FakeResp()

            @contextlib.asynccontextmanager
            async def stream(self, method: str, url: str):
                yield await self.get(url)

        with patch.object(collector.httpx, "AsyncClient", FakeClient):
            load = await collector.fetch_engine_load("http://x:1")

        self.assertIsNone(load)


class SglangPollUnitTests(unittest.IsolatedAsyncioTestCase):
    """A metrics-disabled SGLang node must still render concurrency AND KV —
    the load API carries both — instead of a row of zeros."""

    UNITS = {
        9: {
            "label": "spark-sg",
            "ssh_target": "tester@spark.test",
            "vllm_url": "http://spark.test:8888",
            "worker": False,
            "engine": None,
        }
    }

    async def _poll(self, load, units=None):
        async def metrics_404(url):
            raise RuntimeError("404 Not Found for url 'http://spark.test:8888/metrics'")

        collector._model_names.clear()
        collector._model_names[9] = "Nemotron-3.5"
        probe = AsyncMock(return_value=load)
        with patch.object(collector, "SPARK_UNITS", units or self.UNITS):
            with patch.object(collector, "_fetch_metrics", metrics_404):
                with patch.object(collector, "_fetch_telemetry", AsyncMock(return_value={})):
                    with patch.object(collector, "fetch_engine_load", probe):
                        return await collector.poll_unit(9), probe

    async def _poll_http(self, routes, units=None):
        """Poll with the REAL load parser behind a canned HTTP client, so the
        path from a raw ``/v1/loads`` body to the published sentinel is
        exercised rather than a hand-built ``EngineLoad``."""

        async def metrics_404(url):
            raise RuntimeError("404 Not Found for url 'http://spark.test:8888/metrics'")

        collector._model_names.clear()
        collector._model_names[9] = "Nemotron-3.5"
        patcher, requested = _patch_http(routes)
        with patcher:
            with patch.object(collector, "SPARK_UNITS", units or self.UNITS):
                with patch.object(collector, "_fetch_metrics", metrics_404):
                    with patch.object(collector, "_fetch_telemetry", AsyncMock(return_value={})):
                        return await collector.poll_unit(9), requested

    async def test_stated_cache_hit_rate_is_never_published(self):
        # The load API does carry cache_hit_rate, but the metrics reporter
        # writes it only inside `if self.current_scheduler_metrics_enabled:`
        # — on the metrics-disabled server that makes this route the only
        # signal source it is structurally constant 0. A stated fraction is
        # not a reading of this endpoint either, so nothing may reach the
        # cache row: the unit keeps the unknown sentinel and the cluster
        # aggregate stays unknown with it.
        envelope = {
            "loads": [
                {
                    "num_running_reqs": 2,
                    "num_waiting_reqs": 1,
                    "num_used_tokens": 450_000,
                    "max_total_num_tokens": 1_000_000,
                    "token_usage": 0.45,
                    "cache_hit_rate": 0.6,
                }
            ]
        }
        stats, requested = await self._poll_http({"/v1/loads": envelope})

        self.assertEqual(requested, ["http://spark.test:8888/v1/loads"])
        self.assertTrue(stats.model_hosted)
        self.assertEqual(stats.model_source, "sglang")
        self.assertFalse(stats.model_metrics)
        self.assertEqual((stats.requests_running, stats.requests_waiting), (2, 1))
        self.assertAlmostEqual(stats.kv_cache_pct, 45.0)
        self.assertEqual(stats.kv_cache_used_tokens, 450_000)
        self.assertEqual(stats.kv_prefix_hit_rate, -1.0)
        self.assertEqual(ClusterStats(units=[stats]).kv_prefix_hit_rate, -1.0)

    async def test_load_fallback_fills_concurrency_and_kv(self):
        stats, probe = await self._poll(
            collector.EngineLoad(
                running=2,
                waiting=1,
                used_tokens=450_000,
                total_tokens=1_000_000,
                kv_pct=45.0,
            )
        )

        probe.assert_awaited_once_with("http://spark.test:8888")
        self.assertTrue(stats.model_hosted)
        self.assertEqual(stats.model_source, "sglang")
        self.assertFalse(stats.model_metrics)
        self.assertEqual((stats.requests_running, stats.requests_waiting), (2, 1))
        self.assertEqual(stats.kv_total_tokens, 1_000_000)
        self.assertEqual(stats.kv_cache_used_tokens, 450_000)
        self.assertAlmostEqual(stats.kv_cache_pct, 45.0)
        # The load snapshot states no prefix rate this endpoint actually
        # measured (EngineLoad), so the unit keeps the unknown sentinel and
        # the cache row paints "—" rather than a manufactured "hit 0%".
        self.assertEqual(stats.kv_prefix_hit_rate, -1.0)
        self.assertEqual(stats.model_name, "Nemotron-3.5")
        # A healthy load-API fallback reports no metrics error at all.
        self.assertNotIn("metrics:", stats.error)

    async def test_load_fallback_fabricates_no_throughput(self):
        # The load API carries no token counters: a tok/s figure here would be
        # invented, and poll_cluster's delta machinery would publish it.
        stats, _ = await self._poll(
            collector.EngineLoad(running=2, waiting=1, used_tokens=450_000, total_tokens=1_000_000)
        )

        self.assertFalse(stats.model_metrics)
        self.assertEqual(stats.throughput_tok_s, 0.0)
        self.assertEqual(stats.prompt_throughput_tok_s, 0.0)
        self.assertEqual(stats.generation_tokens_total, 0.0)
        self.assertEqual(stats.prompt_tokens_total, 0.0)

    async def test_load_without_capacity_sets_no_kv_denominator(self):
        # /get_load reports used tokens and no capacity: the used count must
        # land (it is real) while capacity stays absent rather than being
        # invented from the token count. The percentage is a reading of its
        # own — /v1/loads states token_usage, and a fraction needs no
        # denominator — so a stated one survives; only a route that states
        # none leaves the sentinel.
        stats, _ = await self._poll(
            collector.EngineLoad(
                running=2,
                waiting=1,
                used_tokens=5,
                total_tokens=0,
                kv_pct=50.0,
            )
        )

        self.assertEqual(stats.kv_cache_used_tokens, 5)
        self.assertEqual(stats.kv_total_tokens, 0)
        self.assertEqual(stats.kv_cache_pct, 50.0)
        self.assertEqual(stats.kv_prefix_hit_rate, -1.0)

    async def test_load_without_a_percentage_keeps_the_sentinel(self):
        # /get_load states neither capacity nor a fill: the dataclass default
        # (0.0) would reach the pane as a confidently empty pool, so the
        # unknown has to arrive as the sentinel the UI paints as "—".
        stats, _ = await self._poll(collector.EngineLoad(running=2, waiting=1, used_tokens=4096))

        self.assertEqual(stats.kv_cache_used_tokens, 4096)
        self.assertEqual(stats.kv_total_tokens, 0)
        self.assertEqual(stats.kv_cache_pct, -1.0)

    async def test_declared_vllm_node_never_probes_the_load_api(self):
        units = {9: {**self.UNITS[9], "engine": "vllm"}}
        stats, probe = await self._poll(None, units)

        probe.assert_not_awaited()
        self.assertFalse(stats.model_hosted)
        self.assertIn("metrics:", stats.error)


class ClusterStatsKvAggregationTests(unittest.TestCase):
    """Tests for ClusterStats KV aggregation properties."""

    def setUp(self):
        from stats import ClusterStats

        self.ClusterStats = ClusterStats

    def test_hosted_units_returns_model_hosted_units_only(self):
        s1 = SparkUnitStats(label="Spark-0", model_hosted=True)
        s2 = SparkUnitStats(label="Spark-1", model_hosted=False)
        cs = self.ClusterStats(units=[s1, s2])

        hosted = cs.hosted_units
        self.assertEqual(len(hosted), 1)
        self.assertEqual(hosted[0].label, "Spark-0")

    def test_total_kv_capacity_is_from_first_hosted_unit(self):
        s1 = SparkUnitStats(label="Spark-0", model_hosted=True, kv_total_tokens=100000)
        s2 = SparkUnitStats(label="Spark-1", model_hosted=True, kv_total_tokens=200000)
        cs = self.ClusterStats(units=[s1, s2])

        self.assertEqual(cs.total_kv_capacity_tokens, 100000)

    def test_kv_aggregates_without_hosted_units(self):
        s = SparkUnitStats(label="Spark-0", model_hosted=False)
        cs = self.ClusterStats(units=[s])

        self.assertEqual(cs.total_kv_capacity_tokens, 0)
        # No hosted unit states a used figure: unknown, not a confident
        # empty count.
        self.assertEqual(cs.total_kv_used_tokens, -1)
        # Nothing hosted is no reading, not an empty pool.
        self.assertEqual(cs.kv_cache_pct, -1.0)
        self.assertEqual(cs.kv_prefix_hit_rate, -1.0)
        self.assertEqual(cs.total_kv_blocks, 0)

    def test_kv_cache_pct_aggregates_from_hosted(self):
        s1 = SparkUnitStats(label="Spark-0", model_hosted=True, kv_cache_pct=42.0)
        cs = self.ClusterStats(units=[s1])

        self.assertAlmostEqual(cs.kv_cache_pct, 42.0)

    def test_kv_prefers_first_hosted_unit_with_a_reading(self):
        """Mixed cluster: the first hosted unit is a load-only SGLang
        endpoint (no KV reading anywhere), the second is a vLLM node with a
        real pool. The cluster must surface the real reading, not the first
        unit's sentinels — hidden KV is the same wrong-render class as a
        fabricated one."""
        load_only = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            model_metrics=False,
            kv_cache_pct=-1.0,
            kv_total_tokens=0,
            kv_total_blocks=0,
            kv_prefix_hit_rate=-1.0,
        )
        vllm = SparkUnitStats(
            label="Spark-1",
            model_hosted=True,
            kv_cache_pct=45.0,
            kv_total_tokens=1000,
            kv_cache_used_tokens=450,
            kv_total_blocks=100,
            kv_prefix_hit_rate=60.0,
        )
        cs = self.ClusterStats(units=[load_only, vllm])

        self.assertEqual(cs.kv_cache_pct, 45.0)
        self.assertEqual(cs.total_kv_capacity_tokens, 1000)
        self.assertEqual(cs.total_kv_used_tokens, 450)
        self.assertEqual(cs.kv_prefix_hit_rate, 60.0)
        self.assertEqual(cs.total_kv_blocks, 100)

    def test_kv_scan_is_ordered_first_reading_wins(self):
        """The scan is in hosted order and stops at the first qualifying
        unit: a second unit with DIFFERENT readings must never displace the
        first, for every property (a fixture whose later unit is load-only
        could not tell first-wins from last-wins)."""
        first = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            kv_cache_pct=45.0,
            kv_total_tokens=1000,
            kv_cache_used_tokens=450,
            kv_total_blocks=100,
            kv_prefix_hit_rate=60.0,
        )
        second = SparkUnitStats(
            label="Spark-1",
            model_hosted=True,
            kv_cache_pct=80.0,
            kv_total_tokens=2000,
            kv_cache_used_tokens=1600,
            kv_total_blocks=200,
            kv_prefix_hit_rate=90.0,
        )
        cs = self.ClusterStats(units=[first, second])

        self.assertEqual(cs.kv_cache_pct, 45.0)
        self.assertEqual(cs.total_kv_capacity_tokens, 1000)
        self.assertEqual(cs.total_kv_used_tokens, 450)
        self.assertEqual(cs.kv_prefix_hit_rate, 60.0)
        self.assertEqual(cs.total_kv_blocks, 100)

    def test_kv_all_unknown_cluster_stays_sentinel(self):
        """Every hosted unit load-only: the cluster answers in sentinels —
        no reading, not an empty pool."""
        load_only = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            model_metrics=False,
            kv_cache_pct=-1.0,
            kv_total_tokens=0,
            kv_total_blocks=0,
            kv_prefix_hit_rate=-1.0,
        )
        cs = self.ClusterStats(units=[load_only])

        self.assertEqual(cs.kv_cache_pct, -1.0)
        self.assertEqual(cs.total_kv_capacity_tokens, 0)
        self.assertEqual(cs.total_kv_used_tokens, -1)
        self.assertEqual(cs.kv_prefix_hit_rate, -1.0)
        self.assertEqual(cs.total_kv_blocks, 0)

    def test_kv_used_surfaces_standalone_when_no_unit_states_a_pool(self):
        """A /get_load-shaped unit states used tokens but no capacity. With
        no pool anywhere in the cluster that used count is a genuine
        standalone measurement (the wide pane publishes it alone), so it
        surfaces; used pairs with capacity whenever a unit states one."""
        s = SparkUnitStats(
            label="Spark-0", model_hosted=True, kv_cache_used_tokens=500, kv_total_tokens=0
        )
        cs = self.ClusterStats(units=[s])

        self.assertEqual(cs.total_kv_used_tokens, 500)
        self.assertEqual(cs.total_kv_capacity_tokens, 0)

    def test_kv_used_is_unknown_when_pool_fill_was_rejected(self):
        """A pool whose usage gauge was rejected states capacity but no
        fill: its used count is the dataclass default 0, not an idle
        reading. Painting "0/3.8M tok" beside a kv% row that correctly
        reads "no reading" is the same unknown-as-zero class the pass
        fixes for the percentage."""
        s = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            kv_cache_pct=-1.0,
            kv_total_tokens=3_800_000,
            kv_cache_used_tokens=0,
        )
        cs = self.ClusterStats(units=[s])

        self.assertEqual(cs.total_kv_used_tokens, -1)
        self.assertEqual(cs.total_kv_capacity_tokens, 3_800_000)

    def test_kv_used_surfaces_for_a_genuine_idle_pool(self):
        """A pool with a known 0% fill genuinely states zero used tokens:
        the count is a reading, not the dataclass default."""
        s = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            kv_cache_pct=0.0,
            kv_total_tokens=1000,
            kv_cache_used_tokens=0,
        )
        cs = self.ClusterStats(units=[s])

        self.assertEqual(cs.total_kv_used_tokens, 0)

    def test_kv_standalone_used_yields_to_an_unknown_pool(self):
        """A pool-stating unit with a rejected fill leaves the cluster's
        used count unknown; another unit's capacityless used count
        describes a DIFFERENT pool and must not be paired with this
        denominator."""
        pooled = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            kv_cache_pct=-1.0,
            kv_total_tokens=1000,
            kv_cache_used_tokens=0,
        )
        standalone = SparkUnitStats(
            label="Spark-1",
            model_hosted=True,
            kv_cache_pct=-1.0,
            kv_total_tokens=0,
            kv_cache_used_tokens=500,
        )
        cs = self.ClusterStats(units=[pooled, standalone])

        self.assertEqual(cs.total_kv_used_tokens, -1)
        self.assertEqual(cs.total_kv_capacity_tokens, 1000)

    def test_kv_used_prefers_the_pooled_unit_over_a_standalone_used(self):
        """When one unit states a pool, its used count wins over another
        unit's capacityless used figure: the two would not describe the
        same pool."""
        standalone = SparkUnitStats(
            label="Spark-0",
            model_hosted=True,
            model_metrics=False,
            kv_cache_used_tokens=500,
            kv_total_tokens=0,
            kv_cache_pct=-1.0,
            kv_prefix_hit_rate=-1.0,
        )
        pooled = SparkUnitStats(
            label="Spark-1",
            model_hosted=True,
            kv_cache_pct=45.0,
            kv_total_tokens=1000,
            kv_cache_used_tokens=450,
            kv_prefix_hit_rate=60.0,
        )
        cs = self.ClusterStats(units=[standalone, pooled])

        self.assertEqual(cs.total_kv_used_tokens, 450)
        self.assertEqual(cs.total_kv_capacity_tokens, 1000)

    def test_kv_cache_pct_default_is_the_no_reading_sentinel(self):
        """The dataclass default is the sentinel, never a confident 0% pool:
        a unit that becomes hosted without a collector write renders as no
        reading, like ``kv_prefix_hit_rate`` beside it."""
        self.assertEqual(SparkUnitStats().kv_cache_pct, -1.0)


class PollUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_hardware_fetch_starts_before_vllm_finishes(self):
        metrics_started = asyncio.Event()
        release_metrics = asyncio.Event()
        telemetry_started = asyncio.Event()

        async def fetch_metrics(vllm_url):
            metrics_started.set()
            await release_metrics.wait()
            return ""

        async def fetch_telemetry(ssh_target):
            telemetry_started.set()
            return {}

        metrics_mock = AsyncMock(side_effect=fetch_metrics)
        telemetry_mock = AsyncMock(side_effect=fetch_telemetry)
        units = {
            7: {
                "label": "test-node",
                "ssh_target": "tester@spark.test",
                "vllm_url": "http://spark.test:8000",
                "worker": True,
            }
        }
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", metrics_mock):
                with patch.object(collector, "_fetch_telemetry", telemetry_mock):
                    poll_task = asyncio.create_task(collector.poll_unit(7))
                    try:
                        await metrics_started.wait()
                        await asyncio.sleep(0)
                        self.assertTrue(telemetry_started.is_set())
                    finally:
                        release_metrics.set()
                        await poll_task

        metrics_mock.assert_awaited_once_with("http://spark.test:8000")
        telemetry_mock.assert_awaited_once_with("tester@spark.test")

    async def test_worker_probe_does_not_repeat_model_name_discovery(self):
        units = {
            7: {
                "label": "test-node",
                "ssh_target": "tester@spark.test",
                "vllm_url": "http://spark.test:8000",
                "worker": True,
            }
        }
        metrics_mock = AsyncMock(
            return_value='vllm:request_generation_tokens_sum{model_name="a"} 0.0\n'
        )
        telemetry_mock = AsyncMock(return_value={})
        collector._model_names.clear()

        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", metrics_mock):
                with patch.object(collector, "_fetch_telemetry", telemetry_mock):
                    with patch.object(collector.httpx, "AsyncClient") as http_client:
                        stats = await collector.poll_unit(7)

        self.assertTrue(stats.model_hosted)
        metrics_mock.assert_awaited_once_with("http://spark.test:8000")
        http_client.assert_not_called()

    async def test_endpoint_less_unit_polls_hardware_only(self):
        units = {
            7: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
            }
        }
        metrics_mock = AsyncMock()
        load_mock = AsyncMock()
        stack_mock = AsyncMock()
        telemetry_mock = AsyncMock(return_value={"gpu_output": _gpu_line(2190)})
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", metrics_mock):
                with patch.object(collector, "fetch_engine_load", load_mock):
                    with patch.object(collector, "_fetch_stack_log", stack_mock):
                        with patch.object(collector, "_fetch_telemetry", telemetry_mock):
                            stats = await collector.poll_unit(7)

        self.assertTrue(stats.online)
        self.assertFalse(stats.model_hosted)
        self.assertEqual(stats.engine_endpoint, "")
        self.assertEqual(stats.error, "")  # a missing endpoint is not a poll error
        metrics_mock.assert_not_awaited()
        load_mock.assert_not_awaited()
        stack_mock.assert_not_awaited()
        telemetry_mock.assert_awaited_once_with("tester@spark.test")

    async def test_explicit_log_without_endpoint_is_still_read(self):
        units = {
            7: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
                "log": "/var/log/engine.log",
            }
        }
        stack_mock = AsyncMock(return_value=(60 * GIB, 20 * GIB, GIB))
        telemetry = {"gpu_output": _gpu_line(2190), "thrash_output": _thrash_output()}
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", AsyncMock()) as metrics_mock:
                with patch.object(collector, "fetch_engine_load", AsyncMock()) as load_mock:
                    with patch.object(collector, "_fetch_stack_log", stack_mock):
                        with patch.object(
                            collector, "_fetch_telemetry", AsyncMock(return_value=telemetry)
                        ):
                            stats = await collector.poll_unit(7)

        self.assertTrue(stats.online)
        self.assertEqual(stats.engine_endpoint, "")
        self.assertEqual(
            (stats.mem_weights_bytes, stats.mem_kv_pool_bytes, stats.mem_graphs_bytes),
            (60 * GIB, 20 * GIB, GIB),
        )
        stack_mock.assert_awaited_once_with("tester@spark.test", "/var/log/engine.log", 0)
        metrics_mock.assert_not_awaited()
        load_mock.assert_not_awaited()

    async def test_configured_url_sets_the_endpoint_identity(self):
        units = {
            7: {
                "label": "head",
                "ssh_target": "tester@spark.test",
                "vllm_url": "http://spark.test:8000",
                "worker": False,
            }
        }
        metrics_mock = AsyncMock(return_value="vllm:generation_tokens_total 100\n")
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", metrics_mock):
                with patch.object(collector, "_fetch_stack_log", AsyncMock(return_value=(0, 0, 0))):
                    with patch.object(collector, "_fetch_telemetry", AsyncMock(return_value={})):
                        stats = await collector.poll_unit(7)

        self.assertTrue(stats.model_hosted)
        self.assertEqual(stats.engine_endpoint, "http://spark.test:8000")

    async def test_init_model_names_skips_a_hardware_only_unit(self):
        units = {
            7: {
                "label": "head",
                "ssh_target": "tester@spark.test",
                "vllm_url": "http://spark.test:8000",
                "worker": False,
            },
            8: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
            },
        }
        fetch = AsyncMock(return_value="Qwen3.6-27B")
        collector._model_names.clear()
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_model_name", fetch):
                await collector._init_model_names()

        fetch.assert_awaited_once()
        self.assertEqual(collector._model_names, {7: "Qwen3.6-27B"})

    async def test_refresh_model_name_skips_a_hardware_only_unit(self):
        units = {
            7: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
            }
        }
        fetch = AsyncMock()
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector.config, "SIMULATION_NODES", None):
                with patch.object(collector, "_fetch_model_name", fetch):
                    stored = await collector.refresh_unit_model_name(7, 0)

        self.assertFalse(stored)
        fetch.assert_not_awaited()

    async def test_log_off_without_endpoint_reads_nothing(self):
        units = {
            7: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
                "log": "off",
            }
        }
        stack_mock = AsyncMock()
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", AsyncMock()):
                with patch.object(collector, "fetch_engine_load", AsyncMock()):
                    with patch.object(collector, "_fetch_stack_log", stack_mock):
                        with patch.object(
                            collector,
                            "_fetch_telemetry",
                            AsyncMock(return_value={"gpu_output": _gpu_line(2190)}),
                        ):
                            stats = await collector.poll_unit(7)

        self.assertTrue(stats.online)
        stack_mock.assert_not_awaited()

    async def test_store_model_name_skips_a_hardware_only_unit(self):
        units = {
            7: {
                "label": "worker",
                "ssh_target": "tester@spark.test",
                "vllm_url": None,
                "worker": True,
            }
        }
        fetch = AsyncMock()
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_model_name", fetch):
                stored = await collector._store_model_name(object(), 7, 0)

        self.assertFalse(stored)
        fetch.assert_not_awaited()


class ThroughputTests(unittest.TestCase):
    def setUp(self):
        collector._prev_tokens.clear()

    def tearDown(self):
        collector._prev_tokens.clear()

    def test_throughput_uses_token_delta_over_time(self):
        first = SparkUnitStats(model_hosted=True, generation_tokens_total=100.0)
        second = SparkUnitStats(model_hosted=True, generation_tokens_total=160.0)

        collector._update_throughput(1, first, 10.0)
        collector._update_throughput(1, second, 12.0)

        self.assertEqual(second.throughput_tok_s, 30.0)

    def test_counter_reset_does_not_emit_negative_throughput(self):
        first = SparkUnitStats(model_hosted=True, generation_tokens_total=100.0)
        second = SparkUnitStats(model_hosted=True, generation_tokens_total=10.0)

        collector._update_throughput(1, first, 10.0)
        collector._update_throughput(1, second, 12.0)

        self.assertEqual(second.throughput_tok_s, 0.0)

    def test_throughput_zero_when_model_not_hosted(self):
        first = SparkUnitStats(model_hosted=False, generation_tokens_total=100.0)
        second = SparkUnitStats(model_hosted=False, generation_tokens_total=160.0)

        collector._update_throughput(1, first, 10.0)
        collector._update_throughput(1, second, 12.0)

        self.assertEqual(second.throughput_tok_s, 0.0)

    def test_not_hosted_prunes_prev_tokens(self):
        seeded = SparkUnitStats(model_hosted=True, generation_tokens_total=100.0)
        collector._update_throughput(99, seeded, 10.0)
        self.assertIn(99, collector._prev_tokens)

        unstaged = SparkUnitStats(model_hosted=False, generation_tokens_total=160.0)
        collector._update_throughput(99, unstaged, 12.0)

        self.assertNotIn(99, collector._prev_tokens)
        self.assertEqual(unstaged.throughput_tok_s, 0.0)

    def test_rate_overflow_drops_infinite_rate(self):
        # A huge-but-finite delta (5e307 tokens over a 1e-6 s window) overflows
        # to inf — it must not reach the charts.
        collector._prev_tokens[1] = (10.0 - 1e-6, 1e308)
        s = SparkUnitStats(model_hosted=True, generation_tokens_total=1.5e308)

        collector._update_throughput(1, s, 10.0)

        self.assertEqual(s.throughput_tok_s, 0.0)

    def test_prompt_rate_overflow_drops_infinite_rate(self):
        collector._prev_prompt_tokens[1] = (10.0 - 1e-6, 1e308)
        s = SparkUnitStats(model_hosted=True, prompt_tokens_total=1.5e308)

        collector._update_prompt_throughput(1, s, 10.0)

        self.assertEqual(s.prompt_throughput_tok_s, 0.0)


class MemoryThrashParseTests(unittest.TestCase):
    def test_parse_known_output(self):
        output = (
            "33554432 10737418 1048576 6145728 10485760 128849018\n"
            "1200 800 450 0 5 0 0 150000 118500 200 300\n"
            "0.05 2800000\n"
            "0.02 1200000\n"
        )
        result = collector._parse_memory_thrash_output(output)
        self.assertEqual(result["swap_total_kb"], 33554432)
        self.assertEqual(result["swap_used_kb"], 22817014)  # 33554432 - 10737418
        self.assertEqual(result["swap_cached_kb"], 1048576)
        self.assertEqual(result["mem_avail_kb"], 6145728)
        self.assertEqual(result["mem_free_kb"], 10485760)
        self.assertEqual(result["mem_total_kb"], 128849018)
        self.assertEqual(result["pswpin"], 1200)
        self.assertEqual(result["pswpout"], 800)
        self.assertEqual(result["pgmajfault"], 450)
        self.assertEqual(result["allocstall_dma"], 0)
        self.assertEqual(result["allocstall_normal"], 5)
        self.assertEqual(result["allocstall_movable"], 0)
        self.assertEqual(result["allocstall_device"], 0)
        self.assertEqual(result["pgscan_kswapd"], 150000)
        self.assertEqual(result["pgsteal_kswapd"], 118500)
        self.assertEqual(result["workingset_refault_anon"], 200)
        self.assertEqual(result["workingset_refault_file"], 300)
        self.assertEqual(result["psi_some_avg10"], 0.05)
        self.assertEqual(result["psi_some_total"], 2800000)
        self.assertEqual(result["psi_full_avg10"], 0.02)
        self.assertEqual(result["psi_full_total"], 1200000)

    def test_parse_without_optional_psi_lines(self):
        output = (
            "33554432 10737418 1048576 6145728 10485760 128849018\n"
            "1200 800 450 0 5 0 0 150000 118500 200 300\n"
        )

        result = collector._parse_memory_thrash_output(output)

        self.assertEqual(result["swap_total_kb"], 33554432)
        self.assertEqual(result["pswpin"], 1200)
        self.assertNotIn("psi_some_avg10", result)
        self.assertNotIn("psi_full_avg10", result)

    def test_parse_truncated_output_returns_empty(self):
        output = "33554432 10737418\n"
        result = collector._parse_memory_thrash_output(output)
        self.assertEqual(result, {})

    def test_parse_empty_string_returns_empty(self):
        self.assertEqual(collector._parse_memory_thrash_output(""), {})


class ThrashRateComputationTests(unittest.TestCase):
    def setUp(self):
        collector._prev_thrash.clear()

    def tearDown(self):
        collector._prev_thrash.clear()

    def test_first_call_returns_zero_rates(self):
        data = {
            "swap_total_kb": 33554432,
            "swap_used_kb": 22817014,
            "swap_cached_kb": 1048576,
            "mem_avail_kb": 6145728,
            "mem_free_kb": 10485760,
            "mem_total_kb": 128849018,
            "pswpin": 1200,
            "pswpout": 800,
            "pgmajfault": 450,
            "allocstall_dma": 0,
            "allocstall_normal": 5,
            "allocstall_movable": 0,
            "allocstall_device": 0,
            "pgscan_kswapd": 150000,
            "pgsteal_kswapd": 118500,
            "workingset_refault_anon": 200,
            "workingset_refault_file": 300,
            "psi_some_avg10": 0.05,
            "psi_full_avg10": 0.02,
            "psi_some_total": 2800000,
            "psi_full_total": 1200000,
        }
        result = collector._update_thrash_rates("test-host", data, 100.0)
        self.assertEqual(result["swap_in_rate"], 0.0)
        self.assertEqual(result["swap_out_rate"], 0.0)
        self.assertEqual(result["majflt_rate"], 0.0)
        self.assertEqual(result["kswapd_scan_rate"], 0.0)
        self.assertEqual(result["kswapd_steal_rate"], 0.0)
        self.assertEqual(result["workingset_refault_rate"], 0.0)
        self.assertEqual(result["allocstall_this_poll"], 0)
        self.assertEqual(result["psi_full_total_delta"], 0)
        self.assertEqual(result["swap_total_kb"], 33554432)
        self.assertEqual(result["allocstall_total"], 5)

    def test_second_call_computes_rates(self):
        # First call — seed baseline
        data1 = {
            "swap_total_kb": 33554432,
            "swap_used_kb": 22817014,
            "swap_cached_kb": 1048576,
            "mem_avail_kb": 6145728,
            "mem_free_kb": 10485760,
            "mem_total_kb": 128849018,
            "pswpin": 1200,
            "pswpout": 800,
            "pgmajfault": 450,
            "allocstall_dma": 0,
            "allocstall_normal": 5,
            "allocstall_movable": 0,
            "allocstall_device": 0,
            "pgscan_kswapd": 150000,
            "pgsteal_kswapd": 118500,
            "workingset_refault_anon": 200,
            "workingset_refault_file": 300,
            "psi_some_avg10": 0.05,
            "psi_full_avg10": 0.02,
            "psi_some_total": 2800000,
            "psi_full_total": 1200000,
        }
        collector._update_thrash_rates("test-host", data1, 100.0)

        # Second call — 5 seconds later with increased counters
        data2 = {
            "swap_total_kb": 33554432,
            "swap_used_kb": 23000000,
            "swap_cached_kb": 1048576,
            "mem_avail_kb": 6000000,
            "mem_free_kb": 10400000,
            "mem_total_kb": 128849018,
            "pswpin": 1250,  # +50 in 5s = 10/s
            "pswpout": 900,  # +100 in 5s = 20/s
            "pgmajfault": 500,  # +50 in 5s = 10/s
            "allocstall_dma": 0,  # +0
            "allocstall_normal": 8,  # +3
            "allocstall_movable": 0,  # +0
            "allocstall_device": 1,  # +1
            "pgscan_kswapd": 152000,  # +2000 in 5s = 400/s
            "pgsteal_kswapd": 120000,  # +1500 in 5s = 300/s
            "workingset_refault_anon": 250,  # +50
            "workingset_refault_file": 350,  # +50
            "psi_some_avg10": 0.06,
            "psi_full_avg10": 0.03,
            "psi_some_total": 2800100,
            "psi_full_total": 1200100,  # +100
        }
        result = collector._update_thrash_rates("test-host", data2, 105.0)
        self.assertAlmostEqual(result["swap_in_rate"], 10.0)
        self.assertAlmostEqual(result["swap_out_rate"], 20.0)
        self.assertAlmostEqual(result["majflt_rate"], 10.0)
        self.assertAlmostEqual(result["kswapd_scan_rate"], 400.0)
        self.assertAlmostEqual(result["kswapd_steal_rate"], 300.0)
        # workingset_refault: (250-200)+(350-300) = 100 / 5 = 20/s
        self.assertAlmostEqual(result["workingset_refault_rate"], 20.0)
        # allocstall_this_poll: (8-5)+(1-0) = 4
        self.assertEqual(result["allocstall_this_poll"], 4)
        self.assertEqual(result["psi_full_total_delta"], 100)

    def test_counter_reset_does_not_produce_negative_rates(self):
        data1 = {
            "swap_total_kb": 33554432,
            "swap_used_kb": 22817014,
            "swap_cached_kb": 1048576,
            "mem_avail_kb": 6145728,
            "mem_free_kb": 10485760,
            "mem_total_kb": 128849018,
            "pswpin": 1200,
            "pswpout": 800,
            "pgmajfault": 450,
            "allocstall_dma": 0,
            "allocstall_normal": 5,
            "allocstall_movable": 0,
            "allocstall_device": 0,
            "pgscan_kswapd": 150000,
            "pgsteal_kswapd": 118500,
            "workingset_refault_anon": 200,
            "workingset_refault_file": 300,
            "psi_some_avg10": 0.05,
            "psi_full_avg10": 0.02,
            "psi_some_total": 2800000,
            "psi_full_total": 1200000,
        }
        collector._update_thrash_rates("test-host", data1, 100.0)

        # Counter reset — values go backwards
        data2 = {
            "swap_total_kb": 33554432,
            "swap_used_kb": 22817014,
            "swap_cached_kb": 1048576,
            "mem_avail_kb": 6145728,
            "mem_free_kb": 10485760,
            "mem_total_kb": 128849018,
            "pswpin": 100,
            "pswpout": 50,
            "pgmajfault": 30,
            "allocstall_dma": 0,
            "allocstall_normal": 0,
            "allocstall_movable": 0,
            "allocstall_device": 0,
            "pgscan_kswapd": 100,
            "pgsteal_kswapd": 50,
            "workingset_refault_anon": 10,
            "workingset_refault_file": 20,
            "psi_some_avg10": 0.00,
            "psi_full_avg10": 0.00,
            "psi_some_total": 0,
            "psi_full_total": 0,
        }
        result = collector._update_thrash_rates("test-host", data2, 105.0)
        self.assertEqual(result["swap_in_rate"], 0.0)
        self.assertEqual(result["swap_out_rate"], 0.0)
        self.assertEqual(result["majflt_rate"], 0.0)
        self.assertEqual(result["kswapd_scan_rate"], 0.0)
        self.assertEqual(result["kswapd_steal_rate"], 0.0)
        self.assertEqual(result["workingset_refault_rate"], 0.0)
        self.assertEqual(result["allocstall_this_poll"], 0)
        self.assertEqual(result["psi_full_total_delta"], 0)


class ComputeThrashRiskTests(unittest.TestCase):
    def test_s2_like_state_returns_critical(self):
        """S2 has: swap_used=68% (caution), mem_avail=5.3% (caution),
        kswapd_eff=79% (caution), swap_cached=0.9G (caution) => 4 caution => CRITICAL"""
        import stats as st

        s = st.SparkUnitStats(
            mem_total_bytes=128849018 * 1024,  # ~128GB
            mem_avail_kb=6145728,  # ~5.7% (S1-like)
            swap_total_kb=33554432,  # 32GB swap
            swap_used_kb=0.68 * 33554432,  # 68% used
            swap_cached_kb=950 * 1024,  # ~0.9GB
            kswapd_scan_rate=1000,
            kswapd_steal_rate=790,  # 79% efficiency
        )
        level, reason = st.compute_thrash_risk(s)
        self.assertEqual(level, st.ThrashLevel.CRITICAL)
        self.assertIn("swap_used", reason)

    def test_healthy_state_returns_ok(self):
        import stats as st

        s = st.SparkUnitStats(
            mem_total_bytes=128849018 * 1024,
            mem_avail_kb=20000000,  # ~15% available
            swap_total_kb=33554432,
            swap_used_kb=1 * 1024 * 1024,  # 1GB used, ~3%
            swap_cached_kb=100 * 1024,  # 100MB
        )
        level, reason = st.compute_thrash_risk(s)
        self.assertEqual(level, st.ThrashLevel.OK)

    def test_single_critical_triggers_critical(self):
        """One critical signal alone (PSI=5%) triggers CRITICAL."""
        import stats as st

        s = st.SparkUnitStats(
            mem_total_bytes=128849018 * 1024,
            mem_avail_kb=20000000,
            swap_total_kb=33554432,
            swap_used_kb=1 * 1024 * 1024,
            psi_full_avg10=5.0,  # > 1% => CRITICAL
        )
        level, reason = st.compute_thrash_risk(s)
        self.assertEqual(level, st.ThrashLevel.CRITICAL)
        self.assertIn("PSI", reason)


class TelemetryParseTests(unittest.TestCase):
    """Tests for _fetch_telemetry section-parsing logic (pure function)."""

    def test_four_sections_parsed_correctly(self):
        output = (
            "---GPU---\n"
            "gpu line 1\n"
            "---CPU_TEMP---\n"
            "65000\n"
            "---CPU_STAT---\n"
            "cpu  100 200 300 400 500 600 700 800 900\n"
            "---THRASH---\n"
            "128849018 10737418 1048576 6145728 10485760 128849018\n"
        )
        result = collector._parse_telemetry_output(output)
        self.assertEqual(result["gpu_output"], "gpu line 1")
        self.assertEqual(result["cpu_temp"], "65000")
        self.assertEqual(result["cpu_stat"], "cpu  100 200 300 400 500 600 700 800 900")
        self.assertEqual(
            result["thrash_output"], "128849018 10737418 1048576 6145728 10485760 128849018"
        )

    def test_empty_section_does_not_bleed_into_next(self):
        """When a section marker is present but has no output, subsequent sections
        must not bleed into the previous section."""
        output = (
            "---GPU---\n"
            "---CPU_TEMP---\n"
            "65000\n"
            "---CPU_STAT---\n"
            "cpu  100 200\n"
            "---THRASH---\n"
            "100 200 300\n"
        )
        result = collector._parse_telemetry_output(output)
        self.assertEqual(result["gpu_output"], "")
        self.assertEqual(result["cpu_temp"], "65000")
        self.assertEqual(result["cpu_stat"], "cpu  100 200")
        self.assertEqual(result["thrash_output"], "100 200 300")

    def test_missing_section_is_omitted_without_corrupting_neighbors(self):
        output = "---GPU---\nsmi data\n---CPU_STAT---\ncpu  100 200\n---THRASH---\n100 200\n"

        result = collector._parse_telemetry_output(output)

        self.assertEqual(result["gpu_output"], "smi data")
        self.assertNotIn("cpu_temp", result)
        self.assertEqual(result["cpu_stat"], "cpu  100 200")
        self.assertEqual(result["thrash_output"], "100 200")

    def test_sections_are_parsed(self):
        output = (
            "---CPU_STAT---\ncpu  1 2 3\n"
            "---ROCE---\nroce:mlx5_0:1:100:200\n"
            "---TOPOLOGY---\nib:mlx5_0:1:4: ACTIVE:InfiniBand\n"
        )
        result = collector._parse_telemetry_output(output)

        self.assertEqual(result["cpu_stat"], "cpu  1 2 3")
        self.assertEqual(result["roce_output"], "roce:mlx5_0:1:100:200")
        self.assertEqual(result["topology_output"], "ib:mlx5_0:1:4: ACTIVE:InfiniBand")


class NvidiaSmiParseTests(unittest.TestCase):
    """Tests for _parse_nvidia_smi pure function."""

    def test_parses_sm_clock_from_field_seven(self):
        gpu_util, _mem_util, _mem_pct, power, _temp, sm = collector._parse_nvidia_smi(
            "73, 50, 62000, 120000, 430, 64, 2411, 0x0000000000000000\n"
        )
        self.assertEqual(sm, 2411.0)
        self.assertEqual(gpu_util, 73.0)
        self.assertEqual(power, 430.0)

    def test_na_memory_fields_do_not_break_sm_clock(self):
        # GB10 reports [N/A] for FB memory; SM clock must still parse.
        _u, _mu, mem_pct, _p, _t, sm = collector._parse_nvidia_smi(
            "0, 0, [N/A], [N/A], 11, 41, 2411, 0x0\n"
        )
        self.assertEqual(mem_pct, 0.0)
        self.assertEqual(sm, 2411.0)


class RoceParseTests(unittest.TestCase):
    """Tests for _parse_roce_output and _update_roce_rates."""

    def setUp(self):
        collector._prev_roce.clear()

    def test_parses_each_port_with_4x_octet_scaling_and_rate(self):
        output = (
            "roce:mlx5_0:1:100:200:200 Gb/sec (2X NDR)\nroce:mlx5_0:2:50:25:40 Gb/sec (4X QDR)\n"
        )
        ports = collector._parse_roce_output(output)
        self.assertEqual(ports[("mlx5_0", "1")], (100 * 4, 200 * 4, 200e9 / 8))
        self.assertEqual(ports[("mlx5_0", "2")], (50 * 4, 25 * 4, 40e9 / 8))

    def test_unreadable_rate_yields_zero_capacity(self):
        ports = collector._parse_roce_output("roce:mlx5_0:1:100:200\n")
        self.assertEqual(ports[("mlx5_0", "1")], (400, 800, 0.0))

    def test_skips_non_roce_lines(self):
        ports = collector._parse_roce_output("guid:foo:bar\nib:mlx5:1:4: ACTIVE:InfiniBand\n")
        self.assertEqual(ports, {})

    def test_no_usable_ports_returns_empty(self):
        self.assertEqual(collector._parse_roce_output(""), {})

    def test_rates_derive_from_cumulative_delta(self):
        ports = {("mlx5_0", "1"): (800, 400, 25e9)}
        rx1, tx1 = collector._update_roce_rates("h", ports, 10.0)
        self.assertEqual((rx1, tx1), (0.0, 0.0))  # first observation seeds only
        ports = {("mlx5_0", "1"): (1600, 800, 25e9)}
        rx2, tx2 = collector._update_roce_rates("h", ports, 12.0)
        self.assertEqual((rx2, tx2), (400.0, 200.0))

    def test_counter_reset_yields_zero_rate_without_negative(self):
        collector._update_roce_rates("h", {("mlx5_0", "1"): (800, 400, 25e9)}, 10.0)
        rx, tx = collector._update_roce_rates("h", {("mlx5_0", "1"): (0, 0, 25e9)}, 12.0)
        self.assertEqual((rx, tx), (0.0, 0.0))
        # baseline re-seeded, next poll with a fresh counter derives again
        rx2, tx2 = collector._update_roce_rates("h", {("mlx5_0", "1"): (1600, 800, 25e9)}, 14.0)
        self.assertEqual((rx2, tx2), (800.0, 400.0))

    def test_idle_poll_refreshes_baseline_time(self):
        collector._update_roce_rates("h", {("mlx5_0", "1"): (800, 400, 25e9)}, 0.0)
        # No counter movement for 10s: the next nonzero delta is measured
        # against the LATEST poll, not the last busy one.
        collector._update_roce_rates("h", {("mlx5_0", "1"): (800, 400, 25e9)}, 10.0)
        rx, tx = collector._update_roce_rates("h", {("mlx5_0", "1"): (1200, 600, 25e9)}, 11.0)
        self.assertEqual((rx, tx), (400.0, 200.0))

    def test_new_port_seeds_only_and_absent_port_is_dropped(self):
        # Active-set change: a port's lifetime counters appear only now; they
        # must seed the baseline, not count as one interval of traffic.
        rx, tx = collector._update_roce_rates(
            "h", {("mlx5_0", "2"): (90_000_000_000, 80_000_000_000, 25e9)}, 5.0
        )
        self.assertEqual((rx, tx), (0.0, 0.0))
        # The port goes away and the surviving port keeps its own rates.
        rx, tx = collector._update_roce_rates(
            "h", {("mlx5_0", "2"): (90_000_000_100, 80_000_000_100, 25e9)}, 7.0
        )
        self.assertEqual((rx, tx), (50.0, 50.0))
        # A previously unknown port appearing is again seed-only.
        rx, tx = collector._update_roce_rates(
            "h",
            {
                ("mlx5_0", "2"): (90_000_000_200, 80_000_000_200, 25e9),
                ("mlx5_0", "3"): (5, 6, 10e9),
            },
            9.0,
        )
        self.assertEqual((rx, tx), (50.0, 50.0))
        # Port 3 vanished: no negative rate, no stuck baseline.
        rx, tx = collector._update_roce_rates(
            "h", {("mlx5_0", "2"): (90_000_000_400, 80_000_000_400, 25e9)}, 11.0
        )
        self.assertEqual((rx, tx), (100.0, 100.0))


class SSHRunTests(unittest.IsolatedAsyncioTestCase):
    """The transport must not inherit wedged multiplexing, nor leak clients."""

    def test_control_socket_lives_in_a_private_temp_dir(self):
        """A socket inherited from an earlier run can be wedged behind a node
        that rebooted under it; every call then burns ConnectTimeout in the
        mux hello before falling back to a fresh connection. The dir must also
        be private and unpredictable, and on a local filesystem: a unix socket
        cannot be bound on NFS, and a guessable name under a world-writable
        /tmp lets a local user pre-plant a rogue mux master."""
        args = collector._ssh_base_args("host")
        ctrl = next(a for a in args if a.startswith("ControlPath=")).removeprefix("ControlPath=")
        ctrl_dir = Path(ctrl).parent
        self.assertIn(ctrl_dir.parent, {Path(tempfile.gettempdir()), Path("/tmp")})
        self.assertTrue(ctrl_dir.name.startswith("dgx-top-ssh-"))
        self.assertTrue(ctrl.endswith("/ssh-%C"))
        # sun_path is 104 bytes with the NUL: measure the encoded expansion
        self.assertLessEqual(len(os.fsencode(ctrl.replace("%C", "0" * 40))), 103)
        self.assertEqual(stat.S_IMODE(os.stat(ctrl_dir).st_mode), 0o700)
        self.assertEqual(os.stat(ctrl_dir).st_uid, os.getuid())

    def test_control_dir_avoids_a_path_a_socket_cannot_use(self):
        """A unix socket path is bounded by sun_path (104 bytes on macOS), and
        %C spends 40 of them: macOS $TMPDIR is long enough that the socket
        cannot be created there, and ssh then answers "ControlPath too long"
        and fails instead of falling back to a direct connection."""
        long_root = Path(tempfile.gettempdir()) / ("x" * 60)
        long_root.mkdir(exist_ok=True)
        try:
            with patch.object(tempfile, "gettempdir", lambda: str(long_root)):
                path = collector._make_control_dir()
            try:
                self.assertTrue(collector._socket_path_fits(path))
                self.assertNotEqual(path.parent, long_root)
            finally:
                shutil.rmtree(path, ignore_errors=True)
        finally:
            long_root.rmdir()

    def test_socket_path_bound_is_measured_in_bytes(self):
        """sun_path is a byte bound and a path is not one byte per character: a
        UTF-8 root can fit by character count and overflow by 20 % on disk, so
        the check would pick a root whose socket ssh then refuses to create."""
        utf8_root = Path("/tmp") / ("\u4e2d" * 39)  # 39 characters, 117 bytes
        utf8_name = str(utf8_root / ("ssh-" + "0" * 40))
        self.assertLessEqual(len(utf8_name), 103)
        self.assertGreater(len(os.fsencode(utf8_name)), 103)
        self.assertFalse(collector._socket_path_fits(utf8_root))

        ascii_root = Path("/tmp") / ("y" * 48)
        self.assertTrue(collector._socket_path_fits(ascii_root))

    def test_socket_path_rejects_a_root_ssh_would_expand(self):
        """ControlPath is a token string, so a ``%`` in the root is expanded by
        ssh and its literal length says nothing about the socket path."""
        self.assertFalse(collector._socket_path_fits(Path("/tmp/%C")))

    def test_control_dirs_are_unpredictable_and_private(self):
        """``mkdtemp``, not a name derived from the pid: two runs cannot share
        a socket, and no other process can guess the name in advance."""
        dirs = {collector._make_control_dir() for _ in range(3)}
        try:
            self.assertEqual(len(dirs), 3)
            for path in dirs:
                self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o700)
                self.assertEqual(os.stat(path).st_uid, os.getuid())
        finally:
            for path in dirs:
                self.assertTrue(path.name.startswith("dgx-top-ssh-"))
                shutil.rmtree(path, ignore_errors=True)

    def test_control_dir_is_removed_when_the_process_exits(self):
        """The socket dir is per-process scratch, not a cache: a killed or
        exited run must not leave one behind for every launch."""
        probe = "import collector; print(collector._SSH_CTRL_DIR); print(collector._SSH_CTRL)"
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(Path(collector.__file__).parent.parent),
            capture_output=True,
            text=True,
            check=True,
        )
        dir_line, ctrl = proc.stdout.split()
        self.assertTrue(ctrl.startswith(dir_line + os.sep))
        self.assertFalse(Path(dir_line).exists())

    def test_import_survives_a_host_with_no_usable_temp_root(self):
        """The init runs at import, so a host whose temp roots cannot host a
        socket must still start — multiplexing off, the reason kept — instead
        of raising through every entry point's import chain. ``-W
        error::RuntimeWarning`` pins that the announcement cannot restore the
        abort on a warnings-as-errors host."""
        probe = (
            "import tempfile\n"
            "def boom(*a, **k):\n"
            "    raise OSError(30, 'read-only')\n"
            "tempfile.mkdtemp = boom\n"
            "import collector\n"
            "print(collector._SSH_CTRL is None)\n"
            "print(bool(collector._CONTROL_DIR_ERROR))\n"
            "print('ControlPath=' not in ' '.join(collector._ssh_base_args('host')))\n"
        )
        cwd = str(Path(collector.__file__).parent.parent)
        announced = subprocess.run(
            [sys.executable, "-c", probe], cwd=cwd, capture_output=True, text=True
        )
        self.assertEqual(announced.returncode, 0, announced.stderr)
        self.assertEqual(announced.stdout.split(), ["True", "True", "True"])
        self.assertIn("RuntimeWarning", announced.stderr)
        strict = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-c", probe],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        self.assertEqual(strict.returncode, 0, strict.stderr)
        self.assertEqual(strict.stdout.split(), ["True", "True", "True"])

    def test_no_usable_temp_root_degrades_instead_of_aborting(self):
        """An entry point that never opens an ssh connection (``--simulate``)
        must still start without a usable temp root, so the init reports the
        cause instead of raising through the import."""
        with patch.object(collector, "_make_control_dir", side_effect=RuntimeError("read-only")):
            with self.assertWarns(RuntimeWarning):
                directory, error = collector._init_control_dir()
        self.assertIsNone(directory)
        self.assertIn("read-only", str(error))

    def test_mux_options_are_absent_when_no_control_dir_exists(self):
        """Without a socket no mux option may be passed: ``ControlPath=None``
        is not an argument ssh accepts, and the missing directory is precisely
        what disables multiplexing."""
        with patch.object(collector, "_SSH_CTRL", None):
            args = collector._ssh_base_args("host")
        mux = [
            a for a in args if a.startswith(("ControlMaster=", "ControlPath=", "ControlPersist="))
        ]
        self.assertEqual(mux, [])
        self.assertIn("ServerAliveInterval=5", args)
        self.assertEqual(args[-1], "host")

    def test_master_liveness_is_probed(self):
        """Without ServerAlive* a master outliving a node reboot never exits."""
        args = collector._ssh_base_args("host")
        self.assertIn("ServerAliveInterval=5", args)
        self.assertIn("ServerAliveCountMax=3", args)

    async def test_timeout_kills_and_reaps_the_child(self):
        """A cancelled communicate leaves ssh running, holding its mux session
        (and the master) open; the timeout must kill and reap it."""
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "pid"
            cmd = f"echo $$ > {pid_file} && exec sleep 30"
            with (
                patch.object(collector, "SSH_TIMEOUT", 0.25),
                patch.object(collector, "_ssh_base_args", lambda target: ["/bin/sh", "-c"]),
            ):
                with self.assertRaises(asyncio.TimeoutError):
                    await collector._ssh_run("host", cmd)
            pid = int(pid_file.read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    async def test_child_never_reads_the_terminals_input(self):
        """ssh reads its stdin to forward it to the remote command. Inherited,
        that is the TTY the TUI takes keys from, so each poll's ssh children
        raced the input thread for typed bytes and swallowed keypresses."""
        read_fd, write_fd = os.pipe()
        saved_stdin = os.dup(0)
        try:
            os.dup2(read_fd, 0)
            os.write(write_fd, b"k")  # a keypress waiting on the terminal
            with patch.object(collector, "_ssh_base_args", lambda target: ["/bin/sh", "-c"]):
                seen = await collector._ssh_run("host", "dd bs=1 count=1 2>/dev/null")
            os.set_blocking(read_fd, False)
            left_for_the_tui = os.read(read_fd, 1)
        finally:
            os.dup2(saved_stdin, 0)
            for fd in (saved_stdin, read_fd, write_fd):
                os.close(fd)
        self.assertEqual(seen, "")
        self.assertEqual(left_for_the_tui, b"k")


class CappedBodyTests(unittest.IsolatedAsyncioTestCase):
    """Remote bodies are read through a size cap: a foreign listener can
    stream an arbitrarily large body; anything past the cap is a failed fetch,
    never an unbounded buffer."""

    async def test_body_past_the_limit_is_rejected(self):
        async def handler(request):
            return httpx.Response(200, content=b"x" * 17)

        with patch.object(collector, "HTTP_BODY_LIMIT", 16):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(httpx.HTTPError):
                    await collector._read_capped(client, "http://x/metrics")

    async def test_body_within_the_limit_is_returned(self):
        async def handler(request):
            return httpx.Response(200, content=b"vllm:x 1\n")

        with patch.object(collector, "HTTP_BODY_LIMIT", 16):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                body = await collector._read_capped(client, "http://x/metrics")
                self.assertEqual(body, b"vllm:x 1\n")

    async def test_one_byte_chunks_are_joined_exactly(self):
        """The cap counts bytes across chunks, so an exact-limit body split
        into single bytes must come back whole and untruncated."""

        class Resp:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self):
                for _ in range(16):
                    yield b"x"

        class Client:
            @contextlib.asynccontextmanager
            async def stream(self, method, url):
                yield Resp()

        with patch.object(collector, "HTTP_BODY_LIMIT", 16):
            body = await collector._read_capped(Client(), "http://x/metrics")
        self.assertEqual(body, b"x" * 16)

    async def test_many_small_chunks_do_not_amplify_memory(self):
        """The cap bounds memory, not payload: 200 000 one-byte chunks held as
        separate ``bytes`` objects spend ~6.8 MB of headers alone."""

        class Resp:
            def raise_for_status(self):
                pass

            async def aiter_bytes(self):
                for _ in range(200_000):
                    yield b"x"

        class Client:
            @contextlib.asynccontextmanager
            async def stream(self, method, url):
                yield Resp()

        already_tracing = tracemalloc.is_tracing()
        tracemalloc.start()
        try:
            # A process-wide peak would count everything traced before this
            # test (PYTHONTRACEMALLOC, an earlier peak in the same run): reset
            # it and measure only this call's growth.
            tracemalloc.reset_peak()
            baseline, _ = tracemalloc.get_traced_memory()
            body = await collector._read_capped(Client(), "http://x/metrics")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            if not already_tracing:
                tracemalloc.stop()
        self.assertEqual(len(body), 200_000)
        self.assertLess(peak - baseline, 3 * 1024 * 1024)


class TelemetryFetchTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the _SSH_ batch command and end-to-end fetch wiring."""

    async def test_roce_command_matches_ACTIVE_state_by_glob_not_exact(self):
        """state holds '4: ACTIVE' — exact '= ACTIVE' matches skip every port."""
        captured: dict = {}

        async def fake_ssh_run(target, cmd):
            captured["cmd"] = cmd
            return (
                "---ROCE---\n"
                "roce:rocep1s0f1:1:381880659154:381825975309:200 Gb/sec (2X NDR)\n"
                "---TOPOLOGY---\n"
                "ib:rocep1s0f1:1:4: ACTIVE:InfiniBand\n"
            )

        with patch.object(collector, "_ssh_run", side_effect=fake_ssh_run):
            telemetry = await collector._fetch_telemetry("host")

        self.assertIn("*ACTIVE*", captured["cmd"])
        self.assertNotIn('" = "ACTIVE"', captured["cmd"])
        ports = collector._parse_roce_output(telemetry["roce_output"])
        rcv, xmit, cap = ports[("rocep1s0f1", "1")]
        self.assertTrue(rcv > 0 and xmit > 0 and cap > 0)

    async def test_poll_unit_fills_roce_from_telemetry(self):
        units = {
            7: {
                "label": "test-node",
                "ssh_target": "tester@spark.test",
                "vllm_url": "http://spark.test:8000",
                "worker": False,
            }
        }
        metrics_mock = AsyncMock(
            return_value='vllm:request_generation_tokens_sum{model_name="a"} 0.0\n'
        )
        telemetry_mock = AsyncMock(
            return_value={
                "roce_output": "roce:rocep1s0f1:1:80000:70000:200 Gb/sec (2X NDR)\n",
            }
        )
        collector._prev_roce.clear()
        collector._prev_roce["tester@spark.test"] = {
            ("rocep1s0f1", "1"): (time.monotonic() - 1.0, 0, 0)
        }

        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_fetch_metrics", metrics_mock):
                with patch.object(collector, "_fetch_telemetry", telemetry_mock):
                    with patch.object(collector.httpx, "AsyncClient") as http_client:
                        stats = await collector.poll_unit(7)

        self.assertTrue(stats.roce_rx_bps > 0)  # 80000*4 bytes over ~1s
        self.assertTrue(stats.roce_tx_bps > 0)
        # One port at 200 Gb/s -> full-duplex capacity of 2 * 25e9 B/s.
        self.assertAlmostEqual(stats.roce_capacity_bps, 2 * 25e9)
        http_client.assert_not_called()


class CpuStatParseTests(unittest.TestCase):
    """Tests for _parse_cpu_stat pure function."""

    def test_normal_dual_core_output(self):
        stat_text = (
            "cpu  100 200 300 400 500 600 700 800 900\n"
            "cpu0 10 20 30 40 50 60 70 80 90\n"
            "cpu1 100 200 300 400 500 600 700 800 900\n"
        )
        core_count, utils = collector._parse_cpu_stat("test-host", stat_text)
        self.assertEqual(core_count, 2)
        self.assertEqual(len(utils), 2)
        self.assertEqual(utils[0], 0.0)  # first call, no previous
        self.assertEqual(utils[1], 0.0)

    def test_empty_output(self):
        core_count, utils = collector._parse_cpu_stat("test-host", "")
        self.assertEqual(core_count, 0)
        self.assertEqual(utils, [])

    def test_single_core(self):
        stat_text = "cpu  100 200 300 400 500 600 700 800 900\ncpu0 10 20 30 40 50 60 70 80 90\n"
        core_count, utils = collector._parse_cpu_stat("test-host", stat_text)
        self.assertEqual(core_count, 1)
        self.assertEqual(len(utils), 1)


async def _canned_body(payload: dict):
    yield json.dumps(payload).encode()


class InitModelNamesTests(unittest.IsolatedAsyncioTestCase):
    """Tests for one-shot startup model-name discovery."""

    def setUp(self):
        collector._model_names.clear()

    async def test_populates_cache_with_one_shared_client(self):
        bodies = [
            {"data": [{"id": "model-a"}]},
            {"data": [{"model": "model-b"}]},
        ]
        requested: list[str] = []

        @contextlib.asynccontextmanager
        async def stream(method: str, url: str):
            requested.append(url)
            body = bodies.pop(0)
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.aiter_bytes = lambda: _canned_body(body)
            yield resp

        client = MagicMock()
        client.stream = stream
        client_context = MagicMock()
        client_context.__aenter__ = AsyncMock(return_value=client)
        client_context.__aexit__ = AsyncMock(return_value=False)
        units = {
            1: {"vllm_url": "http://one.test:8000"},
            2: {"vllm_url": "http://two.test:8000"},
        }

        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(
                collector.httpx, "AsyncClient", return_value=client_context
            ) as async_client:
                await collector._init_model_names()

        self.assertEqual(collector._model_names, {1: "model-a", 2: "model-b"})
        async_client.assert_called_once_with(timeout=10)
        self.assertEqual(len(requested), 2)

    async def test_failed_lookup_does_not_block_other_cache_entries(self):
        @contextlib.asynccontextmanager
        async def stream(method: str, url: str):
            if url.startswith("http://two.test"):
                raise RuntimeError("unavailable")
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            resp.aiter_bytes = lambda: _canned_body({"data": [{"id": "model-a"}]})
            yield resp

        client = MagicMock()
        client.stream = stream
        client_context = MagicMock()
        client_context.__aenter__ = AsyncMock(return_value=client)
        client_context.__aexit__ = AsyncMock(return_value=False)
        units = {
            1: {"vllm_url": "http://one.test:8000"},
            2: {"vllm_url": "http://two.test:8000"},
        }

        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector.httpx, "AsyncClient", return_value=client_context):
                await collector._init_model_names()

        self.assertEqual(collector._model_names, {1: "model-a"})


if __name__ == "__main__":
    unittest.main()


class ReviewHardeningTests(unittest.TestCase):
    """Robustness contract: a malformed remote payload degrades one field or
    one node — it never raises past the parser or kills the cluster tick."""

    def test_coerce_count_degrades_malformed_values(self):
        self.assertEqual(collector._coerce_count({"a": 1}), 0)
        self.assertEqual(collector._coerce_count([2]), 0)
        self.assertEqual(collector._coerce_count("garbage"), 0)
        self.assertEqual(collector._coerce_count(None), 0)
        self.assertEqual(collector._coerce_count("3"), 3)
        self.assertEqual(collector._coerce_count(2.7), 2)

    def test_get_load_malformed_entries_degrade_not_raise(self):
        # A non-numeric field must never raise out of the parse: a poll_unit that
        # raises propagates out of poll_cluster, so one bad payload would kill the
        # whole cluster poll tick.
        entries = [
            {"num_reqs": {"a": 1}, "num_waiting_reqs": [2]},
            {"num_reqs": "3", "num_waiting_reqs": None},
            {"num_reqs": 4, "num_waiting_reqs": 1},
            # JSON 1e999 parses to float inf — int(inf) raises OverflowError,
            # which must degrade to 0, not escape.
            {"num_reqs": 1e999, "num_waiting_reqs": 0},
            {"num_reqs": 2, "num_waiting_reqs": 1, "num_tokens": "x", "num_pending_tokens": 1e999},
        ]
        patcher, _ = _patch_http({"/get_load": entries})
        with patcher:
            load = asyncio.run(collector.fetch_engine_load("http://x:1"))
        self.assertEqual((load.running, load.waiting), (7, 2))
        self.assertEqual((load.used_tokens, load.total_tokens), (0, 0))

    def test_histogram_skips_garbage_bucket_lines(self):
        lines = [
            'vllm:ttft_bucket{le="0.1"} 10',
            'vllm:ttft_bucket{le="0.5"} abc',  # garbage count
            'vllm:ttft_bucket{le="x"} 20',  # garbage bound
            'vllm:ttft_bucket{le="+Inf"} 40',
            "vllm:ttft_count 40",
        ]
        buckets, count = collector._parse_prometheus_histogram(lines, "vllm:ttft")
        self.assertEqual(count, 40.0)
        # the garbage line is skipped whole — its bound goes with it
        self.assertEqual(buckets, {0.1: 10.0, float("inf"): 40.0})
        # quantiles still computable from the surviving buckets
        q = collector._estimate_quantile(buckets, count, 0.2)
        self.assertGreater(q, 0.0)
        self.assertLessEqual(q, 0.1)

    def test_multi_engine_kv_capacity_weighted(self):
        text = (
            'vllm:cache_config_info{engine="0",num_gpu_blocks="100",'
            'block_size="16",kv_cache_size_tokens="1600"} 0\n'
            'vllm:cache_config_info{engine="1",num_gpu_blocks="300",'
            'block_size="16",kv_cache_size_tokens="4800"} 0\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.2\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.6\n'
        )
        s = collector._parse_engine_metrics(text)
        self.assertEqual(s.kv_total_blocks, 400)  # summed, not last-engine
        self.assertEqual(s.kv_total_tokens, 6400)
        self.assertAlmostEqual(s.kv_cache_pct, 50.0)  # (0.2*100 + 0.6*300)/400
        self.assertEqual(s.kv_cache_used_tokens, int(6400 * 0.5))
        self.assertEqual(s.kv_cache_free_blocks, int(400 * 0.5))

    def test_multi_engine_kv_unpaired_counts_use_plain_mean(self):
        text = (
            'vllm:cache_config_info{engine="0",num_gpu_blocks="100",'
            'block_size="16",kv_cache_size_tokens="1600"} 0\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.2\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.6\n'
        )
        s = collector._parse_engine_metrics(text)
        self.assertAlmostEqual(s.kv_cache_pct, 40.0)
        self.assertEqual(s.kv_total_tokens, 1600)

    def test_namespace_picked_by_sample_evidence(self):
        vllm_majority = (
            "vllm:generation_tokens_total 5.0\n"
            "vllm:num_requests_running 1.0\n"
            "vllm:prompt_tokens_total 2.0\n"
            "sglang:generation_tokens_total 9.0\n"
        )
        s = collector._parse_engine_metrics(vllm_majority)
        self.assertEqual(s.model_source, "vllm")
        self.assertEqual(s.generation_tokens_total, 5.0)
        self.assertEqual(s.requests_running, 1)
        # SGLang's concurrency names are not read under the vLLM profile, so
        # an SGLang-majority payload must be parsed through SGLang's own.
        sglang_majority = (
            "vllm:generation_tokens_total 5.0\n"
            "sglang:generation_tokens_total 9.0\n"
            "sglang:num_running_reqs 2.0\n"
            "sglang:prompt_tokens_total 3.0\n"
        )
        s2 = collector._parse_engine_metrics(sglang_majority)
        self.assertEqual(s2.model_source, "sglang")
        self.assertEqual(s2.generation_tokens_total, 9.0)
        self.assertEqual(s2.requests_running, 2)
        self.assertEqual(s2.prompt_tokens_total, 3.0)

    def test_metrics_engine_is_none_without_sample_evidence(self):
        self.assertIsNone(collector.metrics_engine(""))
        self.assertIsNone(collector.metrics_engine("# HELP vllm:x help\n"))
        self.assertEqual(collector.detect_engine("# HELP vllm:x help\n"), "vllm")
        self.assertEqual(collector.metrics_engine("sglang:num_running_reqs 1\n"), "sglang")
        self.assertEqual(collector.metrics_engine("vllm:prompt_tokens_total 1\n"), "vllm")

    def test_tie_on_sample_evidence_resolves_to_vllm(self):
        # Locked rule: majority of sample lines, tie -> vLLM. A one-line-each
        # payload must not flip the parse to SGLang (which would zero every
        # vLLM series on a mixed/half-scraped exposition).
        tie = "vllm:prompt_tokens_total 1\nsglang:num_running_reqs 1\n"
        self.assertEqual(collector.metrics_engine(tie), "vllm")
        self.assertEqual(collector._parse_engine_metrics(tie).model_source, "vllm")

    def test_help_only_namespace_mention_is_not_sample_evidence(self):
        text = (
            "# HELP vllm:generation_tokens_total some help text\n"
            "# TYPE vllm:generation_tokens_total counter\n"
        )
        self.assertEqual(collector._ns_sample_count(text.splitlines(), "vllm:"), 0)
        s = collector._parse_engine_metrics(text)
        self.assertFalse(s.model_hosted)

    def test_prompt_nan_only_keeps_baseline_source(self):
        # A transient NaN on the modern counter must NOT switch the prompt
        # baseline onto the legacy name (the generation_tokens rule).
        text = "vllm:prompt_tokens_total  NaN\nvllm:prompt_tokens  77.0\n"
        s = collector._parse_engine_metrics(text)
        self.assertEqual(s.prompt_tokens_total, 0.0)
        # legacy-only payloads still read the legacy name
        s2 = collector._parse_engine_metrics("vllm:prompt_tokens  77.0\n")
        self.assertEqual(s2.prompt_tokens_total, 77.0)


# ─── live endpoint switch (collector.set_unit_endpoint) ──────────────


def _switch_config(tmp_path, engine_line: str = ""):
    import config

    path = tmp_path / "config.toml"
    path.write_text(
        "[[nodes]]\n"
        'label = "head"\n'
        'ssh_target = "head"\n'
        'vllm_url = "http://192.0.2.10:8000"\n' + engine_line
    )
    config.configure(path)
    return path


def _isolate_rate_state(monkeypatch):
    for name in ("_prev_tokens", "_prev_prompt_tokens", "_prev_prefix", "_model_names"):
        monkeypatch.setattr(collector, name, {})
    monkeypatch.setattr(collector, "_endpoint_epoch", {})

    async def no_model(_client, _url):
        return "NewModel"

    monkeypatch.setattr(collector, "_fetch_model_name", no_model)


def _hosted(gen_total: float, prompt_total: float = 0.0) -> SparkUnitStats:
    s = SparkUnitStats(label="head")
    s.model_hosted = True
    s.generation_tokens_total = gen_total
    s.prompt_tokens_total = prompt_total
    s.prefix_queries_total = gen_total
    s.prefix_hits_total = gen_total / 2
    return s


async def test_switch_never_turns_the_counter_jump_into_a_rate(tmp_path, monkeypatch):
    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    totals = iter([1_000_000.0, 1_000_100.0, 5_000_000.0, 5_000_050.0])

    async def fake_poll_unit(uid):
        return _hosted(next(totals), prompt_total=2_000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)

    await collector.poll_cluster()  # seeds the old engine's baseline
    before = await collector.poll_cluster()
    assert before.units[0].throughput_tok_s > 0

    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", "sglang")
    after = await collector.poll_cluster()  # new engine: +4M tokens vs old
    assert after.units[0].throughput_tok_s == 0.0

    later = await collector.poll_cluster()  # rated against the new engine only
    assert 0 < later.units[0].throughput_tok_s


async def test_poll_straddling_a_switch_returns_the_new_endpoint(tmp_path, monkeypatch):
    """AC3: the unit's result is polled after the switch — never the old
    engine's numbers — and it, not the old counters, seeds the new baseline."""
    import asyncio

    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    started = asyncio.Event()
    release = asyncio.Event()
    totals = iter([1_000_000.0, 1_000_100.0, 5_000_000.0, 5_000_050.0])
    polled_urls: list[str] = []

    async def fake_poll_unit(uid):
        polled_urls.append(collector.SPARK_UNITS[uid]["vllm_url"])
        value = next(totals)
        if value == 1_000_100.0:
            started.set()
            await release.wait()  # this poll straddles the switch
        return _hosted(value)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    await collector.poll_cluster()

    in_flight = asyncio.create_task(collector.poll_cluster())
    await started.wait()  # the old endpoint's poll is in flight
    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", "sglang")
    release.set()
    straddling = await in_flight

    assert polled_urls == [
        "http://192.0.2.10:8000",
        "http://192.0.2.10:8000",
        "http://192.0.2.10:8001",
    ]
    assert straddling.units[0].generation_tokens_total == 5_000_000.0
    assert straddling.units[0].throughput_tok_s == 0.0
    assert collector._prev_tokens[1][1] == 5_000_000.0  # baseline is the new engine's
    later = await collector.poll_cluster()
    assert 0 < later.units[0].throughput_tok_s  # rated on the new engine's 50 tokens


def _two_unit_config(tmp_path):
    import config

    path = tmp_path / "config.toml"
    path.write_text(
        '[[nodes]]\nlabel = "head"\nssh_target = "head"\nvllm_url = "http://192.0.2.10:8000"\n'
        '[[nodes]]\nlabel = "worker"\nssh_target = "worker"\nvllm_url = "http://192.0.2.11:8000"\n'
    )
    config.configure(path)


async def test_switches_landing_mid_poll_are_re_polled_until_stable(tmp_path, monkeypatch):
    """F8 boundaries: a second switch during the re-poll is polled too; the
    unswitched unit keeps its single poll."""
    import asyncio

    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    gates = {
        ":8000": (asyncio.Event(), asyncio.Event()),
        ":8001": (asyncio.Event(), asyncio.Event()),
    }
    calls: list[tuple[int, str]] = []

    async def fake_poll_unit(uid):
        url = collector.SPARK_UNITS[uid]["vllm_url"]
        calls.append((uid, url))
        if uid == 1 and url[-5:] in gates:
            started, release = gates[url[-5:]]
            started.set()
            await release.wait()
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    in_flight = asyncio.create_task(collector.poll_cluster())
    for current, target in ((":8000", ":8001"), (":8001", ":8002")):
        started, release = gates[current]
        await started.wait()
        collector.set_unit_endpoint(1, f"http://192.0.2.10{target}", None)
        release.set()
    await in_flight

    assert calls == [
        (1, "http://192.0.2.10:8000"),
        (2, "http://192.0.2.11:8000"),
        (1, "http://192.0.2.10:8001"),
        (1, "http://192.0.2.10:8002"),
    ]


async def test_a_mid_poll_switch_never_skews_the_other_units_rates(tmp_path, monkeypatch):
    """Re-polling a switched unit takes time; an unswitched unit's sample is
    stamped when it landed, so its rate stays its own (100 tok/s here)."""
    import asyncio
    import types

    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(collector, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    started, release = asyncio.Event(), asyncio.Event()
    armed = [False]

    async def fake_poll_unit(uid):
        url = collector.SPARK_UNITS[uid]["vllm_url"]
        if uid == 2:
            return _hosted(1000.0 + 100.0 * clock[0])  # a steady 100 tok/s
        if armed[0] and url.endswith(":8000"):
            started.set()
            await release.wait()
        if url.endswith(":8001"):
            clock[0] += 5.0  # the re-poll costs five seconds
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    await collector.poll_cluster()  # t=0: baselines
    clock[0] = 10.0
    armed[0] = True
    in_flight = asyncio.create_task(collector.poll_cluster())
    await started.wait()
    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
    release.set()
    stats = await in_flight

    assert abs(stats.units[1].throughput_tok_s - 100.0) < 1e-9


async def test_switch_updates_settings_and_model_name_with_the_engine_rule(tmp_path, monkeypatch):
    import config

    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    collector._model_names[1] = "OldModel"

    epoch = collector.set_unit_endpoint(1, "http://192.0.2.10:8001/", "sglang")
    assert 1 not in collector._model_names  # the old engine's name is gone at once
    assert await collector.refresh_unit_model_name(1, epoch) is True

    node = config.get_settings().nodes[0]
    assert node.vllm_url == "http://192.0.2.10:8001"
    assert config.SPARK_UNITS[1]["vllm_url"] == "http://192.0.2.10:8001"
    # Undeclared engine stays detected from the endpoint's own metrics.
    assert node.engine is None and config.SPARK_UNITS[1]["engine"] is None
    assert collector._model_names[1] == "NewModel"

    _switch_config(tmp_path, 'engine = "vllm"\n')
    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", "sglang")
    assert config.get_settings().nodes[0].engine == "sglang"
    assert config.SPARK_UNITS[1]["engine"] == "sglang"


async def test_late_startup_model_name_never_overwrites_a_switch(tmp_path, monkeypatch):
    """AC2: the startup fetch of the old URL answers after the switch stored
    the new endpoint's name; the switch's name stands."""
    import asyncio

    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    old_answers = asyncio.Event()

    async def fetch(_client, url):
        if url == "http://192.0.2.10:8000":
            await old_answers.wait()
            return "OldModel"
        return "NewModel"

    monkeypatch.setattr(collector, "_fetch_model_name", fetch)
    startup = asyncio.create_task(collector._init_model_names())
    await asyncio.sleep(0.01)  # the startup fetch is in flight

    epoch = collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
    assert await collector.refresh_unit_model_name(1, epoch) is True
    old_answers.set()
    await startup

    assert collector._model_names[1] == "NewModel"


async def test_older_switch_name_fetch_never_overwrites_a_newer_switch(tmp_path, monkeypatch):
    """Two switches on one unit; the first one's fetch answers last."""
    import asyncio

    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    first_answers = asyncio.Event()

    async def fetch(_client, url):
        if url.endswith(":8001"):
            await first_answers.wait()
            return "FirstModel"
        return "SecondModel"

    monkeypatch.setattr(collector, "_fetch_model_name", fetch)
    first = asyncio.create_task(
        collector.refresh_unit_model_name(
            1, collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
        )
    )
    await asyncio.sleep(0.01)
    second = collector.set_unit_endpoint(1, "http://192.0.2.10:8002", None)
    assert await collector.refresh_unit_model_name(1, second) is True
    first_answers.set()
    assert await first is False

    assert collector._model_names[1] == "SecondModel"


# ─── GPU clock lock (detect, apply, reset) ───────────────────────────

BOOT = "5f1d0c6e-0d0e-4c1e-9f3a-2b8d7c6e5a41"


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        (f"boot {BOOT}\nlock 0,2200 {BOOT} 1761950000\n", 2200.0),
        (f"lock 0,2400 {BOOT} 7\nboot {BOOT}", 2400.0),  # line order does not matter
        (f"boot {BOOT}\n", 0.0),  # no marker: nothing recorded
        (f"boot {BOOT}\nlock 0,2200 another-boot 7\n", 0.0),  # recorded before a reboot
        (f"lock 0,2200 {BOOT} 7\n", 0.0),  # current boot id unreadable
        (f"boot \nlock 0,2200 {BOOT} 7\n", 0.0),
        (f"boot {BOOT}\nlock 0,abc {BOOT} 7\n", 0.0),
        (f"boot {BOOT}\nlock -1,2200 {BOOT} 7\n", 0.0),
        (f"boot {BOOT}\nlock 0,0 {BOOT} 7\n", 0.0),
        (f"boot {BOOT}\nlock 3000,2200 {BOOT} 7\n", 0.0),  # min above max
        (f"boot {BOOT}\nlock 2200 {BOOT} 7\n", 0.0),  # no min,max pair
        (f"boot {BOOT}\nlock 0,2200 7\n", 0.0),  # no boot id in the marker
        (f"boot {BOOT}\nlock 0,2200 {BOOT}\n", 0.0),  # no apply time
        (f"boot {BOOT}\nlock 0,\u00b2\u00b200 {BOOT} 7\n", 0.0),  # non-ASCII digits
        (f"boot {BOOT}\nlock 0,999999 {BOOT} 7\n", 0.0),
        ("", 0.0),
    ],
)
def test_parse_clock_lock_accepts_only_a_current_well_formed_marker(section, expected):
    ceiling, marker = collector._parse_clock_lock(section)
    assert ceiling == expected
    assert bool(marker) == (expected > 0)


def test_parse_clock_lock_marker_identifies_one_apply():
    _, first = collector._parse_clock_lock(f"boot {BOOT}\nlock 0,2200 {BOOT} 100\n")
    _, again = collector._parse_clock_lock(f"boot {BOOT}\nlock 0,2200 {BOOT} 100\n")
    _, later = collector._parse_clock_lock(f"boot {BOOT}\nlock 0,2200 {BOOT} 160\n")
    assert first == again != later


def _gpu_line(clock_mhz: float) -> str:
    return f"73, 10, 1000, 120000, 45.5, 64, {clock_mhz:.0f}, 0x0000000000000000"


async def _poll_with_telemetry(telemetry: dict) -> SparkUnitStats:
    units = {
        1: {
            "label": "spark-1",
            "ssh_target": "tester@spark.test",
            "vllm_url": "http://spark.test:8000",
            "worker": False,
        }
    }
    with patch.object(collector, "SPARK_UNITS", units):
        with patch.object(collector, "_fetch_metrics", AsyncMock(side_effect=OSError("down"))):
            with patch.object(collector, "fetch_engine_load", AsyncMock(return_value=None)):
                with patch.object(collector, "_fetch_telemetry", AsyncMock(return_value=telemetry)):
                    return await collector.poll_unit(1)


async def test_poll_unit_publishes_a_recorded_lock_unless_the_clock_contradicts_it(monkeypatch):
    monkeypatch.setattr(collector, "_contradicted_locks", {})
    marker = f"boot {BOOT}\nlock 0,2200 {BOOT} 100"
    # Held under the cap (2190 observed live under a 2200 lock) and at the slack edge.
    for clock in (2190, 208, 2215):
        s = await _poll_with_telemetry({"gpu_output": _gpu_line(clock), "clock_lock": marker})
        assert s.gpu_clock_lock_mhz == 2200.0, clock
    # Above ceiling + slack: the lock is gone (manual -rgc, driver reload) ...
    s = await _poll_with_telemetry({"gpu_output": _gpu_line(2216), "clock_lock": marker})
    assert s.gpu_clock_lock_mhz == 0.0
    assert s.online
    # ... and stays gone when the GPU idles again under that same marker.
    s = await _poll_with_telemetry({"gpu_output": _gpu_line(208), "clock_lock": marker})
    assert s.gpu_clock_lock_mhz == 0.0
    # A new apply writes a new marker, which is believed again.
    fresh = f"boot {BOOT}\nlock 0,2200 {BOOT} 160"
    s = await _poll_with_telemetry({"gpu_output": _gpu_line(208), "clock_lock": fresh})
    assert s.gpu_clock_lock_mhz == 2200.0


async def test_poll_unit_lock_section_never_changes_availability(monkeypatch):
    monkeypatch.setattr(collector, "_contradicted_locks", {})
    for telemetry in (
        {"gpu_output": _gpu_line(2190)},  # section missing
        {"gpu_output": _gpu_line(2190), "clock_lock": "garbage\n\x00\nlock"},
    ):
        s = await _poll_with_telemetry(telemetry)
        assert s.gpu_clock_lock_mhz == 0.0
        assert s.online and s.gpu_clock_mhz == 2190.0
    # A lock section alone does not make an unreachable GPU look online.
    s = await _poll_with_telemetry({"clock_lock": f"boot {BOOT}\nlock 0,2200 {BOOT} 100"})
    assert not s.online


async def test_telemetry_reads_the_lock_marker_read_only_in_its_own_section():
    captured: dict = {}

    async def fake_ssh_run(target, cmd):
        captured["cmd"] = cmd
        return (
            "---ROCE---\nroce:mlx5_0:1:10:20:200 Gb/sec\n"
            f"---CLOCK_LOCK---\nboot {BOOT}\nlock 0,2200 {BOOT} 100\n"
            "---TOPOLOGY---\nib:mlx5_0:1:4: ACTIVE:InfiniBand\n"
        )

    with patch.object(collector, "_ssh_run", side_effect=fake_ssh_run):
        telemetry = await collector._fetch_telemetry("host")

    cmd = captured["cmd"]
    assert cmd.count("---CLOCK_LOCK---") == 1
    assert "sudo" not in cmd and "-lgc" not in cmd
    # TOPOLOGY stays last: its final pipeline decides the SSH exit status.
    assert cmd.index("---CLOCK_LOCK---") < cmd.index("---TOPOLOGY---")
    assert telemetry["roce_output"] == "roce:mlx5_0:1:10:20:200 Gb/sec"
    assert telemetry["topology_output"] == "ib:mlx5_0:1:4: ACTIVE:InfiniBand"
    assert collector._parse_clock_lock(telemetry["clock_lock"])[0] == 2200.0
    assert subprocess.run(["sh", "-n", "-c", cmd]).returncode == 0


# The remote login shell is unknown: Ubuntu's `sh` is dash, macOS's is bash.
# dash's `echo` treats a leading `-n` as a flag and expands backslash escapes
# (`\c` truncates), so the commands must behave the same under each.
SHELLS = [sh for sh in ("sh", "dash", "bash") if shutil.which(sh)]
# A refusal carrying a backslash escape: forwarded through `echo` under dash,
# it would arrive cut short at the `\c`.
REFUSAL = "sudo: a password is required \\c (sudo -n)"


def _fake_sudo_env(tmp_path, fail: bool) -> dict:
    """PATH with a fake `sudo` that prints like nvidia-smi (or refuses like
    `sudo -n` without NOPASSWD), and HOME pointing at ``tmp_path``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    sudo = bin_dir / "sudo"
    sudo.write_text(
        "#!/bin/sh\n"
        # printf, not echo: dash's echo eats a leading `-n` (the first argument).
        'printf \'%s\\n\' "$*" >> "$HOME/sudo.log"\n'
        + (
            f"printf '%s\\n' '{REFUSAL}' >&2; exit 1\n"
            if fail
            else "printf '%s\\n' 'GPU clocks set for GPU 0000000F:01:00.0'\n"
        )
    )
    sudo.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)}


@pytest.mark.parametrize("shell", SHELLS)
def test_lock_command_records_the_marker_only_after_nvidia_smi_succeeds(tmp_path, shell):
    marker = tmp_path / ".cache" / "dgx-top" / "gpu-clock-lock"

    run = subprocess.run(
        [shell, "-c", collector.clock_lock_command(2200)],
        env=_fake_sudo_env(tmp_path, fail=True),
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0
    assert REFUSAL in run.stderr  # forwarded intact
    assert not marker.exists()

    run = subprocess.run(
        [shell, "-c", collector.clock_lock_command(2200)],
        env=_fake_sudo_env(tmp_path, fail=False),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    content = marker.read_text()
    assert content.startswith("0,2200 ") and content.split()[-1].isdigit()  # apply time
    boot_id = Path("/proc/sys/kernel/random/boot_id")
    if boot_id.exists():  # Linux: the marker the poll reads back is a current lock
        section = f"boot {boot_id.read_text().strip()}\nlock {content}"
        assert collector._parse_clock_lock(section)[0] == 2200.0
    assert (tmp_path / "sudo.log").read_text().splitlines() == [
        "-n nvidia-smi -lgc 0,2200",
        "-n nvidia-smi -lgc 0,2200",
    ]


@pytest.mark.parametrize("shell", SHELLS)
def test_reset_command_removes_the_marker_only_after_nvidia_smi_succeeds(tmp_path, shell):
    marker = tmp_path / ".cache" / "dgx-top" / "gpu-clock-lock"
    marker.parent.mkdir(parents=True)
    marker.write_text(f"0,2200 {BOOT} 100\n")

    run = subprocess.run(
        [shell, "-c", collector.clock_reset_command()],
        env=_fake_sudo_env(tmp_path, fail=True),
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0 and REFUSAL in run.stderr
    assert marker.exists()

    run = subprocess.run(
        [shell, "-c", collector.clock_reset_command()],
        env=_fake_sudo_env(tmp_path, fail=False),
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert not marker.exists()
    assert (tmp_path / "sudo.log").read_text().splitlines() == [
        "-n nvidia-smi -rgc",
        "-n nvidia-smi -rgc",
    ]


async def test_set_clock_lock_reports_each_node_and_never_stops_at_a_failure(monkeypatch):
    units = {
        1: {"label": "spark-1", "ssh_target": "head", "vllm_url": "http://h:8000"},
        2: {"label": "spark-2", "ssh_target": "worker", "vllm_url": "http://w:8000"},
        3: {"label": "spark-3", "ssh_target": "worker-2", "vllm_url": "http://w2:8000"},
    }
    calls: list[tuple[str, str]] = []

    async def fake_ssh_run(target, cmd):
        calls.append((target, cmd))
        if target == "worker":
            raise RuntimeError("\nsudo: a password is required\nsudo: 1 incorrect attempt")
        if target == "worker-2":
            raise asyncio.TimeoutError()
        return ""

    monkeypatch.setattr(collector.config, "SIMULATION_NODES", None)
    with patch.object(collector, "SPARK_UNITS", units):
        with patch.object(collector, "_ssh_run", side_effect=fake_ssh_run):
            locked = await collector.set_clock_lock(2300)
            calls_lock = list(calls)
            calls.clear()
            reset = await collector.set_clock_lock(None)

    assert locked == [
        ("spark-1", None),
        ("spark-2", "sudo: a password is required"),
        ("spark-3", "TimeoutError"),
    ]
    assert sorted(t for t, _ in calls_lock) == ["head", "worker", "worker-2"]
    assert all(cmd == collector.clock_lock_command(2300) for _, cmd in calls_lock)
    assert [label for label, err in reset if err is None] == ["spark-1"]
    assert all(cmd == collector.clock_reset_command() for _, cmd in calls)


async def test_set_clock_lock_under_simulation_locks_the_simulated_cluster(monkeypatch):
    import simulation

    units = {1: {"label": "spark-1", "ssh_target": "sim-1", "vllm_url": "http://sim-1:8000"}}
    ssh = AsyncMock()
    monkeypatch.setattr(collector.config, "SIMULATION_NODES", 3)
    try:
        with patch.object(collector, "SPARK_UNITS", units):
            with patch.object(collector, "_ssh_run", ssh):
                assert await collector.set_clock_lock(2200) == [("spark-1", None)]
                for _ in range(5):
                    for u in simulation.simulate_cluster(3).units:
                        assert u.gpu_clock_lock_mhz == 2200.0
                        assert 0 < u.gpu_clock_mhz <= 2200.0
                assert await collector.set_clock_lock(None) == [("spark-1", None)]
                units_after = simulation.simulate_cluster(3).units
        assert all(u.gpu_clock_lock_mhz == 0.0 for u in units_after)
        ssh.assert_not_called()
    finally:
        simulation.set_clock_lock(0)


# ─── Memory plan from the engine's startup log ───────────────────────

REAL_FETCH_STACK_LOG = collector._fetch_stack_log
GIB = 1024**3

VLLM_LOG = (
    "(Worker_TP0 pid=11) INFO 01-02 03:04:05 [gpu_model_runner.py:1] "
    "Model loading took 70.00 GiB memory and 100.0 seconds\n"
    "(Worker_TP0 pid=11) INFO 01-02 03:04:06 [gpu_worker.py:2] Available KV cache memory: 20.00 GiB\n"
    "(Worker_TP0 pid=11) INFO 01-02 03:04:07 [gpu_model_runner.py:3] "
    "Graph capturing finished in 2 secs, took 0.50 GiB\n"
    "(APIServer pid=1) INFO 01-02 03:04:08 [api_server.py:4] Starting vLLM server\n"
    # a later launch: smaller model, new KV pool, a negative graph delta
    "(Worker_TP0 pid=22) INFO 01-03 03:04:05 [gpu_model_runner.py:1] "
    "Model loading took 60.94 GiB memory and 176.2 seconds\n"
    "(Worker_TP0 pid=22) INFO 01-03 03:04:06 [gpu_worker.py:2] Available KV cache memory: 37.46 GiB\n"
    "(Worker_TP0 pid=22) INFO 01-03 03:04:07 [gpu_model_runner.py:3] "
    "Graph capturing finished in 2 secs, took -0.31 GiB\n"
)

SGLANG_LOG = (
    "[2026-01-02 03:04:05 TP0 EP0] Load weight end. elapsed=364.18 s, type=ExampleForCausalLM, "
    "quant=fp8, avail mem=40.10 GB, mem usage=71.63 GB.\n"
    "[2026-01-02 03:04:06 TP0 EP0] Load weight end. elapsed=61.79 s, type=ExampleForCausalLMDraft, "
    "quant=fp8, avail mem=38.15 GB, mem usage=2.05 GB.\n"
    "[2026-01-02 03:04:07 TP0] KV Cache is allocated. dtype: torch.float8_e4m3fn, "
    "#tokens: 239596, K size: 1.83 GB, V size: 1.83 GB\n"
    "[2026-01-02 03:04:08 TP0] Capture cuda graph end. Time elapsed: 12.00 s. "
    "mem usage=0.75 GB. avail mem=30.00 GB.\n"
)

TENSORFOLD_LOG = (
    "[tensorfold] CUDA sm_121 device 0 (Example GPU, memory shared with the host): model 81.62 GiB; "
    "1 stream at once, the engine's own and 0 more taking 551 pages of 512 rows (13.30 GiB) as they "
    "need them (enough for one at a 281600-token window), 48 MiB fixed each, of 26.4 GiB left "
    "after a 6.0 GiB reserve; prompts in passes of up to 4096 rows, a 2.0 GiB prompt cache\n"
)

# A vLLM launch that pins the pool with kv_cache_memory_bytes: the profiler's
# "Available KV cache memory" line never appears.
VLLM_KV_BYTES_LOG = (
    "(Worker_TP0 pid=153) INFO 11-05 04:31:22 [model_runner.py:522] "
    "Model loading took 71.67 GiB memory and 33.966811 seconds\n"
    "(Worker_TP0 pid=153) INFO 11-05 04:31:41 [gpu_worker.py:711] Initial free memory "
    "111.45 GiB, reserved 10.5 GiB memory for KV Cache as specified by kv_cache_memory_bytes "
    "config and skipped memory profiling.\n"
    "(Worker_TP0 pid=153) INFO 11-05 04:31:51 [model_runner.py:1452] "
    "Graph capturing finished in 9 secs, took 0.02 GiB\n"
)


def test_parse_stack_log_vllm_latest_launch_wins_and_negative_graph_clamps():
    # The window holds two launches. The load line after launch 1's plan starts
    # launch 2, so launch 2 wins (its negative graph delta clamps to 0) and the
    # older, larger model must not leak into the plan.
    weights, kv, graphs = collector._parse_stack_log(VLLM_LOG)
    assert weights == int(60.94 * GIB)
    assert kv == int(37.46 * GIB)
    assert graphs == 0


def test_parse_stack_log_vllm_older_build_wording_and_ansi():
    text = (
        "\x1b[36m(Worker_TP0 pid=1)\x1b[0m INFO 01-02 03:04:05 [model_runner.py:374] "
        "Model loading took 82.01 GiB and 323.66 seconds\n"
        "\x1b[36m(Worker_TP0 pid=1)\x1b[0m INFO 01-02 03:04:07 [model_runner.py:9] "
        "Graph capturing finished in 38 secs, took 1.01 GiB\n"
    )
    assert collector._parse_stack_log(text) == (int(82.01 * GIB), 0, int(1.01 * GIB))


def test_parse_stack_log_sglang_ignores_drafter_and_sums_k_and_v():
    weights, kv, graphs = collector._parse_stack_log(SGLANG_LOG)
    assert weights == int(71.63 * GIB)
    assert kv == int((1.83 + 1.83) * GIB)
    assert graphs == int(0.75 * GIB)


def test_parse_stack_log_tensorfold_has_no_graphs():
    assert collector._parse_stack_log(TENSORFOLD_LOG) == (int(81.62 * GIB), int(13.30 * GIB), 0)


def test_parse_stack_log_vllm_kv_cache_memory_bytes_pool():
    assert collector._parse_stack_log(VLLM_KV_BYTES_LOG) == (
        int(71.67 * GIB),
        int(10.5 * GIB),
        int(0.02 * GIB),
    )


def test_parse_stack_log_only_the_last_sixteen_matching_lines_count():
    old = "(Worker_TP0 pid=1) INFO x [a.py:1] Model loading took 99.00 GiB memory and 1 seconds\n"
    filler = "(Worker_TP0 pid=2) INFO x [a.py:2] Available KV cache memory: 5.00 GiB\n"
    noise = "unrelated line\n" * 50
    text = old + noise + filler * 16
    # 16 matching lines after the old load: it fell out of the window.
    assert collector._parse_stack_log(text) == (0, 5 * GIB, 0)
    assert collector._parse_stack_log(old + filler * 15)[0] == 99 * GIB


@pytest.mark.parametrize("text", ["", "no engine here\n", "Model loading took lots\n", "\x1b[0m\n"])
def test_parse_stack_log_no_match_is_zeros(text):
    assert collector._parse_stack_log(text) == (0, 0, 0)


@pytest.mark.skipif(shutil.which("grep") is None, reason="grep required")
def test_stack_log_pattern_selects_exactly_the_lines_the_parser_reads():
    lines = [
        line
        for line in (VLLM_LOG + VLLM_KV_BYTES_LOG + SGLANG_LOG + TENSORFOLD_LOG).splitlines()
        if "Starting vLLM server" not in line
    ]
    decoys = [
        "Model loading took many seconds",
        "Available KV cache memory: unknown",
        "reserved 10.5 GiB memory for something else",
        "KV Cache is allocated.",
        "Load weight end. elapsed=1 s, no usage",
        "[tensorfold] listening on :8000",
        "(Worker_TP0 pid=1) INFO Starting to load model",
    ]
    out = subprocess.run(
        ["grep", "-a", "-E", collector._STACK_LOG_PATTERN],
        input="\n".join(decoys + lines + decoys) + "\n",
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert out == lines


def test_stack_log_command_per_mode():
    assert collector._stack_log_command("off", 8000) is None
    pattern = collector._STACK_LOG_PATTERN

    file_cmd = collector._stack_log_command("/srv/engine/logs/rank-0.log", 8000)
    assert file_cmd == (
        f"grep -a -E {shlex.quote(pattern)} /srv/engine/logs/rank-0.log | tail -n 16"
    )

    docker_cmd = collector._stack_log_command("docker:engine-1", 8000)
    assert docker_cmd == (
        f"docker logs engine-1 2>&1 | grep -a -E {shlex.quote(pattern)} | tail -n 16"
    )

    auto = collector._stack_log_command(None, 8000)
    assert 'ss -H -ltnp "sport = :8000"' in auto
    assert "readlink" not in auto  # the fd survives a rotated path
    assert "f=/proc/$pid/fd/1" in auto
    assert '[ -f "$f" ]' in auto  # only a regular file is grepped
    assert auto.endswith("; true")  # nothing found is success, not an ssh failure
    for cmd in (file_cmd, docker_cmd, auto):
        assert subprocess.run(["sh", "-n", "-c", cmd]).returncode == 0


def test_stack_log_command_quotes_hostile_values():
    hostile_docker = collector._stack_log_command("docker:x; touch /tmp/pwned #", 80)
    hostile_file = collector._stack_log_command("/srv/a b/$(touch pwned)'.log", 80)
    assert shlex.split(hostile_docker)[:3] == ["docker", "logs", "x; touch /tmp/pwned #"]
    # the hostile path is one argv element of grep, never shell syntax
    argv = shlex.split(hostile_file.split(" | ")[0])
    assert argv[-1] == "/srv/a b/$(touch pwned)'.log"
    assert len(argv) == 5


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/<pid>/fd/1")
def test_stack_log_auto_detect_reads_the_open_fd(tmp_path):
    # The default mode resolves the listener's stdout fd. Reading the fd
    # directly survives the path being unlinked (readlink would then return a
    # " (deleted)" name and the old command would print nothing).
    log = tmp_path / "engine.log"
    log.write_text(VLLM_LOG)
    with open(log, "ab") as out:  # append: keep the fixture, do not truncate
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=out,
            stderr=subprocess.DEVNULL,
        )
    log.unlink()  # only the child's open fd still names the plan
    try:
        bindir = tmp_path / "bin"
        bindir.mkdir()
        fake_ss = bindir / "ss"
        fake_ss.write_text(
            "#!/bin/sh\n"
            "echo 'LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:* "
            f'users:(("python",pid={proc.pid},fd=1))\'\n'
        )
        fake_ss.chmod(0o755)
        env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
        cmd = collector._stack_log_command(None, 8000)
        out_text = subprocess.run(
            ["sh", "-c", cmd], capture_output=True, text=True, env=env, check=True
        ).stdout
    finally:
        proc.kill()
        proc.wait()
    assert collector._parse_stack_log(out_text) == (
        int(60.94 * GIB),
        int(37.46 * GIB),
        0,
    )


@pytest.mark.skipif(shutil.which("grep") is None, reason="grep required")
def test_stack_log_command_runs_for_a_file_and_keeps_the_last_sixteen(tmp_path):
    log = tmp_path / "rank 0.log"
    log.write_text(
        "boot noise\n"
        + "".join(
            f"(Worker_TP0 pid=1) INFO x [a.py:1] Available KV cache memory: {i}.00 GiB\n"
            for i in range(1, 21)
        )
    )
    cmd = collector._stack_log_command(str(log), 8000)
    out = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, check=True).stdout
    assert len(out.splitlines()) == 16
    assert collector._parse_stack_log(out) == (0, 20 * GIB, 0)


@pytest.mark.parametrize(
    "url, port",
    [
        ("http://example.com:8000", 8000),
        ("http://example.com", 80),
        ("https://example.com", 443),
        ("https://example.com:8443", 8443),
        ("http://example.com:99999", 80),
    ],
)
def test_endpoint_port(url, port):
    assert collector._endpoint_port(url) == port


async def test_fetch_stack_log_caches_results_and_failures_for_the_ttl(monkeypatch):
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    clock = [1000.0]
    monkeypatch.setattr(collector.time, "monotonic", lambda: clock[0])
    ssh = AsyncMock(return_value=VLLM_LOG)
    monkeypatch.setattr(collector, "_ssh_run", ssh)

    first = await REAL_FETCH_STACK_LOG("node-a", None, 8000)
    assert first == (int(60.94 * GIB), int(37.46 * GIB), 0)
    clock[0] += collector.STACK_LOG_TTL - 1
    assert await REAL_FETCH_STACK_LOG("node-a", None, 8000) == first
    assert ssh.await_count == 1
    # another node, port or log is its own entry
    await REAL_FETCH_STACK_LOG("node-b", None, 8000)
    await REAL_FETCH_STACK_LOG("node-a", None, 8001)
    await REAL_FETCH_STACK_LOG("node-a", "/srv/engine/logs/rank-0.log", 8000)
    assert ssh.await_count == 4
    # expiry re-reads
    clock[0] += 2
    await REAL_FETCH_STACK_LOG("node-a", None, 8000)
    assert ssh.await_count == 5

    # a failure is the zero plan and is cached too: no ssh per poll
    ssh.reset_mock(side_effect=True)
    ssh.side_effect = RuntimeError("ssh: connection refused")
    clock[0] += 1000
    assert await REAL_FETCH_STACK_LOG("node-a", None, 8000) == (0, 0, 0)
    assert await REAL_FETCH_STACK_LOG("node-a", None, 8000) == (0, 0, 0)
    assert ssh.await_count == 1


async def test_fetch_stack_log_off_never_opens_ssh(monkeypatch):
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    ssh = AsyncMock(return_value=VLLM_LOG)
    monkeypatch.setattr(collector, "_ssh_run", ssh)
    assert await REAL_FETCH_STACK_LOG("node-a", "off", 8000) == (0, 0, 0)
    ssh.assert_not_awaited()


async def test_set_unit_endpoint_drops_the_units_cached_log(tmp_path, monkeypatch):
    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    host = collector.SPARK_UNITS[1]["ssh_target"]
    monkeypatch.setattr(
        collector,
        "_stack_log_cache",
        {(host, None, 8000): (1.0, (1, 2, 3)), ("other-host", None, 8000): (1.0, (4, 5, 6))},
    )
    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
    assert list(collector._stack_log_cache) == [("other-host", None, 8000)]


def _plan_units(log=None, phys_gib=96):
    return {
        1: {
            "label": "spark-1",
            "ssh_target": "tester@spark.test",
            "vllm_url": "http://spark.test:8000",
            "worker": False,
            "log": log,
            "phys_gib": phys_gib,
        }
    }


async def _poll_plan(fetch, telemetry):
    with patch.object(collector, "SPARK_UNITS", _plan_units()):
        with patch.object(collector, "_fetch_metrics", AsyncMock(side_effect=OSError("down"))):
            with patch.object(collector, "fetch_engine_load", AsyncMock(return_value=None)):
                with patch.object(collector, "_fetch_telemetry", AsyncMock(return_value=telemetry)):
                    with patch.object(collector, "_fetch_stack_log", fetch):
                        return await collector.poll_unit(1)


def _thrash_output() -> str:
    # MemTotal 100 GiB, MemAvailable 40 GiB (kB); layout as MemoryThrashParseTests
    return (
        "33554432 10737418 1048576 41943040 10485760 104857600\n"
        "1200 800 450 0 5 0 0 150000 118500 200 300\n"
        "0.05 2800000\n"
        "0.02 1200000\n"
    )


async def test_poll_unit_fills_the_memory_plan_when_the_log_yields_one():
    telemetry = {"gpu_output": _gpu_line(2190), "thrash_output": _thrash_output()}
    probe = AsyncMock(return_value=(60 * GIB, 20 * GIB, GIB))
    s = await _poll_plan(probe, telemetry)
    assert s.mem_total_bytes == 100 * GIB
    assert (s.mem_weights_bytes, s.mem_kv_pool_bytes, s.mem_graphs_bytes) == (
        60 * GIB,
        20 * GIB,
        GIB,
    )
    assert s.mem_phys_bytes == 96 * GIB
    probe.assert_awaited_once_with("tester@spark.test", None, 8000)


async def test_poll_unit_without_memory_reading_leaves_the_plan_unset():
    probe = AsyncMock(return_value=(60 * GIB, 20 * GIB, GIB))
    s = await _poll_plan(probe, {"gpu_output": _gpu_line(2190)})
    assert s.online
    assert (s.mem_weights_bytes, s.mem_kv_pool_bytes, s.mem_graphs_bytes, s.mem_phys_bytes) == (
        0,
        0,
        0,
        0,
    )


async def test_poll_unit_survives_a_failing_log_read_through_the_real_fetch(monkeypatch):
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    monkeypatch.setattr(collector, "_ssh_run", AsyncMock(side_effect=OSError("ssh: no route")))
    telemetry = {"gpu_output": _gpu_line(2190), "thrash_output": _thrash_output()}
    s = await _poll_plan(REAL_FETCH_STACK_LOG, telemetry)
    assert s.online
    assert (s.mem_weights_bytes, s.mem_kv_pool_bytes, s.mem_graphs_bytes) == (0, 0, 0)


# ─── Soft deadline: nothing waits on a node that cannot answer ───────


async def test_poll_cluster_publishes_landed_units_at_the_soft_deadline(tmp_path, monkeypatch):
    import config

    path = tmp_path / "config.toml"
    path.write_text(
        '[[nodes]]\nlabel = "head"\nssh_target = "head"\nvllm_url = "http://192.0.2.10:8000"\n'
        '[[nodes]]\nlabel = "worker"\nssh_target = "worker"\n'
        'vllm_url = "http://192.0.2.11:8000"\nworker = true\n'
    )
    config.configure(path)
    _isolate_rate_state(monkeypatch)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    never = asyncio.Event()

    async def fake_poll_unit(uid):
        if uid == 2:
            await never.wait()  # a node that cannot answer
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    try:
        # wait_for turns "waited for the dead node" into a failure, not a hang
        stats = await asyncio.wait_for(collector.poll_cluster(), 2.0)
    finally:
        never.set()
        await asyncio.sleep(0)

    landed, waiting = stats.units
    assert landed.model_hosted and not landed.pending
    assert waiting.pending and not waiting.online
    assert (waiting.label, waiting.is_worker) == ("worker", True)


async def test_a_straggler_is_polled_once_and_rated_at_landing(tmp_path, monkeypatch):
    import types

    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(collector, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    gate = asyncio.Event()
    polls = {1: 0, 2: 0}

    async def fake_poll_unit(uid):
        polls[uid] += 1
        if uid == 2 and polls[2] == 1:
            await gate.wait()  # the first poll of unit 2 cannot answer
        return _hosted(1000.0 + 100.0 * clock[0])  # a steady 100 tok/s

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    first = await asyncio.wait_for(collector.poll_cluster(), 2.0)
    assert [u.pending for u in first.units] == [False, True]

    # Later calls neither start the straggler again nor wait for it (the
    # deadline is long here: waiting for it would run into the wait_for).
    clock[0] = 10.0
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 5.0)
    second = await asyncio.wait_for(collector.poll_cluster(), 1.0)
    assert polls == {1: 2, 2: 1}
    assert [u.pending for u in second.units] == [False, True]

    clock[0] = 12.0
    gate.set()
    await asyncio.sleep(0.01)  # the straggler lands at t=12 ...
    clock[0] = 20.0  # ... and is picked up by the call at t=20
    third = await asyncio.wait_for(collector.poll_cluster(), 1.0)
    # the node starts its next poll at once instead of idling until the next call
    await asyncio.sleep(0)  # wait_for runs the call inline on 3.12+: let that poll begin
    assert polls == {1: 3, 2: 2}
    landed = third.units[1]
    assert not landed.pending and landed.generation_tokens_total == 1000.0 + 100.0 * 12
    await asyncio.sleep(0)  # that poll lands at t=20 ...

    clock[0] = 30.0  # ... and is published by the call at t=30
    fourth = await asyncio.wait_for(collector.poll_cluster(), 1.0)
    # Each sample is rated at the time it landed (t=12, then t=20): 800 tokens
    # over 8 s. Stamped when harvested (t=20, then t=30) it would read 80.
    assert abs(fourth.units[1].throughput_tok_s - 100.0) < 1e-9


async def test_a_switch_drops_the_carried_snapshot(tmp_path, monkeypatch):
    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    gate = asyncio.Event()
    stuck = [False]
    polled_urls: list[str] = []

    async def fake_poll_unit(uid):
        polled_urls.append(collector.SPARK_UNITS[uid]["vllm_url"])
        if stuck[0]:
            await gate.wait()
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    try:
        first = await asyncio.wait_for(collector.poll_cluster(), 2.0)
        assert first.units[0].model_hosted  # landed under the old endpoint

        stuck[0] = True
        carried = await asyncio.wait_for(collector.poll_cluster(), 2.0)
        # the new poll is still running: the unit is shown from its last landing
        assert carried.units[0].model_hosted and not carried.units[0].pending

        collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
        after = await asyncio.wait_for(collector.poll_cluster(), 2.0)
    finally:
        gate.set()
        await asyncio.sleep(0)

    # never the old engine's numbers under the new endpoint ...
    assert after.units[0].pending and not after.units[0].model_hosted
    # ... and the old endpoint's unfinished poll was abandoned, not awaited
    assert polled_urls == [
        "http://192.0.2.10:8000",
        "http://192.0.2.10:8000",
        "http://192.0.2.10:8001",
    ]


async def test_poll_unit_does_not_wait_on_a_slow_engine_log(monkeypatch):
    monkeypatch.setattr(collector, "STACK_LOG_GRACE", 0.05)
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    release = asyncio.Event()

    async def slow_log(*_args):
        await release.wait()
        return (60 * GIB, 20 * GIB, GIB)

    telemetry = {"gpu_output": _gpu_line(2190), "thrash_output": _thrash_output()}
    try:
        s = await asyncio.wait_for(_poll_plan(slow_log, telemetry), 2.0)
        # the node's rows are in, the plan is simply not there yet
        assert s.online and s.mem_total_bytes == 100 * GIB
        assert (s.mem_weights_bytes, s.mem_kv_pool_bytes, s.mem_graphs_bytes) == (0, 0, 0)

        # an earlier read, however old, stands in for the one still running
        collector._stack_log_cache[("tester@spark.test", None, 8000)] = (
            0.0,
            (50 * GIB, 10 * GIB, 0),
        )
        s = await asyncio.wait_for(_poll_plan(slow_log, telemetry), 2.0)
        assert (s.mem_weights_bytes, s.mem_kv_pool_bytes) == (50 * GIB, 10 * GIB)
    finally:
        release.set()
        await asyncio.sleep(0)


async def test_concurrent_stack_log_reads_share_one_ssh_session(monkeypatch):
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    release = asyncio.Event()

    async def slow_ssh(_target, _command):
        await release.wait()
        return VLLM_LOG

    ssh = AsyncMock(side_effect=slow_ssh)
    monkeypatch.setattr(collector, "_ssh_run", ssh)
    reads = [
        asyncio.ensure_future(REAL_FETCH_STACK_LOG("tester@spark.test", None, 8000))
        for _ in range(3)
    ]
    await asyncio.sleep(0.01)  # all three are waiting on the one read
    reads[0].cancel()  # one waiter leaving must not kill the read the others share
    release.set()
    plans = await asyncio.gather(*reads[1:])
    with pytest.raises(asyncio.CancelledError):
        await reads[0]

    expected = collector._parse_stack_log(VLLM_LOG)
    assert expected[0] > 0
    assert plans == [expected] * 2
    assert ssh.await_count == 1
    assert collector._stack_log_cache[("tester@spark.test", None, 8000)][1] == expected


async def test_the_engine_log_read_outlives_the_grace_and_serves_the_next_poll(monkeypatch):
    monkeypatch.setattr(collector, "STACK_LOG_GRACE", 0.05)
    monkeypatch.setattr(collector, "_stack_log_cache", {})
    release = asyncio.Event()

    async def slow_ssh(_target, _command):
        await release.wait()
        return VLLM_LOG

    monkeypatch.setattr(collector, "_ssh_run", AsyncMock(side_effect=slow_ssh))
    telemetry = {"gpu_output": _gpu_line(2190), "thrash_output": _thrash_output()}
    try:
        first = await asyncio.wait_for(_poll_plan(REAL_FETCH_STACK_LOG, telemetry), 2.0)
        assert first.mem_weights_bytes == 0  # not ready within the grace
    finally:
        release.set()
    await asyncio.sleep(0.01)  # the read finishes after that poll moved on
    second = await asyncio.wait_for(_poll_plan(REAL_FETCH_STACK_LOG, telemetry), 2.0)
    weights, kv, graphs = collector._parse_stack_log(VLLM_LOG)
    assert (second.mem_weights_bytes, second.mem_kv_pool_bytes, second.mem_graphs_bytes) == (
        weights,
        kv,
        graphs,
    )


async def test_a_slow_node_is_polled_every_tick_not_every_other(tmp_path, monkeypatch):
    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    gates: list[asyncio.Event] = []

    async def fake_poll_unit(uid):
        if uid == 2:
            gates.append(asyncio.Event())
            await gates[-1].wait()  # unit 2 always outlasts the deadline
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    try:
        first = await asyncio.wait_for(collector.poll_cluster(), 2.0)
        assert first.units[1].pending
        for tick in range(1, 4):
            gates[-1].set()
            await asyncio.sleep(0.01)  # the slow poll lands between ticks
            stats = await asyncio.wait_for(collector.poll_cluster(), 2.0)
            assert not stats.units[1].pending
            # published, and its next poll is already under way: never a whole idle tick
            await asyncio.sleep(0)  # wait_for runs the call inline on 3.12+: let that poll begin
            assert len(gates) == tick + 1
    finally:
        for gate in gates:
            gate.set()
        await asyncio.sleep(0)


async def test_pending_landed_reports_a_finished_poll_of_a_node_not_yet_shown(
    tmp_path, monkeypatch
):
    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    gate = asyncio.Event()

    async def fake_poll_unit(uid):
        if uid == 2 and not gate.is_set():
            await gate.wait()
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    try:
        await asyncio.wait_for(collector.poll_cluster(), 2.0)
        assert collector.pending_landed() is False  # unit 2 is still polling
        gate.set()
        await asyncio.sleep(0.01)
        assert collector.pending_landed() is True  # finished, not yet published
        await asyncio.wait_for(collector.poll_cluster(), 2.0)
        assert collector.pending_landed() is False  # published
    finally:
        gate.set()
        await asyncio.sleep(0)


async def test_a_raising_poll_does_not_strand_the_other_units(tmp_path, monkeypatch):
    _two_unit_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    broken = [True]

    async def fake_poll_unit(uid):
        if uid == 1 and broken[0]:
            raise RuntimeError("poll blew up")
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    with pytest.raises(RuntimeError, match="poll blew up"):
        await collector.poll_cluster()
    assert 2 in collector._landed  # the unit that landed was kept, not stranded behind the raise
    assert 1 not in collector._flights  # and the raising unit is polled afresh next time

    broken[0] = False
    stats = await collector.poll_cluster()
    assert [u.pending for u in stats.units] == [False, False]


async def test_an_abandoned_flight_that_fails_is_not_reported_as_lost(tmp_path, monkeypatch):
    import gc

    _switch_config(tmp_path)
    _isolate_rate_state(monkeypatch)
    monkeypatch.setattr(collector, "POLL_SOFT_DEADLINE", 0.05)
    reported: list[str] = []
    asyncio.get_running_loop().set_exception_handler(
        lambda _loop, context: reported.append(str(context.get("message")))
    )
    gate = asyncio.Event()
    calls = [0]

    async def fake_poll_unit(uid):
        calls[0] += 1
        if calls[0] == 1:
            await gate.wait()
            raise RuntimeError("the old endpoint went away")
        return _hosted(1000.0)

    monkeypatch.setattr(collector, "poll_unit", fake_poll_unit)
    await asyncio.wait_for(collector.poll_cluster(), 2.0)  # the first poll cannot answer
    collector.set_unit_endpoint(1, "http://192.0.2.10:8001", None)
    await asyncio.wait_for(collector.poll_cluster(), 2.0)  # abandons it, polls the new endpoint
    gate.set()
    await asyncio.sleep(0.01)  # the abandoned poll now fails with nobody waiting
    gc.collect()
    assert reported == []
