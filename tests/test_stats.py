"""Cluster aggregation rules for engine throughput (issue #34)."""

from stats import ClusterStats, SparkUnitStats


def _unit(
    label: str,
    endpoint: str,
    counter: float,
    gen: float,
    prompt: float = 0.0,
    power: float = 0.0,
) -> SparkUnitStats:
    return SparkUnitStats(
        label=label,
        engine_endpoint=endpoint,
        generation_tokens_total=counter,
        throughput_tok_s=gen,
        prompt_throughput_tok_s=prompt,
        power_w=power,
    )


def test_one_endpoint_polled_by_two_units_counts_once():
    head = _unit("head", "http://head:8000", 1000, 100, 400)
    worker = _unit("worker", "http://head:8000", 1000, 100, 400)
    stats = ClusterStats(units=[head, worker])

    assert stats.total_throughput == 100
    assert stats.total_prompt_throughput == 400


def test_endpoint_identity_ignores_a_trailing_slash():
    head = _unit("head", "http://head:8000", 1000, 100, 400)
    worker = _unit("worker", "http://head:8000/", 1000, 100, 400)
    stats = ClusterStats(units=[head, worker])

    assert stats.total_throughput == 100
    assert stats.total_prompt_throughput == 400


def test_failed_duplicate_does_not_zero_the_endpoint():
    head = _unit("head", "http://head:8000", 1000, 100, 400)
    failed = _unit("worker", "http://head:8000", 0, 0)
    stats = ClusterStats(units=[head, failed])

    assert stats.total_throughput == 100
    assert stats.total_prompt_throughput == 400


def test_the_largest_counter_is_the_endpoint_representative():
    # Counter and rate orders are inverted on purpose: a rate-max mutant
    # would pick the stale unit's 50 instead of the fresh unit's 20.
    stale = _unit("head", "http://head:8000", 100, 50, 200)
    fresh = _unit("worker", "http://head:8000", 200, 20, 80)
    stats = ClusterStats(units=[stale, fresh])

    assert stats.total_throughput == 20
    assert stats.total_prompt_throughput == 80


def test_a_recovered_duplicate_does_not_zero_a_rated_endpoint():
    # The worker resumed with the largest counter but its baseline was reset
    # by the failed poll; the head still carries the measurable rate.
    recovered = _unit("worker", "http://head:8000", 300, 0, 0)
    head = _unit("head", "http://head:8000", 200, 100, 400)
    stats = ClusterStats(units=[recovered, head])

    assert stats.total_throughput == 100
    assert stats.total_prompt_throughput == 400


def test_distinct_endpoints_are_summed():
    head = _unit("head", "http://head:8000", 1000, 100, 400)
    other = _unit("other", "http://other:8000", 1000, 50, 200)
    stats = ClusterStats(units=[head, other])

    assert stats.total_throughput == 150
    assert stats.total_prompt_throughput == 600


def test_distinct_paths_on_one_host_are_distinct_endpoints():
    # The URL is the identity, not its host: two engines on one Spark must
    # both count. A netloc/hostname-keyed mutant collapses these to one.
    first = _unit("head", "http://spark:8000/v1", 1000, 100, 400)
    second = _unit("other", "http://spark:8000/v2", 1000, 50, 200)
    stats = ClusterStats(units=[first, second])

    assert stats.total_throughput == 150
    assert stats.total_prompt_throughput == 600


def test_mixed_rated_and_endpointless_units_are_all_counted():
    endpoint = _unit("head", "http://head:8000", 1000, 100, 400)
    standalone = _unit("hardware", "", 0, 10, 40)
    stats = ClusterStats(units=[endpoint, standalone])

    assert stats.total_throughput == 110
    assert stats.total_prompt_throughput == 440


def test_units_without_an_endpoint_are_summed_individually():
    first = _unit("sim-1", "", 100, 10, 40)
    second = _unit("sim-2", "", 100, 5, 20)
    stats = ClusterStats(units=[first, second])

    assert stats.total_throughput == 15
    assert stats.total_prompt_throughput == 60


def test_hardware_power_still_sums_every_card():
    head = _unit("head", "http://head:8000", 1000, 100, 400, power=100)
    worker = _unit("worker", "http://head:8000", 1000, 100, 400, power=200)
    stats = ClusterStats(units=[head, worker])

    assert stats.total_power == 300
