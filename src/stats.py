from __future__ import annotations

import enum
from dataclasses import dataclass, field


@dataclass
class TopologyPort:
    """A single InfiniBand or RoCE port detected on a node."""

    device: str = ""
    port: str = ""
    state: str = ""
    link_layer: str = ""


@dataclass
class TopologyInterface:
    """A single network interface with link state detected on a node."""

    name: str = ""
    carrier: str = "0"
    mac: str = ""
    driver: str = ""


@dataclass
class TopologyInfo:
    """Derived cluster topology from per-node sysfs reads."""

    topology_type: str = "UNKNOWN"  # SINGLE, DUAL, RING, SWITCHED, UNKNOWN
    description: str = ""  # Human-readable summary
    ports: list[TopologyPort] = field(default_factory=list)
    interfaces: list[TopologyInterface] = field(default_factory=list)


@dataclass
class SparkUnitStats:
    label: str = ""
    is_worker: bool = False
    # Configured engine base URL for this unit; "" = hardware-only or unknown.
    engine_endpoint: str = ""
    # Placeholder for a node whose first poll has not landed yet (the dashboard
    # does not wait for a slow or unreachable node): "not known yet", not "offline".
    pending: bool = False
    model_hosted: bool = False
    model_name: str = ""
    model_source: str = "vllm"  # engine family: "vllm" / "sglang" / "tensorfold" / "rexl"
    model_metrics: bool = True  # False = load-only endpoint (no token counters)
    kv_cache_pct: float = -1.0  # 0-100; -1 = no reading (gauge absent/rejected, /get_load)
    kv_total_blocks: int = 0  # from cache_config_info num_gpu_blocks (vLLM only; 0 on SGLang)
    kv_block_size: int = 0  # tokens per block
    kv_total_tokens: int = 0  # KV capacity: vLLM tokens/blocks×size, SGLang max_total_num_tokens
    kv_prefix_hit_rate: float = -1.0  # prefix cache hit rate 0-100, -1 = unavailable
    kv_cache_free_blocks: int = 0  # free blocks = kv_total_blocks * (1 - usage_pct)
    kv_cache_used_tokens: int = 0  # used token capacity (SGLang num_used_tokens when stated)
    prefix_queries_total: float = 0.0  # cumulative vllm:prefix_cache_queries_total (vLLM only)
    prefix_hits_total: float = 0.0  # cumulative vllm:prefix_cache_hits_total (vLLM only)
    requests_running: int = 0
    requests_waiting: int = 0
    ttft_p50_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    itl_p50_ms: float = 0.0
    itl_p99_ms: float = 0.0
    generation_tokens_total: float = 0.0
    throughput_tok_s: float = 0.0
    # Prompt token tracking (from Spark Monitor inspiration)
    prompt_tokens_total: float = 0.0
    prompt_throughput_tok_s: float = 0.0
    prompt_gen_ratio: float = 0.0
    gpu_util_pct: float = 0.0
    mem_util_pct: float = 0.0
    gpu_mem_pct: float = 0.0
    mem_used_bytes: int = 0
    mem_total_bytes: int = 0
    power_w: float = 0.0
    temp_c: float = 0.0
    cpu_temp_c: float = 0.0
    online: bool = False
    cpu_cores_total: int = 0
    cpu_cores_util: list[float] = field(default_factory=list)
    # Current GPU SM clock (MHz) from nvidia-smi clocks.current.sm; 0 = unavailable.
    gpu_clock_mhz: float = 0.0
    # GPU clock ceiling (MHz) dgx-top locked on this node: its marker matches
    # the current boot and the SM clock has not exceeded it. The driver cannot
    # read a lock back, so 0 means "no lock recorded", not "unlocked".
    gpu_clock_lock_mhz: float = 0.0
    # Aggregate RoCE/InfiniBand RX/TX throughput across active ports (bytes/s).
    roce_rx_bps: float = 0.0
    roce_tx_bps: float = 0.0
    # Full-duplex wire capacity across active ports (bytes/s); 0 = unknown.
    roce_capacity_bps: float = 0.0
    error: str = ""
    # Per-node topology data (raw, for cluster-level derivation)
    topology_ports: list[TopologyPort] = field(default_factory=list)
    topology_interfaces: list[TopologyInterface] = field(default_factory=list)
    swap_total_kb: int = 0
    swap_used_kb: int = 0
    swap_cached_kb: int = 0
    swap_in_rate: float = 0.0
    swap_out_rate: float = 0.0
    majflt_rate: float = 0.0
    psi_some_avg10: float = 0.0
    psi_full_avg10: float = 0.0
    psi_full_total_delta: int = 0
    allocstall_total: int = 0
    allocstall_this_poll: int = 0
    kswapd_scan_rate: float = 0.0
    kswapd_steal_rate: float = 0.0
    workingset_refault_rate: float = 0.0
    mem_avail_kb: int = 0
    mem_free_kb: int = 0
    # Engine memory plan, parsed from the engine's own startup log over SSH
    # (collector._fetch_stack_log). Per-node (per-rank) bytes; 0 = unknown.
    mem_weights_bytes: int = 0
    mem_kv_pool_bytes: int = 0
    mem_graphs_bytes: int = 0
    # Physical RAM (settings.phys_gib); the part MemTotal does not report is
    # the stack's "reserved" slice. 0 = unknown (no reserved slice).
    mem_phys_bytes: int = 0


SWITCH_TEMP_ALERT = 80.0
"""°C at which a switch sensor becomes a critical finding (the node tiles'
``TEMP_ALERT``; duplicated here because the collector cannot import the app)."""


@dataclass
class SwitchPort:
    """One switch interface as the fabric rail shows it."""

    name: str  # RouterOS interface name, e.g. "qsfp56-dd-1-1"
    label: str  # display label: the config's override, else a derived short name
    running: bool = False
    rate: str = ""  # negotiated link rate as reported ("200Gbps"); "" = unknown
    rate_bps: float = 0.0  # ``rate`` in bits/s; 0 = unknown
    rx_bps: float = 0.0  # bits/s over the last poll interval
    tx_bps: float = 0.0
    rx_pps: float = 0.0
    tx_pps: float = 0.0
    queue_drops: int = 0  # tx-queue-drop increase over the last poll interval
    measured: bool = False  # True once a rate delta exists (second poll onward)
    disabled: bool = False  # True when the switch has the port disabled on purpose


@dataclass
class SwitchPsu:
    name: str  # "psu1"
    state: str = ""  # RouterOS psuN-state: "ok", "no-input", ...; "" = not reported
    watts: float = -1.0  # -1 = not reported
    volts: float = -1.0  # input voltage; -1 = not reported


@dataclass
class SwitchStats:
    """One monitored network switch. Readings the switch does not report keep
    their unknown sentinel: -1 for the fields consumers gate on >= 0
    (cpu_pct, hottest, watts, volts), "" / empty for the fields consumers
    gate on != "" / != empty (board, version, uptime, host, rate, fan_state),
    and 0 for the fields consumers gate on > 0 (cpu_mhz, cpu_count,
    mem_used_bytes, mem_total_bytes, rate_bps, queue_drops). Rate/pps fields
    are consumed behind ``measured`` (False = no rate delta exists). Renderers
    map every sentinel to ``—``, never 0."""

    label: str
    host: str = ""  # host part of the configured URL (the tile's meta tab)
    online: bool = False
    pending: bool = False  # first poll not landed yet
    error: str = ""  # why the last poll failed (offline only)
    board: str = ""  # RouterBOARD model name, e.g. "CRS326-24G-2S+"
    version: str = ""  # RouterOS version without the channel, e.g. "7.20.1"
    uptime: str = ""  # RouterOS duration string, e.g. "2d4h10m3s"
    cpu_pct: float = -1.0
    cpu_mhz: float = 0.0
    cpu_count: int = 0
    mem_used_bytes: int = 0
    mem_total_bytes: int = 0
    # Sensor name (RouterOS ``<name>-temperature`` with the suffix stripped:
    # "cpu", "switch", "phy", "board1", "psu1", ...) -> °C, in report order.
    temps: dict[str, float] = field(default_factory=dict)
    # Fan name (``<name>-speed`` stripped: "fan1", "psu2-fan") -> RPM.
    fans: dict[str, float] = field(default_factory=dict)
    fan_state: str = ""  # "ok" or the reported fault; "" = not reported
    psus: list[SwitchPsu] = field(default_factory=list)
    ports: list[SwitchPort] = field(default_factory=list)
    # (level, text) with level "crit" or "warn", most severe first:
    # ("crit", "dd3 link down"), ("warn", "psu1 no-input").
    findings: list[tuple[str, str]] = field(default_factory=list)

    @property
    def alarm(self) -> bool:
        """True when the switch needs attention: a finding, or unreachable
        once its first poll has landed."""
        return bool(self.findings) or (not self.online and not self.pending)

    @property
    def critical(self) -> bool:
        return any(level == "crit" for level, _ in self.findings)

    @property
    def hottest(self) -> float:
        """Highest sensor reading in °C, or -1 when none was reported."""
        return max(self.temps.values(), default=-1.0)


@dataclass
class ClusterStats:
    units: list[SparkUnitStats] = field(default_factory=list)
    topology: TopologyInfo = field(default_factory=TopologyInfo)
    switches: list[SwitchStats] = field(default_factory=list)

    def _engine_representatives(self) -> list[SparkUnitStats]:
        """One unit per distinct engine endpoint, plus every endpoint-less unit.

        An engine endpoint exposes one set of counters, so two cards polling it
        must not each contribute a rate. Within one endpoint the unit with the
        largest cumulative generation counter is authoritative (the same rule
        the per-model history uses), but a unit that just recovered from a
        failed poll has the largest counter and a not-yet-computed rate; prefer
        a unit that currently publishes a rate so that recovery cannot zero a
        live endpoint. If every unit is idle, the largest counter still wins.
        Units with no endpoint (hardware-only, simulated, or legacy snapshots)
        have no shared counters and are kept individually."""
        representatives: dict[str, SparkUnitStats] = {}
        standalone: list[SparkUnitStats] = []
        for unit in self.units:
            endpoint = unit.engine_endpoint.rstrip("/")
            if not endpoint:
                standalone.append(unit)
                continue
            current = representatives.get(endpoint)
            if current is None:
                representatives[endpoint] = unit
                continue
            unit_rated = unit.throughput_tok_s > 0 or unit.prompt_throughput_tok_s > 0
            current_rated = current.throughput_tok_s > 0 or current.prompt_throughput_tok_s > 0
            if unit_rated != current_rated:
                if unit_rated:
                    representatives[endpoint] = unit
                continue
            if unit.generation_tokens_total > current.generation_tokens_total:
                representatives[endpoint] = unit
        return [*standalone, *representatives.values()]

    @property
    def total_throughput(self) -> float:
        return sum(u.throughput_tok_s for u in self._engine_representatives())

    @property
    def total_prompt_throughput(self) -> float:
        return sum(u.prompt_throughput_tok_s for u in self._engine_representatives())

    @property
    def total_power(self) -> float:
        return sum(u.power_w for u in self.units)

    @property
    def avg_power(self) -> float:
        if not self.units:
            return 0.0
        return self.total_power / len(self.units)

    @property
    def max_temp(self) -> float:
        if not self.units:
            return 0.0
        return max(u.temp_c for u in self.units)

    @property
    def max_gpu_util(self) -> float:
        if not self.units:
            return 0.0
        return max(u.gpu_util_pct for u in self.units)

    @property
    def all_online(self) -> bool:
        return len(self.units) > 0 and all(u.online for u in self.units)

    def unit(self, idx: int) -> SparkUnitStats | None:
        try:
            return self.units[idx]
        except IndexError:
            return None

    @property
    def hosted_units(self) -> list[SparkUnitStats]:
        """Units that are hosting a model (have vLLM metrics)."""
        return [u for u in self.units if u.model_hosted]

    @property
    def throughput_measured(self) -> bool:
        """Whether any hosted unit reports token counters, i.e. whether the
        cluster's throughput sum is a measurement rather than a default.

        An endpoint without counters (SGLang started without
        ``--enable-metrics``) publishes no rate at all — its
        ``throughput_tok_s`` is the dataclass's 0.0, not a reading of zero —
        so the consumers that would otherwise paint "0 tok/s" ask this
        first and paint the unknown marker instead. Mirrors the per-model
        gate the serving history already applies (``model_metrics``)."""
        return any(u.model_metrics for u in self.hosted_units)

    @property
    def total_kv_capacity_tokens(self) -> int:
        """Total KV cache token capacity across all hosted units.
        In TP/DP setups, nodes share the same pool, so this is the
        first hosted unit's total (others would be duplicates). In a
        mixed-engine cluster a load-only unit states no capacity, so
        the first unit that states one wins; none does, 0."""
        for u in self.hosted_units:
            if u.kv_total_tokens > 0:
                return u.kv_total_tokens
        return 0

    @property
    def total_kv_used_tokens(self) -> int:
        """Total KV cache used tokens from the first hosted unit that
        states a used figure; -1 when none does. Used pairs with the
        capacity it belongs to — the two figures always come from the same
        unit, so a shared pool is never split across units. A unit that
        states a pool whose fill gauge was rejected states no used count
        (its 0 is the dataclass default, not an idle reading); a genuine
        idle pool has a known fill (0%) and its 0 surfaces. A unit with a
        used count but no capacity (SGLang's ``/get_load``) states a
        standalone measurement, which surfaces only when no unit states a
        pool — a capacityless count is never paired with another unit's
        denominator."""
        pool_units = [u for u in self.hosted_units if u.kv_total_tokens > 0]
        if pool_units:
            for u in pool_units:
                if u.kv_cache_pct >= 0 or u.kv_cache_used_tokens > 0:
                    return u.kv_cache_used_tokens
            return -1
        for u in self.hosted_units:
            if u.kv_cache_used_tokens > 0:
                return u.kv_cache_used_tokens
        return -1

    @property
    def kv_cache_pct(self) -> float:
        """Aggregate KV cache usage percentage from the first hosted unit
        with a known reading. In TP setups all nodes share the same pool,
        so the first unit that states its fill wins. The scans are
        per-attribute, so in a mixed-engine cluster the percentage and the
        token figures may describe different units' pools — no correct
        aggregation exists for heterogeneous pools, so each attribute
        reports its best reading. No hosted unit, or none with a reading,
        is no reading, not an empty pool: -1, like the unit-level sentinel
        and ``kv_prefix_hit_rate``."""
        for u in self.hosted_units:
            if u.kv_cache_pct >= 0:
                return u.kv_cache_pct
        return -1.0

    @property
    def kv_prefix_hit_rate(self) -> float:
        """Prefix cache hit rate from the first hosted unit with a known
        reading; -1 when none has one."""
        for u in self.hosted_units:
            if u.kv_prefix_hit_rate >= 0:
                return u.kv_prefix_hit_rate
        return -1.0

    @property
    def total_kv_blocks(self) -> int:
        """Block-pool size from the first hosted unit that states one
        (vLLM only — SGLang has no block concept); 0 when none does."""
        for u in self.hosted_units:
            if u.kv_total_blocks > 0:
                return u.kv_total_blocks
        return 0


class ThrashLevel(enum.IntEnum):
    OK = 0
    CAUTION = 1
    CRITICAL = 2


def compute_thrash_risk(stats: SparkUnitStats) -> tuple[ThrashLevel, str]:
    """Return (risk_level, reason_string). Multi-factor: any critical signal
    or 3+ caution signals -> CRITICAL. 2+ caution signals -> CAUTION."""
    signals: list[tuple[ThrashLevel, str]] = []

    # MemAvailable ratio
    if stats.mem_total_bytes > 0:
        avail_ratio = stats.mem_avail_kb * 1024 / stats.mem_total_bytes * 100
        if avail_ratio < 5:
            signals.append((ThrashLevel.CRITICAL, f"mem_avail={avail_ratio:.1f}%"))
        elif avail_ratio < 10:
            signals.append((ThrashLevel.CAUTION, f"mem_avail={avail_ratio:.1f}%"))

    # Swap used ratio
    if stats.swap_total_kb > 0:
        swap_used_pct = stats.swap_used_kb / stats.swap_total_kb * 100
        if swap_used_pct > 70:
            signals.append((ThrashLevel.CRITICAL, f"swap_used={swap_used_pct:.0f}%"))
        elif swap_used_pct > 30:
            signals.append((ThrashLevel.CAUTION, f"swap_used={swap_used_pct:.0f}%"))

    # SwapCached (refault churn indicator)
    if stats.swap_cached_kb > 2 * 1024 * 1024:
        signals.append((ThrashLevel.CRITICAL, f"swap_cache={stats.swap_cached_kb / 1e6:.1f}G"))
    elif stats.swap_cached_kb > 512 * 1024:
        signals.append((ThrashLevel.CAUTION, f"swap_cache={stats.swap_cached_kb / 1e6:.1f}G"))

    # PSI full avg10
    if stats.psi_full_avg10 > 1:
        signals.append((ThrashLevel.CRITICAL, f"PSI={stats.psi_full_avg10:.1f}%"))
    elif stats.psi_full_avg10 > 0.1:
        signals.append((ThrashLevel.CAUTION, f"PSI={stats.psi_full_avg10:.1f}%"))

    # Allocstall rate (direct reclaim)
    if stats.allocstall_this_poll > 10:
        signals.append((ThrashLevel.CRITICAL, f"allocstall={stats.allocstall_this_poll}/s"))
    elif stats.allocstall_this_poll > 1:
        signals.append((ThrashLevel.CAUTION, f"allocstall={stats.allocstall_this_poll}/s"))

    # kswapd efficiency (steal/scan ratio <70% means wasted scanning)
    if stats.kswapd_scan_rate > 0:
        ratio = (
            (stats.kswapd_steal_rate / stats.kswapd_scan_rate * 100)
            if stats.kswapd_scan_rate > 0
            else 100
        )
        if ratio < 70:
            signals.append((ThrashLevel.CRITICAL, f"kswapd_eff={ratio:.0f}%"))
        elif ratio < 90:
            signals.append((ThrashLevel.CAUTION, f"kswapd_eff={ratio:.0f}%"))

    # Major fault rate
    if stats.majflt_rate > 100:
        signals.append((ThrashLevel.CRITICAL, f"majflt={stats.majflt_rate:.0f}/s"))
    elif stats.majflt_rate > 10:
        signals.append((ThrashLevel.CAUTION, f"majflt={stats.majflt_rate:.0f}/s"))

    critical_count = sum(1 for lvl, _ in signals if lvl == ThrashLevel.CRITICAL)
    caution_count = sum(1 for lvl, _ in signals if lvl == ThrashLevel.CAUTION)
    reasons = "; ".join(desc for _, desc in signals)

    if critical_count > 0 or caution_count >= 3:
        return (ThrashLevel.CRITICAL, reasons)
    elif caution_count >= 2:
        return (ThrashLevel.CAUTION, reasons)
    return (ThrashLevel.OK, reasons)


@dataclass(frozen=True)
class MemStack:
    """Where one node's memory goes, in bytes, left to right on the stack bar:
    weights | graphs | kv | other | free | reserved.

    ``weights``, ``graphs`` and ``kv`` are the engine's startup-log figures;
    ``other`` is what is *measured* in use beyond them (activations, CUDA
    context, NCCL, drafter, OS) so the bar always sums to the measured total.
    ``usable`` is MemTotal; ``reserved`` is physical RAM MemTotal does not report.
    """

    weights: float
    graphs: float
    kv: float
    other: float
    free: float
    reserved: float
    kv_fill: float  # measured KV pool fill 0-100; -1 = no reading

    @property
    def used(self) -> float:
        return self.weights + self.graphs + self.kv + self.other

    @property
    def usable(self) -> float:
        return self.used + self.free


MEM_STACK_TOLERANCE = 1.05
"""A plan whose weights+graphs+kv exceed measured use by more than this factor
describes a different launch (stale log) and is not drawn."""


def mem_stack(s: SparkUnitStats) -> MemStack | None:
    """The node's memory stack, or None when it cannot be drawn honestly:
    offline, no MemTotal, no plan from the startup log, or a plan larger than
    what is measured in use (stale log)."""
    if not s.online or s.mem_total_bytes <= 0:
        return None
    planned = s.mem_weights_bytes + s.mem_graphs_bytes + s.mem_kv_pool_bytes
    if planned <= 0:
        return None
    used = min(s.mem_used_bytes, s.mem_total_bytes)
    if planned > used * MEM_STACK_TOLERANCE:
        return None
    scale = min(1.0, used / planned)  # a plan a little above measured use is scaled down
    return MemStack(
        weights=s.mem_weights_bytes * scale,
        graphs=s.mem_graphs_bytes * scale,
        kv=s.mem_kv_pool_bytes * scale,
        other=max(0.0, used - planned * scale),
        free=s.mem_total_bytes - used,
        reserved=max(0, s.mem_phys_bytes - s.mem_total_bytes),
        kv_fill=s.kv_cache_pct,
    )
