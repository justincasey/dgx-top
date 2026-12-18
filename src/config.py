"""Configuration loading and validation for dgx-top."""

from __future__ import annotations

import os
import re
import stat
import sysconfig
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

import tomlkit

from themes import DEFAULT_THEME, normalize_model_color, theme_names

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python <3.11 (tomllib not in stdlib until 3.11)
    import tomli as tomllib


class ConfigError(ValueError):
    """Raised when a dgx-top configuration is missing or invalid."""


@dataclass(frozen=True)
class NodeConfig:
    label: str
    ssh_target: str
    vllm_url: str | None
    """Engine base URL, or ``None`` for a hardware-only node (typically a
    tensor-parallel worker rank that serves no HTTP). A hardware-only node is
    still polled over SSH for GPU/CPU/network telemetry; it just has no engine
    metrics, model name, port-based log discovery, or engine preflight check."""
    worker: bool = False
    engine: str | None = None
    """Expected inference engine (``"vllm"``, ``"sglang"``, ``"tensorfold"``
    or ``"rexl"``); ``None`` means infer it from the endpoint's own
    metrics. The URL is engine-agnostic, so the field selects no metric
    profile and no protocol of its own: it suppresses SGLang's load-API
    probe on a node declared as an engine without one (vLLM, TensorFold),
    and it names the engine on a load-only row (``collector.poll_unit``
    sets ``model_source`` from it)."""
    log: str | None = None
    """Where the node's engine writes its startup log, read for the memory
    plan: ``None`` finds the log of the process listening on the endpoint's
    port, ``"off"`` never reads one, ``"docker:<container>"`` reads
    ``docker logs``, an absolute path reads that file."""


@dataclass(frozen=True)
class SwitchConfig:
    """A network switch shown beside the nodes (``[[switches]]``).

    Read-only: dgx-top only issues GET requests and RouterOS's read-only
    ``monitor`` command. The password never lives in the file: ``password_env``
    names the environment variable that holds it."""

    label: str
    url: str  # REST base URL, scheme + host[:port], no path
    user: str
    password_env: str = "DGX_TOP_SWITCH_PASSWORD"
    kind: str = "routeros"
    ca_file: str | None = None  # PEM bundle to verify an https switch (private CA)
    ports: tuple[tuple[str, str], ...] = ()
    """(interface, label) pairs in display order. Empty: every running
    ethernet port, labelled with a derived short name."""


@dataclass(frozen=True)
class ModelConfig:
    """A served model with a locked hue (``[[models]]``).

    The name matches the short model name the collector derives
    (``collector._short_model_name``); the color is a normalized ``#rrggbb``
    hex (named entries resolve to their SERIES_HUES hex at load time).
    ``color`` is ``None`` only when the entry declares none — the model
    auto-assigns as today."""

    name: str
    color: str | None = None


MAX_MODELS = 32
"""Largest number of [[models]] entries: one per live model with headroom."""


ENGINES = {"vllm", "sglang", "tensorfold", "rexl"}
"""Recognised values for ``NodeConfig.engine``.

Must stay equal to ``collector.ENGINE_PROFILES``: every engine the collector
can parse needs a declared value. The collector imports this module, so the
two sets cannot be derived from one another; ``tests/test_config.py`` pins
the coupling instead of leaving it to drift."""

LOG_DOCKER_PREFIX = "docker:"
LOG_DOCKER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
"""Docker's own container-name grammar; ``NodeConfig.log`` interpolates the
name into a remote shell command, so nothing outside it is accepted."""


METER_TREATMENTS = {"gradient", "spark", "tick", "line"}
CHART_MODES = {"area", "oscilloscope", "lines"}
DEFAULT_METER_TREATMENT = "spark"
"""Meter treatment when the config states none: the sparkline history of the
metric, the densest read of a steady-state node."""
DEFAULT_CHART = "oscilloscope"
"""Serving-chart renderer when the config states none: the instrumented
oscilloscope (graticule, axis, edge markers, Δ slope). ``area`` is the
reference footer, ``lines`` the legacy braille chart."""
"""Decode-chart renderers: the ramp area chart (the reference footer), the
instrumented oscilloscope (default), and the legacy braille-fill line
chart."""

MAX_NODES = 12
"""Largest cluster dgx-top displays (one or more Sparks)."""

MAX_SWITCHES = 4
SWITCH_KINDS = {"routeros"}
"""Switch operating systems the collector can read. RouterOS v7's REST API is
the only one today; the field exists so another protocol (SNMP) can be added
without changing what an existing configuration means."""
SWITCH_PORT_LABEL_MAX = 8
"""Cells a port label may take: the fabric rail's row gutter."""
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

CLOCK_CEILING_MIN = 1500
CLOCK_CEILING_MAX = 2400
"""Bounds (MHz) of ``app.clock_ceiling_mhz`` and of the `c` menu's ceiling: the
menu only locks a ceiling from 1500 to 2400 MHz."""

PHYS_GIB_MIN = 16
PHYS_GIB_MAX = 4096
"""Bounds (GiB) of ``app.phys_gib``, the physical memory of one node."""


@dataclass(frozen=True)
class Settings:
    nodes: tuple[NodeConfig, ...]
    poll_interval: int = 5
    history_length: int = 40
    theme: str = DEFAULT_THEME
    meter_treatment: str = DEFAULT_METER_TREATMENT
    chart: str = DEFAULT_CHART
    quiet: bool = False
    # GPU clock ceiling (MHz) the `c` menu applies: nvidia-smi -lgc 0,<ceiling>.
    clock_ceiling_mhz: int = 2200
    # Physical memory per node (GiB); the part MemTotal does not show is "reserved".
    phys_gib: int = 128
    switches: tuple[SwitchConfig, ...] = ()
    models: tuple[ModelConfig, ...] = ()


def _parse_theme(app: dict, override: str | None) -> str:
    """Resolve the configured theme, validating it against known theme names."""
    theme = app.get("theme", DEFAULT_THEME)
    if not isinstance(theme, str) or not theme.strip():
        raise ConfigError("app.theme must be a non-empty theme name")
    theme = theme.strip()
    if override is not None:
        theme = override.strip()
        if not theme:
            raise ConfigError("--theme must be a non-empty theme name")
    if theme not in theme_names():
        available = ", ".join(theme_names())
        raise ConfigError(f"unknown theme {theme!r}; available themes: {available}")
    return theme


def default_config_path() -> Path:
    override = os.environ.get("DGX_TOP_CONFIG")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "dgx-top" / "config.toml"


def example_config_path() -> Path:
    """Resolve the example configuration shipped with dgx-top."""
    source = Path(__file__).with_name("config.example.toml")
    if source.is_file():
        return source
    installed = Path(sysconfig.get_path("data")) / "share" / "dgx-top" / "config.example.toml"
    if installed.is_file():
        return installed
    raise ConfigError(
        "example configuration not found; reinstall dgx-top or run from the source tree"
    )


def _require_text(raw: dict, key: str, node_number: int) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"nodes[{node_number}].{key} must be a non-empty string")
    return value.strip()


def _parse_node(raw: object, node_number: int) -> NodeConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"nodes[{node_number}] must be a TOML table")
    label = _require_text(raw, "label", node_number)
    ssh_target = _require_text(raw, "ssh_target", node_number)
    # A target starting with '-' would be parsed as an ssh option, so
    # "-oProxyCommand=..." would run locally. Reject it at load time.
    if ssh_target.startswith("-"):
        raise ConfigError(f"nodes[{node_number}].ssh_target must not start with '-'")
    worker = raw.get("worker", False)
    if not isinstance(worker, bool):
        raise ConfigError(f"nodes[{node_number}].worker must be true or false")
    raw_url = raw.get("vllm_url")
    if raw_url is None:
        vllm_url: str | None = None
    else:
        vllm_url = _require_text(raw, "vllm_url", node_number).rstrip("/")
        parsed = urlparse(vllm_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ConfigError(f"nodes[{node_number}].vllm_url must be an http(s) base URL")
    engine = raw.get("engine")
    if engine is not None:
        if not isinstance(engine, str) or engine.strip().lower() not in ENGINES:
            raise ConfigError(
                f"nodes[{node_number}].engine must be one of: " + ", ".join(sorted(ENGINES))
            )
        engine = engine.strip().lower()
        if vllm_url is None:
            raise ConfigError(f"nodes[{node_number}].engine requires vllm_url")
    log = raw.get("log")
    if log is not None:
        message = (
            f'nodes[{node_number}].log must be "off", "docker:<container>" or an absolute file path'
        )
        if not isinstance(log, str):
            raise ConfigError(message)
        if log.strip().lower() == "off":
            log = "off"
        elif log.startswith(LOG_DOCKER_PREFIX):
            if not LOG_DOCKER_NAME.fullmatch(log[len(LOG_DOCKER_PREFIX) :]):
                raise ConfigError(message)
        elif not log.startswith("/") or "\0" in log or "\n" in log or "\r" in log:
            raise ConfigError(message)
    return NodeConfig(label, ssh_target, vllm_url, worker, engine, log)


def _parse_switch(raw: object, number: int) -> SwitchConfig:
    where = f"switches[{number}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a TOML table")

    def text(key: str) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{where}.{key} must be a non-empty string")
        return value.strip()

    label = text("label")
    url = text("url").rstrip("/")
    try:
        parsed = urlparse(url)
    except ValueError:
        raise ConfigError(
            f"{where}.url must be an http(s) URL with no path, e.g. https://192.0.2.10"
        ) from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError(
            f"{where}.url must be an http(s) URL with no path, e.g. https://192.0.2.10"
        )
    if parsed.username or parsed.password:
        # Credentials in the URL would sit in the file and in error messages.
        raise ConfigError(f"{where}.url must not carry credentials; use user and password_env")
    try:
        port = parsed.port  # raises on a non-numeric or out-of-range port
    except ValueError:
        raise ConfigError(f"{where}.url has an invalid port") from None
    if parsed.netloc.endswith(":") or (port is not None and port < 1):
        # An empty port ("host:") or port 0 is not a server to talk to.
        raise ConfigError(f"{where}.url has an invalid port")
    user = text("user")
    password_env = raw.get("password_env", SwitchConfig.password_env)
    if not isinstance(password_env, str) or not _ENV_NAME.fullmatch(password_env):
        raise ConfigError(f"{where}.password_env must be an environment variable name")
    kind = raw.get("kind", SwitchConfig.kind)
    if not isinstance(kind, str) or kind.strip().lower() not in SWITCH_KINDS:
        raise ConfigError(f"{where}.kind must be one of: " + ", ".join(sorted(SWITCH_KINDS)))
    ca_file = raw.get("ca_file")
    if ca_file is not None:
        if not isinstance(ca_file, str) or not ca_file.strip():
            raise ConfigError(f"{where}.ca_file must be a file path")
        if parsed.scheme != "https":
            raise ConfigError(f"{where}.ca_file only applies to an https url")
        resolved = Path(ca_file.strip()).expanduser()
        if not resolved.is_absolute():
            raise ConfigError(f"{where}.ca_file must be an absolute path")
        if not resolved.is_file():
            raise ConfigError(f"{where}.ca_file not found: {resolved}")
        ca_file = str(resolved)
    raw_ports = raw.get("ports", {})
    if not isinstance(raw_ports, dict):
        raise ConfigError(f'{where}.ports must be a table of interface = "label"')
    ports: list[tuple[str, str]] = []
    for name, port_label in raw_ports.items():
        if (
            not isinstance(port_label, str)
            or not port_label.strip()
            or len(port_label.strip()) > SWITCH_PORT_LABEL_MAX
            or not port_label.strip().isprintable()
            or not name.strip()
            or not name.isprintable()
        ):
            raise ConfigError(
                f"{where}.ports.{name} must be a label of 1 to {SWITCH_PORT_LABEL_MAX} characters"
            )
        ports.append((name.strip(), port_label.strip()))
    if len({p[1].casefold() for p in ports}) != len(ports):
        raise ConfigError(f"{where}.ports labels must be unique")
    return SwitchConfig(label, url, user, password_env, kind.strip().lower(), ca_file, tuple(ports))


def _parse_models(raw: object) -> tuple[ModelConfig, ...]:
    """Validate the ``[[models]]`` array. Each entry must name a model; the
    color is optional (absent = auto-assign). Names are unique
    case-insensitively; colors normalize to lowercase ``#rrggbb`` hexes."""
    if not isinstance(raw, list):
        raise ConfigError("models must be an array of [[models]] tables")
    if len(raw) > MAX_MODELS:
        raise ConfigError(f"configuration supports up to {MAX_MODELS} [[models]] entries")
    models: list[ModelConfig] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw, 1):
        where = f"models[{index}]"
        if not isinstance(entry, dict):
            raise ConfigError(f"{where} must be a TOML table")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{where}.name must be a non-empty string")
        name = name.strip()
        key = name.casefold()
        if key in seen:
            raise ConfigError(f"models[{index}].name must be unique ({name!r} is already listed)")
        seen.add(key)
        color = entry.get("color")
        if color is not None:
            try:
                color = normalize_model_color(color)
            except ValueError as exc:
                raise ConfigError(f"{where}.color must be a named color or a #rrggbb hex: {exc}")
        models.append(ModelConfig(name, color))
    return tuple(models)


def _synthetic_nodes(n: int) -> tuple[NodeConfig, ...]:
    """Build ``n`` offline-equivalent NodeConfigs for simulation mode."""
    return tuple(
        NodeConfig(
            label=f"spark-{i}",
            ssh_target=f"sim-{i}",
            vllm_url=f"http://sim-{i}:8000",
            worker=(i > 1),
        )
        for i in range(1, n + 1)
    )


def _parse_app(raw: dict, theme: str | None) -> tuple[int, int, str, str, str, bool, int, int]:
    """Validate the ``[app]`` block and return (poll_interval, history_length,
    theme, meter_treatment, chart, quiet, clock_ceiling_mhz, phys_gib)."""
    app = raw.get("app", {})
    if not isinstance(app, dict):
        raise ConfigError("[app] must be a TOML table")
    poll_interval = app.get("poll_interval", 5)
    history_length = app.get("history_length", 40)
    if not isinstance(poll_interval, int) or not 1 <= poll_interval <= 60:
        raise ConfigError("app.poll_interval must be an integer from 1 to 60")
    if not isinstance(history_length, int) or not 10 <= history_length <= 1000:
        raise ConfigError("app.history_length must be an integer from 10 to 1000")
    meter_treatment = app.get("meter_treatment", DEFAULT_METER_TREATMENT)
    if not isinstance(meter_treatment, str) or meter_treatment not in METER_TREATMENTS:
        raise ConfigError(
            "app.meter_treatment must be one of: " + ", ".join(sorted(METER_TREATMENTS))
        )
    chart = app.get("chart", DEFAULT_CHART)
    if not isinstance(chart, str) or chart not in CHART_MODES:
        raise ConfigError("app.chart must be one of: " + ", ".join(sorted(CHART_MODES)))
    quiet = app.get("quiet", False)
    if not isinstance(quiet, bool):
        raise ConfigError("app.quiet must be true or false")
    ceiling = app.get("clock_ceiling_mhz", 2200)
    # bools fall outside the range too
    if not isinstance(ceiling, int) or not CLOCK_CEILING_MIN <= ceiling <= CLOCK_CEILING_MAX:
        raise ConfigError(
            f"app.clock_ceiling_mhz must be an integer from {CLOCK_CEILING_MIN} "
            f"to {CLOCK_CEILING_MAX}"
        )
    phys_gib = app.get("phys_gib", 128)
    # bools fall outside the range too
    if not isinstance(phys_gib, int) or not PHYS_GIB_MIN <= phys_gib <= PHYS_GIB_MAX:
        raise ConfigError(f"app.phys_gib must be an integer from {PHYS_GIB_MIN} to {PHYS_GIB_MAX}")
    return (
        poll_interval,
        history_length,
        _parse_theme(app, theme),
        meter_treatment,
        chart,
        quiet,
        ceiling,
        phys_gib,
    )


def load_config(
    path: str | Path | None = None,
    theme: str | None = None,
    simulate: int | None = None,
) -> Settings:
    config_path = effective_config_path(path)
    raw: dict = {}
    if config_path.is_file():
        try:
            with config_path.open("rb") as handle:
                raw = tomllib.load(handle)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {config_path}: {exc}") from exc

    if simulate is not None:
        if not isinstance(simulate, int) or simulate < 1 or simulate > MAX_NODES:
            raise ConfigError(f"simulate must be an integer from 1 to {MAX_NODES}")
        app_settings = _parse_app(raw, theme)
        return Settings(
            _synthetic_nodes(simulate), *app_settings, models=_parse_models(raw.get("models", []))
        )

    if not config_path.is_file():
        raise ConfigError(
            f"configuration not found: {config_path}\n"
            "Run `dgx-top init` (or `uv run dgx-top init` from the source tree) to create it, "
            "then edit the node settings."
        )
    raw_nodes = raw.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ConfigError("configuration must define at least one [[nodes]] table")
    if len(raw_nodes) > MAX_NODES:
        raise ConfigError(f"configuration supports up to {MAX_NODES} displayed nodes")
    nodes = tuple(_parse_node(node, index) for index, node in enumerate(raw_nodes, 1))
    labels = [node.label.casefold() for node in nodes]
    if len(set(labels)) != len(labels):
        raise ConfigError("node labels must be unique")

    raw_switches = raw.get("switches", [])
    if not isinstance(raw_switches, list):
        raise ConfigError("switches must be an array of [[switches]] tables")
    if len(raw_switches) > MAX_SWITCHES:
        raise ConfigError(f"configuration supports up to {MAX_SWITCHES} switches")
    switches = tuple(_parse_switch(sw, index) for index, sw in enumerate(raw_switches, 1))
    if len({sw.label.casefold() for sw in switches} | set(labels)) != len(labels) + len(switches):
        raise ConfigError("switch labels must be unique and differ from node labels")

    raw_models = raw.get("models", [])
    if not isinstance(raw_models, list):
        raise ConfigError("models must be an array of [[models]] tables")
    models = _parse_models(raw_models)

    app_settings = _parse_app(raw, theme)
    return Settings(nodes, *app_settings, switches=switches, models=models)


def effective_config_path(path: str | Path | None = None) -> Path:
    """The file ``load_config`` reads: an explicit path, else the default."""
    return Path(path).expanduser() if path else default_config_path()


_SETTINGS: Settings | None = None
_CONFIG_PATH: Path | None = None
SPARK_UNITS: dict[int, dict[str, object]] = {}
HISTORY_LEN = 40
SIMULATION_NODES: int | None = None
"""When set, ``collector.poll_cluster`` returns synthetic data for this many
units instead of SSH/HTTP polling. Owned here (not in the collector) so
``configure(simulate=N)`` is the single source of truth."""
SWITCHES: tuple[SwitchConfig, ...] = ()
"""The configured switches, in display order (``collector.poll_cluster``)."""


def configure(
    path: str | Path | None = None, theme: str | None = None, simulate: int | None = None
) -> Settings:
    """Load settings and update compatibility globals used by the collector."""
    global _SETTINGS, _CONFIG_PATH, HISTORY_LEN, SIMULATION_NODES, SWITCHES
    settings = load_config(path, theme=theme, simulate=simulate)
    _SETTINGS = settings
    # Simulated nodes have no file behind them: nothing may be written back.
    _CONFIG_PATH = None if simulate is not None else effective_config_path(path)
    HISTORY_LEN = settings.history_length
    SIMULATION_NODES = simulate
    SWITCHES = settings.switches
    SPARK_UNITS.clear()
    SPARK_UNITS.update(
        {
            index: {
                "label": node.label,
                "ssh_target": node.ssh_target,
                "vllm_url": node.vllm_url,
                "worker": node.worker,
                "engine": node.engine,
                "log": node.log,
                "phys_gib": settings.phys_gib,
            }
            for index, node in enumerate(settings.nodes, 1)
        }
    )
    return settings


def get_settings() -> Settings:
    if _SETTINGS is None:
        raise ConfigError("dgx-top has not loaded a configuration")
    return _SETTINGS


def config_path() -> Path | None:
    """The configuration file backing the loaded settings; None when the
    settings are synthetic (``--simulate``) and nothing may be saved."""
    return _CONFIG_PATH


def set_node_endpoint(unit_id: int, url: str, engine: str | None) -> NodeConfig:
    """Point a configured node (1-based ``unit_id``) at another engine URL.

    Updates the loaded ``Settings`` and the collector's ``SPARK_UNITS`` view
    together. ``engine`` replaces the node's engine only when the node
    declares one; an undeclared engine stays detected from the endpoint's
    own metrics, exactly as ``save_node_endpoint`` leaves the file."""
    global _SETTINGS
    settings = get_settings()
    old = settings.nodes[unit_id - 1]
    node = replace(
        old,
        vllm_url=url.rstrip("/"),
        engine=engine if old.engine is not None else None,
    )
    nodes = settings.nodes[: unit_id - 1] + (node,) + settings.nodes[unit_id:]
    _SETTINGS = replace(settings, nodes=nodes)
    SPARK_UNITS[unit_id]["vllm_url"] = node.vllm_url
    SPARK_UNITS[unit_id]["engine"] = node.engine
    return node


def set_model_color(name: str, color: str | None) -> ModelConfig:
    """Update the in-memory settings for one model's locked color.

    ``color`` is a named color or a ``#rrggbb`` hex, or None (clear). The entry
    is created when ``color`` is given and absent, replaced when present, and
    removed when ``color`` is None. ``Settings`` is rebuilt with the same other fields."""
    global _SETTINGS
    settings = get_settings()
    key = name.strip().casefold()
    models = list(settings.models)
    old = next((m for m in models if m.name.casefold() == key), None)
    if color is None:
        models = [m for m in models if m.name.casefold() != key]
    else:
        normalized = normalize_model_color(color)
        if old is None:
            models.append(ModelConfig(name.strip(), normalized))
        else:
            models = [
                ModelConfig(m.name, normalized) if m.name.casefold() == key else m for m in models
            ]
    _SETTINGS = replace(settings, models=tuple(models))
    return ModelConfig(name.strip(), normalize_model_color(color) if color else None)


def save_model_color(path: str | Path, name: str, color: str | None) -> None:
    """Write one model's locked color into the configuration file.

    Edits the ``[[models]]`` entry for ``name`` in place with tomlkit, so
    comments and every other key survive; a file tomlkit cannot reproduce
    byte for byte (``[[models]]`` split by another table) is refused instead.
    ``color`` is a named color or a ``#rrggbb`` hex, or None: None removes the
    entry entirely (a name-only entry is the auto-assign state, not a thing
    this app writes), a color creates the entry or replaces its ``color`` key.
    The entry's name must equal ``name`` (case-insensitively) — a file edited
    since it was loaded is refused rather than written to the wrong model.
    The edited text must load through ``load_config`` before it replaces the
    original, which happens atomically (sibling temp file, ``os.replace``)
    with the original permission bits. Every refusal raises ``ConfigError``
    and leaves the file byte-for-byte unchanged."""
    target = Path(path).expanduser().resolve()
    name = name.strip()
    key = name.casefold()
    if color is not None:
        try:
            color = normalize_model_color(color)
        except ValueError as exc:
            raise ConfigError(
                f"models[{name!r}].color must be a named color or a #rrggbb hex: {exc}"
            )
    try:
        original = target.read_text(encoding="utf-8")
        mode = stat.S_IMODE(target.stat().st_mode)
    except (OSError, UnicodeError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise ConfigError(f"cannot read {target}: {reason}") from exc
    try:
        doc = tomlkit.parse(original)
    except Exception as exc:
        raise ConfigError(f"invalid TOML in {target}: {exc}") from exc
    if doc.as_string() != original:
        # tomlkit regroups an array of tables split by another table
        # ([[models]] … [app] … [[models]]); writing it back would move
        # whole sections and re-attach their comments. Refuse rather than
        # reformat.
        raise ConfigError(
            f"{target} cannot be edited in place (tables or comments would move, "
            f"e.g. [[models]] entries split by another table); set models[{name!r}] by hand"
        )
    models = doc.get("models")
    if color is None:
        # Clearing a model with no entry is a no-op: the file is already
        # correct, and the in-memory settings still change.
        if models is None:
            return
        if not isinstance(models, list):
            raise ConfigError(f"{target} has no [[models]] entries")
        for index, entry in enumerate(list(models)):
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("name"), str)
                and str(entry.get("name")).strip().casefold() == key
            ):
                del models[index]
                if len(models) == 0:
                    del doc["models"]
                break
        else:
            return
    else:
        if models is None:
            models = tomlkit.aot()
            doc["models"] = models
        if not isinstance(models, list):
            raise ConfigError(f"{target} has no [[models]] entries")
        entry = None
        for existing in models:
            if (
                isinstance(existing, dict)
                and isinstance(existing.get("name"), str)
                and str(existing.get("name")).strip().casefold() == key
            ):
                entry = existing
                break
        if entry is None:
            if not isinstance(models, tomlkit.items.AoT):
                # `models = [...]` is an inline array: appending a table
                # renders invalid TOML, so refuse with the same hand-edit
                # guidance as the split-table case instead of blaming the
                # temp file. Replacing/clearing an existing entry is fine.
                raise ConfigError(
                    f"{target} uses an inline models = [...] array, not [[models]] "
                    f"tables; add models[{name!r}] by hand"
                )
            entry = tomlkit.table()
            entry["name"] = tomlkit.string(name)
            models.append(entry)
        entry["color"] = tomlkit.string(color)
    try:
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    except OSError as exc:
        raise ConfigError(f"cannot write {target.parent}: {exc.strerror or exc}") from exc
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(tomlkit.dumps(doc))
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        # Re-validate what this edit can break. The theme rides as an
        # override: a session started with --theme may run on a file whose
        # own theme name is not valid, and that is no reason to refuse.
        saved = load_config(tmp, theme=DEFAULT_THEME)
        if color is None:
            if any(m.name.casefold() == key for m in saved.models):
                raise ConfigError(f"edited [[models]] did not drop {name!r}")
        else:
            saved_entry = next((m for m in saved.models if m.name.casefold() == key), None)
            if saved_entry is None or saved_entry.color != color:
                raise ConfigError(f"edited [[models]] did not read back as {name!r} at {color}")
        os.replace(tmp, target)
    except ConfigError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise ConfigError(f"cannot write {target}: {reason}") from exc


def save_node_endpoint(
    path: str | Path, unit_id: int, label: str, url: str, engine: str | None
) -> None:
    """Write one node's new endpoint into the configuration file.

    Edits the ``unit_id``-th (1-based) ``[[nodes]]`` entry in place with
    tomlkit, so comments and every other key survive; a file tomlkit cannot
    reproduce byte for byte (``[[nodes]]`` split by another table) is refused
    instead. ``engine`` is written only when the entry already declares one;
    ``worker`` is never touched.
    The entry's label must equal ``label`` — a file edited since it was
    loaded is refused rather than written to the wrong node. The edited text
    must load through ``load_config`` before it replaces the original, which
    happens atomically (sibling temp file, ``os.replace``) with the
    original permission bits. Every refusal raises ``ConfigError`` and leaves
    the file byte-for-byte unchanged."""
    target = Path(path).expanduser().resolve()
    url = url.rstrip("/")
    try:
        original = target.read_text(encoding="utf-8")
        mode = stat.S_IMODE(target.stat().st_mode)
    except (OSError, UnicodeError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise ConfigError(f"cannot read {target}: {reason}") from exc
    try:
        doc = tomlkit.parse(original)
    except Exception as exc:
        raise ConfigError(f"invalid TOML in {target}: {exc}") from exc
    if doc.as_string() != original:
        # tomlkit regroups an array of tables split by another table
        # ([[nodes]] … [app] … [[nodes]]); writing it back would move whole
        # sections and re-attach their comments. Refuse rather than reformat.
        raise ConfigError(
            f"{target} cannot be edited in place (tables or comments would move, "
            f"e.g. [[nodes]] entries split by another table); set nodes[{unit_id}] by hand"
        )
    nodes = doc.get("nodes")
    if not isinstance(nodes, list) or not 1 <= unit_id <= len(nodes):
        raise ConfigError(f"{target} has no nodes[{unit_id}] entry")
    entry = nodes[unit_id - 1]
    if not isinstance(entry, dict) or str(entry.get("label", "")).strip() != label:
        raise ConfigError(f"nodes[{unit_id}] in {target} is no longer {label!r}")
    entry["vllm_url"] = url
    if engine is not None and "engine" in entry:
        entry["engine"] = engine
    try:
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    except OSError as exc:
        raise ConfigError(f"cannot write {target.parent}: {exc.strerror or exc}") from exc
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(tomlkit.dumps(doc))
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        # Re-validate what this edit can break. The theme rides as an
        # override: a session started with --theme may run on a file whose
        # own theme name is not valid, and that is no reason to refuse.
        saved = load_config(tmp, theme=DEFAULT_THEME).nodes[unit_id - 1]
        if saved.label != label or saved.vllm_url != url:
            raise ConfigError(f"edited nodes[{unit_id}] did not read back as {label!r} at {url}")
        os.replace(tmp, target)
    except ConfigError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise ConfigError(f"cannot write {target}: {reason}") from exc


NVIDIA_SMI_CMD = (
    "nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,"
    "power.draw,temperature.gpu,clocks.current.sm,clocks_throttle_reasons.active"
    " --format=csv,noheader,nounits"
)
