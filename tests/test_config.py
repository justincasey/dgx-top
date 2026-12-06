import os
from pathlib import Path

import pytest

import config
from config import ConfigError, load_config

VALID_CONFIG = """
[app]
poll_interval = 3
history_length = 60

[[nodes]]
label = "primary"
ssh_target = "spark-primary"
vllm_url = "http://spark-primary.example.com:8000/"
worker = false
"""


def _write(tmp_path: Path, text: str = VALID_CONFIG) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_load_config_supports_ssh_alias_and_separate_vllm_url(tmp_path: Path):
    settings = load_config(_write(tmp_path))

    assert settings.poll_interval == 3
    assert settings.history_length == 60
    assert settings.nodes[0].ssh_target == "spark-primary"
    assert settings.nodes[0].vllm_url == "http://spark-primary.example.com:8000"


def test_ssh_target_starting_with_dash_is_rejected(tmp_path: Path):
    """A target starting with '-' would be parsed as an ssh option, so
    "-oProxyCommand=..." would run a local command instead of reaching a node."""
    path = _write(tmp_path, VALID_CONFIG.replace("spark-primary", "-oProxyCommand=x"))
    with pytest.raises(ConfigError, match="must not start with '-'"):
        load_config(path)


def test_missing_config_has_actionable_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="dgx-top init"):
        load_config(tmp_path / "missing.toml")


def test_required_node_fields_are_validated(tmp_path: Path):
    text = VALID_CONFIG.replace('ssh_target = "spark-primary"', "")

    with pytest.raises(ConfigError, match="ssh_target"):
        load_config(_write(tmp_path, text))


def test_node_without_vllm_url_is_hardware_only(tmp_path: Path):
    text = VALID_CONFIG.replace(
        'vllm_url = "http://spark-primary.example.com:8000/"\n', ""
    ).replace("worker = false", "worker = true")

    settings = load_config(_write(tmp_path, text))

    assert settings.nodes[0].vllm_url is None
    assert settings.nodes[0].worker is True


@pytest.mark.parametrize("url", ['""', '"   "'])
def test_present_but_empty_vllm_url_is_rejected(tmp_path: Path, url: str):
    text = VALID_CONFIG.replace(
        'vllm_url = "http://spark-primary.example.com:8000/"', f"vllm_url = {url}"
    )

    with pytest.raises(ConfigError, match="vllm_url"):
        load_config(_write(tmp_path, text))


def test_engine_without_vllm_url_is_rejected(tmp_path: Path):
    text = VALID_CONFIG.replace(
        'vllm_url = "http://spark-primary.example.com:8000/"\n', ""
    ).replace("worker = false", 'worker = true\nengine = "vllm"')

    with pytest.raises(ConfigError, match="engine requires vllm_url"):
        load_config(_write(tmp_path, text))


def test_explicit_log_without_vllm_url_is_allowed(tmp_path: Path):
    text = VALID_CONFIG.replace(
        'vllm_url = "http://spark-primary.example.com:8000/"\n', ""
    ).replace("worker = false", 'worker = true\nlog = "/var/log/engine.log"')

    node = load_config(_write(tmp_path, text)).nodes[0]

    assert node.vllm_url is None
    assert node.log == "/var/log/engine.log"


def _write_cluster(tmp_path: Path, n: int) -> Path:
    lines = [
        "[app]",
        "poll_interval = 3",
        "history_length = 60",
    ]
    for i in range(1, n + 1):
        lines += [
            "[[nodes]]",
            f'label = "node-{i}"',
            f'ssh_target = "node-{i}"',
            f'vllm_url = "http://192.0.2.{i}:8000"',
        ]
        if i > 1:
            lines.append("worker = true")
    return _write(tmp_path, "\n".join(lines) + "\n")


def test_cluster_accepts_up_to_twelve_nodes(tmp_path: Path):
    settings = load_config(_write_cluster(tmp_path, 12))
    assert len(settings.nodes) == 12


def test_cluster_rejects_more_than_twelve_nodes(tmp_path: Path):
    with pytest.raises(ConfigError, match="supports up to 12"):
        load_config(_write_cluster(tmp_path, 13))


def test_configure_stores_a_missing_url_as_none(tmp_path: Path):
    text = VALID_CONFIG.replace(
        'vllm_url = "http://spark-primary.example.com:8000/"\n', ""
    ).replace("worker = false", "worker = true")
    path = _write(tmp_path, text)

    try:
        config.configure(path)
        assert config.SPARK_UNITS[1]["vllm_url"] is None
    finally:
        config.configure(_write(tmp_path))  # restore a normal in-memory cluster


def test_simulate_builds_synthetic_nodes_without_config(tmp_path: Path):
    settings = load_config(tmp_path / "missing.toml", simulate=8)
    assert len(settings.nodes) == 8
    assert settings.nodes[0].label == "spark-1"
    assert settings.nodes[7].worker is True
    assert settings.poll_interval == 5  # defaults when no [app] block


def test_default_theme_is_tokyo_night(tmp_path: Path):
    settings = load_config(_write(tmp_path))

    assert settings.theme == "tokyo-night"


def test_theme_option_is_loaded(tmp_path: Path):
    text = VALID_CONFIG.replace("poll_interval = 3", 'poll_interval = 3\ntheme = "nord"')
    settings = load_config(_write(tmp_path, text))

    assert settings.theme == "nord"


def test_unknown_theme_is_rejected_with_options(tmp_path: Path):
    text = VALID_CONFIG.replace("poll_interval = 3", 'poll_interval = 3\ntheme = "neon"')

    with pytest.raises(ConfigError, match=r"unknown theme 'neon'"):
        load_config(_write(tmp_path, text))


def test_theme_override_wins_over_config(tmp_path: Path):
    text = VALID_CONFIG.replace("poll_interval = 3", 'poll_interval = 3\ntheme = "nord"')
    settings = load_config(_write(tmp_path, text), theme="tokyo-night-storm")

    assert settings.theme == "tokyo-night-storm"


def test_empty_theme_override_is_rejected(tmp_path: Path):
    with pytest.raises(ConfigError, match="non-empty theme"):
        load_config(_write(tmp_path), theme=" ")


def test_theme_override_is_validated(tmp_path: Path):
    with pytest.raises(ConfigError, match=r"unknown theme 'nope'"):
        load_config(_write(tmp_path), theme="nope")


def _with_app_line(line: str) -> str:
    return VALID_CONFIG.replace("history_length = 60", f"history_length = 60\n{line}")


def test_meter_treatment_validation(tmp_path: Path):
    for treatment in ("gradient", "spark", "tick", "line"):
        path = tmp_path / f"{treatment}.toml"
        path.write_text(_with_app_line(f'meter_treatment = "{treatment}"'))
        assert load_config(path).meter_treatment == treatment

    path = tmp_path / "bogus.toml"
    path.write_text(_with_app_line('meter_treatment = "blocks"'))
    with pytest.raises(ConfigError, match="meter_treatment"):
        load_config(path)

    # default is the sparkline treatment
    assert load_config(_write(tmp_path)).meter_treatment == "spark"


def test_chart_validation(tmp_path: Path):
    for chart in ("area", "oscilloscope", "lines"):
        path = tmp_path / f"{chart}.toml"
        path.write_text(_with_app_line(f'chart = "{chart}"'))
        assert load_config(path).chart == chart

    path = tmp_path / "bogus.toml"
    path.write_text(_with_app_line('chart = "sparklines"'))
    with pytest.raises(ConfigError, match="app.chart"):
        load_config(path)

    # default is the instrumented oscilloscope
    assert load_config(_write(tmp_path)).chart == "oscilloscope"


def test_quiet_validation(tmp_path: Path):
    path = tmp_path / "quiet.toml"
    path.write_text(_with_app_line("quiet = true"))
    assert load_config(path).quiet is True

    path = tmp_path / "notquiet.toml"
    path.write_text(_with_app_line("quiet = false"))
    assert load_config(path).quiet is False

    path = tmp_path / "bogus.toml"
    path.write_text(_with_app_line('quiet = "yes"'))
    with pytest.raises(ConfigError, match="quiet"):
        load_config(path)

    assert load_config(_write(tmp_path)).quiet is False


def test_clock_ceiling_validation(tmp_path: Path):
    # Default is the 2200 MHz ceiling the `c` menu applies.
    assert load_config(_write(tmp_path)).clock_ceiling_mhz == 2200

    path = tmp_path / "ceiling.toml"
    path.write_text(_with_app_line("clock_ceiling_mhz = 2400"))
    assert load_config(path).clock_ceiling_mhz == 2400

    for bad in ('"2200"', "true", "99", "1499", "2401", "10000", "2200.0"):
        path.write_text(_with_app_line(f"clock_ceiling_mhz = {bad}"))
        with pytest.raises(ConfigError, match="clock_ceiling_mhz"):
            load_config(path)


def _with_node_line(extra: str, tmp_path: Path) -> Path:
    return _write(tmp_path, VALID_CONFIG.replace("worker = false", f"worker = false\n{extra}"))


def test_node_engine_key_is_optional_and_validated(tmp_path: Path):
    # Absent: the engine is inferred from the endpoint's own metrics.
    assert load_config(_write(tmp_path)).nodes[0].engine is None

    for engine in ("vllm", "sglang", "tensorfold"):
        path = _with_node_line(f'engine = "{engine}"', tmp_path)
        assert load_config(path).nodes[0].engine == engine

    # Case and surrounding whitespace are normalized away; a regression
    # that compares the raw value would reject valid mixed-case configs.
    for raw, expected in ((" SGLang ", "sglang"), ("VLLM", "vllm"), ("TensorFold", "tensorfold")):
        path = _with_node_line(f'engine = "{raw}"', tmp_path)
        assert load_config(path).nodes[0].engine == expected

    path = _with_node_line('engine = "tgi"', tmp_path)
    with pytest.raises(ConfigError, match="engine"):
        load_config(path)

    path = _with_node_line("engine = 3", tmp_path)
    with pytest.raises(ConfigError, match="engine"):
        load_config(path)


def test_engine_reaches_the_collector_units(tmp_path: Path):
    import config as cfg
    from config import configure

    configure(_with_node_line('engine = "sglang"', tmp_path))
    try:
        assert cfg.SPARK_UNITS[1]["engine"] == "sglang"
        assert cfg.SPARK_UNITS[1]["vllm_url"] == "http://spark-primary.example.com:8000"
    finally:
        configure(_write(tmp_path))


def test_node_log_key_is_optional_and_validated(tmp_path: Path):
    # Absent: auto-detect.
    assert load_config(_write(tmp_path)).nodes[0].log is None

    for good in ("off", "docker:engine-1", "docker:a.b_c-d", "/srv/engine/logs/rank-0.log"):
        assert load_config(_with_node_line(f'log = "{good}"', tmp_path)).nodes[0].log == good
    assert load_config(_with_node_line('log = " OFF "', tmp_path)).nodes[0].log == "off"

    # The value reaches a remote shell command: anything outside the grammar is refused.
    for bad in (
        '"docker:"',
        '"docker:-x"',
        '"docker:a b"',
        '"docker:a;rm -rf /"',
        '"docker:a\\nb"',
        '"relative/rank-0.log"',
        '"~/rank-0.log"',
        '"/srv/a\\nb.log"',
        '"/srv/a\\u0000b.log"',
        '""',
        "3",
        "true",
    ):
        with pytest.raises(ConfigError, match=r"nodes\[1\]\.log"):
            load_config(_with_node_line(f"log = {bad}", tmp_path))


def test_phys_gib_validation(tmp_path: Path):
    assert load_config(_write(tmp_path)).phys_gib == 128

    path = tmp_path / "phys.toml"
    for good in (16, 96, 4096):
        path.write_text(_with_app_line(f"phys_gib = {good}"))
        assert load_config(path).phys_gib == good

    for bad in ('"128"', "true", "15", "4097", "0", "-128", "128.0"):
        path.write_text(_with_app_line(f"phys_gib = {bad}"))
        with pytest.raises(ConfigError, match="phys_gib"):
            load_config(path)


def test_log_and_phys_gib_reach_the_collector_units(tmp_path: Path):
    import config as cfg
    from config import configure

    text = VALID_CONFIG.replace("worker = false", 'worker = false\nlog = "docker:engine-1"')
    text = text.replace("poll_interval = 3", "poll_interval = 3\nphys_gib = 96")
    configure(_write(tmp_path, text))
    try:
        assert cfg.SPARK_UNITS[1]["log"] == "docker:engine-1"
        assert cfg.SPARK_UNITS[1]["phys_gib"] == 96
    finally:
        configure(_write(tmp_path))


def test_save_node_endpoint_keeps_the_log_key(tmp_path: Path):
    from config import save_node_endpoint

    text = SCAN_CONFIG.replace("[[nodes]]", '[[nodes]]\nlog = "/srv/engine/logs/rank-0.log"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text)

    save_node_endpoint(path, 1, "head", "http://head:8001", "vllm")

    assert load_config(path).nodes[0].log == "/srv/engine/logs/rank-0.log"
    assert load_config(path).nodes[1].log is None


def test_declared_engines_match_the_collector_profiles():
    """``config.ENGINES`` gates the declared value and
    ``collector.ENGINE_PROFILES`` parses the same engine family, so a profile
    added without a declared value (or the reverse) leaves the two halves of
    one vocabulary out of step — the declared key would then name a row's
    engine while nothing could parse that engine's metrics. The collector
    imports config, so the two sets cannot be derived from one another — this
    is the pin that keeps them from drifting apart silently."""
    import collector
    import config as cfg

    assert cfg.ENGINES == set(collector.ENGINE_PROFILES)


def test_configure_resets_simulate_flag_without_simulate(tmp_path: Path):
    """A non-simulate configure must clear a prior --simulate flag (no leak)."""
    import config as cfg
    from config import configure

    configure(_write(tmp_path), simulate=5)
    try:
        assert cfg.SIMULATION_NODES == 5
        configure(_write(tmp_path))  # real config, no simulate
        assert cfg.SIMULATION_NODES is None
    finally:
        configure(_write(tmp_path), simulate=None)  # ensure clean


# ─── save_node_endpoint (scan write-back) ────────────────────────────

SCAN_CONFIG = """# dgx-top cluster
[app]
poll_interval = 5  # seconds

# the head serves the model
[[nodes]]
label = "head"
ssh_target = "spark@head"
vllm_url = "http://head:8000"  # recipe port
engine = "vllm"

[[nodes]]
label = "worker"
ssh_target = "spark@worker"
vllm_url = "http://worker:8000"
worker = true
"""


def _scan_config(tmp_path: Path, mode: int = 0o600) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(SCAN_CONFIG)
    path.chmod(mode)
    return path


def test_save_adds_a_url_to_a_hardware_only_node(tmp_path: Path):
    from config import save_node_endpoint

    path = tmp_path / "config.toml"
    path.write_text(SCAN_CONFIG.replace('vllm_url = "http://worker:8000"\n', ""))

    save_node_endpoint(path, 2, "worker", "http://worker:30000", None)

    worker = load_config(path).nodes[1]
    assert worker.vllm_url == "http://worker:30000"
    assert worker.worker is True


def test_save_edits_one_node_and_keeps_comments_and_other_keys(tmp_path: Path):
    from config import save_node_endpoint

    path = _scan_config(tmp_path)

    save_node_endpoint(path, 1, "head", "http://head:8001", "sglang")
    save_node_endpoint(path, 2, "worker", "http://worker:30000/", "sglang")

    text = path.read_text()
    for comment in ("# dgx-top cluster", "# seconds", "# the head serves the model"):
        assert comment in text
    assert 'vllm_url = "http://head:8001"  # recipe port' in text
    settings = load_config(path)
    head, worker = settings.nodes
    assert (head.vllm_url, head.engine, head.worker) == ("http://head:8001", "sglang", False)
    # No engine key is invented; worker is untouched.
    assert (worker.vllm_url, worker.engine, worker.worker) == ("http://worker:30000", None, True)
    assert "engine" not in text.split('label = "worker"')[1]


@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_save_keeps_the_file_mode(tmp_path: Path, mode: int):
    from config import save_node_endpoint

    path = _scan_config(tmp_path, mode)

    save_node_endpoint(path, 1, "head", "http://head:8001", "vllm")

    assert path.stat().st_mode & 0o777 == mode


def test_save_refuses_a_node_whose_label_changed_and_leaves_bytes(tmp_path: Path):
    from config import save_node_endpoint

    path = _scan_config(tmp_path)
    before = path.read_bytes()

    with pytest.raises(ConfigError, match="no longer 'worker'"):
        save_node_endpoint(path, 1, "worker", "http://head:8001", "vllm")

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_save_refuses_a_file_tomlkit_would_reformat_and_leaves_bytes(tmp_path: Path):
    """AC8: [[nodes]] split by another table does not round-trip through
    tomlkit (it would move [app] and its comments); refuse, never rewrite."""
    from config import save_node_endpoint

    path = tmp_path / "config.toml"
    path.write_text(
        "# first node\n"
        "[[nodes]]\n"
        'label = "head"\n'
        'ssh_target = "spark@head"\n'
        'vllm_url = "http://head:8000"\n'
        "\n"
        "# app section\n"
        "[app]\n"
        "poll_interval = 5\n"
        "\n"
        "# second node\n"
        "[[nodes]]\n"
        'label = "worker"\n'
        'ssh_target = "spark@worker"\n'
        'vllm_url = "http://worker:8000"\n'
    )
    assert [n.label for n in load_config(path).nodes] == ["head", "worker"]  # a valid file
    before = path.read_bytes()

    with pytest.raises(ConfigError, match=r"cannot be edited in place.*nodes\[1\] by hand"):
        save_node_endpoint(path, 1, "head", "http://head:8001", None)

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_save_never_replaces_the_file_with_an_invalid_result(tmp_path: Path):
    from config import save_node_endpoint

    path = _scan_config(tmp_path)
    before = path.read_bytes()

    with pytest.raises(ConfigError, match="http"):
        save_node_endpoint(path, 1, "head", "ftp://head:8001", "vllm")

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_save_through_a_symlink_edits_the_target(tmp_path: Path):
    from config import save_node_endpoint

    target = _scan_config(tmp_path)
    link = tmp_path / "link.toml"
    link.symlink_to(target)

    save_node_endpoint(link, 1, "head", "http://head:8001", "vllm")

    assert link.is_symlink()
    assert load_config(target).nodes[0].vllm_url == "http://head:8001"


def test_save_failure_to_write_is_a_config_error(tmp_path: Path):
    from config import save_node_endpoint

    directory = tmp_path / "ro"
    directory.mkdir()
    path = _scan_config(directory)
    before = path.read_bytes()
    directory.chmod(0o555)
    try:
        with pytest.raises(ConfigError, match="cannot write"):
            save_node_endpoint(path, 1, "head", "http://head:8001", "vllm")
    finally:
        directory.chmod(0o755)
    assert path.read_bytes() == before


def test_packaging_ships_every_src_module_and_tomlkit():
    """setuptools' ``py-modules`` is a hand-written allowlist: a module left
    out builds green and crashes non-editable installs at import."""
    from config import tomllib

    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())
    shipped = set(project["tool"]["setuptools"]["py-modules"])
    modules = {p.stem for p in (root / "src").glob("*.py")}

    assert modules <= shipped, f"unshipped modules: {sorted(modules - shipped)}"
    assert any(dep.startswith("tomlkit") for dep in project["project"]["dependencies"])


# ─── [[switches]] ─────────────────────────────────────────────────────

SWITCH = """
[[switches]]
label = "fabric"
url = "https://192.0.2.10/"
user = "monitor"
"""


def test_switch_parses_with_defaults_and_ordered_ports(tmp_path: Path):
    text = (
        VALID_CONFIG + SWITCH + '[switches.ports]\n"qsfp56-dd-2-1" = "b"\n"qsfp56-dd-1-1" = "a"\n'
    )
    (switch,) = load_config(_write(tmp_path, text)).switches
    assert switch.label == "fabric"
    assert switch.url == "https://192.0.2.10"
    assert (switch.password_env, switch.kind, switch.ca_file) == (
        "DGX_TOP_SWITCH_PASSWORD",
        "routeros",
        None,
    )
    assert switch.ports == (("qsfp56-dd-2-1", "b"), ("qsfp56-dd-1-1", "a"))


def test_config_without_switches_has_none(tmp_path: Path):
    assert load_config(_write(tmp_path)).switches == ()


@pytest.mark.parametrize("label", ["primary", "PRIMARY"])
def test_switch_label_may_not_repeat_a_node_label(tmp_path: Path, label: str):
    text = VALID_CONFIG + SWITCH.replace('"fabric"', f'"{label}"')
    with pytest.raises(ConfigError, match="switch labels must be unique"):
        load_config(_write(tmp_path, text))


def test_two_switches_may_not_share_a_label(tmp_path: Path):
    with pytest.raises(ConfigError, match="switch labels must be unique"):
        load_config(_write(tmp_path, VALID_CONFIG + SWITCH + SWITCH))


def test_more_than_four_switches_is_rejected(tmp_path: Path):
    text = VALID_CONFIG + "".join(SWITCH.replace("fabric", f"sw{i}") for i in range(5))
    with pytest.raises(ConfigError, match="up to 4 switches"):
        load_config(_write(tmp_path, text))


@pytest.mark.parametrize(
    "ports",
    [
        '"ether1" = "much-too-long"',
        '"ether1" = ""',
        '"ether1" = "a"\n"ether2" = "A"',
        '"ether1" = 3',
    ],
)
def test_bad_port_labels_are_rejected(tmp_path: Path, ports: str):
    text = VALID_CONFIG + SWITCH + "[switches.ports]\n" + ports + "\n"
    with pytest.raises(ConfigError, match=r"switches\[1\]\.ports"):
        load_config(_write(tmp_path, text))


def test_ca_file_on_http_is_rejected(tmp_path: Path):
    ca = tmp_path / "ca.pem"
    ca.write_text("synthetic")
    text = VALID_CONFIG + SWITCH.replace("https", "http") + f'ca_file = "{ca}"\n'
    with pytest.raises(ConfigError, match="only applies to an https url"):
        load_config(_write(tmp_path, text))


def test_missing_ca_file_is_rejected(tmp_path: Path):
    text = VALID_CONFIG + SWITCH + f'ca_file = "{tmp_path / "absent.pem"}"\n'
    with pytest.raises(ConfigError, match="ca_file not found"):
        load_config(_write(tmp_path, text))


def test_existing_ca_file_is_resolved(tmp_path: Path):
    ca = tmp_path / "ca.pem"
    ca.write_text("synthetic")
    (switch,) = load_config(
        _write(tmp_path, VALID_CONFIG + SWITCH + f'ca_file = "{ca}"\n')
    ).switches
    assert switch.ca_file == str(ca)


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('url = "https://admin:pw@192.0.2.10"', "must not carry credentials"),
        ('url = "https://192.0.2.10/rest"', "no path"),
        ('url = "ftp://192.0.2.10"', "http"),
        ('url = "https://192.0.2.10:abc"', "invalid port"),
        ('url = "https://192.0.2.10:99999"', "invalid port"),
        ('password_env = "1BAD"', "environment variable name"),
        ('kind = "snmp"', "kind must be one of"),
    ],
)
def test_invalid_switch_fields_are_rejected(tmp_path: Path, line: str, match: str):
    key = line.split(" =")[0]
    body = "\n".join(row for row in SWITCH.splitlines() if not row.startswith(f"{key} ="))
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, VALID_CONFIG + body + "\n" + line + "\n"))


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ('url = "https://[::1"', "with no path"),
        ('url = "https://192.0.2.10:"', "invalid port"),
        ('url = "https://192.0.2.10:0"', "invalid port"),
    ],
)
def test_unparseable_or_empty_port_urls_are_rejected(tmp_path: Path, line: str, match: str):
    key = line.split(" =")[0]
    body = "\n".join(row for row in SWITCH.splitlines() if not row.startswith(f"{key} ="))
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, VALID_CONFIG + body + "\n" + line + "\n"))


def test_relative_ca_file_is_rejected(tmp_path: Path):
    text = VALID_CONFIG + SWITCH + 'ca_file = "switch-ca.pem"\n'
    with pytest.raises(ConfigError, match="must be an absolute path"):
        load_config(_write(tmp_path, text))


def test_switch_accepts_a_custom_password_env_and_explicit_port(tmp_path: Path):
    text = VALID_CONFIG + SWITCH.replace(
        '"https://192.0.2.10/"', '"https://192.0.2.10:8443/"'
    ).replace('user = "monitor"', 'user = "monitor"\npassword_env = "MY_SWITCH_PW"')
    (switch,) = load_config(_write(tmp_path, text)).switches
    assert switch.url == "https://192.0.2.10:8443"
    assert switch.password_env == "MY_SWITCH_PW"


def test_kind_is_case_insensitive(tmp_path: Path):
    text = VALID_CONFIG + SWITCH + 'kind = "Routeros"\n'
    (switch,) = load_config(_write(tmp_path, text)).switches
    assert switch.kind == "routeros"


def test_exactly_four_switches_is_accepted(tmp_path: Path):
    text = VALID_CONFIG + "".join(SWITCH.replace("fabric", f"sw{i}") for i in range(4))
    assert len(load_config(_write(tmp_path, text)).switches) == 4


# ─── [[models]] locked model colors ───────────────────────────────────────

VALID_MODELS = """
[[models]]
name = "Qwen3.6-27B-Instruct"
color = "violet"
"""


def _with_models(text: str) -> str:
    return VALID_CONFIG + text


def test_models_absent_is_empty_tuple(tmp_path: Path):
    assert load_config(_write(tmp_path)).models == ()


def test_models_named_color_loads_normalized(tmp_path: Path):
    settings = load_config(_write(tmp_path, _with_models(VALID_MODELS)))
    assert settings.models == (config.ModelConfig(name="Qwen3.6-27B-Instruct", color="#8a7cff"),)


def test_models_raw_hex_is_normalized_to_lowercase(tmp_path: Path):
    text = _with_models('[[models]]\nname = "m1"\ncolor = "#8A7CFF"\n')
    assert load_config(_write(tmp_path, text)).models[0].color == "#8a7cff"


def test_models_color_name_is_case_insensitive(tmp_path: Path):
    text = _with_models('[[models]]\nname = "m1"\ncolor = "VIOLET"\n')
    assert load_config(_write(tmp_path, text)).models[0].color == "#8a7cff"


def test_models_absent_color_means_auto_assign(tmp_path: Path):
    text = _with_models('[[models]]\nname = "m1"\n')
    assert load_config(_write(tmp_path, text)).models[0].color is None


def test_models_multiple_entries_keep_order(tmp_path: Path):
    text = _with_models(
        '[[models]]\nname = "a"\ncolor = "violet"\n\n[[models]]\nname = "b"\ncolor = "teal"\n'
    )
    models = load_config(_write(tmp_path, text)).models
    assert [m.name for m in models] == ["a", "b"]
    assert models[1].color == "#2bb5a8"


def test_models_name_is_required(tmp_path: Path):
    text = _with_models('[[models]]\ncolor = "violet"\n')
    with pytest.raises(ConfigError, match="name must be a non-empty string"):
        load_config(_write(tmp_path, text))


def test_models_name_must_be_non_empty_after_stripping(tmp_path: Path):
    text = _with_models('[[models]]\nname = "  "\n')
    with pytest.raises(ConfigError, match="name must be a non-empty string"):
        load_config(_write(tmp_path, text))


def test_models_name_must_be_unique_case_insensitively(tmp_path: Path):
    text = _with_models(
        '[[models]]\nname = "m1"\ncolor = "violet"\n\n[[models]]\nname = "M1"\ncolor = "teal"\n'
    )
    with pytest.raises(ConfigError, match="must be unique"):
        load_config(_write(tmp_path, text))


@pytest.mark.parametrize(
    "bad", ['"chartreuse"', '"#abc"', '"#1234567"', '"#12345"', "123", "true", "[]"]
)
def test_models_color_must_be_named_or_hex(tmp_path: Path, bad: str):
    text = _with_models(f'[[models]]\nname = "m1"\ncolor = {bad}\n')
    with pytest.raises(ConfigError, match="color must be a named color or a #rrggbb hex"):
        load_config(_write(tmp_path, text))


def test_models_must_be_an_array_of_tables(tmp_path: Path):
    text = _with_models('[models]\nname = "m1"\n')
    with pytest.raises(ConfigError, match="models must be an array"):
        load_config(_write(tmp_path, text))


def test_models_cap_is_32(tmp_path: Path):
    entries = "".join(f'\n[[models]]\nname = "m{i}"\ncolor = "violet"\n' for i in range(33))
    text = _with_models(entries)
    with pytest.raises(ConfigError, match="up to 32"):
        load_config(_write(tmp_path, text))
    entries = "".join(f'\n[[models]]\nname = "m{i}"\ncolor = "violet"\n' for i in range(32))
    assert len(load_config(_write(tmp_path, _with_models(entries))).models) == 32


def test_models_name_must_be_a_string(tmp_path: Path):
    text = _with_models('[[models]]\nname = 123\ncolor = "violet"\n')
    with pytest.raises(ConfigError, match="name must be a non-empty string"):
        load_config(_write(tmp_path, text))


def test_models_entries_must_be_tables(tmp_path: Path):
    # A top-level `models = ["m1"]` array whose entries are strings (not
    # [[models]] tables) is rejected with the entry-shape error.
    text = 'models = ["m1"]\n' + VALID_CONFIG
    with pytest.raises(ConfigError, match=r"models\[1\] must be a TOML table"):
        load_config(_write(tmp_path, text))


def test_save_model_color_creates_entry_and_preserves_comments(tmp_path: Path):
    import config as cfg

    text = (
        '# top comment\n[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n\n'
        '# models comment\n[[models]]\nname = "m1"  # keep me\ncolor = "violet"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m1", "teal")
    cfg.save_model_color(path, "m1", "teal")
    saved = path.read_text()
    assert "# top comment" in saved
    assert "# models comment" in saved
    assert 'name = "m1"  # keep me' in saved
    assert 'color = "#2bb5a8"' in saved
    assert cfg.get_settings().models[0].color == "#2bb5a8"


def test_save_model_color_creates_missing_entry(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m1", "blue")
    cfg.save_model_color(path, "m1", "blue")
    saved = path.read_text()
    assert "[[models]]" in saved
    assert 'name = "m1"' in saved
    assert 'color = "#4aa3ff"' in saved


def test_save_model_color_matches_entry_case_insensitively(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n\n'
        '[[models]]\nname = "m1"\ncolor = "violet"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("M1", "teal")
    cfg.save_model_color(path, "M1", "teal")
    assert 'color = "#2bb5a8"' in path.read_text()


def test_save_model_color_clear_removes_the_entry(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n\n'
        '[[models]]\nname = "m1"\ncolor = "violet"\n\n'
        '[[models]]\nname = "m2"\ncolor = "amber"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m1", None)
    cfg.save_model_color(path, "m1", None)
    saved = path.read_text()
    assert "m1" not in saved
    assert "m2" in saved
    assert 'color = "amber"' in saved


def test_save_model_color_clear_with_no_entry_is_a_noop(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m1", None)
    cfg.save_model_color(path, "m1", None)
    assert path.read_text() == text


def test_save_model_color_refuses_split_entries(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n\n'
        '[[models]]\nname = "m1"\ncolor = "violet"\n\n'
        '[[switches]]\nlabel = "s"\nurl = "http://s:443"\nuser = "u"\n\n'
        '[[models]]\nname = "m2"\ncolor = "amber"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    with pytest.raises(ConfigError, match="cannot be edited in place"):
        cfg.save_model_color(path, "m1", "teal")
    assert path.read_text() == text


def test_save_model_color_refuses_appending_to_inline_models_array(tmp_path: Path):
    """A loadable ``models = [{...}]`` inline array cannot take an appended
    table (it would render invalid TOML); refuse with hand-edit guidance and
    leave the file byte-for-byte intact. Replacing an existing entry works."""
    import config as cfg

    text = (
        'models = [{name = "m1", color = "violet"}]\n'
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    with pytest.raises(ConfigError, match="inline models"):
        cfg.save_model_color(path, "m2", "blue")
    assert path.read_text() == text
    # replacing the existing entry in the inline array still works
    cfg.save_model_color(path, "m1", "teal")
    assert 'color = "#2bb5a8"' in path.read_text()


@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_save_model_color_preserves_file_mode(tmp_path: Path, mode: int):
    import stat

    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n'
    )
    path = _write(tmp_path, text)
    os.chmod(path, mode)
    cfg.configure(path)
    cfg.set_model_color("m1", "violet")
    cfg.save_model_color(path, "m1", "violet")
    assert stat.S_IMODE(path.stat().st_mode) == mode
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_set_model_color_updates_settings_in_memory(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m1", "violet")
    assert cfg.get_settings().models[0].color == "#8a7cff"
    cfg.set_model_color("m1", None)
    assert cfg.get_settings().models == ()


def test_save_model_color_appends_second_entry_to_existing_models(tmp_path: Path):
    import config as cfg

    text = (
        '[app]\ntheme = "tokyo-night"\n\n'
        '[[nodes]]\nlabel = "a"\nssh_target = "a"\nvllm_url = "http://a:8000"\n\n'
        '[[models]]\nname = "m1"\ncolor = "violet"\n'
    )
    path = _write(tmp_path, text)
    cfg.configure(path)
    cfg.set_model_color("m2", "blue")
    cfg.save_model_color(path, "m2", "blue")
    saved = path.read_text()
    assert 'name = "m1"' in saved
    assert 'name = "m2"' in saved
    assert 'color = "#4aa3ff"' in saved
    models = cfg.load_config(path).models
    assert [m.name for m in models] == ["m1", "m2"]
