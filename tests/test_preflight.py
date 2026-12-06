import base64
import contextlib
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from collector import EngineLoad
from config import NodeConfig, Settings, SwitchConfig
from preflight import CheckResult, _check_engine, check_switch, run_preflight


@pytest.mark.asyncio
async def test_preflight_returns_nonzero_when_any_check_fails(capsys):
    settings = Settings((NodeConfig("node-a", "node-a", "http://node-a.example.com"),))
    results = (
        CheckResult("node-a", "ssh", True, "ready"),
        CheckResult("node-a", "engine", False, "unreachable"),
    )
    with patch("preflight.check_node", AsyncMock(return_value=results)):
        status = await run_preflight(settings)

    assert status == 1
    output = capsys.readouterr().out
    assert "[PASS] node-a ssh" in output
    assert "[FAIL] node-a engine" in output


@pytest.mark.asyncio
async def test_preflight_returns_zero_when_all_checks_pass(capsys):
    settings = Settings((NodeConfig("node-a", "node-a", "http://node-a.example.com"),))
    results = (
        CheckResult("node-a", "ssh", True, "ready"),
        CheckResult("node-a", "engine", True, "ready"),
    )
    with patch("preflight.check_node", AsyncMock(return_value=results)):
        status = await run_preflight(settings)

    assert status == 0
    assert "Preflight passed" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_endpoint_less_node_skips_the_engine_check_without_http():
    node = NodeConfig("worker", "worker", None, worker=True)
    with patch("preflight.httpx.AsyncClient") as client:
        result = await _check_engine(node)

    assert result.ok and result.skipped
    assert result.detail == "no endpoint configured"
    client.assert_not_called()


@pytest.mark.asyncio
async def test_preflight_prints_skip_and_exits_zero_for_a_hardware_only_node(capsys):
    node = NodeConfig("worker", "worker", None, worker=True)
    ssh = AsyncMock(return_value=CheckResult("worker", "ssh", True, "ready"))
    with patch("preflight._check_ssh", ssh):
        status = await run_preflight(Settings((node,)))

    assert status == 0
    output = capsys.readouterr().out
    assert "[PASS] worker ssh" in output
    assert "[SKIP] worker engine: no endpoint configured" in output
    assert "Preflight passed" in output


@pytest.mark.asyncio
async def test_configured_dead_url_still_fails_preflight():
    node = NodeConfig("worker", "worker", "http://127.0.0.1:1", worker=True)
    ssh = AsyncMock(return_value=CheckResult("worker", "ssh", True, "ready"))
    with patch(
        "preflight.httpx.AsyncClient", _Client(_Resp(status_error=httpx.ConnectError("refused")))
    ):
        with patch("preflight.fetch_engine_load", AsyncMock(return_value=None)):
            with patch("preflight._check_ssh", ssh):
                status = await run_preflight(Settings((node,)))

    assert status == 1


class _Resp:
    def __init__(self, text: str = "", status_error: Exception | None = None):
        self.text = text
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error is not None:
            raise self._status_error

    async def aiter_bytes(self):
        yield self.text.encode()


class _Client:
    """Fake httpx client returning ``response`` for /metrics."""

    def __init__(self, response: _Resp):
        self._response = response

    def __call__(self, *args, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url):
        raise AssertionError("bodies are read through collector._read_capped")

    @contextlib.asynccontextmanager
    async def stream(self, method: str, url: str):
        yield self._response


SGLANG_METRICS = (
    "# HELP sglang:num_running_reqs running\n"
    'sglang:num_running_reqs{model_name="qwen",tp_rank="0",pp_rank="0"} 2.0\n'
)
VLLM_METRICS = 'vllm:num_requests_running{model_name="qwen"} 2.0\n'
TENSORFOLD_METRICS = "tensorfold:num_requests_running 2.0\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, engine",
    [
        (SGLANG_METRICS, "sglang"),
        (VLLM_METRICS, "vllm"),
        (TENSORFOLD_METRICS, "tensorfold"),
    ],
)
async def test_engine_check_accepts_any_namespace(text, engine):
    # The old check required the literal "vllm:", so every SGLang node failed;
    # any engine's own namespace is sample evidence now.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com")
    with patch("preflight.httpx.AsyncClient", _Client(_Resp(text))):
        result = await _check_engine(node)

    assert result.ok
    assert result.check == "engine"
    assert f"{engine} metrics endpoint ready" in result.detail


@pytest.mark.asyncio
async def test_engine_check_accepts_version_bumper_metrics_and_load_api():
    # A server without --enable-metrics serves no /metrics at all but still
    # answers SGLang's load API — healthy, not a hard failure.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com")
    load = AsyncMock(return_value=EngineLoad(running=2, waiting=1))
    with patch("preflight.httpx.AsyncClient", _Client(_Resp(status_error=RuntimeError("404")))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert result.ok
    assert "load endpoint ready" in result.detail
    load.assert_awaited_once_with("http://node-a.example.com")


@pytest.mark.asyncio
async def test_engine_check_fails_when_neither_surface_answers():
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com")
    with patch("preflight.httpx.AsyncClient", _Client(_Resp(status_error=RuntimeError("404")))):
        with patch("preflight.fetch_engine_load", AsyncMock(return_value=None)):
            result = await _check_engine(node)

    assert not result.ok
    assert "no metrics and no load endpoint" in result.detail


@pytest.mark.asyncio
async def test_engine_check_skips_the_load_api_for_a_declared_vllm_node():
    # A node declared engine = "vllm" is never probed for SGLang's routes
    # (matching the collector): a dead /metrics is a real failure there, not
    # a hint to look for a load endpoint.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com", engine="vllm")
    load = AsyncMock(return_value=EngineLoad(running=2, waiting=1))
    with patch("preflight.httpx.AsyncClient", _Client(_Resp(status_error=RuntimeError("404")))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert not result.ok
    assert "no metrics endpoint" in result.detail
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_engine_check_skips_the_load_api_for_a_declared_tensorfold_node():
    # TensorFold has no load API (matching the collector's LOAD_API_ENGINES):
    # a dead /metrics is a real failure there, never a probe for SGLang's
    # routes on a foreign server.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com", engine="tensorfold")
    load = AsyncMock(return_value=EngineLoad(running=2, waiting=1))
    with patch("preflight.httpx.AsyncClient", _Client(_Resp(status_error=RuntimeError("404")))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert not result.ok
    assert "no metrics endpoint" in result.detail
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_engine_check_rejects_an_endpoint_with_only_help_lines():
    # Comment lines are not sample evidence: a 200 with no series is not a
    # metrics endpoint — but it IS recoverable through the load API, so the
    # failure must come after that probe has been tried.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com")
    load = AsyncMock(return_value=None)
    with patch("preflight.httpx.AsyncClient", _Client(_Resp("# HELP vllm:x help\n"))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert not result.ok
    assert result.detail == "endpoint returned no engine metrics"
    load.assert_awaited_once_with("http://node-a.example.com")


@pytest.mark.asyncio
async def test_engine_check_uses_the_load_api_when_metrics_carry_no_engine_samples():
    # A 2xx whose body holds no vllm:/sglang: sample (a redirect the client did
    # not follow, an empty registry, a foreign service) is the same situation
    # as a dead /metrics: the collector monitors that node through the load
    # API, so the check must not fail it.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com")
    load = AsyncMock(return_value=EngineLoad(running=3, waiting=0))
    with patch("preflight.httpx.AsyncClient", _Client(_Resp('{"status": "ok"}\n'))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert result.ok
    assert result.detail == "load endpoint ready (no engine metrics)"
    load.assert_awaited_once_with("http://node-a.example.com")


@pytest.mark.asyncio
async def test_engine_check_skips_the_load_api_for_declared_vllm_without_samples():
    # The declared-vLLM rule is branch-independent: no load probe, and no
    # success, for a node whose own metrics carry no engine samples.
    node = NodeConfig("node-a", "node-a", "http://node-a.example.com", engine="vllm")
    load = AsyncMock(return_value=EngineLoad(running=3, waiting=0))
    with patch("preflight.httpx.AsyncClient", _Client(_Resp('{"status": "ok"}\n'))):
        with patch("preflight.fetch_engine_load", load):
            result = await _check_engine(node)

    assert not result.ok
    assert result.detail == "endpoint returned no engine metrics"
    load.assert_not_awaited()


# ─── Switches ─────────────────────────────────────────────────────────


def _switch_client(monkeypatch, handler):
    real = httpx.AsyncClient

    def client(**kwargs):
        kwargs.pop("verify", None)
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)


SWITCH = SwitchConfig("fabric", "https://192.0.2.10", "monitor", "TEST_SWITCH_PW")


async def test_switch_check_passes_when_identity_answers(monkeypatch):
    monkeypatch.setenv("TEST_SWITCH_PW", "synthetic-secret")
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json={"name": "test-switch"})

    _switch_client(monkeypatch, handler)
    (result,) = await check_switch(SWITCH)
    assert (result.ok, result.warning, result.check) == (True, False, "rest")
    assert seen == [
        (
            "GET",
            "/rest/system/identity",
            "Basic " + base64.b64encode(b"monitor:synthetic-secret").decode(),
        )
    ]


async def test_switch_check_fails_without_the_password_env(monkeypatch):
    monkeypatch.delenv("TEST_SWITCH_PW", raising=False)
    (result,) = await check_switch(SWITCH)
    assert not result.ok
    assert result.detail == "$TEST_SWITCH_PW is not set"


async def test_switch_check_fails_with_an_empty_password_env(monkeypatch):
    monkeypatch.setenv("TEST_SWITCH_PW", "")
    (result,) = await check_switch(SWITCH)
    assert not result.ok
    assert result.detail == "$TEST_SWITCH_PW is not set"


@pytest.mark.parametrize(
    ("response", "detail"),
    [
        (httpx.Response(401), "authentication failed (HTTP 401)"),
        (httpx.Response(200, json={"unexpected": 1}), "identity response has no name"),
        (httpx.Response(200, content=b"<html>"), "malformed response"),
    ],
)
async def test_switch_check_fails_on_a_bad_answer(monkeypatch, response, detail):
    monkeypatch.setenv("TEST_SWITCH_PW", "synthetic-secret")
    _switch_client(monkeypatch, lambda request: response)
    (result,) = await check_switch(SWITCH)
    assert (result.ok, result.detail) == (False, detail)


async def test_http_switch_warns_but_does_not_fail(monkeypatch, capsys):
    monkeypatch.setenv("TEST_SWITCH_PW", "synthetic-secret")
    _switch_client(monkeypatch, lambda request: httpx.Response(200, json={"name": "sw"}))
    cfg = SwitchConfig("fabric", "http://192.0.2.10", "monitor", "TEST_SWITCH_PW")
    settings = Settings(
        (NodeConfig("node-a", "node-a", "http://node-a.example.com"),), switches=(cfg,)
    )
    ok = (
        CheckResult("node-a", "ssh", True, "ready"),
        CheckResult("node-a", "engine", True, "ready"),
    )
    with patch("preflight.check_node", AsyncMock(return_value=ok)):
        assert await run_preflight(settings) == 0
    out = capsys.readouterr().out
    assert "[WARN] fabric transport: http sends the switch password in cleartext" in out
    assert "[PASS] fabric rest: RouterOS REST API ready" in out
    assert "synthetic-secret" not in out


async def test_switch_check_names_an_untrusted_certificate(monkeypatch):
    import ssl

    monkeypatch.setenv("TEST_SWITCH_PW", "synthetic-secret")

    def handler(request):
        try:
            raise ssl.SSLCertVerificationError("certificate verify failed")
        except ssl.SSLError as cause:
            raise httpx.ConnectError("[SSL] certificate verify failed") from cause

    _switch_client(monkeypatch, handler)
    (result,) = await check_switch(SWITCH)
    assert (result.ok, result.detail) == (False, "TLS certificate not trusted (see ca_file)")
