# dgx-top

<p align="center">
  <img src="docs/media/dgx-top-hero.png" alt="dgx-top live on four DGX Sparks and their fabric switch: the SERVING pane charts 194 tok/s from DeepSeek-V4.1-Flash on vLLM beside four node cards and a fabric rail of four 200G links" width="100%">
</p>

[![CI](https://github.com/justincasey/dgx-top/actions/workflows/ci.yml/badge.svg)](https://github.com/justincasey/dgx-top/actions/workflows/ci.yml)

`dgx-top` is an agentless terminal dashboard for monitoring one- to twelve-node NVIDIA DGX Spark clusters serving models with vLLM, SGLang, or TensorFold. It combines hardware telemetry collected over SSH with the engine's HTTP metrics—nothing is installed on the Spark nodes.

## What it shows

- Prompt and generated token throughput as separate time series
- Prompt-to-generation ratio
- Running and waiting requests
- KV-cache utilization, block-allocated token capacity, and prefix-cache hit rate
- The engine serving each model (`vllm` / `sglang` / `tensorfold` / `rexl` badge), detected from its own metrics
- Time-to-first-token p50–p95, with the tail taking warn past 2s and an `!!`
  alarm past 8s
- GPU utilization, temperature, SM clock, memory, and power draw, plus the
  clock ceiling dgx-top locked on each node (`≤2200`)
- CPU utilization, temperature, and per-core activity
- Memory-pressure and thrashing risk from Linux PSI, swap, reclaim, and fault counters
- A per-node memory stack — weights / graphs / KV pool / other / free / reserved — built from the engine's own startup log
- InfiniBand/RoCE link state and throughput (RX/TX rates and wire utilization) derived from sysfs without requiring `ibstat`

**Up close, from a live four-Spark cluster** (vLLM serving DeepSeek-V4.1-Flash across all four nodes, each GPU at 96%):

<p align="center">
  <img src="docs/media/dgx-top-detail-serving.png" alt="SERVING pane: 197 tok/s generated, 733 tok/s prompt, six requests running, 88% prefix-cache hit, TTFT p50 0.5s and p95 1.5s, over an oscilloscope chart of the last 40 polls rising 70 tok/s" width="90%">
</p>

The SERVING pane: generated and prompt token rates, KV-pool use, the request
queue, the prefix-cache hit rate and TTFT p50/p95, over the oscilloscope chart of
total token throughput (prefill + generation) and its Δ5 slope.

<p align="center">
  <img src="docs/media/dgx-top-detail-node-switch.png" alt="Left: node card with GPU 96% at 63C, 107 GiB of memory split into weights, graphs, KV pool and other, per-core CPU and RoCE throughput. Right: switch tile with CPU, memory, every temperature sensor, fans and PSUs, including a psu1 no-input alarm" width="90%">
</p>

Left: a node card — GPU, memory with the weights/graphs/KV stack, per-core CPU, and RoCE.
Right: a fabric switch tile — CPU, memory, every temperature sensor, fans and PSUs,
including a real `psu1 no-input` alarm.

## Requirements

**Control machine**

- macOS or Linux
- Python 3.10 or newer
- OpenSSH client
- Network access to each configured inference-engine HTTP endpoint

**Each DGX Spark node**

- Passwordless SSH public-key authentication
- `nvidia-smi`
- Read access to `/proc` and `/sys`
- A running inference server on each node that serves HTTP:
  - vLLM exposing `/metrics`, or
  - SGLang started with `--enable-metrics` (exposes the `sglang:` series), or
    plain SGLang, whose load API `dgx-top` reads instead, or
  - TensorFold exposing `/metrics` (its `tensorfold:` series repeats every
    reading under vLLM-compatible names), or
  - REXL exposing `/metrics` (its `rexl3_` series; it states the KV pool as
    raw used/capacity token gauges, so the fill percentage is derived from
    them rather than read from a usage fraction)

A node that serves no HTTP endpoint (typically a tensor-parallel worker rank) omits
`vllm_url`; it is monitored for hardware telemetry only and skips the engine check.

`dgx-top` reads whichever engine is there. It identifies the engine family from
the metric names in `/metrics`; a server without `--enable-metrics` is detected
through SGLang's load API (`/v1/loads`, then the deprecated `/get_load`). The
supported route carries the request queues and the KV gauges — used tokens,
capacity and percentage — while `/get_load` states requests and a used-token
count only, so capacity and percentage read `—` on it. The load API says nothing
about token throughput or the prefix-cache hit rate at all: those come from
`/metrics`, so a server started without `--enable-metrics` paints
`no tok/s · sglang` and a `—` cache row rather than a zero nobody measured.

TensorFold publishes its `tensorfold:` series with every reading repeated
under a vLLM-compatible name, so its request queues, token throughput, TTFT
and KV percentage read like vLLM's. It states no block pool, no token
capacity, no prefix-cache hit rate and no inter-token latency, so those rows
paint `—` rather than a zero nobody measured.

`dgx-top` never needs an SSH password, private key contents, sudo credentials, a switch password, or an API token in its configuration: a monitored switch's password is read from an environment variable at run time, never from the file (see [Fabric switches](#fabric-switches)). Monitoring is read-only; the one action that changes a node — locking or resetting the GPU clock ceiling from the `c` menu — runs `sudo -n nvidia-smi` and so needs passwordless sudo for `nvidia-smi` on the nodes (see [GPU clock ceiling](#gpu-clock-ceiling)).

## Quick start

Run from source — no global or tool install needed. `uv` is the only extra
requirement besides Python 3.10+ and an OpenSSH client; `uv sync` installs the
project and its dependencies into a local `.venv`.

```bash
uv sync
uv run dgx-top init      # writes ~/.config/dgx-top/config.toml (mode 0600)
```

Edit the SSH targets and engine URLs in `~/.config/dgx-top/config.toml`, then
validate access and launch:

```bash
uv run dgx-top check
uv run dgx-top
```

## Passwordless SSH

If SSH keys are not configured yet:

```bash
ssh-keygen -t ed25519
ssh-copy-id spark@YOUR_SPARK_HOST
ssh spark@YOUR_SPARK_HOST true
```

The final command must complete without asking for a password. `dgx-top check` uses `BatchMode=yes`, so password prompts fail safely instead of hanging the dashboard.

### Using SSH aliases

Aliases keep usernames, hostnames, ports, jump hosts, and identity-file choices in your normal OpenSSH configuration rather than in dgx-top:

```sshconfig
# ~/.ssh/config
Host spark-primary
    HostName spark01.example.com
    User spark
    IdentityFile ~/.ssh/id_ed25519

Host spark-worker
    HostName spark02.example.com
    User spark
    IdentityFile ~/.ssh/id_ed25519
```

Test each alias before continuing:

```bash
ssh spark-primary true
ssh spark-worker true
```

## Configuration

`dgx-top init` creates this structure:

```toml
[app]
poll_interval = 5
history_length = 40
# theme = "tokyo-night"  # default; any name from `dgx-top themes` works

[[nodes]]
label = "spark-1"
ssh_target = "spark-primary"
vllm_url = "http://spark01.example.com:8000"
worker = false
# engine = "sglang"  # optional; inferred from the endpoint's metrics when absent

[[nodes]]
label = "spark-2"
ssh_target = "spark-worker"
worker = true
# no vllm_url: a tensor-parallel worker rank serves no HTTP endpoint
```

| Setting          | Meaning                                                                     |
| ---------------- | --------------------------------------------------------------------------- |
| `label`          | Short unique name shown in the dashboard                                    |
| `ssh_target`     | Any target accepted by `ssh`, such as `user@host` or an SSH alias; it must not start with `-` (that would be read as an `ssh` option) |
| `vllm_url`       | Inference-engine base URL reachable from the control machine; do not include `/metrics`. Optional: omit it on a node that serves no HTTP endpoint (typically a TP worker); the node is then hardware-only and its engine check is skipped |
| `worker`         | Marks a worker node in a tensor-parallel deployment. A display role, not a statement that the node has no engine: omit `vllm_url` to make it hardware-only |
| `engine`         | Optional `"vllm"`, `"sglang"` or `"tensorfold"`; requires `vllm_url`. Absent: inferred from the endpoint's own metrics (authoritative). Set to `"vllm"` or `"tensorfold"` to skip SGLang's load-API probes entirely |
| `log`            | Optional engine startup log read over SSH for the memory plan (weights / graphs / KV). Absent: the log of the process listening on `vllm_url`'s port when a URL is configured; without a URL nothing is read. `"off"` never reads one; `"docker:<container>"` reads `docker logs`; an absolute path reads that file on the node |
| `poll_interval`  | Initial polling interval in seconds, from 1 to 60                           |
| `history_length` | Number of samples retained in memory, from 10 to 1000                       |
| `theme`          | Color theme name; see [Themes](#themes)                                    |
| `meter_treatment`| Style for the GPU / memory / KV% meters: `spark` (default), `gradient`, `tick`, or `line` |
| `chart`          | SERVING chart renderer: `oscilloscope` (default: graticule, axis, edge markers, Δ slope), `area` (four-row ramp strip) or `lines` (legacy braille); the instrumented renderers fill the spare height and move beside the rows on a wide, short pane |
| `quiet`          | Calm the whole UI: identity hues render neutral; colour appears only on caution/critical |
| `clock_ceiling_mhz` | Default GPU clock ceiling in MHz for the `c` menu, applied as `nvidia-smi -lgc 0,<ceiling>`, from 1500 to 2400 (default 2200); the menu opens on the recorded lock instead when the nodes have one |
| `[[models]]`      | Optional per-model hue locks for the SERVING pane; see [Model color locks](#model-color-locks) |
| `phys_gib`       | Physical memory per node in GiB, from 16 to 4096 (default 128); the part Linux's `MemTotal` does not show counts as reserved |

Optional `[[switches]]` tables (up to 4) add network switches; their keys are listed under [Fabric switches](#fabric-switches).

The SSH target and engine URL are intentionally separate. An SSH alias can resolve through `~/.ssh/config`, while HTTP clients generally cannot use that alias.

To use a different file:

```bash
dgx-top --config /path/to/config.toml check
dgx-top --config /path/to/config.toml
```
Or set `DGX_TOP_CONFIG`.

## Themes

The dashboard is themed with Textual's native theme system. Set the theme in the
configuration file:

```toml
[app]
theme = "tokyo-night"
```

or override it on the command line:

```bash
dgx-top --theme tokyo-night-storm
```

Every Textual built-in theme is supported out of the box — including the full
Tokyo Night family — plus the AEON dashboard theme `dgx-aeon` (the
reference palette) and the classic `dgx-dark`:

- **Dark:** `tokyo-night` (default), `dgx-aeon`, `dgx-dark`, `tokyo-night-storm`,
  `nord`, `gruvbox`, `dracula`, `monokai`, `catppuccin-mocha`,
  `catppuccin-macchiato`, `catppuccin-frappe`, `rose-pine`, `rose-pine-moon`,
  `solarized-dark`, `atom-one-dark`, `textual-dark`, `flexoki`, `ansi-dark`
- **Light:** `tokyo-night-light`, `catppuccin-latte`, `solarized-light`,
  `rose-pine-dawn`, `atom-one-light`, `textual-light`, `ansi-light`

Run `dgx-top themes` for the complete list. An unknown theme name is rejected
with the available options when the configuration is loaded.

### Switching themes while running

Press `t` in the dashboard to open a fuzzy theme picker. Highlighting an entry
previews it live and `enter` keeps it; `escape` restores the previous theme. The
switch is session-only — set `theme` in the configuration file to make it stick.

### Design system

The dashboard renders a **tiling-desktop** language (Tokyo Night
foundation): every panel is a hand-painted box-drawing window on a strict
character grid — no CSS borders. The focused SERVING window uses the **heavy**
charset `┏━┓┃┣┫` (a neon glow rendered in weight); node windows use the
**light** charset `╭─╮│├┤`. Each window's title is inset into the top rule as a
btop-style caret tab, with a right-edge meta tab flush at the corner:

```
╭─┤ ^ worker-node worker ├────────────┤ 192.0.2.11 ├─╮
```

The caret and role are cyan for the host, orange for a worker; the SERVING
title carries the model in the body foreground (per-model hues return when
several models are served), and every window border is dim grey. The
**waybar** rides the top and is the **only chrome**: one row with the controls
left — single-word labels, each hotkey underlined (`s scan`, `+/- poll`,
`r refresh`, `c clock`, `m color`, `t theme`, `q quit`) — and the working stats right:
a warn marker when a node is unreachable or hot (not while a node's first poll is still pending), gen `tok/s`, the clock-lock
chip and the `● online/total` fleet chip. The legend gives way first, shedding
entries from its tail, then the stats drop in order (the rate, then the lock
chip); the fleet chip is the last thing kept. The model names itself in the
SERVING window's title and the pool reading lives on its `kv%` row, so the bar
carries live rates only; the topology label (`DUAL`/`SWITCHED`) leaves with the
header title and is not shown elsewhere. The footer status bar is dropped at
every size.

The SERVING pane is a strict column grid, not free-form text: a **9-cell label
gutter**, a **22-cell graph**, a two-space gap, then the value — so every value
in the pane starts on the same cell, and a short figure never shifts the column
beside it.

```
│ gen      ▁▂▃▅▇█▆▄▂▁▂▄▆▇█▇▅▃▁▂▄▆█  1435 tok/s   │
│ kv       ▁▂▃▄▅▆▇█▇▆▅▄▃▂▁▁▂▃▄▅▆▇█  587K/3.8M tok │
│ kv%      ███▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  15%          │
```

The semantic palette maps every theme onto these roles:

| Role | dgx-aeon | Meaning |
| --- | --- | --- |
| `bg` | `#0B0E14` | Canvas; never drawn explicitly |
| `fg` | `#C8D0DA` | Primary text and the values you scan for |
| `dim` | `#6B7484` | Chrome: labels, units, separators, unfocused borders |
| `track` | derived | Meter remainder (`▓`) |
| `panel`/`panel_hi` | derived | Status-bar segment fills |
| `accent` | `#7C5CFF` | Orchestrating identity: KV, RoCE, model |
| `blue` | `#4AA3FF` | GPU utilization |
| `cyan` | `#57D4F0` | Focus borders and the host caret |
| `warn` | `#E8863B` | CPU, worker, and caution |
| `ok` | `#3FD07F` | Health: live dots, MEM %, cache hits |

Utilization meters are btop gradient bars — each `█` cell ramps
green → yellow → orange → red by fill position; identity metrics (KV) keep a
single hue over a dim `▓` track, and the SERVING `kv%` row is that same plain
bar. The area chart footer ramps the same way by column height. Alarm state
never depends on color alone: `✗` marks an unreachable node, `…` a node whose first poll is still pending, `!!` a TTFT p95
past 8s and `!` past 2s, and the value is bold. `tokyo-night` is the default;
`dgx-aeon` carries the reference design's own hues.

## Preflight checks

`dgx-top check` tests every node and switch concurrently:

1. The SSH target accepts key-based, non-interactive authentication.
2. `nvidia-smi` is available and `/proc/stat` is readable.
3. The configured engine's `/metrics` endpoint (or its SGLang load API) is reachable and carries engine metrics. A node with no `vllm_url` prints `[SKIP] <label> engine: no endpoint configured`; a skip is not a failure and does not change the exit status.
4. For each switch: its password environment variable is set and `GET /rest/system/identity` answers with a non-empty `name` (the check does not compare it to the configured label). A plain `http` url passes with a `[WARN]`: the password crosses the network in cleartext.

No collected telemetry or endpoint response body is written to disk.

## Layout

The dashboard is fluid in both axes. Two **arrangements** are chosen by width:

- **At/above 96 columns** the SERVING card tiles as the left column (56% of the
  width) and the **node cards sit beside it to the right** — a small cluster
  stacks its cards in one column next to SERVING, a larger one wraps a narrow
  card grid inside the right column.
- **Below 96 columns** a full-width **SERVING hero** sits on top and the node
  grid fills the rest.

<p align="center">
  <img src="docs/media/dgx-top-2node.png" alt="dgx-top watching two nodes in a 92-column terminal: the SERVING pane spans the top and the two node cards share the row beneath it" width="70%">
</p>

The narrow arrangement at 92×40 with two nodes configured: SERVING spans the full
width and the two cards split the row beneath it. The image at the top of this
page is the wide one — SERVING left, the node cards stacked beside it and the
switch in the fabric rail.

The node grid's column count and per-tile grammar are chosen so the cluster
always keeps the most detail it can carry:

| Composition | Layout |
| --- | --- |
| Wide, few nodes | SERVING tiles left with the four-row area footer; node cards stack right beside it, each a full card (meter, core grid, RoCE) |
| Wide, many nodes | SERVING left with the chart; the right column wraps a **card grid** (each tile held at a usable width) |
| Narrow, few nodes | SERVING hero on top, full **card** tiles in one row |
| Narrow, many nodes | SERVING hero on top, node **cards tile into rows** below, each held at a minimum width; when no usable card fits, every node collapses to a **condensed table row** |

**Every node card is the same size.** The cards share one width — equal columns
of `grid width ÷ columns` cells, the remainder left blank at the right edge — and
one height, the densest card's. The memory block always reserves its bar and
legend, so a node that reports no engine plan, sits idle, or drops offline for a
poll never changes its tile: what a node reports never moves the layout.

Height picks how tight it gets. Every candidate tier — `roomy` → `compact` →
`rail` → `floor` — has an exact total height for the current width, node count
and arrangement (calibrated to the real rendered heights), and the densest tier
that fits wins, so the dashboard degrades one step at a time and **never
scrolls** (`overflow-y: hidden`); the floor tier packs every node into a compact
condensed table row and fits down to an 8-row viewport. The tiled arrangement is
used only when it reaches a tier at least as rich as the stacked one, so a
narrow right column never densifies the serving surface:

| Tier | Look |
| --- | --- |
| `roomy` | The full reference grammar: `gen` / `prompt` / `kv` / `kv%` graphs, requests, cache, ttft, and the chart footer (four rows for `area`, the spare height for `oscilloscope`/`lines`); node cards carry the gradient meter, the stack legend and RoCE |
| `compact` | The `prompt` and `kv%` graphs and the area chart drop; SERVING keeps gen/kv/requests/cache/ttft; node cards keep gpu/mem/bar/cpu/cores and shed the meters, legend and RoCE |
| `rail` | SERVING folds to a fused gen/req/ttft/kv surface (no chart); node cards run gpu/mem/cpu text; the waybar stays visible |
| `floor` | The never-scroll bottom: each node becomes one **condensed table row** (`● 3  87%  62%  61%`), SERVING to gen/req/ttft, no window frames |

**No breathing room.** The `area` footer is a fixed four-row strip, not a
fit-computed pane: its row bands are identical at every terminal size and
surplus height stays at the bottom of the viewport. The instrumented renderers
(`chart = "oscilloscope"` / `"lines"`) are the opposite by design — they fill
the spare height between their tier bounds, which is what the taller pane is
for. As the layout densifies, lower-value data is dropped rather than crammed:
node cards shed the meters and RoCE before the bar, then the headline block;
the SERVING surface drops the prompt and kv% graphs, then the chart. The base
surface — node gpu/mem/cpu and serving
gen/req/ttft/kv — never disappears at any size. In the tiled arrangement the
desk stretches: the SERVING frame reaches the bottom of the node column and
keeps whatever slack it has as blank rows inside its own border, so the two
columns always end on the same row. With several models served at
once, the requests and ttft rows go per-model (one row each) while the gen row
reports the cluster aggregate. When two hosts serve the same model id, each
host gets its own chart series, labeled `model @ host` with its own hue so the
lines correlate to their hosts.

## Memory stack

When a node's engine startup log can be read, its MEM meter becomes one
segmented bar spanning the node's physical memory (`phys_gib`):

| Segment | Source |
| --- | --- |
| **weights** | the engine's model-load figure, from its startup log |
| **graphs** | CUDA-graph capture memory, from the log (engines that print none show none) |
| **kv** | the KV pool size from the log, filled to the measured KV % (the unfilled remainder is dimmer) |
| **other** | measured use beyond the three above — activations, CUDA context, NCCL, a draft model, the OS. It is what makes the bar always add up to `MemTotal − MemAvailable` |
| **free** | `MemAvailable` |
| **reserved** | physical memory `MemTotal` does not report (hatched) |

Lines are read over SSH from the log of the process listening on the node's
`vllm_url` port (its stdout, when that is a regular file), or from the node's
`log` setting (`"docker:<container>"`, an absolute file path, or `"off"`). vLLM
(`Model loading took`, `Available KV cache memory` — or `reserved N GiB memory
for KV Cache` under `kv_cache_memory_bytes` — `Graph capturing finished`),
SGLang (`Load weight end`, `KV Cache is allocated`, `Capture cuda graph end`) and
TensorFold's startup plan line are recognised; the latest launch in the log wins,
and the log is re-read at most once a minute. A node whose log yields no plan —
or whose plan is larger than what is measured in use (a stale log) — keeps the
plain MEM meter and a blank row where the legend would be, so its card is as
tall as one with a plan and nothing else moves. Only some ranks log a plan (a
TensorFold worker rank, for instance, prints none); point `log` at a file that
has one, or leave that node on the plain meter.

Full node cards add a colour-key row under the bar (`■wts 26 ■gfx 1.0 ■kv 11
■oth 5.5*`, the `*` marking the one derived figure); `compact` cards draw the
bar alone; the `floor` table row carries a short mini bar when it fits. The bar
is also mirrored in the SERVING pane's `rank 0` / `rank 1` rows, so every rank's
accounting can be compared side by side.

## Finding inference endpoints

Recipes don't always start the engine on the port your config names. `dgx-top`
can sweep the configured nodes once and list every vLLM, SGLang or TensorFold
endpoint it finds.

**In the dashboard**, press `s`. The scan window fills in node by node while the
dashboard keeps polling behind it:

```text
 SCAN · 4 nodes · 3.1s
 spark-1
   ● http://spark01:8000  [vllm]  Qwen3.6-27B  monitored
   ○ http://spark01:8001  [sglang]  Gemma-4-26B
 spark-2
   ○ http://spark02:30000  [sglang]  DeepSeek-V4-Flash
 spark-3  ssh failed: ssh: connect to host spark03 port 22: Connection timed out
 spark-4  no inference found (worker)
 ↑↓ select · enter monitor · esc close
```

Pick an endpoint with `enter` and confirm with `y`. The node's tile switches to
it immediately and the node's `vllm_url` is saved to the configuration file
(`engine` too, if the node declares one; comments and other keys are kept,
and the file keeps its permissions). If the file cannot be written — or
cannot be edited without moving its sections, as when `[[nodes]]` entries are
split by another table — the switch still applies for this session and the
notification says why (`applied; config not saved: …`). `n` goes back to the
list, `esc` closes the window and stops anything still scanning. When nothing
is found, the window says `No inference endpoints found on N nodes.`; a node
whose SSH failed is listed on its own row and not counted.

**From the shell**, the same sweep is read-only:

```bash
uv run dgx-top discover            # table
uv run dgx-top discover --json     # for scripts
uv run dgx-top discover --all-ports
```

`discover` is read-only. It exits 0 whenever the sweep ran — finding no
endpoint is still a clean sweep — and exits 1 only when no node could be
listed at all (every SSH failed), so a script can tell an empty result from a
broken one. The table and JSON still print in that case.

How the sweep works:

- One SSH call per node lists its listening TCP ports (`ss -Htln`, or
  `/proc/net/tcp` and `/proc/net/tcp6` where `ss` is missing) and reads the
  kernel's ephemeral port range. No root, no `-p`, nothing installed.
- Port 22 and the ephemeral range (where Ray and NCCL park their listeners)
  are skipped. `--all-ports` probes the ephemeral range too; that flag is
  CLI-only, the `s` scan always skips it.
- Each remaining port is probed **from this machine**, as the dashboard polls:
  `/metrics` identifies the engine; a server without metrics is recognised by
  SGLang's load API; `/v1/models` names the model. Anything else is ignored.
- A wildcard listener is probed at the host in the node's `vllm_url` (or, if
  the node has no URL or that URL is `localhost`, the host `ssh -G` resolves
  for the node's `ssh_target`). A port bound only to loopback (`127.0.0.1`, `::1`) cannot be
  reached from here; it is skipped and not listed.
- The sweep runs once per `s` press or `discover` run; nothing scans in the
  background. Under `--simulate`, the scan shows made-up endpoints and a
  switch is never saved.

Each tile monitors at most one endpoint per node; a node with no `vllm_url`
monitors none (hardware only). When a node serves several, the scan lists them
all and you choose which one the tile follows. The
`monitored` tag is a literal host-and-port match against the node's
`vllm_url`: a node whose config names a different host than the address the
engine binds (an IP where the config says a hostname, say) lists its own live
endpoint as `new`; confirming it simply writes the equivalent URL.

## Model color locks

Each served model renders in a distinct hue in the SERVING pane — chart line,
title legend and per-model requests/ttft rows — picked from an eight-color ramp by the
first-seen model. To pin a model to a specific color, add a `[[models]]`
entry naming it and the color:

```toml
[[models]]
name = "Qwen3.6-27B-Instruct"
color = "amber"      # or a raw "#E8A83B"
```

The name matches the short model name the endpoint reports (case-insensitive).
The color is either a name from the named set (`violet`, `magenta`, `cyan`,
`green`, `amber`, `blue`, `rose`, `teal`) or a raw `#rrggbb` hex (normalized to
lowercase). A locked model takes no auto-assigned slot, and the auto ramp
skips any hue a live locked model already holds, so no auto hue collides with
a live lock while a free ramp hue remains. Auto hues repeat when there are
more auto-assigned models than free ramp hues — once every ramp hue is
locked, the extra model reuses the first one and may match a live lock — or
when two locks name the same color (the two locked models then share it).
`quiet` collapses the locked hue to the foreground, and light themes darken it
toward `#14161F` by 0.32 — the same rule as the auto ramp.

Press `m` for the color menu. It lists every live model with its current
color and source (`locked` or `auto`); select a model to open its color list —
the eight named colors, with the current one marked, plus `clear` for a
locked model and `back`. `enter` on a color asks before writing, `y` saves
the entry in place (comments and other keys survive), `n` backs out of the
confirmation and `esc` closes without writing. Under `--simulate` the change
applies to the session only and nothing is written. The entry is the same one
you would edit by hand, so the two stay in step.

## GPU clock ceiling

Press `c` for the clocks menu. It lists each node's recorded lock and offers
two actions for the whole cluster:

```text
 CLOCKS · ceiling 0,2200 MHz · 4 nodes
 spark-1  locked ≤2200  2.2GHz now
 spark-2  no lock recorded  2.5GHz now
 spark-3  offline
 spark-4  locked ≤2200  208MHz now
 Lock GPU clocks to 0,2200 MHz on 4 nodes
 Reset GPU clocks on 4 nodes
 ↑↓ select · ←→ ceiling ±100 MHz · enter apply · esc close
```

`enter` asks `Run sudo -n nvidia-smi -lgc 0,2200 on 4 nodes? [y/n]` (or
`-rgc` for reset); `y` runs it on every node at once, then one notification
reports the result — `GPU clocks locked to 0,2200 MHz on 4 nodes`, or which
nodes failed and why (`spark-2: sudo: a password is required`). While a lock or
reset is still running, `c` says so instead of opening a second one.

`←`/`→` (or `-`/`+`) move the ceiling down or up 100 MHz at a time, between
1500 and 2400 MHz; the title and the lock action follow, and `enter` → `y`
applies the value shown. Changing it after `enter` drops that confirmation,
so `y` never applies a value you didn't see. The menu opens on the lock dgx-top
recorded on the nodes (the lowest one, if they differ), else on
`clock_ceiling_mhz` (default 2200). The adjusted value is not written to the
configuration; the next time you open the menu it starts from whatever lock is
recorded on the nodes.

Once locked, the header shows `≤2200` (with `3/4` in warn when not every
online node is locked, and the lowest ceiling if they differ), and each node
card's GPU row ends `· ≤2200`, or just `≤` when the card is too narrow for the
value. The header chip shrinks to `≤` before any other header stat drops.

How detection works, and its limit: the NVIDIA driver has no way to read a
`-lgc` lock back — no `nvidia-smi` query field, no NVML call. So when a lock
succeeds, dgx-top writes a marker to `~/.cache/dgx-top/gpu-clock-lock` on the
node (the ceiling, the boot id and the time). Each poll reads it in the same
SSH call as the other telemetry. The marker counts as a lock only for the
boot it was written in, since locks reset on reboot. It also stops counting,
for good, the first time the GPU is seen clocking above the ceiling (+15 MHz),
which is what happens after a manual `nvidia-smi -rgc` or a driver reload.
**A lock applied by hand (`sudo nvidia-smi -lgc …`) is not detected**: the
node shows `no lock recorded` until you apply it from the menu. The lock and
reset run `sudo -n`, which never prompts. A node without passwordless sudo for
`nvidia-smi` reports the sudo error and is left unchanged. Under
`--simulate`, the menu locks the simulated cluster and no SSH is used.

## Fabric switches

dgx-top can show the network switch the Sparks hang off: CPU, memory, every
temperature sensor, fans, PSUs, and per port the link state, negotiated rate,
rx/tx throughput, packet rates and transmit-queue drops. Today it reads MikroTik
RouterOS v7 through its REST API, and only reads: `GET` requests to
`/rest/system/resource`, `/rest/system/health` and `/rest/interface` (and
`/rest/system/identity` from `dgx-top check`), plus one
`POST /rest/interface/ethernet/monitor` with `once` (RouterOS exposes that
read-only command as a POST). Nothing is ever written to the switch. A switch
that cannot answer is polled in the background like a slow node and never
holds the node tiles back. Switches are not simulated: `--simulate` shows none.

```toml
[[switches]]
label = "fabric"
url = "https://192.0.2.10"
user = "dgx-top"
password_env = "DGX_TOP_SWITCH_PASSWORD"  # the default
# ca_file = "~/.config/dgx-top/switch-ca.pem"
[switches.ports]                           # optional
"qsfp56-dd-1-1" = "spark-1"
"qsfp56-dd-2-1" = "spark-2"
```

```bash
export DGX_TOP_SWITCH_PASSWORD='…'   # from your password manager, never the file
dgx-top check
```

| Setting        | Meaning |
| -------------- | ------- |
| `label`        | Short name shown on the tile; unique across nodes and switches |
| `url`          | REST base URL, `http(s)://host[:port]` with no path and no credentials |
| `user`         | RouterOS user dgx-top logs in as (HTTP Basic auth) |
| `password_env` | Name of the environment variable holding that user's password (default `DGX_TOP_SWITCH_PASSWORD`); a missing variable shows the switch offline with `$NAME is not set` |
| `kind`         | Switch operating system; only `"routeros"` (the default) today |
| `ca_file`      | Optional absolute path to a PEM bundle that verifies an `https` switch signed by a private CA; only valid with an `https` url, and the file must exist |
| `ports`        | Optional table of `interface = "label"` (labels up to 8 characters) in display order. Absent: every enabled running ethernet port, labelled by a short name (`qsfp56-dd-1-1` → `dd1`, `qsfp28-3-1` → `q3`, `sfp28-2` → `sfp2`, `ether1` → `eth1`); a port that was running and drops stays listed so the drop shows |

How much of a switch is drawn depends on the room. Port (link) rows are the
first detail dropped:

- **The fabric rail** — at 160 columns or wider, when the dashboard beside it
  still fits the roomy tier and the rail's health rows fit the height
  (`_fabric_rail_floor(switches) <= height - WAYBAR_HEIGHT`), every switch
  moves into a 34-column rail at the right edge. Only the rail shows ports: per port the negotiated speed and
  ↓/↑ bits per second, then an activity sparkline (scaled to the link's
  capacity, so an idle 200G link reads idle) and the packet rate. A short rail
  drops the sparklines first, then folds trailing ports into `+N ports`.
- **A node-sized tile** — everywhere else the switch is one more cell of the
  node grid, exactly a node tile's width and height at every tier: CPU,
  memory, every temperature sensor, fans and PSUs, no port rows. Narrower
  tiers shed detail the way node tiles do.
- **The floor** — one condensed row like a node's: CPU, memory, the hottest
  sensor, with the alarm marker kept ahead of the readings.

Alarms are never shed at any size: a temperature at or above 80 °C, a listed
port whose link is down (disabled ports are not links down), a PSU or fan
fault, or transmit-queue drops always show on the switch's status row and
raise the waybar `!` badge, as does a switch that stops answering.

### A read-only RouterOS user

RouterOS serves REST through its web services: `www-ssl` for HTTPS (needs a
certificate) and `www` for plain HTTP. Prefer `www-ssl`: Basic auth sends the
password with every request, in cleartext over `www`. The REST API logs in
through the API on the user's behalf, so the group needs both the `api` and
`rest-api` policies, plus `read` to read
([MikroTik REST API docs](https://manual.mikrotik.com/docs/developer-guides/rest-api/),
[User docs](https://help.mikrotik.com/docs/spaces/ROS/pages/8978504/User)):

```text
/user/group/add name=dgx-top-read policy=read,api,rest-api
/user/add name=dgx-top group=dgx-top-read
/ip/service/set www-ssl disabled=no certificate=<your-cert>
```

Set the password interactively (`/password` as that user, or WinBox) rather
than on a command line that lands in history. Without `write` the user cannot
change the configuration even if a client tried.

## Synthetic data

Run a whole cluster offline with no SSH or engine access:

```bash
uv run dgx-top --simulate 12
```

`--simulate N` (1-12) generates N synthetic Sparks whose metrics evolve between
polls, so you can design or verify layouts and colour treatments without real
nodes. A `--simulate` run ignores the configured `[[nodes]]`; the `[app]` block
still applies.

## Controls

| Key | Action              |
| --- | ------------------- |
| `+` | Poll faster         |
| `-` | Poll slower         |
| `r` | Refresh immediately |
| `s` | Scan the nodes for inference endpoints (see [Finding inference endpoints](#finding-inference-endpoints)) |
| `c` | Lock or reset the GPU clock ceiling on every node (see [GPU clock ceiling](#gpu-clock-ceiling)) |
| `m` | Choose and lock the color of a served model (see [Model color locks](#model-color-locks)) |
| `t` | Open the fuzzy theme picker (see [Themes](#switching-themes-while-running)) |
| `q` | Quit                |

## Troubleshooting

### `Host key verification failed`

Connect once interactively and verify the host fingerprint:

```bash
ssh YOUR_SSH_TARGET true
```

`dgx-top` does not disable SSH host-key verification.

### SSH works interactively but preflight fails

The connection is probably relying on password authentication. Confirm non-interactive access:

```bash
ssh -o BatchMode=yes YOUR_SSH_TARGET true
```

### Engine metrics fail while SSH passes

The metrics URL is accessed directly from the control machine, not through SSH. Verify it there:

```bash
curl --fail http://YOUR_ENGINE_HOST:8000/metrics
```

SGLang only serves `/metrics` when it was started with `--enable-metrics`. Without it, `dgx-top` falls back to SGLang's load API (`/v1/loads`, then `/get_load`), which fills the request queues and a used-token count but no token throughput—those rows read `no tok/s · sglang`. Only the newer `/v1/loads` carries capacity and the KV percentage; on the deprecated `/get_load` those read an em dash. Its used count is exact on SGLang v0.5.11 and newer (the deprecation shim nets queued tokens out); on older releases, which omit that field, it is the in-flight total (used plus queued). The prefix-cache hit rate and TTFT/ITL come from `/metrics` alone, so they read `—` on either load route however new it is; add `--enable-metrics` to the server's launch flags to get them.

Check the engine bind address, firewall rules, and `vllm_url` (the key keeps its original name for compatibility; it is the engine's base URL). If the engine may have started on a different port, `dgx-top discover` (or `s` in the dashboard) lists the ports each node is actually serving.

### A node appears offline

Run `dgx-top check`, then verify `nvidia-smi` and the Linux telemetry files using the same SSH target. An engine failure alone does not mark hardware offline.

### A node shows `…` instead of its numbers

`…` means that node's first poll has not come back yet; it is not a failure. `dgx-top` never waits for a slow or unreachable node: the reachable nodes fill in within a second or two, and the others keep `…` until their own poll settles — up to about 20 seconds for a node that does not answer at all (SSH's 5 s connect timeout, the engine's `/metrics` 10 s, then SGLang's two load-API probes at 5 s each) — and then show their data, or `✗`. A node that stays `✗`: run `dgx-top check`.

## Development

```bash
git clone https://github.com/justincasey/dgx-top.git
cd dgx-top
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
```

`uv sync` leaves the `dgx-top` script in `.venv/bin`, which is not on your `PATH`, so always run it
through `uv` while developing:

```bash
uv run dgx-top init   # write ~/.config/dgx-top/config.toml
uv run dgx-top check  # verify SSH, telemetry, and engine endpoints
uv run dgx-top        # launch the dashboard
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution workflow.

## Security and privacy

Configuration files are local and ignored by Git. Do not put passwords, private keys, tokens, private hostnames, or private network addresses in issues, logs, screenshots, examples, or commits. See [SECURITY.md](SECURITY.md) for reporting guidance.

## License

[MIT](LICENSE)
