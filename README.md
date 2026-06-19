# Rig Monitor Dashboard

A single-file, config-driven, glassmorphic live dashboard for an NVIDIA GPU box.
It auto-detects your GPUs and CPU temperature sensor and renders one clean card per
component, refreshing every second. Drop it on a machine, point it at your config,
and it shows **that** machine's hardware and models.

> **You're an AI agent reading this to set it up on your operator's box.** Follow the
> steps below. Almost everything is driven by `config.json` — you should rarely need
> to touch `dashboard.py`.

## What it shows

- **CPU** — temperatures from the auto-detected hwmon sensor (AMD `k10temp` / Intel
  `coretemp` / `zenpower`). The primary reading is the big number; the rest are rows.
- **GPUs** — one card per GPU from `nvidia-smi` (temp, power/TDP, utilization, VRAM,
  fan), each with a rolling temperature sparkline. Works for **any** number of GPUs.
- **Liquid cooler** (optional) — reads a JSON cache file (e.g. an NZXT Kraken written
  by a `liquidctl` timer) and shows liquid temp / pump / fans.
- **vLLM endpoints** (optional, a list) — scrapes each endpoint's Prometheus
  `/metrics` and `/v1/models`, showing decode/prefill tok/s, active requests, KV cache,
  MTP accept rate, context length, and summed VRAM across the GPUs that model spans.

It **auto-detects your GPUs and CPU sensor** — you do not list GPUs anywhere. If a
sensor, cooler cache, or vLLM endpoint is missing, that card degrades gracefully
(hidden or shown as DOWN) and the rest of the dashboard keeps working.

## Prerequisites

- An **NVIDIA GPU** with `nvidia-smi` on `PATH` (for the GPU cards).
- **Python 3** (3.9+).
- *(optional)* **lm-sensors / hwmon** for CPU temperatures (Linux sysfs; standard on
  most distros).
- *(optional)* **liquidctl** (or similar) writing a JSON cache file if you want the
  cooler card.
- *(optional)* one or more **vLLM** servers exposing `/metrics` if you want model cards.

GPU and cooler readings come from Linux sysfs / `nvidia-smi`, so the live hardware cards
are a Linux feature. The app itself runs anywhere Python does (it just shows "n/a" /
errors for unavailable sources).

## Steps

1. **Edit `config.json`.** Set your `title`, your `vllm_endpoints` (or leave the list
   empty for none), and your `cooler` type. You do **not** list GPUs — they're
   auto-detected. See the **Config key reference** below.

2. **Install dependencies:**
   ```bash
   bash setup.sh
   ```

3. **Run it:**
   ```bash
   venv/bin/python dashboard.py
   ```
   Then open **http://localhost:8888** (or whatever `port` you set).

4. *(optional)* **Install as a service** so it survives reboots — see
   `dashboard.service.template` (a systemd unit with `{{USER}}` / `{{WORKDIR}}`
   placeholders and inline install instructions).

## Config key reference

`config.json` is shallow-merged over the built-in defaults, so you only need the keys
you want to change.

| Key | Type | Default | Description |
|---|---|---|---|
| `title` | string | `"MY RIG — LIVE"` | Big gradient heading + browser tab title. |
| `subtitle` | string \| null | `null` → hostname | Line under the title. `null`/empty → auto from `socket.gethostname()`. |
| `footer` | string | `"built with the 2Wild dashboard"` | Small uppercase line at the bottom. |
| `port` | int | `8888` | HTTP port the dashboard serves on. |
| `poll_interval` | float | `1.0` | Seconds between backend metric polls. |
| `cpu_sensor` | string | `"auto"` | `"auto"` tries `k10temp`, `coretemp`, `zenpower` in order; or an explicit hwmon `name`; or `"none"` to hide the CPU card. |
| `cooler.type` | string | `"auto"` | `"auto"` = show the card only if the cache exists (else skip silently); `"kraken"` = always show (error card if cache missing); `"none"` = never show. |
| `cooler.cache` | path | `"/tmp/kraken.json"` | JSON cache file your cooler poller writes. |
| `cooler.name` | string | `"Liquid Cooler"` | Cooler card title. |
| `vllm_endpoints` | list | `[]` | One entry per model card (see below). Empty → no model cards. |

### Each `vllm_endpoints[]` entry

| Key | Type | Description |
|---|---|---|
| `label` | string | Card heading, e.g. `"vLLM 27B"`. |
| `metrics_url` | string | Prometheus `/metrics` URL, e.g. `"http://localhost:8000/metrics"`. |
| `models_url` | string *(optional)* | `/v1/models` URL. Default = `metrics_url` with `/metrics` → `/v1/models`. |
| `model_id` | string *(optional)* | Served model id to match in `/v1/models` (else first entry). |
| `gpu_indices` | list of int | `nvidia-smi` GPU indices this model spans — used to sum VRAM. |
| `backend_note` | string | Free text for the "Backend" row, e.g. `"AutoRound INT4 · TP=2"`. |
| `endpoint_label` | string | Free text for the "Endpoint" row, e.g. `":8000 · GPU 0"`. |

### Cooler cache JSON format

If you want the cooler card, write a JSON file at `cooler.cache` with any of these keys
(all optional): `liquid_temp`, `pump_rpm`, `pump_duty`, `fan_rpm`, `fan_duty`,
`cached_ts` (unix seconds, used to show cache age). A typical setup is a small root
timer running `liquidctl status` and dumping these values.

## Notes

- **It auto-detects your GPUs and CPU sensor.** You never enumerate GPUs in the config;
  `nvidia-smi` is the source of truth and the dashboard renders a card per GPU it finds.
  The CPU sensor is resolved by hwmon `name`, not a fragile hwmon index.
- The frontend polls `/api/metrics` (JSON) every 2s; the backend polls hardware every
  `poll_interval` seconds. Nothing crashes if a source is unavailable — it just shows
  "n/a" / an error card.

---

Originally built by 2Wild — github.com/tonyd2wild
