#!/usr/bin/env python3
"""
MY RIG — LIVE
Single-file, config-driven performance dashboard for any NVIDIA GPU box.

What it shows (all auto-detected / config-driven):
- CPU temps      (auto-detected hwmon sensor via sysfs: k10temp / coretemp / zenpower)
- All GPUs       (nvidia-smi — loops every GPU it finds, one card each, with a temp sparkline)
- Liquid cooler  (optional — reads a JSON cache file, e.g. an NZXT Kraken cached by a timer)
- vLLM endpoints (optional list — scrapes Prometheus /metrics + /v1/models, one card per endpoint)

Everything specific to a particular rig lives in `config.json` (next to this file),
which is merged over DEFAULT_CONFIG below. Edit config.json — never this file — to
adapt it to your machine. See README.md for the full config key reference.

Deps: fastapi, uvicorn, httpx  (see requirements.txt)
Run:  venv/bin/python dashboard.py   →   http://localhost:8888
"""

import asyncio
import json
import re
import socket
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

# ---------- config ----------
HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.json"

# DEFAULT_CONFIG — every key documented inline. config.json is shallow-merged
# OVER this dict at startup, so config.json only needs the keys you want to change.
DEFAULT_CONFIG = {
    # Header / chrome --------------------------------------------------------
    "title": "MY RIG — LIVE",          # big gradient H1 + browser tab title
    "subtitle": None,                  # the line under the title; None -> auto from hostname
    "footer": "built with the 2Wild dashboard",  # small uppercase line at the bottom
    "port": 8888,                      # HTTP port the dashboard serves on
    "poll_interval": 1.0,              # seconds between backend metric polls

    # CPU temperature sensor ------------------------------------------------
    #   "auto" -> try k10temp, coretemp, zenpower (in that order) by hwmon name
    #   "<name>" -> use that exact hwmon `name` (e.g. "k10temp")
    #   "none" -> hide the CPU card entirely
    "cpu_sensor": "auto",

    # Liquid cooler card ----------------------------------------------------
    "cooler": {
        # "auto"   -> render the card IF the cache file exists, else silently skip
        # "kraken" -> always render; show an error card if the cache file is missing
        # "none"   -> never render a cooler card
        "type": "auto",
        "cache": "/tmp/kraken.json",   # JSON cache file written by your cooler poller
        "name": "Liquid Cooler",       # card title (e.g. "NZXT Kraken")
    },

    # vLLM endpoints --------------------------------------------------------
    # A list (0 or more). Each entry = one model card. Empty list -> no model cards.
    # Per-endpoint keys:
    #   label          card heading             (e.g. "vLLM 27B")
    #   metrics_url    Prometheus /metrics URL  (e.g. "http://localhost:8000/metrics")
    #   models_url     /v1/models URL           (optional; default = metrics_url with
    #                                            "/metrics" -> "/v1/models")
    #   model_id       served model id to match in /v1/models (optional; else data[0])
    #   gpu_indices    list of nvidia-smi GPU indices this model spans (VRAM sum + label)
    #   backend_note   free text for the "Backend" row (e.g. "AutoRound INT4 · TP=2")
    #   endpoint_label free text for the "Endpoint" row (e.g. ":8000 · GPU 0")
    "vllm_endpoints": [],
}


def load_config():
    """Load config.json (if present) shallow-merged over DEFAULT_CONFIG. Nested
    dicts ('cooler') are merged one level deep so partial overrides still work."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    try:
        if CONFIG_PATH.exists():
            user = json.loads(CONFIG_PATH.read_text())
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
    except Exception as e:
        print(f"[config] failed to load {CONFIG_PATH}: {e} — using defaults")
    # Resolve auto subtitle.
    if not cfg.get("subtitle"):
        cfg["subtitle"] = socket.gethostname()
    return cfg


CONFIG = load_config()
POLL_INTERVAL = float(CONFIG.get("poll_interval", 1.0))
SPARK_LEN = 60  # 60 samples ~= last 60s


def _find_hwmon(sensor_name):
    """Resolve a hwmon dir by its `name` (e.g. k10temp). The hwmon index is NOT
    stable across reboots / PCIe re-enumeration, so never hardcode it."""
    try:
        for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
            nf = d / "name"
            if nf.exists() and nf.read_text().strip() == sensor_name:
                return d
    except Exception:
        pass
    return None


def _resolve_cpu_hwmon(sensor_cfg):
    """Return (hwmon_dir, detected_name) per the cpu_sensor config.
    "auto" tries k10temp, coretemp, zenpower in order. "none" -> (None, None).
    An explicit name resolves that name directly."""
    if not sensor_cfg or sensor_cfg == "none":
        return None, None
    if sensor_cfg == "auto":
        for name in ("k10temp", "coretemp", "zenpower"):
            d = _find_hwmon(name)
            if d is not None:
                return d, name
        return None, None
    d = _find_hwmon(sensor_cfg)
    return d, (sensor_cfg if d is not None else None)


CPU_HWMON, CPU_SENSOR_NAME = _resolve_cpu_hwmon(CONFIG.get("cpu_sensor", "auto"))

# ---------- state ----------
STATE = {
    "ts": 0,
    "cpu": {},
    "gpus": [],
    "cooler": {},
    "endpoints": [],
    "history": {},      # keyed dynamically: "gpu<index>_temp" / "gpu<index>_power"
    "config": {},       # echoed subset the frontend needs (cooler name etc.)
}

# Per-GPU sparkline history, keyed by GPU index so it works for ANY number of GPUs.
_gpu_temp_hist = defaultdict(lambda: deque(maxlen=SPARK_LEN))
_gpu_pow_hist = defaultdict(lambda: deque(maxlen=SPARK_LEN))

# Per-endpoint previous-scrape state for wall-clock-delta tok/s, keyed by metrics_url.
# Each value = {"ts","prompt","gen","max_ctx"}; max_ctx is fetched once then cached.
_ep_prev = {}


# ---------- collectors ----------
def read_cpu():
    """Read every tempN_input present under the detected hwmon. Uses tempN_label
    from sysfs when available, else 'Temp N'. The first reading is the primary
    (shown as the big number); the rest become rows. Graceful 'n/a' if none."""
    if CPU_HWMON is None:
        return {"available": False}
    try:
        readings = []  # list of {"label","value"} in temp index order
        for f in sorted(CPU_HWMON.glob("temp*_input")):
            m = re.match(r"temp(\d+)_input", f.name)
            if not m:
                continue
            n = m.group(1)
            try:
                val = round(int(f.read_text().strip()) / 1000.0, 1)
            except Exception:
                continue
            label_file = CPU_HWMON / f"temp{n}_label"
            if label_file.exists():
                label = label_file.read_text().strip() or f"Temp {n}"
            else:
                label = f"Temp {n}"
            readings.append({"label": label, "value": val})
        if not readings:
            return {"available": False}
        return {
            "available": True,
            "sensor": CPU_SENSOR_NAME or "cpu",
            "primary": readings[0],
            "rows": readings[1:],
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


def read_gpus():
    """nvidia-smi, dynamic — one entry per GPU it finds. Also pushes temp/power
    into the per-index sparkline history."""
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,fan.speed",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if r.returncode != 0:
            return [{"error": (r.stderr or "nvidia-smi failed").strip()}]
        gpus = []
        for line in r.stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            idx = int(parts[0])
            gpu = {
                "index": idx,
                "name": parts[1].replace("NVIDIA GeForce ", ""),
                "temp": float(parts[2]),
                "power": float(parts[3]),
                "util": float(parts[4]),
                "mem_used": float(parts[5]),
                "mem_total": float(parts[6]),
                "fan": float(parts[7]) if parts[7].replace(".", "").isdigit() else None,
            }
            gpus.append(gpu)
            _gpu_temp_hist[idx].append(gpu["temp"])
            _gpu_pow_hist[idx].append(gpu["power"])
        if not gpus:
            return [{"error": "no GPUs reported by nvidia-smi"}]
        return gpus
    except FileNotFoundError:
        return [{"error": "nvidia-smi not found"}]
    except Exception as e:
        return [{"error": str(e)}]


def read_cooler():
    """Read the cooler JSON cache per config.cooler. Returns:
      {"available": False}                 -> render no card (type auto, no cache)
      {"error": "..."}                     -> render an error card (type kraken, no cache)
      {...cooler fields..., "available":True} -> render the data card
    """
    cooler = CONFIG.get("cooler", {})
    ctype = cooler.get("type", "auto")
    if ctype == "none":
        return {"available": False}
    cache = Path(cooler.get("cache", "/tmp/kraken.json"))
    try:
        if cache.exists():
            data = json.loads(cache.read_text())
            data["available"] = True
            return data
        # No cache file.
        if ctype == "kraken":
            return {"error": "cache miss"}
        return {"available": False}  # auto -> silently skip
    except Exception as e:
        if ctype == "kraken":
            return {"error": str(e)}
        return {"available": False}


def parse_prom(text):
    """Parse Prometheus text format -> dict of metric name -> float (summed across
    label permutations, last value otherwise)."""
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([\d\.eE+\-]+)", line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        if name in out:
            out[name] += val
        else:
            out[name] = val
    return out


def _default_models_url(metrics_url):
    """Derive the /v1/models URL from a /metrics URL when models_url isn't set."""
    if metrics_url.endswith("/metrics"):
        return metrics_url[: -len("/metrics")] + "/v1/models"
    return metrics_url


async def fetch_endpoint(client, ep):
    """Generic vLLM scraper — one endpoint. Reuses parse_prom + the wall-clock-delta
    tok/s method + a one-time max_ctx fetch from models_url. Per-endpoint deltas are
    tracked in _ep_prev keyed by metrics_url. Returns a metrics dict with the
    endpoint's label / gpu_indices / backend_note / endpoint_label echoed in, plus
    'up' True/False. MTP accept = None when there are no spec_decode counters."""
    metrics_url = ep.get("metrics_url", "")
    label = ep.get("label", "vLLM")
    gpu_indices = ep.get("gpu_indices", [])
    backend_note = ep.get("backend_note", "")
    endpoint_label = ep.get("endpoint_label", "")
    models_url = ep.get("models_url") or _default_models_url(metrics_url)
    model_id = ep.get("model_id")

    base = {
        "label": label,
        "gpu_indices": gpu_indices,
        "backend_note": backend_note,
        "endpoint_label": endpoint_label,
    }

    prev = _ep_prev.setdefault(metrics_url, {"ts": 0, "prompt": 0, "gen": 0, "max_ctx": None})

    try:
        r = await client.get(metrics_url, timeout=2.0)
        m = parse_prom(r.text)
        now = time.time()

        # max context window — fetch once from /v1/models (static), then cache.
        if prev["max_ctx"] is None:
            try:
                mr = await client.get(models_url, timeout=2.0)
                data = mr.json().get("data", [])
                row = None
                if model_id:
                    row = next((d for d in data if d.get("id") == model_id), None)
                row = row or (data[0] if data else None)
                if row and row.get("max_model_len"):
                    prev["max_ctx"] = int(row["max_model_len"])
            except Exception:
                pass

        prompt_total = m.get("vllm:prompt_tokens_total", 0)
        gen_total = m.get("vllm:generation_tokens_total", 0)
        drafts = m.get("vllm:spec_decode_num_drafts_total", 0)
        draft_toks = m.get("vllm:spec_decode_num_draft_tokens_total", 0)
        accepted = m.get("vllm:spec_decode_num_accepted_tokens_total", 0)

        prompt_tps = 0.0
        gen_tps = 0.0
        if prev["ts"]:
            dt = now - prev["ts"]
            if dt > 0:
                prompt_tps = max(0, (prompt_total - prev["prompt"]) / dt)
                gen_tps = max(0, (gen_total - prev["gen"]) / dt)

        prev["ts"] = now
        prev["prompt"] = prompt_total
        prev["gen"] = gen_total

        # MTP accept rate: accepted / draft_tokens (lifetime). None when MTP is off.
        mtp_accept = (accepted / draft_toks * 100.0) if draft_toks > 0 else None

        model_name = label
        mm = re.search(r'model_name="([^"]+)"', r.text)
        if mm:
            model_name = mm.group(1)

        out = dict(base)
        out.update({
            "up": True,
            "model": model_name,
            "running": int(m.get("vllm:num_requests_running", 0)),
            "waiting": int(m.get("vllm:num_requests_waiting", 0)),
            "kv_cache_perc": round(m.get("vllm:kv_cache_usage_perc", 0) * 100, 2),
            "prompt_tps": round(prompt_tps, 1),
            "gen_tps": round(gen_tps, 1),
            "prompt_tokens_total": int(prompt_total),
            "gen_tokens_total": int(gen_total),
            "prefix_cache_hits": int(m.get("vllm:prefix_cache_hits_total", 0)),
            "prefix_cache_queries": int(m.get("vllm:prefix_cache_queries_total", 0)),
            "preemptions": int(m.get("vllm:num_preemptions_total", 0)),
            "mtp_accept_pct": round(mtp_accept, 1) if mtp_accept is not None else None,
            "mtp_drafts": int(drafts),
            "max_ctx": prev["max_ctx"],
        })
        return out
    except Exception as e:
        out = dict(base)
        out.update({"up": False, "error": str(e)})
        return out


# ---------- poll loop ----------
async def poll_loop():
    endpoints = CONFIG.get("vllm_endpoints", []) or []
    async with httpx.AsyncClient() as client:
        while True:
            try:
                ep_tasks = [asyncio.create_task(fetch_endpoint(client, ep)) for ep in endpoints]
                STATE["cpu"] = read_cpu()
                STATE["gpus"] = read_gpus()
                STATE["cooler"] = read_cooler()
                STATE["endpoints"] = [await t for t in ep_tasks] if ep_tasks else []
                hist = {}
                for idx, dq in _gpu_temp_hist.items():
                    hist[f"gpu{idx}_temp"] = list(dq)
                for idx, dq in _gpu_pow_hist.items():
                    hist[f"gpu{idx}_power"] = list(dq)
                STATE["history"] = hist
                STATE["config"] = {"cooler_name": CONFIG.get("cooler", {}).get("name", "Liquid Cooler")}
                STATE["ts"] = time.time()
            except Exception as e:
                STATE["error"] = str(e)
            await asyncio.sleep(POLL_INTERVAL)


# ---------- FastAPI ----------
app = FastAPI()


@app.on_event("startup")
async def startup():
    asyncio.create_task(poll_loop())


@app.get("/api/metrics")
async def api_metrics():
    return JSONResponse(STATE)


INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root{
    --bg:#0a0e14; --bg2:#0f1520; --card:rgba(22,28,40,0.65); --border:rgba(120,160,220,0.18);
    --txt:#e6edf6; --dim:#8a96aa; --accent:#5eead4; --accent2:#a78bfa;
    --green:#34d399; --yellow:#fbbf24; --red:#f87171;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html,body{height:100%}
  body{
    font-family:'SF Pro Display','Segoe UI',system-ui,sans-serif;
    background:
      radial-gradient(1100px 600px at 12% -10%, rgba(94,234,212,0.10), transparent 60%),
      radial-gradient(900px 500px at 90% 0%, rgba(167,139,250,0.10), transparent 60%),
      linear-gradient(160deg,#070a10 0%,#0a0e14 100%);
    color:var(--txt); min-height:100vh; padding:24px 32px 60px;
    letter-spacing:0.01em;
  }
  header{
    display:flex;justify-content:space-between;align-items:center;
    margin-bottom:24px;padding-bottom:16px;
    border-bottom:1px solid var(--border);
  }
  h1{
    font-size:28px;font-weight:800;letter-spacing:0.02em;
    background:linear-gradient(90deg,var(--accent) 0%,var(--accent2) 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  }
  .pulse{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--green);
         box-shadow:0 0 12px var(--green);margin-right:8px;animation:p 2s infinite}
  @keyframes p{0%,100%{opacity:1}50%{opacity:0.4}}
  .meta{font-size:13px;color:var(--dim);text-align:right;line-height:1.6}
  .meta .ts{color:var(--accent);font-variant-numeric:tabular-nums}

  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}
  .card{
    background:var(--card);
    backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
    border:1px solid var(--border);
    border-radius:16px;padding:20px 22px;
    box-shadow:0 8px 30px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.04);
    transition:border-color 0.3s;
  }
  .card:hover{border-color:rgba(120,160,220,0.35)}
  .card h2{
    font-size:13px;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;
    color:var(--dim);margin-bottom:14px;display:flex;align-items:center;gap:8px;
  }
  .card h2 .badge{
    font-size:10px;padding:2px 8px;border-radius:8px;
    background:rgba(94,234,212,0.12);color:var(--accent);
    border:1px solid rgba(94,234,212,0.3);letter-spacing:0.06em;
  }
  .row{display:flex;justify-content:space-between;align-items:baseline;padding:6px 0;font-size:14px}
  .row .label{color:var(--dim)}
  .row .val{font-weight:600;font-variant-numeric:tabular-nums}
  .big{font-size:42px;font-weight:800;font-variant-numeric:tabular-nums;letter-spacing:-0.02em;margin:4px 0 2px}
  .sub{font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:0.12em}
  .stack{display:flex;gap:18px;align-items:flex-end;margin-bottom:14px;flex-wrap:wrap}
  .stack > div{flex:1;min-width:90px}

  .pill{
    display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;
    font-weight:700;letter-spacing:0.06em;text-transform:uppercase;
  }
  .pill.green{background:rgba(52,211,153,0.15);color:var(--green);border:1px solid rgba(52,211,153,0.3)}
  .pill.yellow{background:rgba(251,191,36,0.15);color:var(--yellow);border:1px solid rgba(251,191,36,0.3)}
  .pill.red{background:rgba(248,113,113,0.15);color:var(--red);border:1px solid rgba(248,113,113,0.3)}

  .bar{height:6px;background:rgba(255,255,255,0.05);border-radius:4px;overflow:hidden;margin:6px 0 2px}
  .bar > span{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));
              border-radius:4px;transition:width 0.4s}

  .spark{margin-top:10px;height:36px;width:100%}
  .spark path{fill:none;stroke:var(--accent);stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
  .spark .area{fill:url(#sparkfill);stroke:none}

  .err{color:var(--red);font-size:12px;margin-top:6px}
  .footer{margin-top:30px;text-align:center;color:var(--dim);font-size:11px;letter-spacing:0.1em;text-transform:uppercase}
</style>
</head>
<body>
<header>
  <div>
    <h1>__TITLE__</h1>
    <div style="font-size:12px;color:var(--dim);margin-top:4px;letter-spacing:0.08em">
      <span class="pulse"></span>__SUBTITLE__
    </div>
  </div>
  <div class="meta">
    <div>updated <span class="ts" id="ts">—</span></div>
    <div style="font-size:11px;margin-top:2px">refresh 2s</div>
  </div>
</header>

<svg width="0" height="0" style="position:absolute">
  <defs>
    <linearGradient id="sparkfill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#5eead4" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#5eead4" stop-opacity="0"/>
    </linearGradient>
  </defs>
</svg>

<div class="grid" id="grid"></div>

<div class="footer">__FOOTER__</div>

<script>
function pillFor(temp, low, mid){
  if(temp == null) return '<span class="pill green">--</span>';
  if(temp < low) return `<span class="pill green">${temp.toFixed(1)}°C</span>`;
  if(temp < mid) return `<span class="pill yellow">${temp.toFixed(1)}°C</span>`;
  return `<span class="pill red">${temp.toFixed(1)}°C</span>`;
}

function sparkline(values, max){
  if(!values || values.length < 2) return '';
  const W = 320, H = 36, pad = 2;
  max = max || Math.max(...values, 1);
  const min = Math.min(...values, 0);
  const range = Math.max(max - min, 1);
  const step = (W - pad*2) / (values.length - 1);
  const pts = values.map((v,i)=>{
    const x = pad + i*step;
    const y = H - pad - ((v - min) / range) * (H - pad*2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const line = `M ${pts.join(' L ')}`;
  const area = `M ${pad},${H-pad} L ${pts.join(' L ')} L ${(W-pad).toFixed(1)},${H-pad} Z`;
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <path class="area" d="${area}"/><path d="${line}"/></svg>`;
}

function fmtTs(t){
  if(!t) return '—';
  const d = new Date(t*1000);
  return d.toLocaleTimeString('en-US',{hour12:false}) + '.' + String(d.getMilliseconds()).padStart(3,'0').slice(0,2);
}

function render(s){
  document.getElementById('ts').textContent = fmtTs(s.ts);
  const grid = document.getElementById('grid');
  const cards = [];

  // CPU
  const cpu = s.cpu || {};
  if(cpu.available){
    const p = cpu.primary || {label:'Temp', value:null};
    let rows = '';
    (cpu.rows || []).forEach(r => {
      rows += `<div class="row"><span class="label">${r.label}</span><span class="val">${r.value != null ? r.value.toFixed(1)+' °C' : '--'}</span></div>`;
    });
    cards.push(`
      <div class="card">
        <h2>CPU <span class="badge">${cpu.sensor || 'cpu'}</span></h2>
        <div class="stack">
          <div>
            <div class="sub">${p.label}</div>
            <div class="big">${p.value != null ? p.value.toFixed(1) : '--'}<span style="font-size:18px;color:var(--dim)">°C</span></div>
            ${pillFor(p.value, 70, 85)}
          </div>
        </div>
        ${rows}
      </div>
    `);
  }

  // GPUs
  (s.gpus || []).forEach(g => {
    if(g.error){
      cards.push(`<div class="card"><h2>GPU</h2><div class="err">${g.error}</div></div>`);
      return;
    }
    const memPct = (g.mem_used / g.mem_total * 100);
    const utilColor = g.util > 80 ? 'red' : g.util > 40 ? 'yellow' : 'green';
    const spark = s.history && s.history['gpu'+g.index+'_temp'] ? sparkline(s.history['gpu'+g.index+'_temp']) : '';
    cards.push(`
      <div class="card">
        <h2>GPU ${g.index} <span class="badge">${g.name}</span></h2>
        <div class="stack">
          <div>
            <div class="sub">Temp</div>
            <div class="big">${g.temp.toFixed(0)}<span style="font-size:18px;color:var(--dim)">°C</span></div>
            ${pillFor(g.temp, 70, 85)}
          </div>
          <div>
            <div class="sub">Power</div>
            <div class="big">${g.power.toFixed(0)}<span style="font-size:18px;color:var(--dim)">W</span></div>
            <span class="pill ${g.power > 300 ? 'red' : g.power > 200 ? 'yellow' : 'green'}">${(g.power/350*100).toFixed(0)}% TDP</span>
          </div>
        </div>
        <div class="row"><span class="label">Utilization</span><span class="val">${g.util.toFixed(0)} %</span></div>
        <div class="bar"><span style="width:${g.util}%"></span></div>
        <div class="row"><span class="label">VRAM</span><span class="val">${(g.mem_used/1024).toFixed(1)} / ${(g.mem_total/1024).toFixed(1)} GiB</span></div>
        <div class="bar"><span style="width:${memPct}%"></span></div>
        <div class="row"><span class="label">Fan</span><span class="val">${g.fan != null ? g.fan.toFixed(0)+' %' : '--'}</span></div>
        ${spark}
      </div>
    `);
  });

  // Cooler
  const k = s.cooler || {};
  const coolerName = (s.config && s.config.cooler_name) || 'Liquid Cooler';
  if(k.error){
    cards.push(`<div class="card"><h2>${coolerName}</h2><div class="err">${k.error}</div></div>`);
  } else if(k.available){
    cards.push(`
      <div class="card">
        <h2>${coolerName} <span class="badge">AIO</span></h2>
        <div class="stack">
          <div>
            <div class="sub">Liquid</div>
            <div class="big">${k.liquid_temp != null ? k.liquid_temp.toFixed(1) : '--'}<span style="font-size:18px;color:var(--dim)">°C</span></div>
            ${pillFor(k.liquid_temp, 40, 50)}
          </div>
        </div>
        <div class="row"><span class="label">Pump</span><span class="val">${k.pump_rpm || '--'} RPM · ${k.pump_duty || '--'}%</span></div>
        <div class="bar"><span style="width:${k.pump_duty || 0}%"></span></div>
        <div class="row"><span class="label">Fans</span><span class="val">${k.fan_rpm || '--'} RPM · ${k.fan_duty || '--'}%</span></div>
        <div class="bar"><span style="width:${k.fan_duty || 0}%"></span></div>
        ${k.cached_ts ? `<div class="row" style="margin-top:6px"><span class="label">Cache age</span><span class="val">${((s.ts - k.cached_ts)).toFixed(1)}s</span></div>` : ''}
      </div>
    `);
  }

  // vLLM endpoints (one card per configured endpoint)
  (s.endpoints || []).forEach(v => {
    const idxs = v.gpu_indices || [];
    const epGpus = (s.gpus || []).filter(g => g && idxs.includes(g.index));
    const vramStr = epGpus.length
      ? `${(epGpus.reduce((a,g)=>a+g.mem_used,0)/1024).toFixed(1)} / ${(epGpus.reduce((a,g)=>a+g.mem_total,0)/1024).toFixed(1)} GiB`
      : '--';
    const vramPct = epGpus.length
      ? (epGpus.reduce((a,g)=>a+g.mem_used,0) / epGpus.reduce((a,g)=>a+g.mem_total,0) * 100) : 0;

    if(v.error || !v.up){
      cards.push(`<div class="card" style="min-width:0"><h2>${v.label || 'vLLM'} ${v.endpoint_label ? '<span class="badge">'+v.endpoint_label+'</span>' : ''} <span class="pill red">DOWN</span></h2><div class="err">${v.error || 'unreachable'}</div></div>`);
      return;
    }
    const modelShort = (v.model || v.label || '').split('/').pop() || v.label;
    const statusPill = `<span class="pill green">UP</span>`;
    const busy = (v.running || 0) > 0;
    const slotPill = busy ? `<span class="pill yellow">BUSY</span>` : `<span class="pill green">IDLE</span>`;
    const ctxStr = v.max_ctx ? (v.max_ctx >= 1024 ? (v.max_ctx/1024).toFixed(0)+'K' : v.max_ctx) : '--';
    const dec = (v.gen_tps != null) ? v.gen_tps.toFixed(0) : '--';
    const pre = (v.prompt_tps != null) ? v.prompt_tps.toFixed(0) : '--';
    cards.push(`
      <div class="card" style="min-width:0">
        <h2>${v.label || 'vLLM'} <span class="badge">${modelShort}</span> ${statusPill} ${slotPill}</h2>
        <div class="stack">
          <div>
            <div class="sub">Decode tok/s</div>
            <div class="big" style="color:var(--accent)">${dec}</div>
          </div>
          <div>
            <div class="sub">Prefill tok/s</div>
            <div class="big">${pre}</div>
          </div>
        </div>
        <div class="row"><span class="label">Active</span><span class="val">${(v.running||0)}${v.waiting ? ' · '+v.waiting+' wait' : ''}</span></div>
        <div class="row"><span class="label">KV cache</span><span class="val">${v.kv_cache_perc != null ? v.kv_cache_perc.toFixed(1)+' %' : 'n/a'}</span></div>
        <div class="bar"><span style="width:${Math.min(v.kv_cache_perc || 0,100)}%"></span></div>
        <div class="row"><span class="label">MTP accept</span><span class="val">${v.mtp_accept_pct != null ? v.mtp_accept_pct.toFixed(1)+' %' : 'n/a'}</span></div>
        <div class="row"><span class="label">Context</span><span class="val">${ctxStr}</span></div>
        <div class="row"><span class="label">VRAM</span><span class="val">${vramStr}</span></div>
        <div class="bar"><span style="width:${Math.min(vramPct,100)}%"></span></div>
        ${v.backend_note ? `<div class="row"><span class="label">Backend</span><span class="val">${v.backend_note}</span></div>` : ''}
        ${v.endpoint_label ? `<div class="row"><span class="label">Endpoint</span><span class="val">${v.endpoint_label}</span></div>` : ''}
      </div>
    `);
  });

  grid.innerHTML = cards.join('');
}

async function tick(){
  try {
    const r = await fetch('/api/metrics', {cache: 'no-store'});
    const s = await r.json();
    render(s);
  } catch(e) {
    document.getElementById('ts').textContent = 'FETCH ERR: ' + e.message;
  }
}
tick();
setInterval(tick, 2000);
</script>
</body>
</html>
"""


def _html_escape(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def render_index():
    """Inject title / subtitle / footer from config into the static template."""
    html = INDEX_HTML
    html = html.replace("__TITLE__", _html_escape(CONFIG.get("title", "MY RIG — LIVE")))
    html = html.replace("__SUBTITLE__", _html_escape(CONFIG.get("subtitle", "")))
    html = html.replace("__FOOTER__", _html_escape(CONFIG.get("footer", "")))
    return html


@app.get("/")
async def index():
    return HTMLResponse(render_index())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(CONFIG.get("port", 8888)), log_level="warning")
