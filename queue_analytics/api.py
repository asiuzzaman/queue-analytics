"""Tiny stats API + dashboard for the running pipeline.

    uvicorn queue_analytics.api:app --port 8000
    open http://localhost:8000      (auto-refreshing dashboard)
    curl http://localhost:8000/stats

The pipeline and the API are separate processes that share output/stats.json.
In production this would be a message queue (MQTT/Kafka/Redis) or a database.
"""
from __future__ import annotations

import json
import os

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

STATS_PATH = os.environ.get("QUEUE_STATS_PATH", "output/stats.json")
app = FastAPI(title="Queue Analytics")


@app.get("/stats")
def stats():
    try:
        with open(STATS_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return JSONResponse({"error": "no stats yet - is the pipeline running?"}, status_code=503)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!doctype html><html><head><title>Queue Analytics</title>
<style>body{font-family:system-ui;margin:40px}.grid{display:flex;gap:16px}
.card{border:1px solid #ddd;border-radius:12px;padding:20px;min-width:150px}
.v{font-size:36px;font-weight:700}.alert{background:#fee;border-color:#f66}</style></head>
<body><h2>Queue Analytics</h2><div class="grid" id="g"></div><p id="a"></p>
<script>
async function tick(){
  const r = await fetch('/stats'); const s = await r.json();
  if (s.error){ document.getElementById('g').innerText = s.error; return; }
  const card = (k,v)=>`<div class="card ${s.alert?'alert':''}"><div>${k}</div><div class="v">${v}</div></div>`;
  document.getElementById('g').innerHTML =
    card('In queue', s.people_in_queue) + card('Avg wait', (s.avg_wait_seconds ?? '-') + 's') +
    card('Longest now', s.max_current_wait_seconds + 's') + card('Served', s.served_count) +
    card('FPS', s.processing_fps);
  document.getElementById('a').innerText = s.alert ? 'ALERT: ' + s.alert_reason : '';
}
tick(); setInterval(tick, 1000);
</script></body></html>"""
