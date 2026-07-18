from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.storage import Storage


def create_app(database_path: Path) -> FastAPI:
    app = FastAPI(title="AETHER MT5", version="1.1.0")
    storage = Storage(database_path)

    @app.get("/api/status")
    def status():
        return {
            "connection": storage.get_state("connection", {}),
            "engine": storage.get_state("engine", {}),
            "performance": storage.performance(),
            "market_context": storage.get_state("market_context", {}),
        }

    @app.get("/api/reliability")
    def reliability():
        return storage.all_reliability()

    @app.get("/api/signals")
    def signals(limit: int = 100):
        return storage.recent_signals(min(max(limit, 1), 1000))

    @app.get("/api/performance")
    def performance(limit: int = 1000):
        return storage.performance(min(max(limit, 1), 10_000))

    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse(_HTML)

    return app


_HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AETHER MT5</title>
<style>
:root{color-scheme:dark;--bg:#07111f;--panel:#0d1b2a;--line:#20344b;--text:#eaf2ff;--muted:#93a8c2;--good:#46d39a;--bad:#ff6b7a;--warn:#f6c453}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#06101c,#0a1727);font:14px system-ui;color:var(--text)}
main{max-width:1240px;margin:auto;padding:24px}.top{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1{font-size:25px;margin:0}.tag{border:1px solid var(--line);border-radius:999px;padding:7px 11px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:18px 0}.card{background:rgba(13,27,42,.92);border:1px solid var(--line);border-radius:14px;padding:16px}.k{color:var(--muted);font-size:12px}.v{font-size:24px;font-weight:750;margin-top:5px}
table{width:100%;border-collapse:collapse;background:rgba(13,27,42,.92);border:1px solid var(--line);border-radius:14px;overflow:hidden}th,td{text-align:left;padding:11px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-size:11px;text-transform:uppercase}.up{color:var(--good);font-weight:700}.down{color:var(--bad);font-weight:700}.flat{color:var(--warn)}.small{font-size:12px;color:var(--muted)}
@media(max-width:800px){.grid{grid-template-columns:repeat(2,1fr)}th:nth-child(6),td:nth-child(6),th:nth-child(7),td:nth-child(7){display:none}}
</style></head>
<body><main>
<div class="top"><div><h1>AETHER MT5 Adaptive Intelligence</h1><div class="small">Evidence ensemble · multi-market scanner · auditable outcomes</div></div><div class="tag" id="status">Loading…</div></div>
<div class="grid">
<div class="card"><div class="k">Mode</div><div class="v" id="mode">—</div></div>
<div class="card"><div class="k">Graded</div><div class="v" id="graded">0</div></div>
<div class="card"><div class="k">Observed win rate</div><div class="v" id="wr">—</div></div>
<div class="card"><div class="k">Last scan</div><div class="v" style="font-size:14px" id="scan">—</div></div>
</div>
<div class="card" style="margin-bottom:18px"><div class="k">Live currency strength (learned each scan from all markets)</div><div id="ctx" style="margin-top:9px;display:flex;gap:8px;flex-wrap:wrap"><span class="small">Waiting for first scan…</span></div></div>
<table><thead><tr><th>Time</th><th>Market</th><th>TF</th><th>Direction</th><th>Confidence</th><th>Probabilities D/F/U</th><th>Outcome</th><th>Entry</th></tr></thead><tbody id="rows"></tbody></table>
<div class="card" style="margin-top:18px"><div class="k">Component reliability learned from graded live outcomes (0.5 = neutral prior)</div><div id="rel" style="margin-top:9px" class="small">No graded outcomes yet — weights start at the neutral prior.</div></div>
</main>
<script>
const f=n=>Number(n).toFixed(3); const esc=s=>String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[m]));
async function refresh(){
 try{
  const [sigs,status,rel]=await Promise.all([fetch('/api/signals?limit=100').then(r=>r.json()),fetch('/api/status').then(r=>r.json()),fetch('/api/reliability').then(r=>r.json())]);
  const e=status.engine||{},p=status.performance||{},c=status.connection||{};
  document.getElementById('status').textContent=(c.connected?'CONNECTED':'OFFLINE')+' · '+(c.account?.server||'');
  document.getElementById('mode').textContent=(e.mode||'—').toUpperCase(); document.getElementById('graded').textContent=p.graded||0;
  document.getElementById('wr').textContent=p.win_rate==null?'—':(p.win_rate*100).toFixed(1)+'%'; document.getElementById('scan').textContent=e.last_scan?new Date(e.last_scan).toLocaleString():'—';
  document.getElementById('rows').innerHTML=sigs.map(x=>`<tr><td>${new Date(x.created_at).toLocaleString()}</td><td>${esc(x.symbol)}</td><td>${esc(x.timeframe)}</td><td class="${x.direction.toLowerCase()}">${esc(x.direction)}</td><td>${f(x.confidence)}</td><td>${f(x.p_down)} / ${f(x.p_flat)} / ${f(x.p_up)}</td><td>${esc(x.outcome||'PENDING')}</td><td>${Number(x.entry_price).toFixed(5)}</td></tr>`).join('')||'<tr><td colspan="8">No signals yet.</td></tr>';
  const ctx=status.market_context||{}; const tfs=Object.keys(ctx);
  if(tfs.length){
   document.getElementById('ctx').innerHTML=tfs.map(tf=>{
    const entries=Object.entries(ctx[tf]||{}).sort((a,b)=>b[1]-a[1]);
    return entries.map(([ccy,v])=>`<span class="tag" style="color:${v>0.15?'var(--good)':v<-0.15?'var(--bad)':'var(--muted)'}">${esc(tf)} ${esc(ccy)} ${v>0?'+':''}${Number(v).toFixed(2)}</span>`).join('');
   }).join('');
  }
  if(rel.length){
   const grouped={};
   rel.forEach(r=>{const k=r.symbol+' '+r.timeframe;(grouped[k]=grouped[k]||[]).push(r);});
   document.getElementById('rel').innerHTML=Object.entries(grouped).map(([k,rows])=>
    `<div style="margin-bottom:6px"><b>${esc(k)}</b>: `+rows.map(r=>`${esc(r.component)}=${Number(r.ewma).toFixed(2)} (${r.samples})`).join(' · ')+`</div>`).join('');
  }
 }catch(err){document.getElementById('status').textContent='Dashboard error: '+err}
}
refresh();setInterval(refresh,5000);
</script></body></html>
"""
