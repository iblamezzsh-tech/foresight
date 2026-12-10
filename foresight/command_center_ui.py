"""Local HTML presentation for Command Center, no external assets or writes."""
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

CSS = """
:root{color-scheme:dark;--bg:#0b1018;--panel:#121c29;--line:#2a394c;--muted:#a6b6ca;--accent:#69ded0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf4fc;font:15px/1.55 system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:28px}header{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:4px 0}h2{font-size:20px;margin:0 0 14px}h3{font-size:15px;margin:0 0 8px}
small,.muted{color:var(--muted)}a{color:var(--accent);text-decoration:none}a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
nav{display:flex;gap:14px;flex-wrap:wrap}.eyebrow{font-size:12px;color:var(--accent);letter-spacing:.12em;text-transform:uppercase}
section{margin-top:24px}.panel,.tile{border:1px solid var(--line);background:var(--panel);border-radius:14px;padding:18px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:12px}.value{font-size:27px;font-weight:650;overflow-wrap:anywhere}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
th,td{padding:11px 12px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-size:12px;white-space:nowrap}
.badge{display:inline-block;border:1px solid var(--line);border-radius:5px;padding:3px 7px;font-size:12px;overflow-wrap:anywhere}
.alert{border-left:3px solid #f3ba74;padding:8px 14px;margin:8px 0;background:#241e1b;color:#ffdfb5}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:340px;overflow:auto;color:var(--muted);font-size:12px}
summary{cursor:pointer;color:var(--accent)}meter{width:92px;height:12px;display:block}footer{margin-top:28px;color:var(--muted);font-size:12px}
@media(max-width:600px){main{padding:16px}.panel{padding:12px}td,th{padding:8px}}
"""


def e(value):
    return escape("—" if value is None else str(value), quote=True)


def pct(value):
    return f"{value * 100:.1f}%" if type(value) in (int, float) else "—"


def detail(value):
    if value is None:
        return "Not reported"
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    if len(raw) > 24000:
        raw = raw[:24000] + "\n[Display truncated; see configured source artifact]"
    return "<details><summary>Inspect recorded evidence</summary><pre>" + e(raw) + "</pre></details>"


def tile(label, value, note=""):
    return f'<div class="tile"><div class="muted">{e(label)}</div><div class="value">{e(value)}</div><small>{e(note)}</small></div>'


def table(headers, rows):
    if not rows:
        return '<p class="muted">No records available.</p>'
    return ('<div class="scroll"><table><thead><tr>' +
            "".join("<th scope='col'>" + e(x) + "</th>" for x in headers) +
            "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + x + "</td>" for x in row)
            + "</tr>" for row in rows) + "</tbody></table></div>")


def operational_panel(state):
    ops = state.get("operations", {})
    monitor = state.get("monitor", {})
    checks = [[e(k), e(v["outcome"]), e(v["severity"]), detail(v["detail"]), e(v["action"])]
              for k,v in ops.get("checks",{}).items()]
    incidents = [[e(v["key"]),e(v["generation"]),e(v["opened_at"]),e(v["last_seen"]),
                  e(v["occurrences"]),e("Current" if v["current_scope"] else "Previous"),detail(v["detail"])]
                 for v in ops.get("incidents",[])]
    events = [[e(v["at"]),e(v["key"]),e(v["generation"]),e(v["transition"])]
              for v in ops.get("events",[])]
    history = [[e(v["at"]),e(v["detail"]["origin"]),e(v["detail"]["forecast_count"]),
                e(v["detail"]["abstentions"]),e(v["detail"]["settled"]),e(v["detail"]["pending_matured"]),
                e(v["detail"]["brier"])] for v in reversed(ops.get("history",[]))]
    banner = ('<div class="alert">Monitoring degraded; displayed sample may be stale.</div>'
              if monitor.get("status") == "degraded" else "")
    return f"""<section class="panel" id="operations"><h2>Operational control plane</h2>
    {banner}<p class="muted">Sampler: {e(monitor.get("status","on demand"))} · Sample age (seconds): {e(monitor.get("sample_age_seconds"))} · Open incidents: {e(ops.get("open_count"))}</p>
    <p>Unknown checks are not healthy. Incidents close only after a passing observation in the same scope.</p>
    {table(["Contract","Outcome","Severity","Evidence","Operator action"],checks)}
    <h3>Open incidents</h3>{table(["Incident","Generation","Opened","Last failed","Occurrences","Scope","Evidence"],incidents)}
    <h3>Incident transitions</h3>{table(["Time","Incident","Generation","Transition"],events)}
    <h3>Sample history</h3>{table(["Time","Origin","Forecasts","Abstain","Settled","Pending matured","Brier"],history)}
    <h3>Native autonomous cycle</h3>{detail(state.get("cycle"))}</section>"""


def render(state):
    forecast = state["forecast"] or {}
    ledger = state["sources"]["ledger"]
    registry = state["sources"]["registry"]
    counts = ledger.get("counts", {})
    forecast_rows = []
    for row in forecast.get("rows", []):
        interval = row.get("return_interval90")
        p = row["p_up"]
        forecast_rows.append([e(row["symbol"]), e(row["target_session"]),
            f'<meter min="0" max="1" value="{p}" aria-label="Probability of positive return"></meter>{pct(p)}',
            e(pct(row.get("expected_return"))), e(" – ".join(map(pct, interval)) if interval else None),
            e(pct(row.get("p_loss_3pct"))), e(row["status"]),
            detail(row)])
    ledger_rows = [[e(row[k]) for k in ("symbol", "origin", "target")] +
                   [e(pct(row["p"])), e(row["status"]), e(pct(row["actual_return"])), e(row["settled_at"])]
                   for row in ledger.get("rows", [])]
    models = [[e(m["model_id"]), e(m["version"]), e(m["horizon"]), e(m["holdout_end"]),
               e(m["historical_evidence"]), e(m["distribution_evidence"]),
               e("Present / not verified" if m["artifact_present"] else "Missing"), detail(m)]
              for m in registry.get("models", [])]
    modules = "".join(f'<article class="tile"><h3>{e(name)}</h3><span class="badge">{e(m["status"])}</span>{detail(m["evidence"]) if m["evidence"] else ""}</article>'
                      for name, m in state["modules"].items())
    sources = "".join(tile(name.title(), source["status"], source.get("error_type", "Configured local artifact"))
                      for name, source in state["sources"].items())
    alerts = "".join(f'<div class="alert">{e(a)}</div>' for a in state["alerts"])
    kpis = (tile("Forecast origin", forecast.get("as_of"), "Exchange session") +
            tile("Forecast horizon", forecast.get("horizon"), "Trading sessions") +
            tile("Abstentions", forecast.get("abstentions"), f'Of {forecast.get("total", "—")} report rows') +
            tile("Recorded / settled", f'{counts["total"]} / {counts["settled"]}' if counts else None, "Selected model only") +
            tile("Matured unsettled", counts.get("matured_unsettled"), ledger.get("last_completed_session", "")) +
            tile("Recorded Brier loss", f'{counts["brier"]:.4f}' if counts.get("brier") is not None else None,
                 "Descriptive; lower is better"))
    refresh = f'<meta http-equiv="refresh" content="{state["monitor"]["interval_seconds"]}">' if state.get("monitor") else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Foresight / Command Center</title><style>{CSS}</style>{refresh}</head><body><main>
<header><div><div class="eyebrow">Foresight / Research operations</div><h1>Command Center</h1>
<div class="muted">Read-only local console · Research only · No live approval</div></div>
<nav aria-label="Navigation"><a href="/">Refresh snapshot</a><a href="/api/snapshot">JSON snapshot</a><a href="#forecasts">Forecasts</a><a href="#ledger">Ledger</a></nav></header>
<p class="muted">Snapshot: {e(state["generated_at"])} · Selected model: {e(state["selected_model"])}</p>
{alerts}<section aria-label="Overview" class="grid">{kpis}</section>
<section><h2>Source health</h2><div class="grid">{sources}</div></section>
{operational_panel(state)}
<section id="forecasts" class="panel"><h2>Forecast panel</h2><p class="muted">Observation cutoff: {e(forecast.get("observation_cutoff"))} · Clock: {e(forecast.get("clock_status"))} · Target: {e(forecast.get("target_status"))}</p>
<p>Original model statuses are displayed for research only. No trading instruction is implied. Maximum 200 displayed rows.</p>
{table(["Symbol","Target","P(up)","Expected return","90% interval","P(loss ≥3%)","Engine status","Evidence"],forecast_rows)}
{detail(forecast.get("review_state"))}</section>
<section><h2>Intelligence evidence</h2><p class="muted">Reported means a field exists in the configured report, not that a component is healthy or validated.</p><div class="grid">{modules}</div></section>
<section id="ledger" class="panel"><h2>Prospective ledger</h2><p class="muted">{e(ledger.get("metric_scope"))} · Settled origin dates: {e(counts.get("settled_origins"))} · Latest 200 rows at most.</p>
{table(["Symbol","Origin","Target","P(up)","Status","Actual return","Settled at"],ledger_rows)}
<h3>Recent settlement audit</h3>{detail(ledger.get("audit"))}</section>
<section class="panel"><h2>Model registry</h2><p class="muted">Scanned valid manifests: {e(registry.get("total_scanned_models"))} · Manifest errors: {e(registry.get("manifest_errors"))}. Recorded evidence flags are not independent validation. Artifact checksums are not recomputed.</p>
{table(["Model ID","Version","Horizon","Holdout end","Historical gate","Distribution gate","Artifact","Manifest"],models)}</section>
<footer>Monitoring refreshes configured local artifacts; optional state DB stores operational history only. No market feed, trade execution, model promotion or source artifact mutation. Missing evidence is never replaced with simulated metrics.</footer>
</main></body></html>"""


def handler_for(collect, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, status, body, content_type="text/plain; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self._send(403, b"Local host required")
            if self.path not in ("/", "/api/snapshot"):
                return self._send(404, b"Not found")
            try:
                state = collect()
                if self.path == "/api/snapshot":
                    body = json.dumps(state, ensure_ascii=False, allow_nan=False).encode()
                    kind = "application/json; charset=utf-8"
                else:
                    body = render(state).encode()
                    kind = "text/html; charset=utf-8"
            except (OSError, ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
                return self._send(503, b"Snapshot unavailable; inspect local artifacts")
            self._send(200, body, kind)

        def do_POST(self):
            self._send(405, b"Read-only interface")

    return Handler


def serve(collect, port):
    # No public bind, no remote writes, no arbitrary request-controlled file paths.
    with HTTPServer(("127.0.0.1", port), handler_for(collect, port)) as server:
        print(f"Foresight Command Center: http://127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
