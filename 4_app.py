import os
import time as _time
import secrets
import sqlite3
import importlib.util
from contextlib import asynccontextmanager
from typing import Literal, Any
import requests as _req
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from langgraph.types import Command

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location("agent_graph", os.path.join(BASE_DIR, "3_agent_graph.py"))
agent_graph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_graph)

_mcp = agent_graph._mcp_mod
GEOCODER_DB_PATH = os.environ.get("GEOCODER_DB_PATH", os.path.join(BASE_DIR, "kerala_geocoder.db"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    modal_url = os.environ.get("MODAL_PARSER_URL", "https://abhiram1445--parse.us-east.modal.run").strip()
    if modal_url:
        print(f"🚀 [Startup] Using remote Modal Qwen2.5-3B endpoint: {modal_url}", flush=True)
    else:
        print("🔄 [Startup] Pre-loading local 4-bit Qwen2.5-3B + QLoRA/DPO adapter...", flush=True)
        agent_graph.load_local_qwen_adapter()
    print("✅ [Startup] KSDMA Emergency Response API ready!", flush=True)
    yield


app = FastAPI(
    title="KSDMA Disaster Response Orchestrator",
    version="2.2.0",
    lifespan=lifespan,
)


class CoordinateRequest(BaseModel):
    thread_id: str = Field(..., example="INC-WAYANAD-001")
    raw_report: str = Field(..., example="Meppadiyil mazha thudarnnu peyyunnu, kunnu idiyan chance und, veedukalil vellam keri")
    image_base64: str = Field(default="", description="Optional compressed JPEG data URL")


class ApproveRequest(BaseModel):
    thread_id: str = Field(..., example="INC-WAYANAD-001")
    approve: Literal["yes", "no"] = Field(..., example="yes")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "KSDMA Disaster Response Orchestrator"}


@app.get("/dispatches")
async def list_dispatches():
    return {"dispatches": _mcp.list_recent_dispatches(limit=15)}


_RAIN_CACHE = {"ts": 0.0, "points": []}
_INCIDENT_PINS, _APPROVED_RELIEF_CAMPS = _mcp.load_tactical_state(limit=25)


def _requires_relief_camps(hazard_str: str, severity_str: str = "") -> bool:
    h = (hazard_str or "").lower()
    s = (severity_str or "").upper()
    if any(k in h for k in ("tree", "branch", "traffic", "power", "pole", "minor")):
        return False
    return any(k in h for k in ("flood", "landslide", "mudslide", "waterlogging", "inundat", "cyclone", "surge", "erosion", "collapse", "dam")) or s in ("CRITICAL", "RED")


@app.get("/tactical-map-data")
async def tactical_map_data(lat: float = 10.35, lon: float = 76.45):
    now = _time.time()
    if now - _RAIN_CACHE["ts"] > 900 or not _RAIN_CACHE["points"]:
        dists = [
            ("Thiruvananthapuram", 8.5241, 76.9366), ("Kollam", 8.8932, 76.6141),
            ("Pathanamthitta", 9.2648, 76.7870), ("Alappuzha", 9.4981, 76.3388),
            ("Kottayam", 9.5916, 76.5222), ("Idukki", 9.8494, 76.9710),
            ("Ernakulam", 9.9816, 76.2999), ("Thrissur", 10.5276, 76.2144),
            ("Palakkad", 10.7867, 76.6548), ("Malappuram", 11.0510, 76.0711),
            ("Kozhikode", 11.2588, 75.7804), ("Wayanad", 11.6854, 76.1320),
            ("Kannur", 11.8745, 75.3704), ("Kasaragod", 12.4996, 74.9869),
        ]
        try:
            lats = ",".join(str(d[1]) for d in dists)
            lons = ",".join(str(d[2]) for d in dists)
            r = _req.get(
                f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}&current=precipitation,rain&hourly=precipitation&past_days=1&forecast_days=1&timezone=Asia%2FKolkata",
                timeout=5,
            ).json()
            pts = []
            items = r if isinstance(r, list) else [r]
            for idx, item in enumerate(items):
                cur_rain = float(item.get("current", {}).get("precipitation") or 0.0)
                rain_24h = sum(p for p in item.get("hourly", {}).get("precipitation", [])[-24:] if p is not None)
                if cur_rain > 0.0 or rain_24h >= 2.0:
                    intensity = min(1.0, max(0.35, round(max(cur_rain * 10.0, rain_24h) / 65.0, 2)))
                    pts.append([dists[idx][1], dists[idx][2], intensity, round(rain_24h, 1), dists[idx][0]])
            _RAIN_CACHE["points"] = pts
            _RAIN_CACHE["ts"] = now
        except Exception:
            _RAIN_CACHE["points"] = []

    facilities = []
    if os.path.exists(GEOCODER_DB_PATH):
        conn = sqlite3.connect(GEOCODER_DB_PATH, timeout=10)
        rows = conn.execute(
            """SELECT name, category, lat, lon, pincode FROM places
               WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?
                 AND (LOWER(name_clean) LIKE '%hospital%' OR LOWER(name_clean) LIKE '%phc%'
                      OR LOWER(name_clean) LIKE '%chc%' OR LOWER(name_clean) LIKE '%school%'
                      OR LOWER(name_clean) LIKE '%college%' OR LOWER(category) LIKE '%hospital%')
               LIMIT 18""",
            (lat - 0.12, lat + 0.12, lon - 0.12, lon + 0.12),
        ).fetchall()
        conn.close()
        for r in rows:
            is_hosp = any(k in (r[0] or "").lower() or k in (r[1] or "").lower() for k in ("hospital", "phc", "chc", "medical"))
            facilities.append({
                "name": r[0],
                "type": "hospital" if is_hosp else "relief_camp",
                "lat": float(r[2]),
                "lon": float(r[3]),
                "pincode": r[4] or "",
            })

    return {
        "rainfall_heat": _RAIN_CACHE["points"],
        "incidents": _INCIDENT_PINS[-25:],
        "approved_camps": _APPROVED_RELIEF_CAMPS[-30:],
        "facilities": facilities,
    }


@app.post("/coordinate-response")
async def coordinate_response(req: CoordinateRequest) -> dict[str, Any]:
    config = {"configurable": {"thread_id": req.thread_id}}
    initial_state = {
        "thread_id": req.thread_id,
        "raw_report": req.raw_report,
        "image_base64": req.image_base64 or "",
        "image_analysis": "",
        "parsed_incident": {},
        "weather_data": "",
        "corroboration_data": "",
        "credibility_verdict": "",
        "retrieved_sops": [],
        "is_grounded": False,
        "action_plan": "",
        "malayalam_alert": "",
        "dispatch_status": "IN_PROGRESS",
    }

    try:
        result = await agent_graph.disaster_graph.ainvoke(initial_state, config=config)
        snapshot = await agent_graph.disaster_graph.aget_state(config)

        if snapshot.next:
            _p_inc = result.get("parsed_incident") or {}
            if _p_inc.get("lat") and _p_inc.get("lon"):
                pin_obj = {
                    "thread_id": req.thread_id,
                    "place": _p_inc.get("panchayat_or_location") or "Incident",
                    "district": _p_inc.get("district") or "Kerala",
                    "hazard": _p_inc.get("hazard_type") or "Alert",
                    "urgency": _p_inc.get("urgency") or "MODERATE",
                    "status": "PENDING",
                    "lat": _p_inc["lat"],
                    "lon": _p_inc["lon"],
                }
                _INCIDENT_PINS[:] = [p for p in _INCIDENT_PINS if p.get("thread_id") != req.thread_id]
                _INCIDENT_PINS.append(pin_obj)
                _mcp.save_tactical_state(req.thread_id, pin_obj, [])
            return {
                "thread_id": req.thread_id,
                "status": "PENDING_DISTRICT_COLLECTOR_SIGN_OFF",
                "credibility_verdict": result.get("credibility_verdict"),
                "parsed_incident": result.get("parsed_incident"),
                "live_weather": result.get("weather_data"),
                "corroboration_data": result.get("corroboration_data"),
                "image_analysis": result.get("image_analysis"),
                "is_grounded": result.get("is_grounded"),
                "ksdma_action_plan": result.get("action_plan"),
                "malayalam_alert_draft": result.get("malayalam_alert"),
            }
        return {"thread_id": req.thread_id, "status": result.get("dispatch_status", "COMPLETED")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Orchestration error: {str(e)}")


@app.post("/approve-dispatch")
async def approve_dispatch(
    req: ApproveRequest,
    x_collector_pin: str = Header(default="", alias="X-Collector-Pin"),
) -> dict[str, Any]:
    expected_pin = os.environ.get("COLLECTOR_PIN", "").strip()
    if expected_pin:
        is_valid = secrets.compare_digest(
            x_collector_pin.strip().encode("utf-8"),
            expected_pin.encode("utf-8"),
        )
        if not is_valid:
            raise HTTPException(status_code=401, detail="Unauthorized: Invalid District Collector PIN.")

    config = {"configurable": {"thread_id": req.thread_id}}
    snapshot = await agent_graph.disaster_graph.aget_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"No active incident found for thread_id '{req.thread_id}'")

    try:
        final_state = await agent_graph.disaster_graph.ainvoke(Command(resume=req.approve), config=config)
        for _pin in _INCIDENT_PINS:
            if _pin.get("thread_id") == req.thread_id:
                is_yes = req.approve.strip().lower() == "yes"
                _pin["status"] = "APPROVED" if is_yes else "REJECTED"
                camps_for_thread = []
                if is_yes and _pin.get("lat") and _pin.get("lon"):
                    _top3 = _mcp.get_nearest_relief_camps(float(_pin["lat"]), float(_pin["lon"]), limit=3)
                    _APPROVED_RELIEF_CAMPS[:] = [c for c in _APPROVED_RELIEF_CAMPS if c.get("thread_id") != req.thread_id]
                    for _rank, _c in enumerate(_top3, 1):
                        camp_entry = {
                            "thread_id": req.thread_id,
                            "incident_place": _pin.get("place", ""),
                            "rank": _rank,
                            **_c,
                        }
                        camps_for_thread.append(camp_entry)
                        _APPROVED_RELIEF_CAMPS.append(camp_entry)
                _mcp.save_tactical_state(req.thread_id, _pin, camps_for_thread)
        return {
            "thread_id": req.thread_id,
            "collector_decision": req.approve,
            "dispatch_status": final_state.get("dispatch_status"),
            "confirmed_hazard": final_state.get("confirmed_hazard", ""),
            "parsed_incident": final_state.get("parsed_incident"),
            "malayalam_alert_sent": final_state.get("malayalam_alert") if req.approve == "yes" else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dispatch resume error: {str(e)}")


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KSDMA Emergency Operations</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Malayalam:wght@400;500;600&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css" />
  <script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet.heat/0.2.0/leaflet-heat.js"></script>
  <style>
    :root, [data-theme="light"] {
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --tab-active-bg: #ffffff;
      --tab-active-border: #cbd5e1;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text: #0f172a;
      --text-secondary: #334155;
      --text-muted: #64748b;
      --primary: #0369a1;
      --primary-text: #ffffff;
      --primary-hover: #0284c7;
      --accent: #0284c7;
      --green-bg: #f0fdf4;
      --green-text: #166534;
      --green-border: #bbf7d0;
      --amber-bg: #fffbeb;
      --amber-text: #92400e;
      --amber-border: #fde68a;
      --red-bg: #fef2f2;
      --red-text: #991b1b;
      --red-border: #fecaca;
      --mal-bg: #fefce8;
      --mal-border: #fde047;
      --mal-accent: #f59e0b;
      --mal-text: #78350f;
      --cite-bg: #e0f2fe;
      --cite-text: #0369a1;
      --cite-border: #bae6fd;
      --shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
      --map-filter: none;
      --zoom-bg: #ffffff;
      --zoom-text: #0f172a;
      --zoom-border: #cbd5e1;
    }

    [data-theme="dark"] {
      --bg: #050505;
      --surface: #111113;
      --surface-alt: #18181b;
      --tab-active-bg: #222226;
      --tab-active-border: #383842;
      --border: #242429;
      --border-strong: #36363e;
      --text: #fafafa;
      --text-secondary: #d4d4d8;
      --text-muted: #8e8e98;
      --primary: #38bdf8;
      --primary-text: #090d16;
      --primary-hover: #7dd3fc;
      --accent: #38bdf8;
      --green-bg: rgba(22, 101, 52, 0.26);
      --green-text: #86efac;
      --green-border: rgba(34, 197, 94, 0.35);
      --amber-bg: rgba(146, 64, 14, 0.28);
      --amber-text: #fcd34d;
      --amber-border: rgba(245, 158, 11, 0.38);
      --red-bg: rgba(153, 27, 27, 0.30);
      --red-text: #fca5a5;
      --red-border: rgba(239, 68, 68, 0.40);
      --mal-bg: rgba(217, 119, 6, 0.14);
      --mal-border: rgba(245, 158, 11, 0.40);
      --mal-accent: #f59e0b;
      --mal-text: #fde68a;
      --cite-bg: rgba(56, 189, 248, 0.14);
      --cite-text: #7dd3fc;
      --cite-border: rgba(56, 189, 248, 0.32);
      --shadow: 0 6px 20px rgba(0, 0, 0, 0.70);
      --map-filter: invert(100%) hue-rotate(180deg) brightness(88%) contrast(94%) grayscale(35%);
      --zoom-bg: #18181b;
      --zoom-text: #fafafa;
      --zoom-border: #36363e;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.2s, color 0.2s;
    }

    /* Sticky Top Alert Banner */
    .alert-toast {
      display: none;
      position: sticky;
      top: 0;
      z-index: 60;
      background: linear-gradient(90deg, #991b1b, #b91c1c);
      color: #ffffff;
      padding: 11px 32px;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
      border-bottom: 1px solid rgba(255, 255, 255, 0.18);
      box-shadow: 0 4px 18px rgba(185, 28, 28, 0.35);
      animation: slideDown 0.25s ease-out;
    }
    .alert-toast.show { display: flex; }
    @keyframes slideDown {
      from { transform: translateY(-100%); opacity: 0; }
      to { transform: translateY(0); opacity: 1; }
    }
    .alert-toast-left {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 13.5px;
    }
    .pulse-badge {
      background: rgba(255, 255, 255, 0.2);
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }
    .alert-toast-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .toast-cta {
      background: #ffffff;
      color: #991b1b;
      border: none;
      border-radius: 6px;
      padding: 7px 14px;
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .toast-cta:hover { background: #f8fafc; }
    .toast-close {
      background: transparent;
      border: 1px solid rgba(255,255,255,0.35);
      color: #fff;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      cursor: pointer;
    }

    /* Sticky Topbar */
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 32px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 50;
      transition: top 0.2s ease;
    }
    body.has-toast .topbar {
      top: 47px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-mark {
      width: auto;
      min-width: 46px;
      height: 34px;
      padding: 0 9px;
      border-radius: 7px;
      background: var(--primary);
      color: var(--primary-text);
      font-weight: 700;
      font-size: 12px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      letter-spacing: 0.04em;
    }

    .brand h1 {
      font-size: 15.5px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }

    .brand p {
      font-size: 12px;
      color: var(--text-muted);
    }

    .nav-tabs {
      display: flex;
      align-items: center;
      gap: 4px;
      background: var(--surface-alt);
      padding: 4px;
      border-radius: 9px;
      border: 1px solid var(--border);
    }

    .nav-tab {
      font-family: inherit;
      font-size: 13px;
      font-weight: 500;
      color: var(--text-secondary);
      background: transparent;
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 7px 14px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      transition: all 0.15s;
    }
    .nav-tab:hover { color: var(--text); }
    .nav-tab.active {
      background: var(--tab-active-bg);
      border-color: var(--tab-active-border);
      color: var(--text);
      font-weight: 600;
      box-shadow: var(--shadow);
    }

    .nav-count {
      background: #dc2626;
      color: #fff;
      font-size: 11px;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 999px;
      display: none;
    }
    .nav-count.has-items { display: inline-block; }

    .topbar-right {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      font-weight: 500;
      color: var(--green-text);
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      padding: 5px 11px;
      border-radius: 999px;
    }

    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #16a34a;
    }

    .theme-btn, .link-btn {
      font-family: inherit;
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text-secondary);
      text-decoration: none;
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--surface);
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .theme-btn:hover, .link-btn:hover { background: var(--surface-alt); color: var(--text); border-color: var(--border-strong); }

    .container {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 32px 64px;
    }

    .view-panel { display: none; }
    .view-panel.active { display: block; }

    .intake-wrapper {
      max-width: 680px;
      margin: 8px auto 0;
    }

    @media (max-width: 960px) {
      .topbar, .container, .alert-toast { padding-left: 16px; padding-right: 16px; }
      body.has-toast .topbar { top: 0; }
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 11px;
      padding: 24px;
      box-shadow: var(--shadow);
    }

    .card-header {
      margin-bottom: 20px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
    }

    .card-title {
      font-size: 15.5px;
      font-weight: 600;
      color: var(--text);
    }

    .step-label {
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }

    .form-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }

    .label-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
    }
    .label-bar label { margin-bottom: 0; }

    .lang-pill {
      font-size: 11px;
      font-weight: 500;
      color: var(--text-muted);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      padding: 2px 8px;
      border-radius: 999px;
    }

    label {
      display: block;
      font-size: 12.5px;
      font-weight: 500;
      color: var(--text-secondary);
      margin-bottom: 6px;
    }

    input[type="text"], input[type="password"], select, textarea {
      width: 100%;
      font-family: inherit;
      font-size: 14px;
      color: var(--text);
      background: var(--surface-alt);
      border: 1px solid var(--border-strong);
      border-radius: 7px;
      padding: 10px 12px;
      transition: border-color 0.15s, box-shadow 0.15s, background-color 0.15s;
    }

    input:focus, select:focus, textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18);
    }

    textarea {
      resize: vertical;
      min-height: 124px;
      line-height: 1.5;
    }

    .char-counter {
      text-align: right;
      font-size: 11.5px;
      color: var(--text-muted);
      margin-top: 5px;
    }

    .upload-box {
      margin-top: 16px;
      border: 2px dashed var(--border-strong);
      background: var(--surface-alt);
      border-radius: 10px;
      padding: 20px 18px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      gap: 8px;
      cursor: pointer;
      transition: border-color 0.15s, background-color 0.15s;
    }
    .upload-box:hover {
      border-color: var(--accent);
      background: var(--cite-bg);
    }
    .upload-icon {
      width: 40px;
      height: 40px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border-strong);
      display: grid;
      place-items: center;
      font-size: 18px;
      margin-bottom: 2px;
    }
    .upload-info strong {
      display: block;
      font-size: 13.5px;
      font-weight: 600;
      color: var(--text);
    }
    .upload-info small {
      display: block;
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 2px;
    }
    .photo-preview-wrap {
      margin-top: 12px;
      display: none;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: var(--surface-alt);
      border: 1px solid var(--border-strong);
      border-radius: 9px;
      padding: 10px 14px;
    }
    .photo-preview-wrap.show { display: flex; }
    .photo-preview-left {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .photo-thumb {
      width: 68px;
      height: 68px;
      object-fit: cover;
      border-radius: 7px;
      border: 1px solid var(--border-strong);
    }
    .visual-card {
      display: none;
      margin-bottom: 18px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left: 3px solid #8b5cf6;
      border-radius: 8px;
      padding: 12px 14px;
      gap: 14px;
      align-items: center;
    }
    .visual-card.show { display: flex; }
    .visual-card img {
      width: 84px;
      height: 84px;
      object-fit: cover;
      border-radius: 7px;
      border: 1px solid var(--border-strong);
      flex-shrink: 0;
    }
    .presets {
      margin-top: 14px;
      margin-bottom: 22px;
    }

    .preset-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 6px;
    }

    .preset-btn {
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      color: var(--text-secondary);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      cursor: pointer;
      transition: all 0.15s;
    }
    .preset-btn:hover {
      border-color: var(--border-strong);
      color: var(--text);
    }
    .preset-btn.selected {
      border-color: var(--accent);
      color: var(--accent);
      background: var(--cite-bg);
    }

    .btn-primary {
      width: 100%;
      font-family: inherit;
      font-size: 14px;
      font-weight: 600;
      color: var(--primary-text);
      background: var(--primary);
      border: none;
      border-radius: 8px;
      padding: 12px 16px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 9px;
      transition: background 0.15s, transform 0.05s;
    }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-primary:disabled { opacity: 0.7; cursor: not-allowed; }

    .spinner {
      width: 15px;
      height: 15px;
      border: 2px solid currentColor;
      border-right-color: transparent;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      display: inline-block;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    .empty-state {
      text-align: center;
      padding: 56px 24px;
      color: var(--text-muted);
    }
    .empty-state h3 {
      font-size: 15.5px;
      font-weight: 600;
      color: var(--text-secondary);
      margin-bottom: 6px;
    }
    .empty-state p {
      font-size: 13.5px;
      max-width: 440px;
      margin: 0 auto 16px;
    }

    .briefing-top {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }

    .location-heading {
      font-size: 20px;
      font-weight: 600;
      letter-spacing: -0.015em;
    }

    .hazard-sub {
      font-size: 13.5px;
      color: var(--text-secondary);
      margin-top: 2px;
    }

    .badges {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .badge {
      font-size: 11.5px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text-secondary);
    }
    .badge-amber { background: var(--amber-bg); color: var(--amber-text); border-color: var(--amber-border); }
    .badge-red { background: var(--red-bg); color: var(--red-text); border-color: var(--red-border); }
    .badge-green { background: var(--green-bg); color: var(--green-text); border-color: var(--green-border); }

    /* Telemetry Metric Cards with Semantic Left Accents */
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-bottom: 20px;
    }
    @media (max-width: 640px) { .metrics { grid-template-columns: repeat(2, 1fr); } }

    .metric-box {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-left-width: 3px;
      border-radius: 8px;
      padding: 12px 14px;
    }
    .metric-rain { border-left-color: #0284c7; }
    .metric-topsoil { border-left-color: #d97706; }
    .metric-deepsoil { border-left-color: #6366f1; }
    .metric-reports { border-left-color: #16a34a; }

    .metric-label {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
    }
    .metric-val {
      font-size: 16.5px;
      font-weight: 600;
      margin-top: 3px;
      color: var(--text);
    }

    .section { margin-bottom: 18px; }
    .section-title {
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      margin-bottom: 6px;
    }
    .section-body {
      font-size: 14px;
      color: var(--text);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
      white-space: pre-wrap;
    }

    .action-bullets {
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin: 0;
      padding: 0;
    }
    .action-bullets li {
      position: relative;
      padding-left: 18px;
      line-height: 1.55;
    }
    .action-bullets li::before {
      content: "•";
      position: absolute;
      left: 2px;
      color: var(--accent);
      font-weight: 700;
    }
    .sop-cite {
      display: inline-block;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      font-weight: 600;
      background: var(--cite-bg);
      color: var(--cite-text);
      border: 1px solid var(--cite-border);
      padding: 1px 6px;
      border-radius: 5px;
    }

    .malayalam-box {
      font-family: 'Noto Sans Malayalam', 'Inter', sans-serif;
      font-size: 15px;
      line-height: 1.75;
      background: var(--mal-bg);
      border: 1px solid var(--mal-border);
      border-left: 4px solid var(--mal-accent);
      color: var(--mal-text);
      border-radius: 8px;
      padding: 14px 16px;
    }

    details {
      margin-bottom: 18px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-alt);
    }
    summary {
      padding: 10px 14px;
      font-size: 13px;
      font-weight: 500;
      color: var(--text-secondary);
      cursor: pointer;
    }
    .raw-log {
      padding: 12px 14px;
      border-top: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: var(--text-secondary);
      white-space: pre-wrap;
    }

    .auth-panel {
      border-top: 1px solid var(--border);
      padding-top: 18px;
      margin-top: 18px;
    }
    .auth-controls {
      display: flex;
      gap: 10px;
      margin-top: 8px;
      flex-wrap: wrap;
    }
    .auth-controls input { flex: 1; min-width: 180px; }

    .btn-approve {
      font-family: inherit;
      font-size: 13.5px;
      font-weight: 600;
      background: #15803d;
      color: #fff;
      border: none;
      border-radius: 7px;
      padding: 10px 18px;
      cursor: pointer;
    }
    .btn-approve:hover { background: #166534; }

    .btn-reject {
      font-family: inherit;
      font-size: 13.5px;
      font-weight: 500;
      background: var(--surface);
      color: var(--red-text);
      border: 1px solid var(--red-border);
      border-radius: 7px;
      padding: 10px 14px;
      cursor: pointer;
    }
    .btn-reject:hover { background: var(--red-bg); }

    .confirmed-callout {
      display: none;
      margin-top: 14px;
      padding: 13px 16px;
      border-radius: 8px;
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      border-left: 4px solid #16a34a;
      color: var(--green-text);
      font-size: 13.5px;
    }
    .confirmed-callout.show { display: block; }
    .map-confirmed-bar {
      display: none;
      margin-bottom: 12px;
      padding: 10px 14px;
      border-radius: 8px;
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      color: var(--green-text);
      font-size: 13px;
      font-weight: 600;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
    }
    .map-confirmed-bar.show { display: flex; }
    .result-banner {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 8px;
      font-size: 13.5px;
      font-weight: 500;
      background: var(--green-bg);
      color: var(--green-text);
      border: 1px solid var(--green-border);
    }

    .ledger-card { margin-top: 24px; }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
    }
    th {
      text-align: left;
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
    }
    td {
      padding: 13px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    tr:last-child td { border-bottom: none; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
    .mal-cell { font-family: 'Noto Sans Malayalam', sans-serif; max-width: 460px; }

    .ledger-empty {
      text-align: center;
      padding: 36px 16px;
      color: var(--text-muted);
    }
    .ledger-empty-icon {
      font-size: 22px;
      margin-bottom: 6px;
      opacity: 0.7;
    }

    /* Tactical Map & Floating Legend */
    .map-shell {
      position: relative;
      border-radius: 8px;
      overflow: hidden;
      border: 1px solid var(--border);
    }
    #tacticalMap {
      height: calc(100vh - 220px);
      min-height: 480px;
      width: 100%;
      z-index: 1;
    }
    .leaflet-tile-pane { filter: var(--map-filter); }
    .leaflet-control-zoom a {
      background-color: var(--zoom-bg) !important;
      color: var(--zoom-text) !important;
      border-color: var(--zoom-border) !important;
    }
    .leaflet-control-zoom a:hover {
      background-color: var(--surface-alt) !important;
    }

    .map-legend {
      position: absolute;
      bottom: 16px;
      left: 16px;
      z-index: 10;
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      padding: 8px 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      font-weight: 500;
      color: var(--text-secondary);
      box-shadow: var(--shadow);
      opacity: 0.95;
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .legend-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      display: inline-block;
    }
  </style>
</head>
<body>
  <div id="alertToast" class="alert-toast" role="alert">
    <div class="alert-toast-left">
      <span class="pulse-badge">New Citizen Alert</span>
      <span id="alertToastMsg">Incoming distress report triaged and awaiting District Collector sign-off.</span>
    </div>
    <div class="alert-toast-actions">
      <button type="button" class="toast-cta" onclick="openCollectorDesk()">Open Collector Desk &rarr;</button>
      <button type="button" class="toast-close" onclick="dismissToast()">Dismiss</button>
    </div>
  </div>

  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">SDMA</div>
      <div>
        <h1>Kerala State Emergency Operations</h1>
        <p>Citizen Report Verification &amp; District Collector Desk</p>
      </div>
    </div>

    <nav class="nav-tabs" aria-label="Primary Views">
      <button type="button" id="tab-intake" class="nav-tab active" onclick="switchView('intake')">Citizen Intake</button>
      <button type="button" id="tab-collector" class="nav-tab" onclick="switchView('collector')">
        Collector Desk <span id="collectorBadge" class="nav-count">1</span>
      </button>
      <button type="button" id="tab-maps" class="nav-tab" onclick="switchView('maps')">Maps</button>
    </nav>

    <div class="topbar-right">
      <span class="status-pill"><span class="dot"></span> Telegram Active</span>
      <button type="button" id="themeToggleBtn" class="theme-btn" onclick="toggleTheme()">🌙 Dark</button>
      <a class="link-btn" href="/docs" target="_blank">API</a>
    </div>
  </header>

  <main class="container">
    <div id="view-intake" class="view-panel active">
      <div class="intake-wrapper">
        <section class="card">
          <div class="card-header">
            <span class="card-title">Citizen Emergency Report</span>
            <span class="step-label">Field Intake</span>
          </div>

          <div class="form-row">
            <div>
              <label for="threadId">Incident ID</label>
              <input type="text" id="threadId" value="WAYANAD-4902" />
            </div>
            <div>
              <label for="districtSelect">District</label>
              <select id="districtSelect" onchange="updateIncidentId()">
                <option value="Wayanad">Wayanad</option>
                <option value="Idukki">Idukki</option>
                <option value="Kollam">Kollam</option>
                <option value="Alappuzha">Alappuzha</option>
                <option value="Ernakulam">Ernakulam</option>
                <option value="Kozhikode">Kozhikode</option>
                <option value="Thrissur">Thrissur</option>
                <option value="Malappuram">Malappuram</option>
                <option value="Palakkad">Palakkad</option>
                <option value="Kannur">Kannur</option>
                <option value="Kasaragod">Kasaragod</option>
                <option value="Kottayam">Kottayam</option>
                <option value="Pathanamthitta">Pathanamthitta</option>
                <option value="Thiruvananthapuram">Thiruvananthapuram</option>
              </select>
            </div>
          </div>

          <div>
            <div class="label-bar">
              <label for="rawReport">Field Message</label>
              <span class="lang-pill">Malayalam &bull; Manglish &bull; English</span>
            </div>
            <textarea id="rawReport" oninput="updateCharCount()">Meppadiyil mazha thudarnnu peyyunnu, kunnu idiyan chance und, veedukalil vellam keri</textarea>
            <div class="char-counter" id="charCounter">83 characters</div>
          </div>

          <input type="file" id="photoInput" accept="image/*" style="display:none;" onchange="handlePhotoSelect(event)" />
          <div id="uploadDropzone" class="upload-box" onclick="document.getElementById('photoInput').click()">
            <div class="upload-icon">📷</div>
            <div class="upload-info">
              <strong>Upload Ground Photo (Optional)</strong>
              <small>Click to attach a photo of flooding, landslide, fallen tree, or road blockage (JPG, PNG)</small>
            </div>
          </div>
          <div id="photoPreviewWrap" class="photo-preview-wrap">
            <div class="photo-preview-left">
              <img id="photoThumb" class="photo-thumb" alt="Selected ground photo" />
              <div style="font-size:13px; color:var(--text);">
                <strong id="photoName">photo.jpg</strong>
                <div id="photoMeta" style="font-size:12px; color:var(--text-muted);">Photo attached to report</div>
              </div>
            </div>
            <button type="button" id="clearPhotoBtn" class="preset-btn" onclick="clearPhoto()">Remove</button>
          </div>

          <div class="presets">
            <label>Sample Reports</label>
            <div class="preset-list">
              <button type="button" class="preset-btn selected" onclick="loadPreset(this, 'Wayanad', 'Meppadiyil mazha thudarnnu peyyunnu, kunnu idiyan chance und, veedukalil vellam keri')">Wayanad &bull; Landslide</button>
              <button type="button" class="preset-btn" onclick="loadPreset(this, 'Kollam', 'Kadakkal townil shaktamaya mazha, thodu karakavinju roadil vellam keri')">Kollam &bull; Flood</button>
              <button type="button" class="preset-btn" onclick="loadPreset(this, 'Idukki', 'Munnar gap roadil mannu idinju gathagatham thadasapettu')">Idukki &bull; Slope</button>
              <button type="button" class="preset-btn" onclick="loadPreset(this, 'Alappuzha', 'Kuttanad padasekharathil madal veenu veedukalil vellam kayarunnu')">Alappuzha &bull; Waterlogging</button>
            </div>
          </div>

          <button id="analyzeBtn" class="btn-primary" onclick="runTriage()">Send Emergency Alert &amp; Verify Telemetry</button>
        </section>
      </div>
    </div>

    <div id="view-collector" class="view-panel">
      <section class="card">
        <div class="card-header">
          <span class="card-title">District Collector Decision Briefing</span>
          <span class="step-label">Human-in-the-Loop Authorization</span>
        </div>

        <div id="emptyState" class="empty-state">
          <h3>No active incident briefing</h3>
          <p>Submit a field report from Citizen Intake to cross-check live IMD rainfall telemetry, crowd reports, and KSDMA Orange Book protocols.</p>
          <button type="button" class="preset-btn" onclick="switchView('intake')">&larr; Go to Citizen Intake</button>
        </div>

        <div id="briefingContent" style="display:none;">
          <div class="briefing-top">
            <div>
              <div class="location-heading" id="locHeading">—</div>
              <div class="hazard-sub" id="hazardSub">—</div>
            </div>
            <div class="badges" id="badgeGroup"></div>
          </div>

          <div class="metrics">
            <div class="metric-box metric-rain">
              <div class="metric-label">24h Rain</div>
              <div class="metric-val" id="mRain">—</div>
            </div>
            <div class="metric-box metric-topsoil">
              <div class="metric-label">Topsoil (0–7cm)</div>
              <div class="metric-val" id="mTopSoil">—</div>
            </div>
            <div class="metric-box metric-deepsoil">
              <div class="metric-label">Deep Soil</div>
              <div class="metric-val" id="mDeepSoil">—</div>
            </div>
            <div class="metric-box metric-reports">
              <div class="metric-label">3h Reports</div>
              <div class="metric-val" id="mReports">—</div>
            </div>
          </div>

          <div id="visualEvidenceCard" class="visual-card">
            <img id="collectorPhotoImg" alt="Citizen field evidence" />
            <div>
              <div class="section-title" style="margin-bottom:3px;">AI Visual Field Verification</div>
              <div id="visualEvidenceText" style="font-size:13.5px; color:var(--text);">—</div>
            </div>
          </div>

          <div class="section">
            <div class="section-title">Situation Summary</div>
            <div class="section-body" id="summaryText">—</div>
          </div>

          <div class="section">
            <div class="section-title">Recommended Collector Action (KSDMA Orange Book)</div>
            <div class="section-body" id="actionPlanText">—</div>
          </div>

          <div class="section">
            <div class="section-title">Public Malayalam Alert Draft</div>
            <div class="malayalam-box" id="malayalamText">—</div>
          </div>

          <details>
            <summary>View IMD Weather &amp; Crowd Corroboration Log</summary>
            <div class="raw-log" id="telemetryLog">—</div>
          </details>

          <div class="auth-panel" id="authPanel">
            <label for="collectorPin">Collector Authorization PIN</label>
            <div class="auth-controls">
              <input type="password" id="collectorPin" placeholder="Enter COLLECTOR_PIN" />
              <button class="btn-approve" id="approveBtn" onclick="submitDecision('yes')">Approve &amp; Send Telegram Alert</button>
              <button class="btn-reject" id="rejectBtn" onclick="submitDecision('no')">Hold / Reject</button>
              <button type="button" class="link-btn" onclick="switchView('maps')">View on Map &rarr;</button>
            </div>
            <div id="confirmedCallout" class="confirmed-callout"></div>
            <div id="dispatchBanner" class="result-banner" style="display:none;"></div>
          </div>
        </div>
      </section>

      <section class="card ledger-card">
        <div class="card-header">
          <span class="card-title">Official Broadcast Ledger</span>
          <span class="step-label" id="ledgerCount">0 Records</span>
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Dispatch ID</th>
                <th>District &amp; Panchayat</th>
                <th>Severity</th>
                <th>Malayalam Broadcast</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody id="ledgerBody">
              <tr>
                <td colspan="5">
                  <div class="ledger-empty">
                    <div class="ledger-empty-icon">📋</div>
                    <div>Loading dispatch records...</div>
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <div id="view-maps" class="view-panel">
      <section class="card">
        <div class="card-header">
          <span class="card-title">Live KSDMA Tactical Map &amp; Relief Camp Locator</span>
          <span class="step-label">Geospatial Operations</span>
        </div>
        <div id="mapConfirmedBar" class="map-confirmed-bar"><span id="mapConfirmedText"></span><span id="mapCampNote" style="font-weight:500;font-size:12px;"></span></div>
        <div class="map-shell">
          <div id="tacticalMap"></div>
          <div class="map-legend">
            <span class="legend-item"><span class="legend-dot" style="background:#f97316;"></span> Pending Incident</span>
            <span class="legend-item"><span class="legend-dot" style="background:#16a34a;"></span> Approved / Medical</span>
            <span class="legend-item"><span class="legend-dot" style="background:#9333ea;"></span> Nearest KSDMA Camps</span>
            <span class="legend-item"><span class="legend-dot" style="background:#0284c7;"></span> Relief Facility / IMD Rain</span>
          </div>
        </div>
      </section>
    </div>
  </main>

  <script>
    let tacticalMap = null;
    let mapLayers = null;

    function applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
      localStorage.setItem('ksdma_theme', theme);
      const btn = document.getElementById('themeToggleBtn');
      if (btn) {
        btn.textContent = theme === 'dark' ? '☀️ Light' : '🌙 Dark';
      }
    }

    function toggleTheme() {
      const current = document.documentElement.getAttribute('data-theme') || 'light';
      applyTheme(current === 'dark' ? 'light' : 'dark');
    }

    applyTheme(localStorage.getItem('ksdma_theme') || 'light');

    function updateCharCount() {
      const len = (document.getElementById('rawReport').value || '').length;
      document.getElementById('charCounter').textContent = `${len} character${len === 1 ? '' : 's'}`;
    }

    function formatVerdict(rawVerdict) {
      if (!rawVerdict) return 'Pending Review';
      return rawVerdict
        .toLowerCase()
        .split('_')
        .map(w => w.charAt(0).toUpperCase() + w.slice(1))
        .join(' ');
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function renderFormattedActionPlan(rawText) {
      let text = (rawText || '—').trim();
      // Remove leading preamble like "District Collector, Idukki:" before numbered steps
      text = text.replace(/^District Collector[^:\n]*:\s*/i, '');
      // Split by newlines, bullet symbols, or inline numbered markers like "1) ", "2) ", "1. "
      const lines = text
        .split(/\n+|(?=\s*[•\-\*]\s+)|(?=\s*\b\d+[\)\.]\s+)/)
        .map(l => l.replace(/^[•\-\*]+\s*/, '').replace(/^\d+[\)\.]\s*/, '').trim())
        .filter(Boolean);

      const items = (lines.length > 1 ? lines : text.split(/(?<=\.)\s+(?=[A-Z])/).filter(Boolean))
        .map(line => {
          const safe = escapeHtml(line).replace(/\[Page\s*(\d+)\]/gi, '<span class="sop-cite">Page $1</span>');
          return `<li>${safe}</li>`;
        })
        .join('');

      return `<ul class="action-bullets">${items}</ul>`;
    }

    function switchView(viewName) {
      ['intake', 'collector', 'maps'].forEach(v => {
        document.getElementById(`view-${v}`).classList.toggle('active', v === viewName);
        document.getElementById(`tab-${v}`).classList.toggle('active', v === viewName);
      });

      if (viewName === 'maps') {
        initTacticalMap();
        setTimeout(() => {
          if (tacticalMap) tacticalMap.invalidateSize();
          const curLat = window._lastIncidentLat || 10.35;
          const curLon = window._lastIncidentLon || 76.45;
          refreshTacticalMap(curLat, curLon, window._lastIncidentLat ? 12 : 7);
        }, 80);
      } else if (viewName === 'collector') {
        loadDispatches();
      }
    }

    function openCollectorDesk() {
      dismissToast();
      switchView('collector');
      const pinInput = document.getElementById('collectorPin');
      if (pinInput) pinInput.focus();
    }

    function showTopAlert(text) {
      document.getElementById('alertToastMsg').textContent = text;
      document.getElementById('alertToast').classList.add('show');
      document.body.classList.add('has-toast');
      const badge = document.getElementById('collectorBadge');
      badge.textContent = '1';
      badge.classList.add('has-items');
    }

    function dismissToast() {
      document.getElementById('alertToast').classList.remove('show');
      document.body.classList.remove('has-toast');
    }

    function initTacticalMap() {
      if (tacticalMap || typeof L === 'undefined') return;
      const el = document.getElementById('tacticalMap');
      if (!el) return;
      tacticalMap = L.map('tacticalMap').setView([10.35, 76.45], 7);
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors',
        maxZoom: 18
      }).addTo(tacticalMap);
      mapLayers = L.layerGroup().addTo(tacticalMap);
    }

    async function refreshTacticalMap(focusLat = 10.35, focusLon = 76.45, zoomLevel = 7) {
      initTacticalMap();
      if (!tacticalMap || !mapLayers) return;
      try {
        const res = await fetch(`/tactical-map-data?lat=${focusLat}&lon=${focusLon}`);
        const data = await res.json();
        mapLayers.clearLayers();

        const heatPts = (data.rainfall_heat || []).map(p => [p[0], p[1], p[2]]);
        if (heatPts.length && typeof L.heatLayer === 'function') {
          L.heatLayer(heatPts, { radius: 42, blur: 28, maxZoom: 10 }).addTo(mapLayers);
        }

        (data.approved_camps || []).forEach(c => {
          const capText = c.capacity ? ` &bull; Capacity: ${c.capacity}` : '';
          L.circleMarker([c.lat, c.lon], {
            radius: 9, color: '#ffffff', weight: 2.5, fillColor: '#9333ea', fillOpacity: 0.96
          }).bindPopup(
            `<strong>⛺ Official KSDMA Camp #${c.rank}</strong><br>` +
            `<b>${c.name}</b>${c.pincode ? ' (PIN: ' + c.pincode + ')' : ''}<br>` +
            `Distance from ${c.incident_place}: <b>${c.distance_km} km</b>${capText}`
          ).addTo(mapLayers);
        });

        (data.facilities || []).forEach(f => {
          const isHosp = f.type === 'hospital';
          const color = isHosp ? '#16a34a' : '#0284c7';
          const tag = isHosp ? 'Medical / CHC / PHC' : 'Designated Relief Camp';
          L.circleMarker([f.lat, f.lon], {
            radius: 6, color: '#fff', weight: 1.5, fillColor: color, fillOpacity: 0.9
          }).bindPopup(`<strong>${f.name}</strong><br>${tag}${f.pincode ? ' &bull; PIN: ' + f.pincode : ''}`).addTo(mapLayers);
        });

        let latestConfirmed = window._confirmedIncident || null;
        (data.incidents || []).forEach(inc => {
          const st = (inc.status || 'PENDING').toUpperCase();
          const c = st === 'APPROVED' ? '#16a34a' : (st === 'REJECTED' ? '#64748b' : '#f97316');
          const confirmedHaz = (latestConfirmed && st === 'APPROVED') ? latestConfirmed.hazard : inc.hazard;
          const label = st === 'APPROVED'
            ? `CONFIRMED: ${confirmedHaz.toUpperCase()}`
            : (st === 'REJECTED' ? 'REJECTED / HELD' : 'PENDING REVIEW');
          if (st === 'APPROVED' && !latestConfirmed) {
            const severe = /flood|landslide|mudslide|waterlogging|cyclone|surge|collapse/i.test(confirmedHaz) && !/tree|branch/i.test(confirmedHaz);
            latestConfirmed = { place: `${inc.place}, ${inc.district}`, hazard: confirmedHaz, needsCamps: severe };
          }
          L.circleMarker([inc.lat, inc.lon], {
            radius: 10, color: '#fff', weight: 2.5, fillColor: c, fillOpacity: 0.95
          }).bindPopup(
            `<strong>${inc.place}, ${inc.district}</strong><br>` +
            (st === 'APPROVED'
              ? `Confirmed Incident: <b style="color:#16a34a">${confirmedHaz}</b>`
              : `Reported Hazard: ${inc.hazard}<br>Status: <b style="color:${c}">${label}</b>`)
          ).addTo(mapLayers);
        });

        const mapBar = document.getElementById('mapConfirmedBar');
        if (latestConfirmed && mapBar) {
          document.getElementById('mapConfirmedText').textContent =
            `✅ Confirmed at ${latestConfirmed.place}: ${latestConfirmed.hazard}`;
          document.getElementById('mapCampNote').textContent = latestConfirmed.needsCamps
            ? '⛺ Relief camps displayed (evacuation-grade hazard)'
            : 'ℹ️ Relief camps hidden (non-evacuation incident)';
          mapBar.classList.add('show');
        }

        if (zoomLevel > 7) {
          tacticalMap.flyTo([focusLat, focusLon], zoomLevel, { duration: 1.0 });
        }
      } catch (e) {
        console.error('Map refresh failed:', e);
      }
    }

    function updateIncidentId() {
      const dist = document.getElementById('districtSelect').value.toUpperCase();
      const num = Math.floor(1000 + Math.random() * 9000);
      document.getElementById('threadId').value = `${dist}-${num}`;
    }

    function loadPreset(btnEl, district, text) {
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('selected'));
      if (btnEl) btnEl.classList.add('selected');
      document.getElementById('districtSelect').value = district;
      document.getElementById('rawReport').value = text;
      updateCharCount();
      updateIncidentId();
    }

    window._selectedImageBase64 = "";

    function handlePhotoSelect(event) {
      const file = event.target.files && event.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = function(e) {
        const img = new Image();
        img.onload = function() {
          const maxDim = 768;
          let w = img.width, h = img.height;
          if (w > maxDim || h > maxDim) {
            if (w > h) { h = Math.round(h * maxDim / w); w = maxDim; }
            else { w = Math.round(w * maxDim / h); h = maxDim; }
          }
          const canvas = document.createElement('canvas');
          canvas.width = w;
          canvas.height = h;
          canvas.getContext('2d').drawImage(img, 0, 0, w, h);
          const compressed = canvas.toDataURL('image/jpeg', 0.78);
          window._selectedImageBase64 = compressed;
          document.getElementById('photoThumb').src = compressed;
          document.getElementById('photoName').textContent = file.name;
          document.getElementById('photoMeta').textContent = `Attached (${Math.round(compressed.length / 1024)} KB) • Ready to send`;
          document.getElementById('photoPreviewWrap').classList.add('show');
          document.getElementById('uploadDropzone').style.display = 'none';
        };
        img.src = e.target.result;
      };
      reader.readAsDataURL(file);
    }

    function clearPhoto() {
      window._selectedImageBase64 = "";
      document.getElementById('photoInput').value = "";
      document.getElementById('photoPreviewWrap').classList.remove('show');
      document.getElementById('uploadDropzone').style.display = 'flex';
    }

    async function runTriage() {
      const btn = document.getElementById('analyzeBtn');
      const threadId = document.getElementById('threadId').value.trim();
      const rawReport = document.getElementById('rawReport').value.trim();
      if (!rawReport) return;

      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span> Analyzing report &amp; checking telemetry...';
      document.getElementById('dispatchBanner').style.display = 'none';
      document.getElementById('confirmedCallout').classList.remove('show');

      try {
        const res = await fetch('/coordinate-response', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ thread_id: threadId, raw_report: rawReport, image_base64: window._selectedImageBase64 || "" })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Request failed');

        const parsed = data.parsed_incident || {};
        const weather = data.live_weather || data.weather_data || '';
        const crowd = data.corroboration_data || '';

        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('briefingContent').style.display = 'block';

        const placeLabel = parsed.panchayat_or_location || parsed.panchayat || 'Local';
        const distLabel = parsed.district || 'Kerala';
        const hazLabel = parsed.hazard_type || 'Weather Alert';
        const sev = (parsed.urgency || parsed.severity || 'MODERATE').toUpperCase();

        document.getElementById('locHeading').textContent = `${placeLabel}, ${distLabel}`;
        document.getElementById('hazardSub').textContent = `Detected Hazard: ${hazLabel}`;

        const badgeClass = sev.includes('RED') || sev.includes('HIGH') || sev.includes('CRITICAL') ? 'badge-red' : 'badge-amber';
        document.getElementById('badgeGroup').innerHTML = `
          <span class="badge">${formatVerdict(data.credibility_verdict)}</span>
          <span class="badge ${badgeClass}">${sev}</span>
        `;

        const rainMatch = weather.match(/Past 24h Cumulative Rain:\s*([\d.]+)\s*mm/i);
        const topMatch = weather.match(/Top \(0-7cm\)\s*=\s*([\d.]+)/i);
        const deepMatch = weather.match(/Deep \(7-28cm\)\s*=\s*([\d.]+)/i);
        const countMatch = crowd.match(/Past 3h Count:\s*(\d+)/i);

        document.getElementById('mRain').textContent = rainMatch ? `${rainMatch[1]} mm` : '0.0 mm';
        document.getElementById('mTopSoil').textContent = topMatch ? `${topMatch[1]} m³` : '—';
        document.getElementById('mDeepSoil').textContent = deepMatch ? `${deepMatch[1]} m³` : '—';
        document.getElementById('mReports').textContent = countMatch ? `${countMatch[1]}` : '1';

        document.getElementById('summaryText').textContent = parsed.english_summary || rawReport;
        const visCard = document.getElementById('visualEvidenceCard');
        if (window._selectedImageBase64 && data.image_analysis && data.image_analysis !== 'NO_IMAGE_ATTACHED') {
          document.getElementById('collectorPhotoImg').src = window._selectedImageBase64;
          document.getElementById('visualEvidenceText').textContent = data.image_analysis;
          visCard.classList.add('show');
        } else {
          visCard.classList.remove('show');
        }
        document.getElementById('actionPlanText').innerHTML = renderFormattedActionPlan(data.ksdma_action_plan || data.action_plan);
        document.getElementById('malayalamText').textContent = data.malayalam_alert_draft || data.malayalam_alert || '—';
        document.getElementById('telemetryLog').textContent = `${weather}\n\n${crowd}`;

        if (parsed.lat && parsed.lon) {
          window._lastIncidentLat = parsed.lat;
          window._lastIncidentLon = parsed.lon;
        }

        showTopAlert(`[${sev}] ${hazLabel} reported at ${placeLabel}, ${distLabel} — Awaiting Collector PIN sign-off.`);
      } catch (err) {
        alert(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Send Emergency Alert & Verify Telemetry';
      }
    }

    async function submitDecision(decision) {
      const threadId = document.getElementById('threadId').value.trim();
      const pin = document.getElementById('collectorPin').value.trim();
      const approveBtn = document.getElementById('approveBtn');
      const rejectBtn = document.getElementById('rejectBtn');
      const banner = document.getElementById('dispatchBanner');

      if (decision === 'yes' && !pin) {
        banner.style.display = 'block';
        banner.style.background = 'var(--red-bg)';
        banner.style.color = 'var(--red-text)';
        banner.style.borderColor = 'var(--red-border)';
        banner.textContent = 'Please enter the Collector Authorization PIN first.';
        return;
      }

      approveBtn.disabled = true;
      rejectBtn.disabled = true;
      banner.style.display = 'block';
      banner.style.background = 'var(--surface-alt)';
      banner.style.color = 'var(--text-secondary)';
      banner.style.borderColor = 'var(--border-strong)';
      banner.textContent = decision === 'yes' ? 'Authorizing & broadcasting to Telegram...' : 'Recording hold/rejection...';

      try {
        const res = await fetch('/approve-dispatch', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Collector-Pin': pin
          },
          body: JSON.stringify({ thread_id: threadId, approve: decision })
        });
        const data = await res.json();
        if (!res.ok) {
          const msg = Array.isArray(data.detail)
            ? data.detail.map(e => `${e.loc.join('.')}: ${e.msg}`).join(' | ')
            : (data.detail || 'Authorization failed');
          throw new Error(msg);
        }

        const placeStr = document.getElementById('locHeading').textContent || 'Reported Location';
        const hazStr = data.confirmed_hazard || (document.getElementById('hazardSub').textContent || '').replace('Detected Hazard:', '').trim() || 'Incident';
        const isSevereEvac = /flood|landslide|mudslide|waterlogging|cyclone|surge|collapse/i.test(hazStr) && !/tree|branch/i.test(hazStr);

        if (decision === 'yes') {
          window._confirmedIncident = { place: placeStr, hazard: hazStr, needsCamps: isSevereEvac };
          const callout = document.getElementById('confirmedCallout');
          callout.innerHTML = `<strong>✅ Collector Confirmed:</strong> <b>${escapeHtml(placeStr)}</b> has an active <b>${escapeHtml(hazStr)}</b>.` +
            (isSevereEvac ? ' Nearest KSDMA relief camps are now highlighted on the Tactical Map.' : ' Localized road/clearance incident — relief camps hidden.');
          callout.classList.add('show');
        }

        banner.style.background = 'var(--green-bg)';
        banner.style.color = 'var(--green-text)';
        banner.style.borderColor = 'var(--green-border)';
        banner.textContent = data.dispatch_status || data.dispatch_receipt || data.status || 'Broadcast Confirmed';
        document.getElementById('collectorBadge').classList.remove('has-items');
        dismissToast();
        loadDispatches();
      } catch (err) {
        banner.style.background = 'var(--red-bg)';
        banner.style.color = 'var(--red-text)';
        banner.style.borderColor = 'var(--red-border)';
        banner.textContent = 'Error: ' + err.message;
      } finally {
        approveBtn.disabled = false;
        rejectBtn.disabled = false;
      }
    }

    async function loadDispatches() {
      try {
        const res = await fetch('/dispatches');
        const payload = await res.json();
        const rows = Array.isArray(payload)
          ? payload
          : (payload.dispatches || payload.records || payload.items || []);
        const tbody = document.getElementById('ledgerBody');
        document.getElementById('ledgerCount').textContent = `${rows.length} Record${rows.length === 1 ? '' : 's'}`;

        if (!rows.length) {
          tbody.innerHTML = `
            <tr>
              <td colspan="5">
                <div class="ledger-empty">
                  <div class="ledger-empty-icon">📋</div>
                  <div>No official broadcasts dispatched yet. Approved alerts will appear here.</div>
                </div>
              </td>
            </tr>`;
          return;
        }

        tbody.innerHTML = rows.map(r => {
          const sev = (r.alert_level || r.severity || '').toUpperCase();
          const sevClass = sev.includes('RED') || sev.includes('HIGH') || sev.includes('CRITICAL') ? 'badge-red' : 'badge-amber';
          const ok = (r.status || '').includes('SENT') || (r.status || '').includes('CONFIRMED');
          return `
            <tr>
              <td class="mono">${r.dispatch_id}</td>
              <td><strong>${r.district}</strong> <span style="color:var(--text-muted);">(${r.panchayat})</span></td>
              <td><span class="badge ${sevClass}">${sev}</span></td>
              <td class="mal-cell">${r.malayalam_msg || r.malayalam_alert || ''}</td>
              <td><span class="badge ${ok ? 'badge-green' : ''}">${r.status}</span></td>
            </tr>
          `;
        }).join('');
      } catch (e) {
        console.error(e);
      }
    }

    loadDispatches();
  </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def collector_dashboard():
    return DASHBOARD_HTML
