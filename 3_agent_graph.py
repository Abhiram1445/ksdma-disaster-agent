import os
import json
import re
import asyncio
import importlib.util
from typing import TypedDict, Literal
import requests
from pydantic import BaseModel, Field
from groq import Groq
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODAL_PARSER_URL = os.environ.get("MODAL_PARSER_URL", "https://abhiram1445--parse.us-east.modal.run").strip()

_mcp_spec = importlib.util.spec_from_file_location("ksdma_mcp_tools", os.path.join(BASE_DIR, "2_mcp_server.py"))
_mcp_mod = importlib.util.module_from_spec(_mcp_spec)
_mcp_spec.loader.exec_module(_mcp_mod)

MANGLISH_NOISE_WORDS = {
    "nalla", "mazha", "maza", "ond", "und", "veedukalil", "vellam", "keri",
    "thudarnnu", "peyyunnu", "kunnu", "idiyan", "chance", "road", "block",
    "maram", "veenu", "tadassam", "thadassam", "aayi", "kombu", "odinju",
}

DISTRICT_MALAYALAM = {
    "Thiruvananthapuram": "തിരുവനന്തപുരം",
    "Kollam": "കൊല്ലം",
    "Pathanamthitta": "പത്തനംതിട്ട",
    "Alappuzha": "ആലപ്പുഴ",
    "Kottayam": "കോട്ടയം",
    "Idukki": "ഇടുക്കി",
    "Ernakulam": "എറണാകുളം",
    "Thrissur": "തൃശ്ശൂർ",
    "Palakkad": "പാലക്കാട്",
    "Malappuram": "മലപ്പുറം",
    "Kozhikode": "കോഴിക്കോട്",
    "Wayanad": "വയനാട്",
    "Kannur": "കണ്ണൂർ",
    "Kasaragod": "കാസർഗോഡ്",
}

MANGLISH_HAZARD_GLOSSARY = [
    (("urulpottal", "urulpott"), "Landslide / Debris Flow", "landslide / debris flow"),
    (("mannidichil", "mannu idinju", "mannidinju"), "Landslide / Mudslide", "mudslide / earth collapse"),
    (("kunnidichil", "kunnu idiyan", "kunnu idinju"), "Landslide / Hill Collapse", "hill slope collapse"),
    (("kallu urundu", "kallurundu"), "Rockfall", "rocks rolling down onto road"),
    (("cheril",), "Mud / Slush Hazard", "heavy mud and slush accumulation"),
    (("maram kadapuzhi",), "Uprooted Tree / Road Blockage", "uprooted tree blocking the road"),
    (("maram veenu", "maram"), "Fallen Tree / Road Blockage", "tree fallen across the road"),
    (("kombu odinju", "kombu veenu", "kombu"), "Fallen Branch / Road Blockage", "snapped tree branch blocking the road"),
    (("post odinju", "kambi potti"), "Downed Electric Pole / Live Wire", "snapped electric pole / broken power line"),
    (("kodunkattu", "kattu adichu"), "Storm / Strong Gale", "severe storm winds"),
    (("malamvellappokkam",), "Flash Flood", "sudden flash flood"),
    (("ozhukkil pettu",), "Swept in Water Current", "person or vehicle caught in strong water current"),
    (("mungi",), "Submergence / Drowning Risk", "area or vehicle submerged in deep water"),
    (("karayidinju",), "Riverbank Collapse / Erosion", "riverbank collapse and erosion"),
    (("vellappokkam", "vellapokkam"), "Flood", "active flooding"),
    (("vellam kayari", "vellam keri"), "Flood / House Inundation", "floodwater entering homes and roads"),
    (("vellam pongi",), "Rising Water Level", "rapidly rising river or stream water level"),
    (("ozhukku",), "Strong Water Current", "dangerous water current"),
    (("chuzhi",), "Whirlpool / Water Hazard", "dangerous whirlpool"),
    (("kallamazha",), "Torrential Downpour", "torrential rain downpour"),
]


def _enrich_manglish_incident(raw_report: str, incident: dict) -> dict:
    txt = (raw_report or "").lower()
    matched_hazards, matched_phrases = [], []

    for keywords, haz_label, eng_phrase in MANGLISH_HAZARD_GLOSSARY:
        if any(k in txt for k in keywords):
            if haz_label not in matched_hazards:
                matched_hazards.append(haz_label)
            if eng_phrase not in matched_phrases:
                matched_phrases.append(eng_phrase)

    has_tadassam = any(w in txt for w in ("tadassam", "thadassam", "thadasapettu", "gathagatham", "block"))
    has_mazha = any(w in txt for w in ("mazha", "rain"))

    if matched_hazards:
        primary_haz = matched_hazards[0]
        if has_tadassam and "Blockage" not in primary_haz and "Landslide" not in primary_haz:
            primary_haz = f"{primary_haz} & Road Blockage"
        incident["hazard_type"] = primary_haz
    elif has_tadassam:
        incident["hazard_type"] = "Road Blockage"
    elif has_mazha:
        incident["hazard_type"] = "Heavy Rainfall"

    if has_tadassam and "traffic obstruction" not in matched_phrases:
        matched_phrases.append("traffic obstruction")
    if has_mazha and not matched_phrases:
        matched_phrases.append("continuous rainfall")

    loc = incident.get("panchayat_or_location") or incident.get("district") or "reported area"
    if matched_phrases:
        incident["english_summary"] = f"Field report from {loc}: " + ", ".join(matched_phrases).capitalize() + "."
    else:
        eng_sum = re.sub(r"\s*\(district outside primary schema\)\.?", "", str(incident.get("english_summary", ""))).strip()
        incident["english_summary"] = eng_sum or f"Field report from {loc}: {raw_report}"

    return incident


def _fix_malayalam_names(text: str) -> str:
    if not text:
        return text
    fixes = {
        "ഐദുക്കി": "ഇടുക്കി",
        "ഇദുക്കി": "ഇടുക്കി",
        "മുനാർ": "മൂന്നാർ",
        "മുന്നാർ": "മൂന്നാർ",
        "വയനാഡ്": "വയനാട്",
        "ആലപ്പുഴാ": "ആലപ്പുഴ",
        "തൃശൂർ": "തൃശ്ശൂർ",
        "ഭൂസ്ലൈഡ്": "മണ്ണിടിച്ചിൽ",
        "ലാൻഡ്സ്ലൈഡ്": "മണ്ണിടിച്ചിൽ",
    }
    for bad, good in fixes.items():
        text = text.replace(bad, good)
    return text


def resolve_kerala_geography(raw_report: str, llm_district: str, llm_location: str) -> tuple[str, str]:
    clean_loc_parts = [
        p.strip() for p in (llm_location or "").split(",")
        if p.strip() and not any(w in p.lower().split() for w in MANGLISH_NOISE_WORDS)
    ]
    cleaned_location = clean_loc_parts[0] if clean_loc_parts else (llm_location or "").strip()

    candidates = []
    if cleaned_location and cleaned_location.lower() not in {"unknown", "reported area", "unknown location", "local"}:
        candidates.append(cleaned_location)

    stop_tokens = MANGLISH_NOISE_WORDS | {
        "heavy", "rain", "flood", "water", "landslide", "house", "houses", "road",
        "bridge", "area", "urgent", "entered", "thudarnnu", "peyyunnu", "kayarunnu",
        "thadasapettu", "idiyan", "idinju", "veenu", "karakavinju", "shaktamaya",
        "gathagatham", "mannu", "thodu", "padasekharathil", "madal", "townil",
    }
    for tok in re.findall(r"[A-Za-z]{4,}", raw_report or ""):
        if tok.lower() not in stop_tokens and tok not in candidates:
            candidates.append(tok)

    dist_hint = llm_district if llm_district.lower() not in {"unknown", "kerala"} else ""
    for cand in candidates:
        geo = _mcp_mod.resolve_kerala_location(landmark=cand, district=dist_hint)
        if geo.get("source", "").startswith("LOCAL_GAZETTEER"):
            place = geo["matched_name"]
            dist = geo["district"] or llm_district.strip().title()
            pin = geo.get("pincode", "").strip()
            return dist, (f"{place} (PIN: {pin})" if pin else place)

    return llm_district.strip().title(), cleaned_location or "Reported Area"


def _parse_via_modal_or_groq(raw_report: str, system_prompt: str) -> dict:
    if MODAL_PARSER_URL:
        try:
            resp = requests.post(
                MODAL_PARSER_URL,
                json={"report_text": raw_report, "max_new_tokens": 220},
                timeout=65,
            )
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload.get("parsed"), dict):
                    return payload["parsed"]
                m = re.search(r"\{.*\}", payload.get("raw_output", ""), re.DOTALL)
                if m:
                    return json.loads(m.group(0))
        except Exception as e:
            print(f"⚠️ Modal parser fallback to Groq ({e})", flush=True)

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        client = Groq(api_key=groq_key)
        comp = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Citizen Report: {raw_report}"},
            ],
            temperature=0.0,
            max_tokens=220,
        )
        m = re.search(r"\{.*\}", comp.choices[0].message.content or "", re.DOTALL)
        if m:
            return json.loads(m.group(0))
    return {}


class ParsedIncidentSchema(BaseModel):
    district: str = Field(description="Kerala district name")
    panchayat_or_location: str = Field(description="Specific town, village, or panchayat mentioned")
    hazard_type: str = Field(description="Hazard category")
    urgency: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"] = Field(description="Severity urgency level")
    english_summary: str = Field(description="Concise English translation and summary")


class DisasterAgentState(TypedDict):
    thread_id: str
    raw_report: str
    image_base64: str
    image_analysis: str
    parsed_incident: dict
    weather_data: str
    corroboration_data: str
    credibility_verdict: str
    retrieved_sops: list[str]
    is_grounded: bool
    action_plan: str
    malayalam_alert: str
    dispatch_status: str
    confirmed_hazard: str


def _resolve_active_vision_model(client: Groq) -> list[str]:
    candidates = [
        "qwen/qwen3.8-27b",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.2-90b-vision-preview",
        "llama-3.2-11b-vision-preview",
    ]
    try:
        available = [m.id for m in client.models.list().data]
        avail_set = set(available)
        ordered = [m for m in candidates if m in avail_set]
        for m_id in sorted(available):
            low = m_id.lower()
            if any(k in low for k in ("vision", "vl", "qwen3.8", "maverick", "scout")) and m_id not in ordered:
                ordered.append(m_id)
        if ordered:
            return ordered
    except Exception:
        pass
    return candidates


def _analyze_hazard_image_sync(image_base64: str) -> str:
    if not image_base64 or not image_base64.startswith("data:image"):
        return "NO_IMAGE_ATTACHED"
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not groq_key:
        return "IMAGE_ATTACHED (Vision API key unavailable)"

    client = Groq(api_key=groq_key)
    vision_prompt = (
        "You are an objective, skeptical KSDMA visual damage assessor. Inspect ONLY what is physically visible in this image—do NOT assume or exaggerate hazards. "
        "Distinguish carefully between: 'Fallen Tree / Road Blockage' (uprooted tree/branches across road, even with minor root-ball soil), "
        "'Landslide / Mudslide' (large-scale earth/rock debris burying the road), 'Flooding / Waterlogging', 'Infrastructure Damage', or 'No Hazard Visible'. "
        "Respond ONLY with valid JSON: "
        '{"visual_hazard_detected": "...", "estimated_severity": "LOW|MODERATE|HIGH|CRITICAL|NONE", '
        '"is_genuine_field_photo": true, "visual_evidence_summary": "1 factual, unexaggerated sentence describing strictly what is visible in the photo"}.'
    )

    last_err = None
    for v_model in _resolve_active_vision_model(client):
        try:
            comp = client.chat.completions.create(
                model=v_model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": vision_prompt},
                        {"type": "image_url", "image_url": {"url": image_base64}},
                    ],
                }],
                temperature=0.0,
                max_tokens=260,
            )
            raw_v = re.sub(r"<think>.*?</think>", "", comp.choices[0].message.content or "", flags=re.DOTALL).strip()
            m = re.search(r"\{.*\}", raw_v, re.DOTALL)
            if m:
                vd = json.loads(m.group(0))
                sev = str(vd.get("estimated_severity", "MODERATE")).upper()
                haz = vd.get("visual_hazard_detected", "Unverified")
                gen = "GENUINE_FIELD_PHOTO" if vd.get("is_genuine_field_photo", True) else "UNVERIFIED_OR_SCREENSHOT"
                summ = vd.get("visual_evidence_summary", "")
                return f"VISUAL_VERIFICATION [{gen} | Severity: {sev}]: {haz} — {summ}"
            return f"VISUAL_VERIFICATION: {raw_v[:220]}"
        except Exception as ve:
            last_err = ve
            continue

    return f"IMAGE_ATTACHED_MANUAL_REVIEW (No vision model enabled on current Groq tier: {str(last_err)[:120]})"


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    return await asyncio.to_thread(getattr(_mcp_mod, tool_name), **arguments)


def parse_citizen_report(state: DisasterAgentState) -> dict:
    raw_report = state["raw_report"]
    system_prompt = (
        "You are a Kerala State Disaster Management Authority (KSDMA) emergency intake parser. "
        "Extract structured incident intelligence from citizen reports written in Manglish, Malayalam, or English. "
        "IMPORTANT: Manglish weather words like 'nalla mazha' (heavy rain), 'vellam keri' (water entered), and 'kunnu idiyan' (landslide risk) are hazard descriptions, NEVER place names. "
        "Respond ONLY with a valid JSON object matching these exact keys: "
        '{"district": "...", "panchayat_or_location": "...", "hazard_type": "...", '
        '"urgency": "LOW|MODERATE|HIGH|CRITICAL", "english_summary": "..."}.'
    )

    try:
        parsed_raw = _parse_via_modal_or_groq(raw_report, system_prompt)
    except Exception:
        parsed_raw = {}

    try:
        resolved_dist, resolved_loc = resolve_kerala_geography(
            raw_report,
            parsed_raw.get("district", "Kollam"),
            parsed_raw.get("panchayat_or_location", "Unknown Location"),
        )
        clean_summary = re.sub(
            r",?\s*Nalla Mazh?a", "", parsed_raw.get("english_summary", raw_report), flags=re.IGNORECASE
        ).strip()
        urg = str(parsed_raw.get("urgency", "HIGH")).upper()

        validated = ParsedIncidentSchema(
            district=resolved_dist,
            panchayat_or_location=resolved_loc,
            hazard_type=parsed_raw.get("hazard_type", "Flood"),
            urgency=urg if urg in {"LOW", "MODERATE", "HIGH", "CRITICAL"} else "HIGH",
            english_summary=clean_summary or raw_report,
        )
    except Exception:
        resolved_dist, resolved_loc = resolve_kerala_geography(raw_report, "Kerala", "Reported Area")
        validated = ParsedIncidentSchema(
            district=resolved_dist,
            panchayat_or_location=resolved_loc,
            hazard_type="Landslide / Flood",
            urgency="HIGH",
            english_summary=raw_report,
        )

    return {"parsed_incident": _enrich_manglish_incident(raw_report, validated.model_dump())}


async def gather_evidence_via_mcp(state: DisasterAgentState) -> dict:
    incident = state["parsed_incident"]
    district = incident.get("district", "Kollam")
    panchayat = incident.get("panchayat_or_location", "Unknown")
    clean_panch = re.sub(r"\s*\(PIN:\s*\d+\)", "", panchayat or "").strip()
    search_landmark = (
        clean_panch
        if clean_panch and clean_panch.lower() not in {"unknown", "unknown location", "local"}
        else state.get("raw_report", "")
    )

    print(f"⏱️ [1/4] Parsed incident: {incident}", flush=True)
    weather_report, visual_report = await asyncio.gather(
        call_mcp_tool("get_live_district_weather", {"district": district, "landmark": search_landmark}),
        asyncio.to_thread(_analyze_hazard_image_sync, state.get("image_base64", "")),
    )

    gm = re.search(
        r"GEO_META\|place=([^|]*)\|district=([^|]*)\|pin=([^|]*)\|lat=([^|]*)\|lon=([^|]*)\|",
        str(weather_report),
    )
    if gm:
        incident["lat"] = float(gm.group(4))
        incident["lon"] = float(gm.group(5))
        g_place, g_dist, g_pin = gm.group(1).strip(), gm.group(2).strip(), gm.group(3).strip()
        if g_dist and g_dist.lower() != "kerala":
            district = g_dist
            incident["district"] = g_dist
        if g_place:
            panchayat = f"{g_place} (PIN: {g_pin})" if g_pin else g_place
        elif g_pin and g_pin not in str(panchayat):
            panchayat = f"{panchayat} (PIN: {g_pin})"
        incident["panchayat_or_location"] = panchayat

    print("⏱️ [2/4] Weather resolved, logging corroboration...", flush=True)
    hazard = incident.get("hazard_type", "Flood")
    corroboration_report = await call_mcp_tool(
        "log_and_corroborate_report",
        {
            "district": district,
            "panchayat": panchayat,
            "hazard_type": hazard,
            "raw_report": state["raw_report"],
        },
    )

    updated_incident = dict(incident)
    if "HIGH_CONFIDENCE_CROWD_CLUSTER" in corroboration_report:
        if updated_incident["urgency"] in {"LOW", "MODERATE"}:
            updated_incident["urgency"] = "HIGH"
        elif updated_incident["urgency"] == "HIGH":
            updated_incident["urgency"] = "CRITICAL"
    elif "CORROBORATED_BY_SECOND_WITNESS" in corroboration_report and updated_incident["urgency"] == "LOW":
        updated_incident["urgency"] = "MODERATE"

    print("⏱️ [3/4] Corroboration done, searching KSDMA Orange Book...", flush=True)
    sop_result = await call_mcp_tool(
        "search_ksdma_protocols",
        {"query": f"{hazard} {district} District Collector evacuation relief camp warning protocol"},
    )
    if "LOW_CONFIDENCE_RETRIEVAL" in sop_result:
        sop_result = await call_mcp_tool(
            "search_ksdma_protocols",
            {"query": f"{hazard} evacuation District Emergency Operations Centre relief camp"},
        )

    print("⏱️ [4/4] Drafting Collector briefing via Groq...", flush=True)
    sop_chunks = [chunk.strip() for chunk in sop_result.split("\n\n---\n\n") if chunk.strip()]
    return {
        "parsed_incident": updated_incident,
        "weather_data": weather_report,
        "image_analysis": visual_report,
        "corroboration_data": corroboration_report,
        "retrieved_sops": sop_chunks,
    }


def _resolve_active_groq_model(client: Groq) -> str:
    preferred = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    try:
        available = {m.id for m in client.models.list().data}
        for candidate in preferred:
            if candidate in available:
                return candidate
        for m_id in sorted(available):
            if not any(skip in m_id.lower() for skip in ("whisper", "guard", "tts", "orpheus", "compound")):
                return m_id
    except Exception:
        pass
    return "openai/gpt-oss-120b"


def grounding_and_draft_node(state: DisasterAgentState) -> dict:
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    active_model = _resolve_active_groq_model(client)

    incident = state["parsed_incident"]
    weather = state["weather_data"]
    corroboration = state["corroboration_data"]
    visual_ev = state.get("image_analysis", "NO_IMAGE_ATTACHED")
    sops_text = "\n\n".join(state["retrieved_sops"])
    location = incident.get("panchayat_or_location", "affected area")
    district = incident.get("district", "Kerala")

    prompt = f"""You are the KSDMA Senior Disaster Response Coordinator AI.
Evaluate whether this citizen emergency report is genuine by cross-checking ALL THREE:
(A) Live Meteorological & 24h Soil Saturation Telemetry
(B) Multi-Citizen Crowd Corroboration Logs
(C) Citizen Field Photo Visual AI Verification

### INCIDENT REPORT (PARSED)
{json.dumps(incident, indent=2)}

### LIVE & 24H METEOROLOGICAL TELEMETRY
{weather}

### CROWD CORROBORATION & REPORT CLUSTER LOG
{corroboration}

### CITIZEN FIELD PHOTO VISUAL VERIFICATION
{visual_ev}

### RETRIEVED KSDMA ORANGE BOOK EXCERPTS
{sops_text}

### STRICT INSTRUCTIONS:
1. **Credibility Verdict (`credibility_verdict`):** Classify as one of:
   - `"CONFIRMED_EMERGENCY"` (if weather/soil moisture physically confirms risk OR 2+ reports confirm a crowd cluster OR field photo visually confirms genuine flood/landslide/damage)
   - `"NEEDS_FIELD_VERIFICATION"` (if weather is dry/uncorroborated AND only 1 report exists — advise DEOC to verify via Village Officer/Police before mass panic broadcast)
2. **Anti-Hallucination Self-Grader (`is_grounded`):** Set `true` only if retrieved KSDMA Orange Book excerpts support the recommended action.
3. **Action Plan (`ksdma_action_plan`):** MUST be written strictly in **English only** (never Malayalam or any other script). Write 3 to 4 concise action bullets separated by newline characters (\n). Start each line with '• ' (do NOT use inline 1) 2) 3) numbering). Cite exact `[Page X]` from the excerpts and note whether weather, crowd count, and visual check corroborate the report.
4. **Malayalam Alert (`malayalam_alert`):** Draft a crisp, grammatically natural 2-sentence citizen notice in pure **Malayalam script** for {location}, {district} (under 250 characters), including the 6-digit PIN code if present in `{location}`. IMPORTANT SPELLING: Spell Idukki as 'ഇടുക്കി' (NEVER ഐദുക്കി), Munnar as 'മൂന്നാർ' (NEVER മുനാർ), and landslide as 'മണ്ണിടിച്ചിൽ' (NEVER ഭൂസ്ലൈഡ്). If `credibility_verdict` is `"NEEDS_FIELD_VERIFICATION"`, keep the tone calm and advisory ("ജാഗ്രത പാലിക്കുക; വില്ലേജ് ഓഫീസറുടെ നിർദ്ദേശങ്ങൾ ശ്രദ്ധിക്കുക") without ordering mass evacuation.

Output ONLY raw JSON:
{{
  "credibility_verdict": "CONFIRMED_EMERGENCY" or "NEEDS_FIELD_VERIFICATION",
  "is_grounded": true,
  "ksdma_action_plan": "• ...\\n• ...\\n• ...",
  "malayalam_alert": "..."
}}"""

    completion = client.chat.completions.create(
        model=active_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1400,
    )

    cleaned_resp = re.sub(r"<think>.*?</think>", "", completion.choices[0].message.content or "", flags=re.DOTALL).strip()
    json_match = re.search(r"\{.*\}", cleaned_resp, re.DOTALL)

    dist_ml = DISTRICT_MALAYALAM.get(district, district)
    clean_loc = re.sub(r"\s*\(PIN:.*", "", location).strip()
    fallback_ml = (
        f"KSDMA ജാഗ്രതാ നിർദ്ദേശം ({dist_ml} - {clean_loc}): "
        f"പ്രദേശത്ത് പ്രതികൂല കാലാവസ്ഥയും ഗതാഗത തടസ്സവും റിപ്പോർട്ട് ചെയ്തിട്ടുള്ളതിനാൽ പൊതുജനങ്ങൾ ജാഗ്രത പാലിക്കുക. "
        f"അടിയന്തര സഹായത്തിന് 1077 എന്ന നമ്പറിൽ ബന്ധപ്പെടുക."
    )

    try:
        data = json.loads(json_match.group(0)) if json_match else {}
        credibility_verdict = data.get("credibility_verdict", "NEEDS_FIELD_VERIFICATION")
        is_grounded = bool(data.get("is_grounded", True))
        action_plan = data.get("ksdma_action_plan") or "• Verify via Village Officer and prepare relief camps per KSDMA Orange Book [Page 38]."
        malayalam_alert = _fix_malayalam_names(data.get("malayalam_alert") or fallback_ml)
    except Exception as ge:
        print(f"⚠️ Groq briefing JSON parse fallback ({ge}) | raw={cleaned_resp[:220]}", flush=True)
        credibility_verdict = "CONFIRMED_EMERGENCY" if ("IMD_RED" in weather or "IMD_ORANGE" in weather or "CROWD_CLUSTER" in corroboration) else "NEEDS_FIELD_VERIFICATION"
        is_grounded = bool(state["retrieved_sops"])
        sop_ref = state["retrieved_sops"][0][:280].replace("\n", " ") if state["retrieved_sops"] else "KSDMA Orange Book DEOC & Relief Camp Protocol"
        action_plan = (
            f"• Alert DEOC {district} and dispatch Village Officer/Revenue team to {location} ({incident.get('hazard_type', 'Hazard')}).\n"
            f"• Telemetry & Crowd Check: {weather.splitlines()[-1] if weather else 'Check IMD feed'} | {corroboration.splitlines()[1] if len(corroboration.splitlines()) > 1 else '1 report'}.\n"
            f"• SOP Reference: {sop_ref}"
        )
        malayalam_alert = _fix_malayalam_names(fallback_ml)

    return {
        "credibility_verdict": credibility_verdict,
        "is_grounded": is_grounded,
        "action_plan": action_plan,
        "malayalam_alert": malayalam_alert,
    }


async def human_approval_gate(state: DisasterAgentState) -> dict:
    incident = state["parsed_incident"]
    vis_text = state.get("image_analysis", "")
    confirmed_hazard = incident.get("hazard_type", "Weather Hazard")
    vis_match = re.search(r"VISUAL_VERIFICATION \[[^\]]+\]:\s*([^—\n]+)", vis_text)
    if vis_match:
        det = vis_match.group(1).strip()
        if det and "no hazard" not in det.lower() and "unverified" not in det.lower():
            confirmed_hazard = det

    decision = interrupt({
        "message": "DISTRICT COLLECTOR SIGN-OFF REQUIRED BEFORE CELL BROADCAST",
        "district": incident.get("district"),
        "panchayat": incident.get("panchayat_or_location"),
        "urgency": incident.get("urgency"),
        "credibility_verdict": state["credibility_verdict"],
        "weather_data": state["weather_data"],
        "corroboration_data": state["corroboration_data"],
        "ksdma_action_plan": state["action_plan"],
        "malayalam_alert_draft": state["malayalam_alert"],
    })

    if str(decision).strip().lower() == "yes":
        dispatch_result = await call_mcp_tool(
            "dispatch_collector_alert",
            {
                "district": incident.get("district", "Kollam"),
                "panchayat": incident.get("panchayat_or_location", "Unknown"),
                "alert_level": incident.get("urgency", "HIGH"),
                "malayalam_msg": state["malayalam_alert"],
                "photo_base64": state.get("image_base64", ""),
            },
        )
        loc_str = incident.get("panchayat_or_location", "Location")
        dist_str = incident.get("district", "Kerala")
        return {
            "dispatch_status": f"CONFIRMED ({confirmed_hazard}) at {loc_str}, {dist_str} — {dispatch_result}",
            "confirmed_hazard": confirmed_hazard,
        }
    return {"dispatch_status": "CANCELLED_BY_COLLECTOR", "confirmed_hazard": ""}


def build_disaster_graph():
    builder = StateGraph(DisasterAgentState)
    builder.add_node("parse_citizen_report", parse_citizen_report)
    builder.add_node("gather_evidence_via_mcp", gather_evidence_via_mcp)
    builder.add_node("grounding_and_draft_node", grounding_and_draft_node)
    builder.add_node("human_approval_gate", human_approval_gate)

    builder.add_edge(START, "parse_citizen_report")
    builder.add_edge("parse_citizen_report", "gather_evidence_via_mcp")
    builder.add_edge("gather_evidence_via_mcp", "grounding_and_draft_node")
    builder.add_edge("grounding_and_draft_node", "human_approval_gate")
    builder.add_edge("human_approval_gate", END)

    return builder.compile(checkpointer=MemorySaver())


disaster_graph = build_disaster_graph()
