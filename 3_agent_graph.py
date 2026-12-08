import os
import glob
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
BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_ADAPTER_PATH = os.environ.get(
    "ADAPTER_PATH",
    "/content/drive/MyDrive/Kerala_Disaster_Management/qwen2.5_3b_kerala_sft_dpo",
)

_mcp_spec = importlib.util.spec_from_file_location("ksdma_mcp_tools", os.path.join(BASE_DIR, "2_mcp_server.py"))
_mcp_mod = importlib.util.module_from_spec(_mcp_spec)
_mcp_spec.loader.exec_module(_mcp_mod)

_qwen_model = None
_qwen_tokenizer = None

KERALA_PLACE_TO_DISTRICT = {
    "kadakkal": "Kollam", "punalur": "Kollam", "kottarakkara": "Kollam", "karunagappally": "Kollam",
    "paravur": "Kollam", "sasthamkotta": "Kollam", "pathanapuram": "Kollam", "anchal": "Kollam", "kollam": "Kollam",
    "meppadi": "Wayanad", "vythiri": "Wayanad", "mananthavady": "Wayanad", "kalpetta": "Wayanad",
    "sulthan bathery": "Wayanad", "mundakkai": "Wayanad", "chooralmala": "Wayanad", "wayanad": "Wayanad",
    "munnar": "Idukki", "rajamala": "Idukki", "devikulam": "Idukki", "peerumedu": "Idukki",
    "thodupuzha": "Idukki", "adimali": "Idukki", "kattappana": "Idukki", "nedumkandam": "Idukki", "idukki": "Idukki",
    "neyyattinkara": "Thiruvananthapuram", "nedumangad": "Thiruvananthapuram", "attingal": "Thiruvananthapuram",
    "varkala": "Thiruvananthapuram", "ponmudi": "Thiruvananthapuram", "thiruvananthapuram": "Thiruvananthapuram",
    "ranni": "Pathanamthitta", "konni": "Pathanamthitta", "adoor": "Pathanamthitta", "thiruvalla": "Pathanamthitta",
    "pandalam": "Pathanamthitta", "gavi": "Pathanamthitta", "pathanamthitta": "Pathanamthitta",
    "kuttanad": "Alappuzha", "chengannur": "Alappuzha", "kayamkulam": "Alappuzha", "cherthala": "Alappuzha",
    "haripad": "Alappuzha", "mavelikkara": "Alappuzha", "alappuzha": "Alappuzha",
    "pala": "Kottayam", "changanassery": "Kottayam", "vaikom": "Kottayam", "kanjirappally": "Kottayam",
    "erattupetta": "Kottayam", "mundakayam": "Kottayam", "kottayam": "Kottayam",
    "aluva": "Ernakulam", "perumbavoor": "Ernakulam", "muvattupuzha": "Ernakulam", "kothamangalam": "Ernakulam",
    "kochi": "Ernakulam", "angamaly": "Ernakulam", "paravoor": "Ernakulam", "ernakulam": "Ernakulam",
    "chalakudy": "Thrissur", "athirappilly": "Thrissur", "kodungallur": "Thrissur", "irinjalakuda": "Thrissur",
    "kunnamkulam": "Thrissur", "guruvayur": "Thrissur", "thrissur": "Thrissur",
    "attappadi": "Palakkad", "mannarkkad": "Palakkad", "ottapalam": "Palakkad", "pattambi": "Palakkad",
    "chittur": "Palakkad", "alathur": "Palakkad", "nelliyampathy": "Palakkad", "palakkad": "Palakkad",
    "nilambur": "Malappuram", "kavalappara": "Malappuram", "perinthalmanna": "Malappuram", "manjeri": "Malappuram",
    "tirur": "Malappuram", "ponnani": "Malappuram", "kondotty": "Malappuram", "malappuram": "Malappuram",
    "thamarassery": "Kozhikode", "kodenchery": "Kozhikode", "koyilandy": "Kozhikode", "vadakara": "Kozhikode",
    "perambra": "Kozhikode", "vilangad": "Kozhikode", "kozhikode": "Kozhikode",
    "iritty": "Kannur", "taliparamba": "Kannur", "thalassery": "Kannur", "payyanur": "Kannur",
    "kuthuparamba": "Kannur", "aralam": "Kannur", "kannur": "Kannur",
    "kanhangad": "Kasaragod", "nileshwaram": "Kasaragod", "manjeshwar": "Kasaragod", "kasaragod": "Kasaragod",
}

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

PLACE_MALAYALAM = {
    "munnar": "മൂന്നാർ",
    "meppadi": "മേപ്പാടി",
    "kadakkal": "കടയ്ക്കൽ",
    "kuttanad": "കുട്ടനാട്",
    "chalakudy": "ചാലക്കുടി",
    "nilambur": "നിലമ്പൂർ",
    "iritty": "ഇരിട്ടി",
    "thamarassery": "താമരശ്ശേരി",
    "ponmudi": "പൊന്മുടി",
    "vagamon": "വാഗമൺ",
    "devikulam": "ദേവികുളം",
    "adimali": "അടിമാലി",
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
    matched_hazards = []
    matched_phrases = []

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

    candidates_to_try = []
    if cleaned_location and cleaned_location.lower() not in {"unknown", "reported area", "unknown location", "local"}:
        candidates_to_try.append(cleaned_location)

    report_tokens = [
        w for w in re.findall(r"[A-Za-z]{4,}", raw_report or "")
        if w.lower() not in MANGLISH_NOISE_WORDS and w.lower() not in {
            "heavy", "rain", "flood", "water", "landslide", "house", "houses", "road",
            "bridge", "area", "urgent", "entered", "thudarnnu", "peyyunnu", "kayarunnu",
            "thadasapettu", "idiyan", "idinju", "veenu", "karakavinju", "shaktamaya",
            "gathagatham", "mannu", "thodu", "padasekharathil", "madal", "townil",
        }
    ]
    for tok in report_tokens:
        if tok not in candidates_to_try:
            candidates_to_try.append(tok)

    for cand in candidates_to_try:
        geo = _mcp_mod.resolve_kerala_location(landmark=cand, district=llm_district if llm_district.lower() not in {"unknown", "kerala"} else "")
        if geo.get("source", "").startswith("LOCAL_GAZETTEER"):
            place = geo["matched_name"]
            dist = geo["district"] or llm_district.strip().title()
            pin = geo.get("pincode", "").strip()
            formatted_place = f"{place} (PIN: {pin})" if pin else place
            return dist, formatted_place

    combined = f"{raw_report} {llm_location}".lower()
    for place, dist in sorted(KERALA_PLACE_TO_DISTRICT.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(rf"\b{re.escape(place)}\b", combined):
            clean_place = place.title() if place != dist.lower() else dist
            geo = _mcp_mod.resolve_kerala_location(landmark=clean_place, district=dist)
            pin = geo.get("pincode", "").strip()
            return dist, (f"{clean_place} (PIN: {pin})" if pin else clean_place)

    return llm_district.strip().title(), cleaned_location or "Reported Area"


def find_adapter_path() -> str | None:
    if os.path.exists(DEFAULT_ADAPTER_PATH):
        return DEFAULT_ADAPTER_PATH
    matches = glob.glob("/content/drive/MyDrive/**/qwen2.5_3b_kerala_sft_dpo", recursive=True)
    if matches:
        return matches[0]
    cfg_matches = glob.glob("/content/drive/MyDrive/**/*kerala*sft*dpo*/adapter_config.json", recursive=True)
    if cfg_matches:
        return os.path.dirname(cfg_matches[0])
    return None


def load_local_qwen_adapter():
    global _qwen_model, _qwen_tokenizer
    if _qwen_model is not None and _qwen_tokenizer is not None:
        return _qwen_model, _qwen_tokenizer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    _qwen_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if _qwen_tokenizer.pad_token is None:
        _qwen_tokenizer.pad_token = _qwen_tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    resolved_adapter = find_adapter_path()
    _qwen_model = PeftModel.from_pretrained(base_model, resolved_adapter) if resolved_adapter else base_model
    _qwen_model.eval()
    return _qwen_model, _qwen_tokenizer


def _parse_via_modal_or_groq(raw_report: str, system_prompt: str) -> dict:
    modal_url = os.environ.get("MODAL_PARSER_URL", "https://abhiram1445--parse.us-east.modal.run").strip()
    if modal_url:
        try:
            resp = requests.post(
                modal_url,
                json={"report_text": raw_report, "max_new_tokens": 220},
                timeout=65,
            )
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload.get("parsed"), dict):
                    return payload["parsed"]
                raw_out = payload.get("raw_output", "")
                m = re.search(r"\{.*\}", raw_out, re.DOTALL)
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
        raw_out = comp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", raw_out, re.DOTALL)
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


def _analyze_hazard_image_sync(image_base64: str, raw_report: str, hazard_hint: str) -> str:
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
    fn = getattr(_mcp_mod, tool_name)
    return await asyncio.to_thread(fn, **arguments)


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

    parsed_raw = {}
    if os.environ.get("MODAL_PARSER_URL", "https://abhiram1445--parse.us-east.modal.run").strip():
        try:
            parsed_raw = _parse_via_modal_or_groq(raw_report, system_prompt)
        except Exception:
            parsed_raw = {}
    else:
        import torch
        model, tokenizer = load_local_qwen_adapter()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Citizen Report: {raw_report}"},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        raw_output = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if json_match:
            try:
                parsed_raw = json.loads(json_match.group(0))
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

    enriched = _enrich_manglish_incident(raw_report, validated.model_dump())
    return {"parsed_incident": enriched}


async def gather_evidence_via_mcp(state: DisasterAgentState) -> dict:
    incident = state["parsed_incident"]
    district = incident.get("district", "Kollam")
    panchayat = incident.get("panchayat_or_location", "Unknown")
    _clean_panch = re.sub(r"\s*\(PIN:\s*\d+\)", "", panchayat or "").strip()
    _search_landmark = (
        _clean_panch
        if _clean_panch and _clean_panch.lower() not in {"unknown", "unknown location", "local"}
        else state.get("raw_report", "")
    )

    print(f"⏱️ [1/4] Parsed incident: {incident}", flush=True)
    weather_report, visual_report = await asyncio.gather(
        call_mcp_tool("get_live_district_weather", {"district": district, "landmark": _search_landmark}),
        asyncio.to_thread(_analyze_hazard_image_sync, state.get("image_base64", ""), state["raw_report"], incident.get("hazard_type", "Flood")),
    )
    _gm = re.search(
        r"GEO_META\|place=([^|]*)\|district=([^|]*)\|pin=([^|]*)\|lat=([^|]*)\|lon=([^|]*)\|",
        str(weather_report),
    )
    if _gm:
        incident["lat"] = float(_gm.group(4))
        incident["lon"] = float(_gm.group(5))
        _g_place = _gm.group(1).strip()
        _g_dist = _gm.group(2).strip()
        _g_pin = _gm.group(3).strip()
        if _g_dist and _g_dist.lower() != "kerala":
            district = _g_dist
            incident["district"] = _g_dist
        if _g_place:
            panchayat = f"{_g_place} (PIN: {_g_pin})" if _g_pin else _g_place
        elif _g_pin and _g_pin not in str(panchayat):
            panchayat = f"{panchayat} (PIN: {_g_pin})"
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
    primary_query = f"{hazard} {district} District Collector evacuation relief camp warning protocol"
    sop_result = await call_mcp_tool("search_ksdma_protocols", {"query": primary_query})

    if "LOW_CONFIDENCE_RETRIEVAL" in sop_result:
        refined_query = f"{hazard} evacuation District Emergency Operations Centre relief camp"
        sop_result = await call_mcp_tool("search_ksdma_protocols", {"query": refined_query})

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
    preferred = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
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
3. **Action Plan (`ksdma_action_plan`):** Write 3 to 4 concise action bullets separated by newline characters (\n). Start each line with '• ' (do NOT use inline 1) 2) 3) numbering). Cite exact `[Page X]` from the excerpts and note whether weather, crowd count, and visual check corroborate the report.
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

    raw_resp = completion.choices[0].message.content or ""
    cleaned_resp = re.sub(r"<think>.*?</think>", "", raw_resp, flags=re.DOTALL).strip()
    json_match = re.search(r"\{.*\}", cleaned_resp, re.DOTALL)

    _dist_ml = DISTRICT_MALAYALAM.get(district, district)
    _loc_ml = PLACE_MALAYALAM.get(re.sub(r"\s*\(PIN:.*", "", location).lower().strip(), location)
    fallback_ml = (
        f"KSDMA ജാഗ്രതാ നിർദ്ദേശം ({_dist_ml} - {_loc_ml}): "
        f"പ്രദേശത്ത് പ്രതികൂല കാലാവസ്ഥയും ഗതാഗത തടസ്സവും റിപ്പോർട്ട് ചെയ്തിട്ടുള്ളതിനാൽ പൊതുജനങ്ങൾ ജാഗ്രത പാലിക്കുക. "
        f"അടിയന്തര സഹായത്തിന് 1077 എന്ന നമ്പറിൽ ബന്ധപ്പെടുക."
    )

    try:
        data = json.loads(json_match.group(0)) if json_match else {}
        credibility_verdict = data.get("credibility_verdict", "NEEDS_FIELD_VERIFICATION")
        is_grounded = bool(data.get("is_grounded", True))
        action_plan = data.get("ksdma_action_plan") or "• Verify via Village Officer and prepare relief camps per KSDMA Orange Book [Page 38]."
        malayalam_alert = _fix_malayalam_names(data.get("malayalam_alert") or fallback_ml)
    except Exception as _ge:
        print(f"⚠️ Groq briefing JSON parse fallback ({_ge}) | raw={cleaned_resp[:220]}", flush=True)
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
    else:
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
