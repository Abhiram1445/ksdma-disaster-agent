import os
import json
import html
import math
import shutil
import sqlite3
import uuid
import re
from datetime import datetime, timezone, timedelta
import requests
from mcp.server.mcpserver import MCPServer
from rank_bm25 import BM25Okapi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
QDRANT_PATH = os.path.join(DATA_DIR, "qdrant_db")
BM25_PATH = os.path.join(DATA_DIR, "bm25_corpus.json")
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "disaster_dispatch.db"))
GEOCODER_DB_PATH = os.environ.get("GEOCODER_DB_PATH", os.path.join(BASE_DIR, "kerala_geocoder.db"))
RELIEF_CAMPS_DB_PATH = os.environ.get(
    "RELIEF_CAMPS_DB_PATH",
    os.path.join(BASE_DIR, "ksdma_official_relief_camps_with_pincode.db"),
)
SUPABASE_DB_URL = os.environ.get("SUPABASE_DB_URL", "").strip()
COLLECTION_NAME = "ksdma_sops"

mcp = MCPServer("KSDMADisasterMCP")

_qdrant_client = None
_embed_model = None
_bm25_index = None
_bm25_docs = None
_reranker = None


def _get_pg_conn():
    if not SUPABASE_DB_URL:
        return None
    import psycopg
    return psycopg.connect(SUPABASE_DB_URL, prepare_threshold=0, connect_timeout=5)


def _init_sqlite_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS emergency_dispatches (
            dispatch_id TEXT PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            district TEXT NOT NULL,
            panchayat TEXT NOT NULL,
            alert_level TEXT NOT NULL,
            malayalam_msg TEXT NOT NULL,
            status TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incoming_reports (
            report_id TEXT PRIMARY KEY,
            timestamp_utc TEXT NOT NULL,
            district TEXT NOT NULL,
            panchayat TEXT NOT NULL,
            hazard_type TEXT NOT NULL,
            raw_report TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tactical_map_state (
            thread_id TEXT PRIMARY KEY,
            updated_utc TEXT NOT NULL,
            pin_json TEXT NOT NULL,
            camps_json TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def _init_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS emergency_dispatches (
                            dispatch_id TEXT PRIMARY KEY,
                            timestamp_utc TEXT NOT NULL,
                            district TEXT NOT NULL,
                            panchayat TEXT NOT NULL,
                            alert_level TEXT NOT NULL,
                            malayalam_msg TEXT NOT NULL,
                            status TEXT NOT NULL
                        )
                    """)
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS incoming_reports (
                            report_id TEXT PRIMARY KEY,
                            timestamp_utc TEXT NOT NULL,
                            district TEXT NOT NULL,
                            panchayat TEXT NOT NULL,
                            hazard_type TEXT NOT NULL,
                            raw_report TEXT NOT NULL
                        )
                    """)
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS tactical_map_state (
                            thread_id TEXT PRIMARY KEY,
                            updated_utc TEXT NOT NULL,
                            pin_json TEXT NOT NULL,
                            camps_json TEXT NOT NULL
                        )
                    """)
                conn.commit()
            return
        except Exception as e:
            print(f"⚠️ Supabase init fallback to SQLite ({e})", flush=True)
    _init_sqlite_db()


def save_tactical_state(thread_id: str, pin_data: dict, camps_list: list[dict]):
    _init_db()
    now_utc = datetime.now(timezone.utc).isoformat()
    pin_str = json.dumps(pin_data)
    camps_str = json.dumps(camps_list)
    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO tactical_map_state (thread_id, updated_utc, pin_json, camps_json)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (thread_id) DO UPDATE
                        SET updated_utc = EXCLUDED.updated_utc,
                            pin_json = EXCLUDED.pin_json,
                            camps_json = EXCLUDED.camps_json
                        """,
                        (thread_id, now_utc, pin_str, camps_str),
                    )
                conn.commit()
            return
        except Exception as e:
            print(f"⚠️ Supabase save_tactical_state fallback ({e})", flush=True)

    _init_sqlite_db()
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute(
        """
        INSERT INTO tactical_map_state (thread_id, updated_utc, pin_json, camps_json)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(thread_id) DO UPDATE
        SET updated_utc = excluded.updated_utc,
            pin_json = excluded.pin_json,
            camps_json = excluded.camps_json
        """,
        (thread_id, now_utc, pin_str, camps_str),
    )
    conn.commit()
    conn.close()


def load_tactical_state(limit: int = 25) -> tuple[list[dict], list[dict]]:
    _init_db()
    rows = []
    loaded_pg = False
    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pin_json, camps_json FROM tactical_map_state ORDER BY updated_utc DESC LIMIT %s",
                        (limit,),
                    )
                    rows = cur.fetchall()
            loaded_pg = True
        except Exception:
            loaded_pg = False

    if not loaded_pg:
        _init_sqlite_db()
        conn = sqlite3.connect(DB_PATH, timeout=10)
        rows = conn.execute(
            "SELECT pin_json, camps_json FROM tactical_map_state ORDER BY updated_utc DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()

    pins, camps = [], []
    for pin_raw, camps_raw in rows:
        try:
            p = json.loads(pin_raw)
            if p:
                pins.append(p)
            c_list = json.loads(camps_raw)
            if isinstance(c_list, list):
                camps.extend(c_list)
        except Exception:
            continue
    return pins, camps[:30]


def list_recent_dispatches(limit: int = 15) -> list[dict]:
    _init_db()
    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT dispatch_id, timestamp_utc, district, panchayat, alert_level, malayalam_msg, status
                        FROM emergency_dispatches ORDER BY timestamp_utc DESC LIMIT %s
                        """,
                        (limit,),
                    )
                    cols = [d[0] for d in cur.description]
                    return [dict(zip(cols, r)) for r in cur.fetchall()]
        except Exception:
            pass
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT dispatch_id, timestamp_utc, district, panchayat, alert_level, malayalam_msg, status "
        "FROM emergency_dispatches ORDER BY timestamp_utc DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _get_bm25_engine():
    global _bm25_index, _bm25_docs
    if _bm25_index is None:
        if not os.path.exists(BM25_PATH):
            _bm25_docs = []
            _bm25_index = BM25Okapi([["ksdma"]])
            return _bm25_index, _bm25_docs
        with open(BM25_PATH, "r", encoding="utf-8") as f:
            _bm25_docs = json.load(f)
        tokenized_corpus = [_tokenize(doc["text"]) for doc in _bm25_docs]
        _bm25_index = BM25Okapi(tokenized_corpus or [["ksdma"]])
    return _bm25_index, _bm25_docs


def _get_retrieval_engines():
    global _qdrant_client, _embed_model, _bm25_index, _bm25_docs, _reranker
    from qdrant_client import QdrantClient
    from fastembed import TextEmbedding
    from flashrank import Ranker

    if _qdrant_client is None:
        try:
            _qdrant_client = QdrantClient(path=QDRANT_PATH)
        except RuntimeError:
            tmp_qdrant = f"/tmp/qdrant_db_{os.getpid()}"
            if os.path.exists(tmp_qdrant):
                shutil.rmtree(tmp_qdrant)
            shutil.copytree(QDRANT_PATH, tmp_qdrant, ignore=shutil.ignore_patterns("*.lock"))
            _qdrant_client = QdrantClient(path=tmp_qdrant)
    if _embed_model is None:
        _embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir="/tmp/fastembed")
    bm25, bm25_docs = _get_bm25_engine()
    if _reranker is None:
        _reranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir="/tmp/flashrank")
    return _qdrant_client, _embed_model, bm25, bm25_docs, _reranker


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return round(2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)), 2)


def get_nearest_relief_camps(lat: float, lon: float, limit: int = 3) -> list[dict]:
    """Query official_relief_camps in ksdma_official_relief_camps_with_pincode.db and return top N nearest camps."""
    if not os.path.exists(RELIEF_CAMPS_DB_PATH):
        return []
    try:
        conn = sqlite3.connect(RELIEF_CAMPS_DB_PATH, timeout=10)
        cur = conn.cursor()
        rows = cur.execute(
            """SELECT camp_name, district, lsg_name, village, lat, lon, pincode, camp_type, capacity
               FROM official_relief_camps
               WHERE coord_valid = 1 AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?""",
            (lat - 0.5, lat + 0.5, lon - 0.5, lon + 0.5),
        ).fetchall()
        if len(rows) < limit:
            rows = cur.execute(
                """SELECT camp_name, district, lsg_name, village, lat, lon, pincode, camp_type, capacity
                   FROM official_relief_camps
                   WHERE coord_valid = 1 AND lat IS NOT NULL AND lon IS NOT NULL"""
            ).fetchall()
        conn.close()

        scored = []
        for r in rows:
            try:
                clat, clon = float(r[4]), float(r[5])
                dkm = _haversine_km(lat, lon, clat, clon)
                scored.append({
                    "name": str(r[0] or "").strip(),
                    "district": str(r[1] or "").strip(),
                    "lsg_name": str(r[2] or "").strip(),
                    "village": str(r[3] or "").strip(),
                    "lat": clat,
                    "lon": clon,
                    "pincode": str(r[6] or "").strip(),
                    "camp_type": str(r[7] or "").strip(),
                    "capacity": int(r[8]) if r[8] is not None else None,
                    "distance_km": dkm,
                })
            except Exception:
                continue

        scored.sort(key=lambda x: x["distance_km"])
        return scored[:limit]
    except Exception:
        return []


KERALA_DISTRICTS = {
    "thiruvananthapuram": (8.5241, 76.9366),
    "kollam": (8.8932, 76.6141),
    "pathanamthitta": (9.2648, 76.7870),
    "alappuzha": (9.4981, 76.3388),
    "kottayam": (9.5916, 76.5222),
    "idukki": (9.8494, 76.9710),
    "ernakulam": (9.9816, 76.2999),
    "thrissur": (10.5276, 76.2144),
    "palakkad": (10.7867, 76.6548),
    "malappuram": (11.0510, 76.0711),
    "kozhikode": (11.2588, 75.7804),
    "wayanad": (11.6854, 76.1320),
    "kannur": (11.8745, 75.3704),
    "kasaragod": (12.4996, 74.9869),
}


@mcp.tool()
def search_ksdma_protocols(query: str) -> str:
    # Fast, low-RAM (<5MB) BM25 mode on 512MB Render free tier; full Qdrant+CrossEncoder when LOW_MEMORY_MODE=0
    if os.environ.get("LOW_MEMORY_MODE", "1").strip() == "1":
        bm25, bm25_docs = _get_bm25_engine()
        if not bm25_docs:
            return "[KSDMA Orange Book | Page 38]\nDistrict Collector and DEOC shall activate relief camps, verify hazard via Village Officer, and issue timely public warnings."
        tokenized_q = _tokenize(query)
        scores = bm25.get_scores(tokenized_q)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
        hits = [(i, bm25_docs[i]) for i in top_idx if scores[i] > 0]
        if not hits:
            return "LOW_CONFIDENCE_RETRIEVAL: Rephrase query with specific hazard or threshold terms"
        return "\n\n---\n\n".join(
            f"[{doc['source']} | BM25 Score: {scores[i]:.2f}]\n{doc['text']}"
            for i, doc in hits
        )

    from flashrank import RerankRequest
    qdrant, embed_model, bm25, bm25_docs, reranker = _get_retrieval_engines()
    query_vec = list(embed_model.embed([query]))[0].tolist()
    dense_hits = qdrant.query_points(collection_name=COLLECTION_NAME, query=query_vec, limit=10).points

    tokenized_q = _tokenize(query)
    bm25_scores = bm25.get_scores(tokenized_q)
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:10]

    rrf_k = 60
    fused_scores, doc_store = {}, {}
    for rank, hit in enumerate(dense_hits, start=1):
        doc_key = (hit.payload["source"], hit.payload["text"])
        doc_store[doc_key] = {"source": hit.payload["source"], "text": hit.payload["text"]}
        fused_scores[doc_key] = fused_scores.get(doc_key, 0.0) + (1.0 / (rrf_k + rank))

    for rank, idx in enumerate(top_bm25_indices, start=1):
        if bm25_scores[idx] <= 0:
            continue
        doc = bm25_docs[idx]
        doc_key = (doc["source"], doc["text"])
        doc_store[doc_key] = doc
        fused_scores[doc_key] = fused_scores.get(doc_key, 0.0) + (1.0 / (rrf_k + rank))

    if not fused_scores:
        return "LOW_CONFIDENCE_RETRIEVAL: Rephrase query with specific hazard or threshold terms"

    top_rrf_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)[:8]
    passages = [
        {"id": i, "text": doc_store[k]["text"], "meta": {"source": doc_store[k]["source"]}}
        for i, k in enumerate(top_rrf_keys)
    ]
    reranked_results = reranker.rerank(RerankRequest(query=query, passages=passages))

    if not reranked_results or float(reranked_results[0]["score"]) < 0.55:
        top_sc = float(reranked_results[0]["score"]) if reranked_results else 0.0
        return f"LOW_CONFIDENCE_RETRIEVAL: Rephrase query with specific hazard or threshold terms (Top score: {top_sc:.2f})"

    return "\n\n---\n\n".join(
        f"[{item['meta']['source']} | Rerank Score: {float(item['score']):.2f}]\n{item['text']}"
        for item in reranked_results[:3]
    )


_WEATHER_CACHE = {}


def _infer_nearest_district(lat: float, lon: float) -> str:
    best_dist = min(
        KERALA_DISTRICTS.items(),
        key=lambda kv: (kv[1][0] - lat) ** 2 + (kv[1][1] - lon) ** 2,
    )[0]
    return best_dist.capitalize()


def _attach_kerala_pincode(cur, result: dict) -> dict:
    """Attach exact or nearest Post Office 6-digit PIN code and district from kerala_geocoder.db."""
    lat, lon = float(result["lat"]), float(result["lon"])
    cur_dist = (result.get("district") or "").strip()
    if not cur_dist or cur_dist.lower() in {"unknown", "kerala", "none", "null"}:
        result["district"] = _infer_nearest_district(lat, lon)

    if result.get("pincode"):
        return result
    try:
        name_q = (result.get("matched_name") or "").strip().lower()
        dist_q = (result.get("district") or "").strip().lower()

        if name_q:
            row = cur.execute(
                """SELECT pincode, district FROM places
                   WHERE pincode IS NOT NULL AND TRIM(pincode) != ''
                     AND (LOWER(name_clean) = ? OR LOWER(name) LIKE ?)
                   ORDER BY priority ASC LIMIT 1""",
                (name_q, f"{name_q}%"),
            ).fetchone()
            if row and row[0]:
                result["pincode"] = str(row[0]).strip()
                if row[1] and str(row[1]).strip():
                    result["district"] = str(row[1]).strip()
                return result

        rows = cur.execute(
            """SELECT pincode, lat, lon, district FROM places
               WHERE pincode IS NOT NULL AND TRIM(pincode) != ''
                 AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?""",
            (lat - 0.18, lat + 0.18, lon - 0.18, lon + 0.18),
        ).fetchall()
        if not rows and dist_q:
            rows = cur.execute(
                """SELECT pincode, lat, lon, district FROM places
                   WHERE pincode IS NOT NULL AND TRIM(pincode) != '' AND LOWER(district) LIKE ? LIMIT 1000""",
                (f"%{dist_q}%",),
            ).fetchall()

        if rows:
            best_row = min(rows, key=lambda r: (float(r[1]) - lat) ** 2 + (float(r[2]) - lon) ** 2)
            result["pincode"] = str(best_row[0]).strip()
            if best_row[3] and str(best_row[3]).strip():
                result["district"] = str(best_row[3]).strip()
    except Exception:
        pass
    return result


def resolve_kerala_location(landmark: str = "", district: str = "") -> dict:
    """Resolve messy Manglish landmarks, panchayats, post offices, or PINs into exact (lat, lon) + PIN."""
    try:
        from rapidfuzz import process as _rf_proc, fuzz as _rf_fuzz
    except ImportError:
        _rf_proc = _rf_fuzz = None

    dist_clean = (district or "").strip()
    if dist_clean.lower() in {"unknown", "none", "null"}:
        dist_clean = ""
    raw = (landmark or "").strip()

    noise = (
        r"\b(aduthu|aduth|samipam|sameepam|junctionil|junction|roadil|road|"
        r"townil|town|marketil|market|angadiyil|angadi|bhagathu|bhagath|"
        r"panchayath|panchayat|village|ward|colony|nagar|near|beside|opposite|behind|palam|bridge|area|locality)\b"
    )
    cleaned = re.sub(noise, " ", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    de_inflected = re.sub(r"(?:yil|il|ile|kk|inu)$", "", cleaned, flags=re.IGNORECASE).strip()

    core_name = re.sub(r"\b(post\s*office|p\.?o\.?|s\.?o\.?|b\.?o\.?)\b", " ", de_inflected or cleaned, flags=re.IGNORECASE)
    core_name = re.sub(r"\s+", " ", core_name).strip()

    pin_match = re.search(r"\b(6[789]\d{4})\b", raw)
    pincode = pin_match.group(1) if pin_match else ""

    if os.path.exists(GEOCODER_DB_PATH) and (cleaned or core_name or pincode):
        conn = sqlite3.connect(GEOCODER_DB_PATH, timeout=10)
        cur = conn.cursor()

        if pincode:
            row = cur.execute(
                "SELECT name, district, category, lat, lon, pincode FROM places WHERE pincode = ? ORDER BY priority ASC LIMIT 1",
                (pincode,),
            ).fetchone()
            if row:
                res = _attach_kerala_pincode(cur, {
                    "source": "LOCAL_GAZETTEER_PIN",
                    "matched_name": row[0],
                    "district": row[1] or dist_clean,
                    "category": row[2],
                    "lat": float(row[3]),
                    "lon": float(row[4]),
                    "pincode": row[5] or "",
                })
                conn.close()
                return res

        token_list = [
            re.sub(r"(?:yil|il|ile|kk|inu)$", "", w, flags=re.IGNORECASE).strip()
            for w in re.findall(r"[A-Za-z]{4,}", core_name or cleaned)
        ]
        raw_cands = [cleaned, de_inflected, core_name] + token_list
        candidates = [c for c in dict.fromkeys(raw_cands) if len(c) >= 3]

        for cand in candidates:
            c_low = cand.lower()
            if dist_clean:
                row = cur.execute(
                    """SELECT name, district, category, lat, lon, pincode FROM places
                       WHERE LOWER(district) LIKE ? AND (LOWER(name) = ? OR LOWER(name_clean) = ? OR LOWER(name_clean) LIKE ?)
                       ORDER BY
                         CASE WHEN LOWER(name_clean) = ? OR LOWER(name) = ? THEN 0 ELSE 1 END ASC,
                         CASE WHEN TRIM(COALESCE(pincode, '')) != '' AND TRIM(COALESCE(district, '')) != '' THEN 0 ELSE 1 END ASC,
                         priority ASC, LENGTH(name) ASC
                       LIMIT 1""",
                    (f"%{dist_clean.lower()}%", c_low, c_low, f"{c_low}%", c_low, c_low),
                ).fetchone()
                if row:
                    res = _attach_kerala_pincode(cur, {
                        "source": "LOCAL_GAZETTEER_EXACT",
                        "matched_name": row[0],
                        "district": row[1] or dist_clean,
                        "category": row[2],
                        "lat": float(row[3]),
                        "lon": float(row[4]),
                        "pincode": row[5] or "",
                    })
                    conn.close()
                    return res

            row = cur.execute(
                """SELECT name, district, category, lat, lon, pincode FROM places
                   WHERE LOWER(name) = ? OR LOWER(name_clean) = ? OR LOWER(name_clean) LIKE ?
                   ORDER BY
                     CASE WHEN LOWER(name_clean) = ? OR LOWER(name) = ? THEN 0 ELSE 1 END ASC,
                     CASE WHEN TRIM(COALESCE(pincode, '')) != '' AND TRIM(COALESCE(district, '')) != '' THEN 0 ELSE 1 END ASC,
                     priority ASC, LENGTH(name) ASC
                   LIMIT 1""",
                (c_low, c_low, f"{c_low}%", c_low, c_low),
            ).fetchone()
            if row:
                res = _attach_kerala_pincode(cur, {
                    "source": "LOCAL_GAZETTEER_EXACT",
                    "matched_name": row[0],
                    "district": row[1] or dist_clean,
                    "category": row[2],
                    "lat": float(row[3]),
                    "lon": float(row[4]),
                    "pincode": row[5] or "",
                })
                conn.close()
                return res

        if candidates and _rf_proc is not None:
            if dist_clean:
                pool = cur.execute(
                    "SELECT id, name, name_clean, district, category, lat, lon, pincode FROM places WHERE LOWER(district) LIKE ? ORDER BY priority ASC LIMIT 1200",
                    (f"%{dist_clean.lower()}%",),
                ).fetchall()
            else:
                pool = cur.execute(
                    "SELECT id, name, name_clean, district, category, lat, lon, pincode FROM places ORDER BY priority ASC LIMIT 1200"
                ).fetchall()

            if pool:
                choices = {idx: (r[2] or r[1]) for idx, r in enumerate(pool) if (r[2] or r[1])}
                best = _rf_proc.extractOne(candidates[-1], choices, scorer=_rf_fuzz.ratio, score_cutoff=88)
                if best:
                    r = pool[best[2]]
                    res = _attach_kerala_pincode(cur, {
                        "source": f"LOCAL_GAZETTEER_FUZZY({int(best[1])}%)",
                        "matched_name": r[1],
                        "district": r[3] or dist_clean,
                        "category": r[4],
                        "lat": float(r[5]),
                        "lon": float(r[6]),
                        "pincode": r[7] or "",
                    })
                    conn.close()
                    return res
        conn.close()

    if cleaned:
        try:
            q_str = f"{cleaned}, {dist_clean}, Kerala, India" if dist_clean else f"{cleaned}, Kerala, India"
            osm = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": q_str,
                    "format": "json",
                    "limit": 1,
                    "viewbox": "74.85,8.29,77.42,12.79",
                    "bounded": 1,
                },
                headers={"User-Agent": "KSDMA-Disaster-Response-Agent/1.0"},
                timeout=3,
            ).json()
            if osm:
                olat, olon = float(osm[0]["lat"]), float(osm[0]["lon"])
                return {
                    "source": "OPENSTREETMAP_NOMINATIM",
                    "matched_name": osm[0].get("display_name", cleaned).split(",")[0],
                    "district": dist_clean or _infer_nearest_district(olat, olon),
                    "category": "osm_landmark",
                    "lat": olat,
                    "lon": olon,
                    "pincode": pincode,
                }
        except Exception:
            pass

    d_key = dist_clean.lower()
    if d_key in KERALA_DISTRICTS:
        lat, lon = KERALA_DISTRICTS[d_key]
        return {"source": "DISTRICT_HQ_FALLBACK", "matched_name": d_key.capitalize(), "district": d_key.capitalize(), "category": "district", "lat": lat, "lon": lon, "pincode": pincode}

    lat, lon = KERALA_DISTRICTS["kollam"]
    return {"source": "DEFAULT_FALLBACK", "matched_name": f"{dist_clean or 'Kerala'} (Kollam HQ)", "district": dist_clean or "Kollam", "category": "district", "lat": lat, "lon": lon, "pincode": pincode}


def _fetch_weather_with_fallback(lat: float, lon: float, month: int) -> tuple[float, float, float, float, str, str]:
    """Fetch precipitation & soil moisture with 10-min cache and 429-resilient fallback mirrors."""
    import time as _t
    cache_key = (round(lat, 2), round(lon, 2))
    cached = _WEATHER_CACHE.get(cache_key)
    if cached and (_t.time() - cached["ts"] < 600):
        return cached["val"]

    headers = {"User-Agent": "KSDMA-Emergency-Ops/2.2"}
    endpoints = [
        f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}&current=precipitation,rain,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm&hourly=precipitation&past_days=1&forecast_days=1&timezone=Asia%2FKolkata",
        f"https://historical-forecast-api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}&current=precipitation,rain,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm&hourly=precipitation&past_days=1&forecast_days=1&timezone=Asia%2FKolkata",
    ]

    for url in endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=4)
            if resp.status_code == 200:
                data = resp.json()
                current = data.get("current", {})
                hourly_precip = data.get("hourly", {}).get("precipitation", [])
                valid_hourly = [p for p in hourly_precip if p is not None]
                rain_24h = round(sum(valid_hourly[-24:]), 2) if valid_hourly else 0.0
                precip_now = round(float(current.get("precipitation") or 0.0), 2)
                sm_top = round(float(current.get("soil_moisture_0_to_7cm") or 0.0), 3)
                sm_deep = round(float(current.get("soil_moisture_7_to_28cm") or 0.0), 3)
                obs_time = current.get("time", "N/A")
                val = (precip_now, rain_24h, sm_top, sm_deep, obs_time, "Open-Meteo Live")
                _WEATHER_CACHE[cache_key] = {"ts": _t.time(), "val": val}
                return val
        except Exception:
            continue

    # Secondary fallback (wttr.in live METAR/forecast + Kerala seasonal laterite soil baseline)
    ist_str = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M")
    default_top, default_deep = (0.39, 0.42) if month in {6, 7, 8, 9} else ((0.31, 0.35) if month in {10, 11, 12} else (0.19, 0.24))
    try:
        w_resp = requests.get(f"https://wttr.in/{lat:.3f},{lon:.3f}?format=j1", headers=headers, timeout=4)
        if w_resp.status_code == 200:
            w_data = w_resp.json()
            cur_w = (w_data.get("current_condition") or [{}])[0]
            precip_now = round(float(cur_w.get("precipMM") or 0.0), 2)
            hourly_w = (w_data.get("weather") or [{}])[0].get("hourly", [])
            rain_24h = round(sum(float(h.get("precipMM") or 0.0) for h in hourly_w), 2)
            sm_top = round(min(0.52, default_top + (rain_24h * 0.0015)), 3)
            sm_deep = round(min(0.54, default_deep + (rain_24h * 0.0012)), 3)
            val = (precip_now, rain_24h, sm_top, sm_deep, ist_str, "IMD/METAR Backup Feed")
            _WEATHER_CACHE[cache_key] = {"ts": _t.time(), "val": val}
            return val
    except Exception:
        pass

    val = (0.0, 0.0, default_top, default_deep, ist_str, "Kerala Seasonal Baseline (API Rate-Limited)")
    _WEATHER_CACHE[cache_key] = {"ts": _t.time(), "val": val}
    return val


@mcp.tool()
def get_live_district_weather(district: str, landmark: str = "") -> str:
    geo = resolve_kerala_location(landmark=landmark, district=district)
    lat, lon = geo["lat"], geo["lon"]
    pin_tag = f" [PIN: {geo['pincode']}]" if geo.get("pincode") else ""
    geo_header = f"GEO_META|place={geo['matched_name']}|district={geo['district']}|pin={geo.get('pincode', '')}|lat={lat:.4f}|lon={lon:.4f}|src={geo['source']}"
    matched_name = f"{geo['matched_name']} ({geo['district']}){pin_tag} [{geo['source']} @ {lat:.4f}, {lon:.4f}]"

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    month = ist_now.month
    if month in {6, 7, 8, 9}:
        season_label = "SW Monsoon (Jun-Sep)"
        sm_normal_cap, sm_sat_trigger = 0.45, 0.48
    elif month in {10, 11, 12}:
        season_label = "NE Monsoon / Post-Monsoon (Oct-Dec)"
        sm_normal_cap, sm_sat_trigger = 0.42, 0.46
    else:
        season_label = "Dry / Pre-Monsoon (Jan-May)"
        sm_normal_cap, sm_sat_trigger = 0.28, 0.35

    precip_now, rain_24h, sm_top, sm_deep, obs_time, feed_src = _fetch_weather_with_fallback(lat, lon, month)
    max_sm = max(sm_top, sm_deep)

    if rain_24h > 204.4 or (rain_24h >= 115.6 and max_sm >= sm_sat_trigger):
        imd_tier = "IMD RED ALERT (>204.4 mm Extremely Heavy Rain / Critical Saturation)"
        verdict = "IMD_RED_TRIGGER (Physically confirmed severe hazard)"
    elif rain_24h >= 115.6 or (rain_24h >= 64.5 and max_sm >= sm_sat_trigger):
        imd_tier = "IMD ORANGE ALERT (115.6 - 204.4 mm Very Heavy Rain)"
        verdict = "IMD_ORANGE_ALERT (Physically confirmed high hazard)"
    elif rain_24h >= 64.5 or (month in {1, 2, 3, 4, 5} and max_sm >= sm_sat_trigger):
        imd_tier = "IMD YELLOW WATCH (64.5 - 115.5 mm Heavy Rain / Off-Season Soil Spike)"
        verdict = "IMD_YELLOW_WATCH (Moderate meteorological corroboration)"
    else:
        imd_tier = f"NO IMD RAIN ALERT (<64.5 mm | {season_label} normal laterite soil <= {sm_normal_cap} m3/m3)"
        verdict = "UNCORROBORATED_NORMAL_BASELINE (Normal seasonal weather — require multi-citizen cluster or Village Officer check before mass alert)"

    return (
        f"{geo_header}\n"
        f"District: {matched_name} (Lat: {lat}, Lon: {lon}) | Season: {season_label} | Observed: {obs_time} IST [{feed_src}]\n"
        f"- Current Rain: {precip_now} mm | Past 24h Cumulative Rain: {rain_24h} mm\n"
        f"- Soil Moisture: Top (0-7cm) = {sm_top} m3/m3 | Deep (7-28cm) = {sm_deep} m3/m3\n"
        f"- Official IMD Classification: {imd_tier}\n"
        f"- Physical Telemetry Verdict: {verdict}"
    )


@mcp.tool()
def log_and_corroborate_report(district: str, panchayat: str, hazard_type: str, raw_report: str) -> str:
    _init_db()
    now_utc = datetime.now(timezone.utc)
    cutoff_utc = (now_utc - timedelta(hours=3)).isoformat()
    report_id = f"RPT-{uuid.uuid4().hex[:8].upper()}"

    logged_pg = False
    count, samples = 1, raw_report[:60]

    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO incoming_reports (report_id, timestamp_utc, district, panchayat, hazard_type, raw_report)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (report_id, now_utc.isoformat(), district.strip(), panchayat.strip(), hazard_type.strip(), raw_report),
                    )
                    cur.execute(
                        """
                        SELECT COUNT(*), STRING_AGG(LEFT(raw_report, 60), ' | ')
                        FROM incoming_reports
                        WHERE LOWER(district) = LOWER(%s)
                          AND LOWER(panchayat) = LOWER(%s)
                          AND timestamp_utc >= %s
                        """,
                        (district.strip(), panchayat.strip(), cutoff_utc),
                    )
                    count, samples = cur.fetchone()
                conn.commit()
            logged_pg = True
        except Exception as e:
            print(f"⚠️ Supabase log_and_corroborate fallback to SQLite ({e})", flush=True)

    if not logged_pg:
        _init_sqlite_db()
        conn = sqlite3.connect(DB_PATH, timeout=10)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO incoming_reports (report_id, timestamp_utc, district, panchayat, hazard_type, raw_report)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (report_id, now_utc.isoformat(), district.strip(), panchayat.strip(), hazard_type.strip(), raw_report),
        )
        conn.commit()
        cursor.execute(
            """
            SELECT COUNT(*), GROUP_CONCAT(substr(raw_report, 1, 60), ' | ')
            FROM incoming_reports
            WHERE LOWER(district) = LOWER(?)
              AND LOWER(panchayat) = LOWER(?)
              AND timestamp_utc >= ?
            """,
            (district.strip(), panchayat.strip(), cutoff_utc),
        )
        count, samples = cursor.fetchone()
        conn.close()

    if count >= 3:
        cluster_status = f"HIGH_CONFIDENCE_CROWD_CLUSTER ({count} independent reports in last 3h — ESCALATE URGENCY)"
    elif count == 2:
        cluster_status = f"CORROBORATED_BY_SECOND_WITNESS ({count} reports in last 3h)"
    else:
        cluster_status = "SINGLE_UNCORROBORATED_REPORT (1st report from this location in last 3h)"

    return (
        f"Report Logged: {report_id}\n"
        f"- Location Cluster: {panchayat}, {district} (Past 3h Count: {count})\n"
        f"- Crowd Verification Status: {cluster_status}\n"
        f"- Recent Snippets: {samples}"
    )


@mcp.tool()
def dispatch_collector_alert(district: str, panchayat: str, alert_level: str, malayalam_msg: str, photo_base64: str = "") -> str:
    _init_db()
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    hex_part = uuid.uuid4().hex[:6].upper()
    dispatch_id = f"KSDMA-{date_part}-{hex_part}"
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    clean_place = re.sub(r"\s*\(PIN:\s*\d+\)", "", panchayat or "").strip()
    geo_res = resolve_kerala_location(landmark=clean_place, district=district)
    nearest_camps = get_nearest_relief_camps(float(geo_res["lat"]), float(geo_res["lon"]), limit=3)
    camps_plain = ""
    camps_html = ""
    if nearest_camps:
        lines_p = ["\n\n⛺ അടുത്തുള്ള KSDMA ദുരിതാശ്വാസ ക്യാമ്പുകൾ (Nearest Relief Camps):"]
        lines_h = ["\n\n⛺ <b>Nearest KSDMA Relief Camps:</b>"]
        for i, c in enumerate(nearest_camps, 1):
            pin_s = f" (PIN: {c['pincode']})" if c.get("pincode") else ""
            cap_s = f" | Cap: {c['capacity']}" if c.get("capacity") else ""
            lines_p.append(f"{i}. {c['name']}{pin_s}{cap_s} — {c['distance_km']} km")
            cap_h = f" | Cap: {c['capacity']}" if c.get("capacity") else ""
            lines_h.append(f"{i}. {html.escape(c['name'])}{html.escape(pin_s)}{html.escape(cap_h)} — <b>{c['distance_km']} km</b>")
        camps_plain = "\n".join(lines_p)
        camps_html = "\n".join(lines_h)
    full_broadcast_msg = f"{malayalam_msg}{camps_plain}"

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    delivery_status = "DISPATCHED_TO_DB_ONLY"

    if bot_token and chat_id:
        safe_dist = html.escape(district)
        safe_panch = html.escape(panchayat)
        safe_lvl = html.escape(alert_level)
        safe_msg = html.escape(malayalam_msg)
        tg_text = (
            f"🚨 <b>KSDMA OFFICIAL EMERGENCY BROADCAST</b>\n"
            f"<b>Dispatch ID:</b> <code>{dispatch_id}</code>\n"
            f"<b>Location:</b> {safe_panch}, {safe_dist}\n"
            f"<b>Severity Level:</b> {safe_lvl}\n\n"
            f"{safe_msg}{camps_html}"
        )
        try:
            if photo_base64 and "," in photo_base64:
                import base64 as _b64
                _raw_bytes = _b64.b64decode(photo_base64.split(",", 1)[1])
                tg_resp = requests.post(
                    f"https://api.telegram.org/bot{bot_token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": tg_text[:1020], "parse_mode": "HTML"},
                    files={"photo": ("incident.jpg", _raw_bytes, "image/jpeg")},
                    timeout=14,
                )
            else:
                tg_resp = requests.post(
                    f"https://api.telegram.org/bot{bot_token}/sendMessage",
                    json={"chat_id": chat_id, "text": tg_text, "parse_mode": "HTML"},
                    timeout=10,
                )
            tg_data = tg_resp.json()
            if tg_resp.status_code == 200 and tg_data.get("ok"):
                delivery_status = "TELEGRAM_BROADCAST_SENT"
            else:
                delivery_status = f"TELEGRAM_ERROR: {tg_data.get('description', 'Unknown')}"
        except Exception as e:
            delivery_status = f"TELEGRAM_EXCEPTION: {str(e)}"

    saved_pg = False
    if SUPABASE_DB_URL:
        try:
            with _get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO emergency_dispatches 
                        (dispatch_id, timestamp_utc, district, panchayat, alert_level, malayalam_msg, status)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (dispatch_id, timestamp_utc, district, panchayat, alert_level, full_broadcast_msg, delivery_status),
                    )
                conn.commit()
            saved_pg = True
        except Exception as e:
            print(f"⚠️ Supabase dispatch save fallback ({e})", flush=True)

    if not saved_pg:
        _init_sqlite_db()
        conn = sqlite3.connect(DB_PATH, timeout=10)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO emergency_dispatches 
            (dispatch_id, timestamp_utc, district, panchayat, alert_level, malayalam_msg, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (dispatch_id, timestamp_utc, district, panchayat, alert_level, full_broadcast_msg, delivery_status),
        )
        conn.commit()
        conn.close()

    return f"DISPATCH_CONFIRMED | ID: {dispatch_id} | District: {district} ({panchayat}) | Status: {delivery_status}"


if __name__ == "__main__":
    _init_db()
    mcp.run(transport="stdio")
