# KSDMA Agentic Triage & Emergency Dispatch System

Production architecture for Kerala State Disaster Management Authority (KSDMA) citizen report intake, multi-factor corroboration, and District Collector sign-off:

- **Triage Parser (Modal Serverless):** Fine-tuned `Qwen2.5-3B-Instruct` (`qwen2.5-3b-ksdma-q4_k_m.gguf`) exposed via `POST /parse` (`modal_inference.py`), with Groq fallback.
- **Orchestrator & Dashboard (Render CPU):** FastAPI + Leaflet tactical map (`4_app.py`), 4-node LangGraph human-in-the-loop workflow (`3_agent_graph.py`), and FastMCP tool server (`2_mcp_server.py`).
- **Hybrid RAG & Geospatial Grounding:** Qdrant (`BAAI/bge-small-en-v1.5`) + BM25 + FlashRank over the KSDMA Orange Book, 13,907-row Kerala gazetteer (`kerala_geocoder.db`), 6,377 official KSDMA relief camps (`ksdma_official_relief_camps_with_pincode.db`), live Open-Meteo telemetry, and Supabase Postgres persistence.
