import json
import re
import modal
from pydantic import BaseModel

app = modal.App("ksdma-qwen-triage-parser")

REPO_ID = "Abhiram14/qwen2.5-3b-kerala-disaster-parser-GGUF"
GGUF_FILENAME = "qwen2.5-3b-ksdma-q4_k_m.gguf"
MODEL_PATH = f"/models/{GGUF_FILENAME}"


def download_gguf():
    from huggingface_hub import hf_hub_download
    hf_hub_download(
        repo_id=REPO_ID,
        filename=GGUF_FILENAME,
        local_dir="/models",
    )


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "llama-cpp-python==0.3.16",
        extra_index_url="https://abetlen.github.io/llama-cpp-python/whl/cpu",
    )
    .pip_install(
        "huggingface_hub>=0.25.0",
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.9.0",
    )
    .run_function(download_gguf)
)

SYSTEM_PROMPT = """You are the KSDMA Citizen Triage Parser. Extract structured emergency intelligence from raw Malayalam, Manglish, or English citizen reports in Kerala.
Return ONLY valid JSON with exact keys:
- "district": Kerala district name (one of the 14 Kerala districts, or "Unknown")
- "panchayat_or_location": Specific town, village, panchayat, or landmark mentioned
- "hazard_type": Normalized hazard category (e.g., Landslide, Flash Flood, Dam Release, Coastal Surge, Road Blockage, Building Collapse, Medical Emergency)
- "urgency": One of "CRITICAL", "HIGH", "MODERATE", "LOW"
- "english_summary": Clear 1-2 sentence English operational summary of the situation and casualties/trapped people if mentioned."""


class ParseRequest(BaseModel):
    report_text: str
    max_new_tokens: int = 256


def _extract_json(raw_text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", raw_text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "district": "Unknown",
        "panchayat_or_location": "",
        "hazard_type": "General Emergency",
        "urgency": "HIGH",
        "english_summary": cleaned[:300],
    }


@app.cls(
    image=image,
    cpu=4.0,
    memory=4096,
    scaledown_window=30,
)
@modal.concurrent(max_inputs=2)
class KSDMATriageModel:
    @modal.enter()
    def load_model(self):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=MODEL_PATH,
            n_gpu_layers=0,
            n_threads=4,
            n_ctx=2048,
            verbose=False,
        )

    @modal.fastapi_endpoint(method="POST", label="parse")
    def parse(self, req: ParseRequest):
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": req.report_text.strip()},
            ],
            max_tokens=req.max_new_tokens,
            temperature=0.0,
        )
        raw_output = response["choices"][0]["message"]["content"]
        parsed = _extract_json(raw_output)

        return {
            "status": "ok",
            "parsed": {
                "district": str(parsed.get("district", "Unknown")),
                "panchayat_or_location": str(parsed.get("panchayat_or_location", "")),
                "hazard_type": str(parsed.get("hazard_type", "General Emergency")),
                "urgency": str(parsed.get("urgency", "HIGH")).upper(),
                "english_summary": str(parsed.get("english_summary", "")),
            },
            "raw_output": raw_output,
        }
