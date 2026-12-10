import json
import modal
from pydantic import BaseModel

APP_NAME = "ksdma-qwen-triage-parser"
HF_REPO_ID = "Abhiram14/qwen2.5-3b-kerala-disaster-parser-GGUF"
GGUF_FILENAME = "qwen2.5-3b-ksdma-q4_k_m.gguf"
MODEL_DIR = "/models"
MODEL_PATH = f"{MODEL_DIR}/{GGUF_FILENAME}"

SYSTEM_PROMPT = """You are the KSDMA Citizen Triage Parser. Extract structured emergency intelligence from raw Malayalam, Manglish, or English citizen reports in Kerala.
Return ONLY valid JSON with exact keys:
- "district": Kerala district name (one of the 14 Kerala districts, or "Unknown")
- "panchayat_or_location": Specific town, village, panchayat, or landmark mentioned
- "hazard_type": Normalized hazard category (e.g., Landslide, Flash Flood, Dam Release, Coastal Surge, Road Blockage, Building Collapse, Medical Emergency)
- "urgency": One of "CRITICAL", "HIGH", "MODERATE", "LOW"
- "english_summary": Clear 1-2 sentence English operational summary of the situation and casualties/trapped people if mentioned."""


class ParseRequest(BaseModel):
    report_text: str


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "llama-cpp-python==0.3.4",
        "huggingface_hub>=0.26.0",
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.0.0",
    )
    .run_commands(
        f'python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id=\'{HF_REPO_ID}\', filename=\'{GGUF_FILENAME}\', local_dir=\'{MODEL_DIR}\')"',
        force_build=True,
    )
)

app = modal.App(APP_NAME, image=image)


@app.cls(cpu=4, memory=4096, scaledown_window=300)
class TriageParser:
    @modal.enter()
    def load_model(self):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=2048,
            n_threads=4,
            verbose=False,
        )

    @modal.method()
    def run_parse(self, report_text: str) -> dict:
        response = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": report_text.strip()},
            ],
            temperature=0.0,
            max_tokens=256,
            response_format={"type": "json_object"},
        )
        raw_output = response["choices"][0]["message"]["content"].strip()
        try:
            parsed = json.loads(raw_output)
        except json.JSONDecodeError:
            parsed = {
                "district": "Unknown",
                "panchayat_or_location": "Unknown",
                "hazard_type": "Unparsed Report",
                "urgency": "MODERATE",
                "english_summary": raw_output,
            }
        return {
            "status": "ok",
            "parsed": parsed,
            "raw_output": raw_output,
        }


@app.function()
@modal.fastapi_endpoint(method="POST", label="parse")
def parse(req: ParseRequest):
    parser = TriageParser()
    return parser.run_parse.remote(req.report_text)
