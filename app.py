import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.predict import get_predictor
from src.store import GROUP_DEMO_CONVERSATION, LIVE_DEMO_MESSAGES, get_store

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="CyberShield AI", version="2.4.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Warm up ML model and incident store on startup
@app.on_event("startup")
def startup_event() -> None:
    get_predictor()
    get_store()


class AnalyzeRequest(BaseModel):
    message: str
    platform: str = "Message Analyzer"
    sender: Optional[str] = "Manual Input"
    log_if_flagged: bool = True


class IncidentActionRequest(BaseModel):
    action: str
    note: Optional[str] = None


class GroupScanRequest(BaseModel):
    sender: str
    message: str
    time: str


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/overview")
def api_overview():
    return get_store().get_overview()


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    predictor = get_predictor()
    store = get_store()
    result = predictor.predict(req.message)
    store.record_scanned_message(
        req.platform if req.platform in store.data.get("platform_counts", {}) else "Online Communities",
        result["is_bullying"],
    )
    incident = None
    if req.log_if_flagged and (result["is_bullying"] or result["needs_review"]):
        incident = store.create_incident(
            platform=req.platform,
            sender=req.sender or "Manual Input",
            message=req.message.strip(),
            prediction=result,
        )
    return {"prediction": result, "incident": incident}


@app.get("/api/live/next")
def api_live_next(index: int = 0):
    predictor = get_predictor()
    store = get_store()
    item = LIVE_DEMO_MESSAGES[index % len(LIVE_DEMO_MESSAGES)]
    pred = predictor.predict(item["message"])
    store.record_scanned_message(item["platform"], pred["is_bullying"])
    incident = None
    if pred["is_bullying"]:
        incident = store.create_incident(
            platform=item["platform"],
            sender=item["sender"],
            message=item["message"],
            prediction=pred,
        )
    return {
        "platform": item["platform"],
        "sender": item["sender"],
        "message": item["message"],
        "prediction": pred,
        "incident": incident,
    }


@app.get("/api/group/script")
def api_group_script():
    return {"group_name": "Class 10 – Section A", "participants": 34, "messages": GROUP_DEMO_CONVERSATION}


@app.post("/api/group/scan")
def api_group_scan(req: GroupScanRequest):
    predictor = get_predictor()
    store = get_store()
    pred = predictor.predict(req.message)
    store.record_scanned_message("WhatsApp Groups", pred["is_bullying"])
    incident = None
    if pred["is_bullying"]:
        incident = store.create_incident(
            platform="WhatsApp Groups",
            sender=f"{req.sender} (Class 10-A)",
            message=req.message,
            prediction=pred,
        )
    return {
        "sender": req.sender,
        "time": req.time,
        "message": req.message,
        "prediction": pred,
        "incident": incident,
    }


@app.get("/api/incidents")
def api_incidents(status: Optional[str] = None):
    return {"incidents": get_store().list_incidents(status=status)}


@app.post("/api/incidents/{inc_id}/action")
def api_incident_action(inc_id: str, req: IncidentActionRequest):
    updated = get_store().update_incident(inc_id, req.action, req.note)
    if not updated:
        raise HTTPException(status_code=404, detail="Incident or action not found.")
    return {"incident": updated}


@app.get("/api/incidents/export.csv")
def api_export_csv():
    csv_text = get_store().export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cybershield_incidents.csv"},
    )


@app.get("/api/analytics")
def api_analytics(days: int = 7):
    return get_store().get_analytics(days=days)


@app.get("/api/model-intelligence")
def api_model_intelligence():
    import json
    metrics_path = os.path.join(BASE_DIR, "models", "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        cat_display = {
            "age": "Age-Based",
            "ethnicity": "Ethnicity-Based",
            "gender": "Gender-Based",
            "not_cyberbullying": "Non-Cyberbullying",
            "other_cyberbullying": "Other Cyberbullying",
            "religion": "Religion-Based",
        }
        return {
            "model_name": m["selected_model"],
            "vectorizer": "Word TF-IDF (1-3 ngrams, 30k) + Char-WB TF-IDF (3-5 ngrams, 30k)",
            "dataset_name": "Cyberbullying Tweets Dataset (Deduplicated & Conflict-Cleaned)",
            "dataset_size": m["dataset_size_clean"],
            "dataset_size_raw": m["dataset_size_raw"],
            "train_split": f"80% ({m['train_size']:,} records)",
            "test_split": f"20% ({m['test_size']:,} records)",
            "categories_count": 6,
            "metrics": {
                "training_accuracy": m["model_comparison"][4]["train_acc"],
                "testing_accuracy": m["six_class_metrics"]["testing_accuracy"],
                "precision_weighted": m["six_class_metrics"]["precision_macro"],
                "recall_weighted": m["six_class_metrics"]["recall_macro"],
                "macro_f1": m["six_class_metrics"]["macro_f1"],
            },
            "binary_metrics": m["binary_metrics"],
            "model_comparison": m["model_comparison"],
            "confusion_matrix": m["confusion_matrix"],
            "class_performance": [
                {**c, "category": cat_display.get(c["category"], c["category"])}
                for c in m["class_performance"]
            ],
            "pipeline_steps": [
                {"step": "01", "title": "Context Normalization", "detail": "Preserves negations (not, never, cannot) and pronouns; expands contractions & slang."},
                {"step": "02", "title": "Emoji & Repeat Chars", "detail": "Maps key sentiment emojis to tokens and collapses 3+ repeated characters."},
                {"step": "03", "title": "Word + Char TF-IDF", "detail": "Combines word n-grams (1-3) and character n-grams (3-5) with sublinear TF."},
                {"step": "04", "title": "Stage-1 & 6-Class", "detail": "LogisticRegression + auxiliary Calibrated LinearSVC binary bullying check."},
                {"step": "05", "title": "3-Outcome Decision", "detail": "Outputs Detected, Human Review Required, or Safe without hiding bullying signals."},
            ],
        }
    return {}


# Mount minimal Gradio app at /gradio for Hugging Face Gradio Spaces compatibility
try:
    import gradio as gr

    with gr.Blocks(title="CyberShield AI") as _gradio_demo:
        gr.Markdown("# CyberShield AI\nOpen the [CyberShield AI Dashboard](/) for the full interface.")

    app = gr.mount_gradio_app(app, _gradio_demo, path="/gradio")
except ImportError:
    pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
