import os
import uuid
from flask import Flask, request, jsonify, render_template

from rag import ingest_document, answer_question

app = Flask(__name__)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# session_id -> {document_text, llm_provider, llm_model, filename, history}
SESSIONS = {}


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/model-options")
def model_options():
    return jsonify({
        "ollama": ["gemma:2b", "gemma", "llama3.2:1b", "llama3.1"],
        "gemini": ["gemini-2.0-flash", "gemini-2.5-pro"]
    })


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400

    llm_provider = request.form.get("llm_provider", "ollama").strip()
    llm_model = request.form.get("llm_model", "gemma:2b").strip()

    session_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{session_id}_{f.filename}")
    f.save(save_path)

    try:
        ingest_info = ingest_document(save_path)
    except Exception as e:
        return jsonify({"error": f"Failed to read document: {str(e)}"}), 500

    SESSIONS[session_id] = {
        "document_text": ingest_info["text"],
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "filename": f.filename,
        "history": []
    }

    return jsonify({
        "session_id": session_id,
        "filename": f.filename,
        "chars_loaded": len(ingest_info["text"])
    })


@app.post("/api/chat")
def chat():
    data = request.json or {}
    session_id = (data.get("session_id") or "").strip()
    message = (data.get("message") or "").strip()

    if not session_id or session_id not in SESSIONS:
        return jsonify({"error": "Invalid session. Upload a document first."}), 400

    if not message:
        return jsonify({"error": "Message is empty"}), 400

    s = SESSIONS[session_id]

    try:
        result = answer_question(
            question=message,
            document_text=s["document_text"],
            llm_provider=s["llm_provider"],
            llm_model=s["llm_model"]
        )
    except Exception as e:
        return jsonify({"error": f"Chat failed: {str(e)}"}), 500

    s["history"].append({"role": "user", "content": message})
    s["history"].append({"role": "assistant", "content": result["answer"]})

    return jsonify(result)


@app.post("/api/settings")
def settings():
    data = request.json or {}
    session_id = (data.get("session_id") or "").strip()

    if not session_id or session_id not in SESSIONS:
        return jsonify({"error": "Invalid session"}), 400

    llm_provider = data.get("llm_provider")
    llm_model = data.get("llm_model")

    if llm_provider:
        SESSIONS[session_id]["llm_provider"] = llm_provider
    if llm_model:
        SESSIONS[session_id]["llm_model"] = llm_model

    return jsonify({"ok": True, "session": SESSIONS[session_id]})


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)