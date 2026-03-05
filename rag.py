# rag.py (FAST, NO INDEXING, NO LANGCHAIN LOADERS)

import os
import requests

from pypdf import PdfReader
import docx
import openpyxl

# Gemini via langchain is optional; we can call Gemini via langchain-google-genai
from langchain_google_genai import ChatGoogleGenerativeAI


def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts)


def read_docx(path: str) -> str:
    d = docx.Document(path)
    return "\n".join([p.text for p in d.paragraphs])


def read_xlsx(path: str) -> str:
    wb = openpyxl.load_workbook(path, data_only=True)
    out = []
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        out.append(f"\n\nSheet: {sheet}")
        for row in ws.iter_rows(values_only=True):
            row_text = " | ".join("" if v is None else str(v) for v in row)
            if row_text.strip():
                out.append(row_text)
    return "\n".join(out)


def load_document_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return read_pdf(file_path)
    if ext == ".docx":
        return read_docx(file_path)
    if ext in (".xlsx", ".xlsm", ".xltx", ".xltm"):
        return read_xlsx(file_path)
    raise ValueError("Unsupported file format. Upload PDF, DOCX, or XLSX.")


def ingest_document(file_path: str):
    text = load_document_text(file_path)
    return {"text": text}


# ---------- LLM Calls ----------

def call_ollama(model: str, prompt: str) -> str:
    # Ollama must be running: http://localhost:11434
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(url, json=payload, timeout=300)
    r.raise_for_status()
    return r.json().get("response", "")


def call_gemini(model: str, prompt: str) -> str:
    # Needs: $env:GOOGLE_API_KEY="..."
    llm = ChatGoogleGenerativeAI(model=model, temperature=0)
    resp = llm.invoke(prompt)
    return resp.content


def answer_question(question: str, document_text: str, llm_provider: str, llm_model: str):
    prompt = f"""
You are a helpful document chatbot.
Answer ONLY using the document content below.
If the answer is not present, say: "I don't know based on the document."

DOCUMENT:
{document_text}

QUESTION:
{question}
""".strip()

    if llm_provider == "ollama":
        ans = call_ollama(llm_model, prompt)
    elif llm_provider == "gemini":
        ans = call_gemini(llm_model, prompt)
    else:
        raise ValueError("Invalid provider. Use 'ollama' or 'gemini'.")

    return {"answer": ans, "sources": []}