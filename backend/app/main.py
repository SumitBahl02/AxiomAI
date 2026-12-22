from pathlib import Path
import shutil

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.models.python_response import PythonResponse
from backend.app.models.response import AskResponse
from backend.app.models.retrieval import IndexStatus, RetrievalTrace
from backend.app.service import (
    adaptive_retriever,
    conversation_memory,
    document_ingestor,
    retriever,
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path("data/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="AxiomAI Adaptive Hybrid RAG",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/index/status", response_model=IndexStatus)
def index_status():
    return retriever.get_index_status()


@app.get("/retrieval/trace", response_model=RetrievalTrace)
def retrieval_trace(
    query: str = Query(..., min_length=1, max_length=1000),
    top_k: int = Query(default=5, ge=1, le=25),
):
    return retriever.retrieve_with_trace(query=query, top_k=top_k)


def _process_ask(question: str, uploaded_files: list[str]):
    for file_path in uploaded_files:
        document_ingestor.ingest(file_path)
    return adaptive_retriever.invoke(
        question=question,
        uploaded_files=uploaded_files,
    )


@app.post("/ask", response_model=AskResponse)
async def ask(
    question: str = Form(...),
    files: list[UploadFile] | None = File(None),
):
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    uploaded_files: list[str] = []
    if files:
        for file in files:
            safe_name = Path(file.filename or "upload.pdf").name
            file_path = UPLOAD_DIR / safe_name
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            uploaded_files.append(str(file_path))

    # Offload synchronous ChromaDB / BM25 / LLM calls to Starlette's threadpool
    response = await run_in_threadpool(_process_ask, question, uploaded_files)

    if isinstance(response, PythonResponse):
        artifact_names: list[str] = []
        for artifact in response.artifacts:
            source = Path(artifact)
            if source.is_file():
                destination = ARTIFACT_DIR / source.name
                shutil.copy2(source, destination)
                artifact_names.append(destination.name)
        return AskResponse(answer=response.output, artifacts=artifact_names)

    return AskResponse(answer=str(response))


@app.get("/artifacts/{filename}")
def get_artifact(filename: str):
    safe_name = Path(filename).name
    file_path = ARTIFACT_DIR / safe_name
    if not file_path.exists():
        return {"error": "Artifact not found"}
    return FileResponse(file_path)


@app.post("/reset")
def reset():
    conversation_memory.clear()
    return {"message": "Conversation cleared."}
