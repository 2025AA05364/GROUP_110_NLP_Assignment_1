"""
Group 110 – FastAPI backend service.

Exposes REST endpoints for ingestion, vector-only RAG, Graph RAG, comparison,
graph statistics, and exports.  The Streamlit app (app.py) can call
these endpoints OR import the Python modules directly; both paths work.

Start with:
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

import rag
import kg_rag

# ---------------------------------------------------------------------------
# App and CORS
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Group 110 – Graph RAG API",
    description="News & Geopolitics domain: vector-only and knowledge-graph retrieval.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared state – knowledge graph (loaded once at startup)
# ---------------------------------------------------------------------------

_base_kg: Optional[kg_rag.KnowledgeGraph] = None
_session_chunks: list[dict] = []  # R6: uploaded chunks retained across requests


def _get_base_kg() -> kg_rag.KnowledgeGraph:
    global _base_kg
    if _base_kg is None:
        chunks_path = PROJECT_ROOT / "output" / "chunks.json"
        if not chunks_path.exists():
            raise RuntimeError(
                "output/chunks.json missing. Run python ingest.py first."
            )
        _base_kg = kg_rag.KnowledgeGraph()
        _base_kg.build_from_chunks(str(chunks_path))
    return _base_kg


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _extract_text_from_bytes(filename: str, raw: bytes) -> list[tuple[int, str]]:
    """Return [(page_no, text), ...] from uploaded file bytes."""
    suffix = Path(filename).suffix.lower()
    pages: list[tuple[int, str]] = []

    if suffix == ".pdf":
        import fitz  # PyMuPDF
        with fitz.open(stream=raw, filetype="pdf") as pdf:
            for page_no, page in enumerate(pdf, start=1):
                pages.append((page_no, page.get_text("text") or ""))

    elif suffix == ".txt":
        pages.append((1, raw.decode("utf-8", errors="replace")))

    elif suffix == ".csv":
        import csv as _csv
        import io as _io
        text_rows = []
        reader = _csv.DictReader(_io.StringIO(raw.decode("utf-8", errors="replace")))
        for row in reader:
            text_rows.append(". ".join(f"{k}: {v}" for k, v in row.items() if v and v.strip()))
        pages.append((1, "\n".join(text_rows)))

    elif suffix in {".png", ".jpg", ".jpeg"}:
        try:
            import pytesseract
            from PIL import Image
            image = Image.open(io.BytesIO(raw))
            pages.append((1, pytesseract.image_to_string(image, lang="eng")))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"OCR failed for {filename}: {exc}. Ensure Tesseract is installed.",
            )
    else:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {suffix}. Accepted: .pdf .txt .csv .png .jpg .jpeg",
        )

    return pages


def _chunk_text(text: str, filename: str, page_no: int) -> list[dict]:
    """Tokenizer-based chunking (220 tokens, 32 overlap), matching the ingestion design."""
    normalized = " ".join(re.sub(r"[\x00-\x1f\ue000-\uf8ff]", " ", text).split())
    if not normalized:
        return []
    offsets = rag.tok.encode(normalized, add_special_tokens=False).offsets
    result = []
    start = 0
    doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_") or "upload"
    while start < len(offsets):
        end = min(start + 220, len(offsets))
        if end < len(offsets):
            for j in range(end, start + 149, -1):
                if normalized[offsets[j - 1][1] - 1] in ".!?":
                    end = j
                    break
        a, b = offsets[start][0], offsets[end - 1][1]
        passage = normalized[a:b]
        cid = f"upload-{doc_id}-p{page_no:03}-{a:05}-{_stable_id(passage)}"
        result.append({
            "chunk_id": cid,
            "doc_id": doc_id,
            "source_id": filename,
            "page": page_no,
            "start": a,
            "end": b,
            "text": passage,
            "url": f"upload://{filename}",
        })
        if end == len(offsets):
            break
        start = max(start + 1, end - 32)
    return result


def _search_uploaded(question: str, upload_chunks: list[dict], top_k: int = 5) -> list[dict]:
    if not upload_chunks:
        return []
    import faiss
    vectors = rag.embed([c["text"] for c in upload_chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    q_vec = rag.embed([question])
    scores, rows = index.search(q_vec, min(top_k, len(upload_chunks)))
    hits = []
    for score, row in zip(scores[0], rows[0]):
        if row >= 0:
            hit = dict(upload_chunks[int(row)])
            hit["score"] = float(score)
            hits.append(hit)
    return hits


def _evidence_answer(question: str, hits: list[dict], fallback: str = "Insufficient evidence") -> str:
    if not hits:
        return fallback
    passage = hits[0].get("text", "")
    if not passage:
        return fallback
    try:
        draft = rag.generate(question, [{"passage": passage}]).strip()
        if len(draft.split()) >= 3 and draft.lower() in passage.lower():
            return draft
    except Exception:
        pass
    return passage


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    mode: str = "compare"  # "vector", "graph", or "compare"


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    triples_added: int
    message: str


class QueryResponse(BaseModel):
    question: str
    mode: str
    vector_answer: Optional[str] = None
    graph_answer: Optional[str] = None
    vector_hits: Optional[list] = None
    graph_hits: Optional[list] = None
    reasoning_paths: Optional[list] = None
    citations: Optional[list] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
def health():
    """Returns service status and graph readiness."""
    kg = _get_base_kg()
    metrics = kg.compute_metrics()
    index_path = PROJECT_ROOT / "output" / "vector.faiss"
    return {
        "status": "ok",
        "graph_nodes": metrics["node_count"],
        "graph_edges": metrics["edge_count"],
        "faiss_index_ready": index_path.exists(),
    }


@app.post("/api/ingest", response_model=list[IngestResponse], summary="Ingest uploaded files")
async def ingest_files(files: list[UploadFile] = File(...)):
    """
    Upload one or more .pdf / .txt / .png / .jpg files.

    Each file is parsed, chunked (220-token / 32-overlap), embedded into a
    session-local FAISS index, and mined for triples that extend the base KG.
    Returns per-file ingestion stats.
    """
    kg = _get_base_kg()
    results: list[IngestResponse] = []

    for f in files:
        raw = await f.read()
        try:
            pages = _extract_text_from_bytes(f.filename, raw)
        except HTTPException as exc:
            results.append(IngestResponse(
                filename=f.filename,
                chunks_created=0,
                triples_added=0,
                message=str(exc.detail),
            ))
            continue

        chunks: list[dict] = []
        for page_no, text in pages:
            chunks.extend(_chunk_text(text, f.filename, page_no))

        triples_added = 0
        for chunk in chunks:
            triples = kg_rag.generalize_extract_triples(
                chunk["text"], chunk,
                chunk.get("doc_id", ""), chunk.get("source_id", ""),
                chunk.get("page", 1), chunk.get("url", ""),
            )
            for triple in triples:
                kg.add_triple(triple)
                triples_added += 1

        # R6: retain uploaded chunks so subsequent queries can use them
        _session_chunks.extend(chunks)

        results.append(IngestResponse(
            filename=f.filename,
            chunks_created=len(chunks),
            triples_added=triples_added,
            message="ok" if chunks else "no extractable text found",
        ))

    return results


@app.post("/api/query", response_model=QueryResponse, summary="Run a RAG query")
def run_query(request: QueryRequest):
    """
    Run a question against the indexed corpus.

    - **mode=vector**: dense embedding retrieval only (FAISS).
    - **mode=graph**: hybrid retrieval combining FAISS scores with KG traversal weights.
    - **mode=compare** (default): runs both and returns answers side-by-side.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question must not be empty")

    kg = _get_base_kg()
    mode = request.mode.lower()
    if mode not in {"vector", "graph", "compare"}:
        raise HTTPException(status_code=422, detail="mode must be 'vector', 'graph', or 'compare'")

    vector_result: dict = {}
    graph_result: dict = {}

    if mode in ("vector", "compare"):
        baseline = rag.ask(question)
        vector_result = {
            "answer": baseline.get("answer", "Insufficient evidence"),
            "mode_detail": baseline.get("mode", ""),
            "hits": baseline.get("evidence", [])[:5],
            "context_ids": baseline.get("context_ids", []),
        }

    if mode in ("graph", "compare"):
        baseline = kg_rag.hybrid_ask(question, kg, extra_chunks=_session_chunks or None)
        hits = kg_rag.hybrid_retrieve(question, kg, top_k=5, extra_chunks=_session_chunks or None)
        # Collect reasoning paths for entities mentioned in the question
        q_lower = question.lower()
        entities = [n for n in kg.nodes if str(n).lower() in q_lower]
        paths: list[dict] = []
        seen: set = set()
        for entity in entities:
            for path in kg.multi_hop_search(entity, max_depth=2):
                for edge in path:
                    key = (edge.get("subject"), edge.get("predicate"),
                           edge.get("object"), edge.get("chunk_id"))
                    if key not in seen:
                        seen.add(key)
                        paths.append(edge)
        graph_result = {
            "answer": baseline.get("answer", "Insufficient evidence"),
            "mode_detail": baseline.get("mode", ""),
            "hits": hits[:5],
            "paths": paths[:20],
            "citations": baseline.get("citations", []),
        }

    return QueryResponse(
        question=question,
        mode=mode,
        vector_answer=vector_result.get("answer") if vector_result else None,
        graph_answer=graph_result.get("answer") if graph_result else None,
        vector_hits=_serialisable(vector_result.get("hits", [])),
        graph_hits=_serialisable(graph_result.get("hits", [])),
        reasoning_paths=_serialisable(graph_result.get("paths", [])),
        citations=graph_result.get("citations", []),
    )


@app.get("/api/stats", summary="Graph and index statistics")
def graph_stats():
    """Returns node count, edge count, entity types, top central entities, and index size."""
    kg = _get_base_kg()
    metrics = kg.compute_metrics()
    index_path = PROJECT_ROOT / "output" / "vector.faiss"
    index_size = index_path.stat().st_size if index_path.exists() else 0
    chunks_path = PROJECT_ROOT / "output" / "chunks.json"
    num_chunks = 0
    if chunks_path.exists():
        import json as _json
        num_chunks = len(_json.loads(chunks_path.read_bytes()))
    return {
        **metrics,
        "faiss_index_size_bytes": index_size,
        "corpus_chunks": num_chunks,
    }


@app.get("/api/triples", summary="Export all KG triples as JSON")
def export_triples(format: str = Query("json", pattern="^(json|csv)$")):
    """
    Download the full triple set as JSON or CSV.

    Pass ?format=csv for a comma-separated download.
    """
    kg = _get_base_kg()
    edges = kg.edges

    if format == "csv":
        import csv as _csv
        buf = io.StringIO()
        fieldnames = ["subject", "predicate", "object", "chunk_id",
                      "source_id", "page", "source_url", "evidence_quote",
                      "evidence_type", "confidence"]
        writer = _csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(edges)
        buf.seek(0)
        return StreamingResponse(
            io.BytesIO(buf.getvalue().encode("utf-8")),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=group110_triples.csv"},
        )

    return JSONResponse(content={"triples": edges, "count": len(edges)})


@app.get("/api/multi_hop", summary="Multi-hop traversal from an entity")
def multi_hop(entity: str = Query(..., description="Entity name, e.g. 'India'"),
              depth: int = Query(2, ge=1, le=3)):
    """
    Returns all paths reachable from *entity* up to *depth* hops.
    Useful for exploring the knowledge graph interactively.
    """
    kg = _get_base_kg()
    resolved = kg.disambiguator.resolve_entity(entity)
    if resolved not in kg.nodes:
        raise HTTPException(
            status_code=404,
            detail=f"Entity '{entity}' (resolved to '{resolved}') not found in graph. "
                   f"Known entities: {sorted(kg.nodes)[:20]}",
        )
    paths = kg.multi_hop_search(resolved, max_depth=depth)
    flat: list[dict] = []
    seen: set = set()
    for path in paths:
        for edge in path:
            key = (edge["subject"], edge["predicate"], edge["object"])
            if key not in seen:
                seen.add(key)
                flat.append(edge)
    return {"entity": resolved, "depth": depth, "edges_found": len(flat), "edges": flat}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialisable(obj):
    """Convert numpy types to plain Python so FastAPI can serialise them."""
    if isinstance(obj, list):
        return [_serialisable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# Local dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
