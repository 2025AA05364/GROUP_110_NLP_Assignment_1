"""
Group 110 – Streamlit web interface for Graph RAG (News & Geopolitics).
Run from the project root: python -m streamlit run app.py
"""
from __future__ import annotations

import os
import sys
import re
import json
import csv
import html
import hashlib
import copy
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Graph RAG | Group 110",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system (matches servicemate dark theme) ────────────────────────────
st.markdown("""
<style>
/* Graph RAG — restrained, accessible dark interface */
:root {
  --bg: #0f172a; --surface: #172235; --surface-2: #1e293b;
  --border: #334155; --text-high: #f8fafc; --text: #e2e8f0;
  --text-body: #cbd5e1; --muted: #a8b6c9; --blue: #60a5fa; --accent: #818cf8;
  color-scheme: dark;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: var(--bg); }
.block-container { max-width: 1600px; padding: 3.5rem 2rem 3rem; }
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 { color: var(--text-high); }
[data-testid="stWidgetLabel"] p, [data-testid="stRadio"] label p { color: var(--text); font-size: .9rem; }
[data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"]:has(> [data-testid="stVerticalBlockBorderWrapper"]) { border-radius: 10px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--border); }
.top-header, .panel-card, .kpi-card, .answer-card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
.top-header { display:flex; align-items:center; justify-content:space-between; gap:16px; padding:18px; margin-bottom:16px; flex-wrap:wrap; }
.brand-area { display:flex; align-items:center; gap:12px; }
.brand-icon { width:44px; height:44px; border-radius:10px; background:#1d4ed8; display:grid; place-items:center; font-size:22px; flex-shrink:0; }
.brand-title { font-size:1.15rem; font-weight:700; color:var(--text-high); }
.brand-subtitle, .section-subtitle { color:var(--muted); font-size:.82rem; margin-top:4px; line-height:1.5; }
.header-meta { display:flex; flex-wrap:wrap; gap:8px; }
.meta-pill { padding:6px 10px; border:1px solid var(--border); border-radius:6px; color:var(--text-body); font-size:.78rem; }
.meta-pill strong { color:var(--text-high); }
.section-heading { margin-bottom:12px; }
.section-title, .panel-title { font-size:1rem; font-weight:650; color:var(--text-high); }
.panel-title { display:flex; align-items:center; gap:8px; padding-bottom:10px; margin-bottom:10px; border-bottom:1px solid var(--border); }
.panel-title-icon { color:var(--blue); }
.panel-card, .kpi-card, .answer-card { padding:14px; }
.kpi-label, .kpi-note { color:var(--muted); font-size:.8rem; }
.kpi-value { color:var(--text-high); font-size:1.5rem; font-weight:700; }
.answer-card { height:100%; overflow-wrap:anywhere; }
.answer-label { font-size:.85rem; font-weight:700; margin-bottom:10px; }
.label-vector { color:#93c5fd; } .label-graph { color:#c4b5fd; }
.answer-text { color:var(--text); font-size:.95rem; line-height:1.65; }
.mode-tag { display:inline-block; margin-top:12px; padding:4px 8px; border-radius:5px; background:var(--surface-2); color:var(--text-body); font-size:.75rem; }
.evidence-row, .triple-row { display:flex; gap:8px; align-items:flex-start; padding:10px 0; border-bottom:1px solid var(--border); font-size:.82rem; flex-wrap:wrap; overflow-wrap:anywhere; }
.evidence-row:last-child, .triple-row:last-child { border-bottom:0; }
.evidence-score, .triple-subj { color:#93c5fd; font-weight:600; }
.evidence-source { color:var(--text); font-weight:600; }
.evidence-text, .triple-src { color:var(--muted); line-height:1.5; }
.triple-pred { color:#c4b5fd; background:var(--surface-2); padding:2px 6px; border-radius:4px; }
.triple-obj { color:#86efac; font-weight:600; }
.triple-src { font-size:.75rem; margin-left:auto; }
[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] { background:var(--surface); border:1px solid var(--border); border-radius:8px; }
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color:var(--text-body); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:var(--text); }
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] > div > div { background:#374151 !important; border-color:var(--border); border-radius:8px; }
[data-testid="stTextInput"] input { color:var(--text-high); background:#374151 !important; font-size:1rem; }
[data-testid="stTextInput"] input::placeholder { color:var(--muted); opacity:1; }
.stApp button[kind="secondary"], .stApp button[kind="secondaryFormSubmit"], [data-testid="stDownloadButton"] button, [data-testid="stFileUploaderDropzone"] button { background:var(--surface-2); color:var(--text-high); border:1px solid var(--border); border-radius:8px; }
.stApp button[kind="primary"] { background:#2563eb; color:#fff; border:1px solid #2563eb; border-radius:8px; font-weight:600; }
.stApp button[kind="primary"] p, .stApp button[kind="secondary"] p, [data-testid="stDownloadButton"] button p { color:inherit; }
.stApp button[kind="secondary"]:hover, [data-testid="stDownloadButton"] button:hover { border-color:var(--blue); color:var(--text-high); background:#26364d; }
.stApp button[kind="primary"]:hover { background:#1d4ed8; }
.stApp button:disabled { opacity:.55; cursor:not-allowed; }
.stApp button:focus-visible, .stApp input:focus-visible, .stApp summary:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }
[data-testid="stMetricLabel"] p { color:var(--muted); font-size:.82rem; }
[data-testid="stMetricValue"] { color:var(--text-high); font-size:1.65rem; }
hr { border-color:var(--border); }
.empty-state, .small-note { color:var(--muted); font-size:.82rem; line-height:1.6; overflow-wrap:anywhere; }
.empty-state { text-align:center; padding:20px 5px; }
@media(max-width:850px) { .block-container { padding:3.5rem 1rem 2rem; } .top-header { align-items:flex-start; } }
</style>
""", unsafe_allow_html=True)


def safe(value: object) -> str:
    return html.escape(str(value), quote=True)


# ── Backend imports ───────────────────────────────────────────────────────────
try:
    import rag
    import kg_rag
    import faiss
    import fitz
    import numpy as np
    from PIL import Image
except Exception as exc:
    st.error("The project backend could not be loaded.")
    st.code(str(exc))
    st.markdown(
        "Run the setup commands in README.md from the project root. "
        "The ONNX models and FAISS index must be available before starting Streamlit."
    )
    st.stop()


# ── Utility functions (logic unchanged) ──────────────────────────────────────

def _stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


@st.cache_resource(show_spinner="Loading knowledge graph…")
def load_base_graph():
    graph = kg_rag.KnowledgeGraph()
    chunks_file = PROJECT_ROOT / "output" / "chunks.json"
    if not chunks_file.exists():
        raise FileNotFoundError("output/chunks.json is missing. Run python ingest.py first.")
    graph.build_from_chunks(str(chunks_file))
    return graph


def _extract_pages(uploaded_file):
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    raw = uploaded_file.getvalue()
    pages = []
    if suffix == ".pdf":
        with fitz.open(stream=raw, filetype="pdf") as pdf:
            for page_no, page in enumerate(pdf, start=1):
                pages.append((page_no, page.get_text("text") or ""))
    elif suffix == ".txt":
        pages.append((1, raw.decode("utf-8", errors="replace")))
    elif suffix == ".csv":
        import io as _io
        text_rows = []
        reader = csv.DictReader(_io.StringIO(raw.decode("utf-8", errors="replace")))
        for row in reader:
            text_rows.append(". ".join(f"{k}: {v}" for k, v in row.items() if v and str(v).strip()))
        pages.append((1, "\n".join(text_rows)))
    elif suffix in {".png", ".jpg", ".jpeg"}:
        try:
            import pytesseract
            image = Image.open(uploaded_file)
            pages.append((1, pytesseract.image_to_string(image, lang="eng")))
        except Exception as exc:
            st.warning(
                f"OCR could not read {name}: {exc}. On macOS: brew install tesseract. "
                "On Linux: sudo apt install tesseract-ocr."
            )
    return pages


def _chunk_page(text, filename, page_no, url):
    # Tokenizer-based chunking: up to 220 model tokens with 32-token overlap.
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
            "chunk_id": cid, "doc_id": doc_id, "source_id": filename,
            "page": page_no, "start": a, "end": b, "text": passage,
            "url": f"upload://{filename}"
        })
        if end == len(offsets):
            break
        start = max(start + 1, end - 32)
    return result


def process_uploads(uploaded_files):
    all_chunks = []
    messages = []
    for uploaded in uploaded_files or []:
        pages = _extract_pages(uploaded)
        file_chunks = []
        for page_no, text in pages:
            file_chunks.extend(_chunk_page(text, uploaded.name, page_no, f"upload://{uploaded.name}"))
        if file_chunks:
            all_chunks.extend(file_chunks)
            messages.append(f"{uploaded.name}: {len(file_chunks)} chunks created.")
        else:
            messages.append(f"{uploaded.name}: no extractable text found.")
    return all_chunks, messages


def add_upload_triples(base_graph, upload_chunks):
    graph = copy.deepcopy(base_graph)
    added = 0
    for chunk in upload_chunks:
        try:
            triples = kg_rag.generalize_extract_triples(
                chunk["text"], chunk, chunk.get("doc_id", ""),
                chunk.get("source_id", ""), chunk.get("page", 1), chunk.get("url", "")
            )
            for triple in triples:
                graph.add_triple(triple)
                added += 1
        except Exception:
            continue
    return graph, added


def search_uploaded(question, upload_chunks, top_k=5):
    if not upload_chunks:
        return []
    vectors = rag.embed([c["text"] for c in upload_chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    query_vector = rag.embed([question])
    scores, rows = index.search(query_vector, min(top_k, len(upload_chunks)))
    hits = []
    for score, row in zip(scores[0], rows[0]):
        if row >= 0:
            hit = dict(upload_chunks[int(row)])
            hit["score"] = float(score)
            hits.append(hit)
    return hits


def evidence_answer(question, hits, fallback="Insufficient evidence"):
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


def get_query_paths(graph, question, max_depth=2):
    q = question.lower()
    entities = [node for node in graph.nodes if str(node).lower() in q]
    paths = []
    seen = set()
    for entity in entities:
        for path in graph.multi_hop_search(entity, max_depth=max_depth):
            for edge in path:
                key = (edge.get("subject"), edge.get("predicate"), edge.get("object"), edge.get("chunk_id"))
                if key not in seen:
                    seen.add(key)
                    paths.append(edge)
    return paths[:30]


def run_vector(question, upload_chunks):
    baseline = rag.ask(question)
    base_hits = baseline.get("evidence", []) or []
    extra_hits = search_uploaded(question, upload_chunks, top_k=5)
    combined = base_hits + extra_hits
    combined.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
    answer = baseline.get("answer", "Insufficient evidence")
    if extra_hits and (not base_hits or extra_hits[0].get("score", 0) > base_hits[0].get("score", 0)):
        answer = evidence_answer(question, extra_hits)
    return {
        "answer": answer,
        "mode": baseline.get("mode", "Vector-only RAG"),
        "hits": combined[:8],
        "context_ids": baseline.get("context_ids", []),
    }


def run_graph(question, graph, upload_chunks):
    baseline = kg_rag.hybrid_ask(question, graph, extra_chunks=upload_chunks or [])
    base_hits = kg_rag.hybrid_retrieve(question, graph, top_k=5, extra_chunks=upload_chunks or [])
    extra_hits = search_uploaded(question, upload_chunks, top_k=5)
    combined = base_hits + extra_hits
    unique = {}
    for hit in combined:
        cid = hit.get("chunk_id")
        if cid and (cid not in unique or hit.get("score", 0) > unique[cid].get("score", 0)):
            unique[cid] = hit
    hits = sorted(unique.values(), key=lambda x: float(x.get("score", 0)), reverse=True)[:8]
    answer = baseline.get("answer", "Insufficient evidence")
    if extra_hits and (not base_hits or extra_hits[0].get("score", 0) > base_hits[0].get("score", 0)):
        answer = evidence_answer(question, extra_hits)
    # Prefer the actual edges used for the answer (from hybrid_ask); fall back to
    # candidate traversal paths when hybrid_ask used vector-only generation.
    reasoning_edges = baseline.get("used_edges") or []
    paths_actual = bool(reasoning_edges)
    paths = reasoning_edges if reasoning_edges else get_query_paths(graph, question, max_depth=2)
    return {
        "answer": answer,
        "mode": baseline.get("mode", "Graph RAG"),
        "hits": hits,
        "paths": paths,
        "paths_actual": paths_actual,
        "citations": baseline.get("citations", []),
    }


def edge_rows(edges):
    return [{
        "Subject": e.get("subject", ""),
        "Predicate": e.get("predicate", ""),
        "Object": e.get("object", ""),
        "Source": e.get("source_id", ""),
        "Page": e.get("page", ""),
        "Chunk ID": e.get("chunk_id", ""),
        "Evidence": e.get("evidence_quote", ""),
    } for e in edges]


def graph_dot(edges):
    lines = ["digraph G {",
             'rankdir="LR";',
             'bgcolor="#0A0E1A";',
             'node [shape=box, style="rounded,filled", fillcolor="#131E30", '
             'color="#3B82F6", fontcolor="#E2EAF5", fontname="Inter", fontsize=11];',
             'edge [color="#6366F1", fontcolor="#A78BFA", fontname="Inter", fontsize=9];']
    nodes = set()
    for e in edges[:25]:
        s, o = str(e.get("subject", "")), str(e.get("object", ""))
        if not s or not o:
            continue
        nodes.update([s, o])
        s2 = s.replace('"', "'")
        o2 = o.replace('"', "'")
        p2 = str(e.get("predicate", "")).replace('"', "'")
        lines.append(f'"{s2}" -> "{o2}" [label="{p2}"];')
    if not nodes:
        lines.append('"No matching triples" [shape=plaintext, fontcolor="#94A3B8"];')
    lines.append("}")
    return "\n".join(lines)


# ── Load graph & process uploads ──────────────────────────────────────────────
try:
    base_kg = load_base_graph()
except Exception as exc:
    st.error(f"Could not build the base graph: {exc}")
    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.html("""
    <div style="text-align:center;padding:14px 0 18px;">
        <div style="width:54px;height:54px;margin:auto;display:flex;
                    align-items:center;justify-content:center;
                    background:#2563eb;
                    border-radius:16px;font-size:26px;
                    ">
            🕸️
        </div>
        <div style="font-size:1.1rem;font-weight:800;color:#F1F5F9;margin-top:11px;">
            Graph RAG
        </div>
        <div style="font-size:.68rem;color:#a8b6c9;margin-top:3px;">
            NEWS &amp; GEOPOLITICS · GROUP 110
        </div>
        <div style="margin-top:10px;">
            <span style="background:rgba(99,102,241,.12);border:1px solid rgba(99,102,241,.25);
                         color:#A78BFA;padding:5px 10px;border-radius:20px;
                         font-size:.64rem;font-weight:700;">
                ● SYSTEM READY
            </span>
        </div>
    </div>
    """)

    st.divider()

    st.markdown("##### 📂 DOCUMENT INGESTION")
    uploads = st.file_uploader(
        "Upload files to extend the corpus",
        type=["pdf", "txt", "csv", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        help="PDF text extracted page-by-page. CSV rows converted to sentences. Images use Tesseract OCR.",
    )

    st.divider()

    st.markdown("##### ⚡ RETRIEVAL MODE")
    mode = st.radio(
        "Mode",
        ["Vector-only RAG", "Graph RAG", "Compare both"],
        index=2,
        label_visibility="collapsed",
    )

    st.divider()

    # Live graph stats in sidebar
    _m = base_kg.compute_metrics()
    st.html(f"""
    <div style="text-align:center;padding:8px 0;font-size:.68rem;line-height:2;color:#a8b6c9;">
        <b style="color:#A7B7CC;">CORPUS STATS</b><br>
        <span style="color:#60A5FA;">⬡ {_m['node_count']} nodes</span> ·
        <span style="color:#A78BFA;">{_m['edge_count']} edges</span><br>
        {len(rag.chunks)} chunks · {len(rag.chunks)} embeddings<br>
        <span style="color:#60A5FA;">● FAISS index ready</span>
    </div>
    """)


# ── Upload processing ─────────────────────────────────────────────────────────
upload_chunks, upload_messages = process_uploads(uploads)
working_kg, upload_triple_count = add_upload_triples(base_kg, upload_chunks)

if upload_messages:
    with st.expander(f"📎 Upload processing — {len(upload_chunks)} chunks", expanded=True):
        for msg in upload_messages:
            st.write("• " + msg)
        if upload_triple_count:
            st.write(f"Graph triples extracted from uploads: **{upload_triple_count}**")


# ── Top header ────────────────────────────────────────────────────────────────
metrics = working_kg.compute_metrics()
mode_label = {"Vector-only RAG": "Vector only", "Graph RAG": "Graph RAG", "Compare both": "Compare both"}[mode]

st.html(f"""
<div class="top-header">
    <div class="brand-area">
        <div class="brand-icon">🕸️</div>
        <div>
            <div class="brand-title">Graph RAG — Food Security &amp; Export Restrictions</div>
            <div class="brand-subtitle">
                News &amp; Geopolitics · Knowledge Graph + Dense Retrieval · Group 110
            </div>
        </div>
    </div>
    <div class="header-meta">
        <div class="meta-pill">⚡ <strong>{safe(mode_label)}</strong></div>
        <div class="meta-pill">⬡ <strong>{metrics['node_count']}</strong> nodes</div>
        <div class="meta-pill">↔ <strong>{metrics['edge_count']}</strong> edges</div>
        <div class="meta-pill">📄 <strong>{len(rag.chunks)}</strong> chunks</div>
    </div>
</div>
""")

# ── Session state ─────────────────────────────────────────────────────────────
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# ── Main two-column layout ────────────────────────────────────────────────────
query_col, panel_col = st.columns([2.4, 1], gap="medium")

with query_col:

    # ── Query input ───────────────────────────────────────────────────────────
    with st.container(border=True):
        st.html("""
        <div class="section-heading">
            <div>
                <div class="section-title">🔍 Ask a Question</div>
                <div class="section-subtitle">
                    Multi-hop reasoning across 20 documents — vector and graph retrieval
                </div>
            </div>
        </div>
        """)

        question = st.text_input(
            "Question",
            key="question_input",
            placeholder="Which country sourced grain from Brazil after disruptions in the Black Sea?",
            label_visibility="collapsed",
        )
        ask_clicked = st.button(
            "Run retrieval",
            type="primary",
            disabled=not question.strip(),
            use_container_width=True,
        )

    # ── Run retrieval ─────────────────────────────────────────────────────────
    if ask_clicked and question.strip():
        try:
            with st.spinner("Retrieving evidence and following graph relationships…"):
                vector_result = graph_result = None
                if mode in ["Vector-only RAG", "Compare both"]:
                    vector_result = run_vector(question, upload_chunks)
                if mode in ["Graph RAG", "Compare both"]:
                    graph_result = run_graph(question, working_kg, upload_chunks)

                vector_result = vector_result or {"answer": "", "mode": "", "hits": [], "context_ids": []}
                graph_result  = graph_result  or {"answer": "", "mode": "", "hits": [], "paths": [], "citations": []}

                st.session_state.last_result = {
                    "question": question, "mode": mode,
                    "vector": vector_result, "graph": graph_result,
                }
                st.session_state.qa_history.append({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "question": question,
                    "retrieval_mode": mode,
                    "vector_answer": vector_result.get("answer", ""),
                    "graph_answer": graph_result.get("answer", ""),
                    "vector_context_ids": [h.get("chunk_id") for h in vector_result.get("hits", [])],
                    "graph_context_ids":  [h.get("chunk_id") for h in graph_result.get("hits", [])],
                    "retrieved_triples":  edge_rows(graph_result.get("paths", [])),
                })
        except Exception as exc:
            st.error("The query could not be completed.")
            st.exception(exc)

    # ── Results ───────────────────────────────────────────────────────────────
    last = st.session_state.get("last_result")

    if last:
        # Answer cards
        with st.container(border=True):
            st.html("""
            <div class="section-heading">
                <div>
                    <div class="section-title">💡 Answer</div>
                    <div class="section-subtitle">Synthesised from retrieved evidence</div>
                </div>
            </div>
            """)

            if last["mode"] == "Compare both":
                vcol, gcol = st.columns(2, gap="medium")
                with vcol:
                    v = last["vector"]
                    st.html(f"""
                    <div class="answer-card">
                        <div class="answer-label label-vector">◈ Vector-only RAG</div>
                        <div class="answer-text">{safe(v.get('answer', '—'))}</div>
                        <span class="mode-tag">{safe(v.get('mode', ''))}</span>
                    </div>
                    """)
                with gcol:
                    g = last["graph"]
                    st.html(f"""
                    <div class="answer-card">
                        <div class="answer-label label-graph">⬡ Graph RAG</div>
                        <div class="answer-text">{safe(g.get('answer', '—'))}</div>
                        <span class="mode-tag">{safe(g.get('mode', ''))}</span>
                    </div>
                    """)

            elif last["mode"] == "Vector-only RAG":
                v = last["vector"]
                st.html(f"""
                <div class="answer-card">
                    <div class="answer-label label-vector">◈ Vector-only RAG</div>
                    <div class="answer-text">{safe(v.get('answer', '—'))}</div>
                    <span class="mode-tag">{safe(v.get('mode', ''))}</span>
                </div>
                """)
            else:
                g = last["graph"]
                st.html(f"""
                <div class="answer-card">
                    <div class="answer-label label-graph">⬡ Graph RAG</div>
                    <div class="answer-text">{safe(g.get('answer', '—'))}</div>
                    <span class="mode-tag">{safe(g.get('mode', ''))}</span>
                </div>
                """)

        # Evidence
        selected_hits = (
            last["graph"]["hits"] if last["mode"] == "Graph RAG"
            else last["vector"]["hits"] if last["mode"] == "Vector-only RAG"
            else (last["graph"]["hits"] or last["vector"]["hits"])
        )
        if selected_hits:
            with st.container(border=True):
                st.html("""
                <div class="section-heading">
                    <div>
                        <div class="section-title">📄 Retrieved Evidence</div>
                        <div class="section-subtitle">Top passages supporting the answer</div>
                    </div>
                </div>
                """)
                for hit in selected_hits[:6]:
                    src = hit.get("source_id", hit.get("doc_id", "Source"))
                    page = hit.get("page", "?")
                    score = float(hit.get("score", 0.0))
                    cid = hit.get("chunk_id", "")
                    text = hit.get("text", "")
                    url = hit.get("url", "")
                    with st.expander(f"{src}  ·  p.{page}  ·  score {score:.3f}"):
                        st.markdown(f"**Chunk:** `{cid}`")
                        st.write(text)
                        if url.startswith("http"):
                            st.markdown(f"[Open source document ↗]({url})")

    else:
        # Empty state before first query
        with st.container(border=True):
            st.html("""
            <div style="text-align:center;padding:40px 20px;">
                <div style="font-size:2.5rem;margin-bottom:14px;">🕸️</div>
                <div style="font-size:1rem;font-weight:700;color:#E2EAF5;margin-bottom:8px;">
                    Graph RAG Ready
                </div>
                <div style="font-size:.8rem;color:#a8b6c9;line-height:1.6;max-width:400px;margin:auto;">
                    Ask a question above to run retrieval across 373 chunks from
                    20 geopolitics documents using Vector search, Knowledge Graph
                    traversal, or both side-by-side.
                </div>
            </div>
            """)

            st.html("""
            <div style="margin:20px 0 6px;">
                <div style="font-size:.75rem;font-weight:700;color:#a8b6c9;
                            text-transform:uppercase;letter-spacing:.06em;margin-bottom:10px;">
                    ✨ SAMPLE QUESTIONS
                </div>
            </div>
            """)
            samples = [
                "Which country sourced grain from Brazil after disruptions in the Black Sea?",
                "When did India lift the broken rice export ban?",
                "What exceptions were made to India's wheat export ban?",
                "What role did the Black Sea Grain Initiative play for Ukraine?",
            ]
            c1, c2 = st.columns(2)
            for i, q in enumerate(samples):
                col = c1 if i % 2 == 0 else c2
                with col:
                    st.button(q, key=f"sample_{i}", use_container_width=True,
                              on_click=st.session_state.update,
                              args=({"question_input": q},))


# ── Right panel ───────────────────────────────────────────────────────────────
with panel_col:

    # KPI row
    k1, k2, k3 = st.columns(3)
    k1.metric("Nodes", metrics.get("node_count", 0))
    k2.metric("Edges", metrics.get("edge_count", 0))
    k3.metric("Uploads", upload_triple_count)

    # Graph visualisation
    with st.container(border=True):
        last = st.session_state.get("last_result")
        paths = last["graph"].get("paths", []) if last else []
        paths_actual = last["graph"].get("paths_actual", False) if last else False
        paths_label = "Reasoning Paths" if paths_actual else "Candidate Paths"

        st.html(f"""
        <div class="panel-title">
            <span class="panel-title-icon">⬡</span>
            Knowledge Graph — {paths_label}
        </div>
        """)

        if paths:
            st.graphviz_chart(graph_dot(paths), use_container_width=True)

            # Triples list
            st.html("""
            <div class="panel-title" style="margin-top:14px;">
                <span class="panel-title-icon">↔</span>
                Retrieved Triples
            </div>
            """)
            triples_html = ""
            for e in paths[:15]:
                triples_html += f"""
                <div class="triple-row">
                    <span class="triple-subj">{safe(e.get('subject',''))}</span>
                    <span class="triple-pred">{safe(e.get('predicate',''))}</span>
                    <span class="triple-obj">{safe(e.get('object',''))}</span>
                    <span class="triple-src">p.{safe(e.get('page','?'))}</span>
                </div>
                """
            st.html(f'<div class="panel-card" style="margin-top:0;">{triples_html}</div>')

            ids = sorted({e.get("chunk_id", "") for e in paths if e.get("chunk_id")})
            if ids:
                st.html(f"""
                <div class="small-note">
                    Evidence chunk IDs: {safe(', '.join(ids[:6]))}{'…' if len(ids) > 6 else ''}
                </div>
                """)
        else:
            st.html("""
            <div class="empty-state">
                No graph paths yet.<br>Ask a question to see knowledge graph traversal.
            </div>
            """)

    # Entity types breakdown
    entity_types = metrics.get("entity_types", {})
    if entity_types:
        with st.container(border=True):
            st.html("""
            <div class="panel-title">
                <span class="panel-title-icon">🏷️</span>
                Entity Types
            </div>
            """)
            rows_html = ""
            for etype, count in sorted(entity_types.items(), key=lambda x: -x[1]):
                rows_html += f"""
                <div style="display:flex;justify-content:space-between;
                            padding:7px 0;border-bottom:1px solid #1A2338;
                            font-size:.76rem;">
                    <span style="color:#B9C9DD;">{safe(etype)}</span>
                    <span style="color:#60A5FA;font-weight:700;">{count}</span>
                </div>
                """
            top = metrics.get("top_central_entities", [])
            if top:
                rows_html += f"""
                <div style="margin-top:10px;" class="small-note">
                    Top entities: {safe(', '.join(e[0] for e in top[:4]))}
                </div>
                """
            st.html(f'<div>{rows_html}</div>')


# ── Exports & analytics ───────────────────────────────────────────────────────
st.divider()

with st.container(border=True):
    st.html("""
    <div class="section-heading">
        <div>
            <div class="section-title">📊 Analytics &amp; Exports</div>
            <div class="section-subtitle">Download graph statistics, triples, and Q&amp;A comparison reports</div>
        </div>
    </div>
    """)

    stats_payload = {
        "project": "Group 110 — Global food security and export restrictions",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "node_count": metrics.get("node_count", 0),
        "edge_count": metrics.get("edge_count", 0),
        "entity_types": metrics.get("entity_types", {}),
        "relationship_types": metrics.get("relationship_types", {}),
        "top_central_entities": metrics.get("top_central_entities", []),
        "uploaded_chunks": len(upload_chunks),
        "uploaded_triples": upload_triple_count,
    }

    with st.expander("Graph statistics JSON", expanded=False):
        st.json(stats_payload)

    # Download buttons in a row
    dl1, dl2, dl3, dl4 = st.columns(4)

    with dl1:
        st.download_button(
            "⬇ Graph stats (JSON)",
            data=json.dumps(stats_payload, indent=2),
            file_name="group110_graph_statistics.json",
            mime="application/json",
            use_container_width=True,
        )

    triples_csv_rows = [{
        "subject": e.get("subject"), "predicate": e.get("predicate"),
        "object": e.get("object"), "chunk_id": e.get("chunk_id"),
        "source_id": e.get("source_id"), "page": e.get("page"),
        "source_url": e.get("source_url"), "evidence_quote": e.get("evidence_quote"),
        "confidence": e.get("confidence"),
    } for e in working_kg.edges]

    if triples_csv_rows:
        import pandas as pd
        with dl2:
            st.download_button(
                "⬇ Triples (CSV)",
                data=pd.DataFrame(triples_csv_rows).to_csv(index=False).encode("utf-8"),
                file_name="group110_graph_triples.csv",
                mime="text/csv",
                use_container_width=True,
            )

    history = st.session_state.get("qa_history", [])
    if history:
        with dl3:
            st.download_button(
                "⬇ Q&A report (JSON)",
                data=json.dumps(history, indent=2, ensure_ascii=False),
                file_name="group110_qa_comparison.json",
                mime="application/json",
                use_container_width=True,
            )
        import pandas as pd
        flat = [{
            "timestamp_utc":    h["timestamp_utc"],
            "question":         h["question"],
            "retrieval_mode":   h["retrieval_mode"],
            "vector_answer":    h["vector_answer"],
            "graph_answer":     h["graph_answer"],
            "vector_context_ids": ";".join(h["vector_context_ids"]),
            "graph_context_ids":  ";".join(h["graph_context_ids"]),
        } for h in history]
        with dl4:
            st.download_button(
                "⬇ Q&A report (CSV)",
                data=pd.DataFrame(flat).to_csv(index=False).encode("utf-8"),
                file_name="group110_qa_comparison.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # Q&A history table
    if history:
        st.html("""
        <div class="section-title" style="margin:18px 0 10px;font-size:.83rem;">
            💬 Q&amp;A History
        </div>
        """)
        import pandas as pd
        st.dataframe(
            pd.DataFrame([{
                "Question":      h["question"],
                "Mode":          h["retrieval_mode"],
                "Vector answer": h["vector_answer"][:120] + ("…" if len(h["vector_answer"]) > 120 else ""),
                "Graph answer":  h["graph_answer"][:120]  + ("…" if len(h["graph_answer"])  > 120 else ""),
            } for h in history]),
            use_container_width=True,
            hide_index=True,
        )

st.html("""
<div style="text-align:center;padding:16px 0 4px;font-size:.65rem;color:#a8b6c9;">
    Group 110 · Graph RAG Research Prototype ·
    Answers cite source passages — verify before use
</div>
""")
