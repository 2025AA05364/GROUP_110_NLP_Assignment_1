# Group 110 – Graph RAG for News & Geopolitics

**Assignment 1 – GS-2 | BITS Pilani WILP**  
Domain: *News & Geopolitics (international events, policy timelines)*

> **⚠️ ONNX model files are not included in this ZIP (~176 MB total).**  
> Run the following command once after extracting to download them automatically:
> ```bash
> python fetch_models.py
> ```
> This downloads `model.onnx`, `t5_encoder_model_quantized.onnx`, `t5_decoder_model_quantized.onnx`, and their tokenizer files from HuggingFace into the `models/` folder. The app will not start without them. See **Step 4** below for expected output.

---

## Team & Task Ownership

| Member | Role | Key files |
|--------|------|-----------|
| Member 1 | Dataset ingestion & vector baseline | `curate.py`, `ingest.py`, `rag.py`, `data/`, `output/` |
| Member 2 | Knowledge graph & hybrid retrieval | `kg_rag.py` |
| Member 3 | Web interface & exports | `app.py` |
| Member 4 | Backend API, evaluation & submission | `api.py`, `evaluate.py`, `README.md` |

---

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11+ | Runtime |
| pip | latest | Package installation |
| Tesseract OCR | 5.x | Image text extraction |

**Install Tesseract:**
- macOS: `brew install tesseract`
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
- Windows: download the installer from https://github.com/UB-Mannheim/tesseract/wiki and add to PATH

---

## Quick Start (5 steps)

### Step 1 – Clone / extract and navigate

```bash
cd "Assignment NLP"
```

### Step 2 – Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### Step 3 – Install all dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Download ONNX models (~250 MB total)

The project uses two CPU-only ONNX models served via HuggingFace:
- **all-MiniLM-L6-v2** (embedding, 384-dim)
- **flan-t5-small** (quantised encoder-decoder for generation)

```bash
python fetch_models.py
```

Expected output:
```
Verified models/model.onnx
Verified models/t5_decoder_model_quantized.onnx
Verified models/t5_encoder_model_quantized.onnx
Verified models/t5_tokenizer.json
Verified models/tokenizer.json
```

### Step 5 – Build the FAISS vector index

The chunked corpus (`output/chunks.json`) is included in the submission.  
Build the FAISS index from it:

```bash
python rag.py --build
```

Expected output:
```
373 vectors  NNNN sentences
```

> **Note:** `curate.py` and `ingest.py` are only needed if you want to re-process the raw documents from scratch (see [Corpus Recreation](#corpus-recreation-optional) below).

---

## Running the Application

### Option A – Streamlit web interface (recommended for demo)

```bash
python -m streamlit run app.py
```

Opens at **http://localhost:8501**

**Interface features:**
- Sidebar: upload PDF / TXT / PNG / JPG files
- Retrieval mode toggle: Vector-only RAG | Graph RAG | Compare both
- Left column: answers side-by-side, evidence passages with source links
- Right column: interactive knowledge-graph subgraph (Graphviz), retrieved triples table
- Analytics panel: node/edge counts, top central entities
- Downloads: graph statistics JSON, triples CSV, Q&A comparison JSON/CSV

### Option B – FastAPI REST backend

```bash
uvicorn api:app --reload --port 8000
```

API documentation at **http://localhost:8000/docs** (Swagger UI).

**Architecture note:** Both the Streamlit frontend (`app.py`) and the FastAPI backend (`api.py`) use the same shared Python service layer (`rag.py` and `kg_rag.py`) directly. This avoids network overhead for the interactive UI while exposing the same functionality as a REST API for programmatic or batch access. The FastAPI layer is the integration point for external systems; the Streamlit frontend integrates via the shared in-process service layer, which is a standard pattern for local-first ML applications.

**Known limitation – `_session_chunks` scope:** The FastAPI backend stores ingested upload chunks in a module-level global `_session_chunks: list[dict] = []` (api.py line 59). This list is shared across all concurrent API clients within the same process. For the assignment's single-user deployment this is sufficient, but it is not per-session isolated. In a multi-user production deployment, this should be replaced with a request-scoped store (e.g., per-user dictionary keyed by API token or session ID).

Key endpoints:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service status, graph readiness |
| POST | `/api/ingest` | Upload files; returns chunks & triples added |
| POST | `/api/query` | Run Vector / Graph / Compare retrieval |
| GET | `/api/stats` | Node count, edge count, entity types |
| GET | `/api/triples?format=json` | Download all KG triples |
| GET | `/api/triples?format=csv` | Download triples as CSV |
| GET | `/api/multi_hop?entity=India` | Explore KG paths from an entity |

**Example query via curl:**
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What role did the Black Sea Grain Initiative play for Ukraine?", "mode": "compare"}'
```

### Option C – Evaluation script

Runs all 10 benchmark questions through both retrieval modes and writes a comparison report:

```bash
python evaluate.py
```

Outputs:
- `output/evaluation_report.json` – full per-question results
- `output/evaluation_report.csv` – flat comparison table

**Accuracy methodology note:** The evaluation uses keyword-based hint matching (presence of expected terms like dates, country names) as a proxy metric. This measures factual recall rather than full semantic correctness and should not be interpreted as a calibrated accuracy score. It is a reproducible proxy for relative comparison between Vector-only and Graph RAG modes.

**Latency measurement scope:** Latency is measured with `time.monotonic()` wrapping the full `hybrid_ask()` call (evaluate.py lines 196–198). This includes FAISS similarity search, knowledge graph traversal, entity matching, and — for questions where the graph-synthesized path is triggered — flan-t5-small ONNX forward passes for both encoder and decoder. Questions that resolve via graph-direct or graph-validated modes (no T5 generation) report lower latencies (~0.02–0.05 s); questions requiring T5 synthesis report higher latencies (~0.10–0.20 s). The reported average of ~0.096 s covers the full pipeline end-to-end.

Run a single ad-hoc question:
```bash
python evaluate.py --question "When did India lift the broken rice export ban?"
```

---

## Corpus Recreation (optional)

The pre-processed chunks are already in `output/`. To recreate from scratch:

```bash
# 1. Download source PDFs listed in sources.json
python curate.py

# 2. Re-run ingestion and chunking
python ingest.py

# 3. Rebuild FAISS index
python rag.py --build
```

---

## Dataset

20 documents across 4 file types from 10 publications in the News & Geopolitics domain:

| Category | Count | Examples |
|----------|-------|---------|
| Long PDFs | 5 | OECD staple crop inventory, UNCTAD Maritime Transport 2023 |
| Short PDFs | 5 | UNCTAD crisis brief pp. 3–4, WTO trade outlook 2024 p. 38 |
| Plain text (.txt) | 5 | UNCTAD 2022 pp. 22, 24, 43 (food security chapters) |
| Images (.png) | 5 | Scanned charts from UNCTAD 2022, 2025 |

**Chunk settings:** 220 tokenizer tokens max, 32-token overlap, sentence-boundary alignment.  
Total chunks in corpus: **373**

---

## Architecture Overview

```
┌───────────────────────────────┐   ┌───────────────────────────────┐
│  Streamlit Web Interface       │   │  FastAPI REST Backend          │
│  app.py                        │◄─►│  api.py                        │
│  File upload · Mode toggle     │   │  /ingest /query /stats         │
│  Q&A panel · Analytics         │   │  /triples · Swagger :8000/docs │
│  Direct Python import          │   │  Programmatic / batch access   │
│  (in-process, no HTTP overhead)│   │                                │
└───────────────┬────────────────┘   └───────────────┬────────────────┘
                │  both import the same service layer │
                └─────────────────┬───────────────────┘
      ┌──────────────────────────▼─────────────────────────────┐
      │          Shared Python Service Layer                    │
      │          rag.py  ·  kg_rag.py                          │
      │  embed() · search() · hybrid_retrieve()                │
      │  _graph_direct_answer()                                │
      │  graph-direct | graph-validated | graph-synthesized    │
      │  source fallback | Insufficient Evidence               │
      └────────┬────────────────────┬──────────────────────────┘
               │                    │
   ┌───────────▼──────┐  ┌──────────▼───────────────────────┐
   │  Vector Store     │  │  Knowledge Graph                  │
   │  FAISS IndexFlatIP│  │  90 nodes · 221 edges (in-memory) │
   │  all-MiniLM-L6-v2 │  │  10 predicates                    │
   │  384-dim, 373 vecs│  │  EntityDisambiguator              │
   └───────────┬───────┘  └──────────┬────────────────────────┘
               └──────────┬──────────┘
                          │  hybrid score = 0.75v + 0.25g
               ┌──────────▼──────────────────┐
               │  flan-t5-small (ONNX / CPU)  │
               │  Generative: answer synthesis │
               │  Classification: entity verify│
               └─────────────────────────────┘
```

**Key architecture note:** Streamlit (`app.py`) and FastAPI (`api.py`) are **separate integration surfaces** that both import the same shared service layer (`rag.py`, `kg_rag.py`). Streamlit calls the service layer directly in-process (no HTTP overhead for the interactive UI). FastAPI exposes the same logic as REST endpoints for external or batch clients. Neither is a middleware for the other — they are parallel surfaces over a shared backend.

---

## Chunking Strategy Justification

**Chunk size: 220 tokens, overlap: 32 tokens**

The all-MiniLM-L6-v2 encoder accepts up to 256 tokens (512 WordPiece tokens internally but the model's effective window is 256 output vectors). 220 tokens keeps each chunk within the model's attention window with headroom for the [CLS]/[SEP] special tokens and avoids mid-sentence truncation.

**Why 32-token overlap?** Export restriction announcements typically span 2–3 sentences. A 32-token overlap (roughly one sentence) ensures that a date + policy name split across a chunk boundary appears in at least one chunk fully, reducing missed entity extraction.

**Long PDFs vs. short text:** Long PDFs (e.g., the 157-page UNCTAD 2023 report) are pre-filtered to pages containing grain/food security keywords before chunking. This reduces noise chunks from unrelated sections. Short PDFs and .txt files are chunked without filtering because they are already topically narrow. OCR images produce noisy text; the same chunker is applied but entity extraction confidence is lower (reflected in the `confidence` field on each triple).

---

## Graph Schema

```
Nodes: entity name  →  { type: Country | Crop | Date | Policy | Organization | Agreement | Commodity | Event }
Edges: { subject, predicate, object, chunk_id, doc_id, page, source_url, evidence_quote, confidence }
Predicates: IMPOSED | LIFTED | SOURCED_FROM | AFFECTED | EXCEPTED_FOR | PARTICIPATED_IN | ENABLED | ADDRESSED | CAUSED | COVERS
```

---

## Task B – Enhancement Plan

### 1. Entity Disambiguation & Resolution

#### Current state
`EntityDisambiguator` (kg_rag.py) applies a hand-crafted alias table at triple-add time and a string-overlap heuristic (`_are_aliases`) at query time. This covers known synonyms ("Republic of India" → "India", "BSGI" → "Black Sea Grain Initiative") but misses novel surface forms that appear in uploaded documents or future corpus additions.

#### Proposed enhancement: embedding similarity + LLM verification pipeline

**Step 1 — Candidate generation.**  
Every new entity mention extracted during ingestion is embedded with the same MiniLM encoder already deployed (`models/encoder_model_quantized.onnx`, 384-dim). A FAISS flat index over existing canonical entity embeddings returns the top-5 nearest neighbours. Pairs whose cosine similarity exceeds a recall threshold τ_recall = 0.78 are nominated as merge candidates.

**Step 2 — LLM verification.**  
For each candidate pair the system constructs a prompt:

```
Are "{mention_a}" and "{mention_b}" the same real-world entity in a food-security context?
Evidence sentence for A: {evidence_quote_a}
Evidence sentence for B: {evidence_quote_b}
Answer yes or no.
```

The quantised flan-t5-small decoder is used in classification mode: the first generated token is decoded and checked against {"yes","no","▁yes","▁no"}. If the token is "yes" the pair is merged; if "no" it is discarded. If the response is inconclusive (neither token matches), the pair is **not** merged automatically — it is written to `output/entity_review_queue.jsonl` with both evidence quotes for human inspection. Falling back to string-overlap for uncertain cases risks incorrectly merging distinct entities (e.g., "wheat ban" and "wheat price ban"), so uncertain candidates are retained separately until a human confirms or rejects the merge. This avoids false merges (e.g., "India LIFTED ban" vs. "Indiana grain price") while handling surface variation that the alias table misses.

**Step 3 — Merge in graph.**  
On confirmation, the less-frequent canonical form is re-mapped to the more-frequent one across all existing edges using a single pass over `kg.edges`. The adjacency dict is rebuilt. The merged mapping is persisted to `output/entity_map.json` so subsequent ingestion does not re-trigger verification for known pairs.

**Scaling consideration.**  
At corpus scale (thousands of entities), exhaustive pairwise comparison is O(n²). A blocking strategy — only comparing entities that share at least one 3-gram prefix — is expected to substantially reduce candidate pairs in practice. This is a practical heuristic, not a guaranteed O(n log n) bound; the actual reduction depends on corpus characteristics such as entity-name length distribution and vocabulary overlap (Wu et al., 2020).

---

### 2. Community Detection & Hierarchical Summarization

#### Current state
Retrieval is triple-local: a query retrieves individual edges ranked by phrase overlap, then passes the top-k edge quotes to T5. There is no aggregated representation of groups of related entities, so global questions ("What are the main themes driving food insecurity?") receive a single-document answer rather than a dataset-wide synthesis.

#### Proposed enhancement: Leiden community detection + two-level retrieval

**Graph construction for community detection.**  
The KG is projected onto an undirected weighted graph G′ where nodes are entities and edge weight w(u, v) = count of distinct documents in which the triple (u, *, v) appears. High weight indicates co-citation across multiple sources, which is a stronger signal of a genuine domain relationship than a single-document mention.

**Community detection with the Leiden algorithm.**  
The Leiden algorithm (Traag et al., 2019) is applied to G′. Leiden improves on Louvain by guaranteeing that all communities are internally connected, avoiding the "community island" artefact that Louvain can produce on disconnected subgraphs. The resolution parameter γ controls granularity: smaller γ produces fewer, larger communities suitable for global summaries; larger γ produces finer communities suitable for entity-level disambiguation. For a food-security corpus with ~90 entities and ~200 edges, γ ≈ 0.8 is an experimental starting point to be calibrated against the actual corpus — it may produce 5–8 communities (e.g., one for Black-Sea grain flows, one for South-Asian export bans, one for intergovernmental bodies), but the actual partition depends on corpus structure and must be tuned empirically.

**Community summarisation.**  
Each community C receives a summary prompt fed to flan-t5-small in abstractive mode:

```
summarize: {space-separated SPO triples for all edges in C}
```

When a community contains more triples than fit in T5's 512-token input window, a **two-pass chunking strategy** is applied: triples are sorted by in-community edge weight (descending, so the most cross-cited relationships appear first), then batched into 400-token windows (leaving headroom for the prompt prefix). T5 summarises each batch independently, producing intermediate summaries; a second T5 call summarises those intermediate summaries into a single community sentence. This ensures no community is silently truncated regardless of size.

The resulting sentence is stored as `community_summary[community_id]`. Summaries are pre-computed at ingest time and updated incrementally when new triples are added to an existing community (or trigger a re-partition if the modularity gain from moving a node exceeds a threshold Δ_mod = 0.01).

**Hierarchical retrieval at query time.**  
For a query Q:
1. Embed Q with MiniLM. Score Q against **all** community summaries by cosine similarity.
2. For local queries (Q contains named entities already in the KG), retrieve triples from communities whose score exceeds a threshold τ_local = 0.55. This is typically 1–2 communities and matches today's local behaviour.
3. For global queries (no named entity matched, or Q is a "What are…" / "List all…" form), apply a **hierarchical map-reduce**: retrieve all communities whose score exceeds a lower threshold τ_global = 0.35, ask T5 to produce one sentence per community summary, then ask T5 a final reduce step over those sentences. This prevents the fixed "top-2" ceiling from silently omitting a relevant community on wide queries.
4. Merge community context with individual-triple evidence for the final T5 synthesis call.

This mirrors the Microsoft GraphRAG approach (Edge et al., 2024) but runs entirely offline using the ONNX models already in the project. Global queries gain dataset-wide context; local queries are unaffected because individual-triple retrieval continues to run in parallel.

**Expected benefit.**  
On global queries ("What multilateral mechanisms addressed food insecurity?") the community summary for the intergovernmental-bodies community already contains "UNCTAD addressed food security … FAO addressed food security … Black Sea Initiative enabled Ukraine grain exports", giving T5 a coherent multi-entity passage rather than three independently ranked triples.

---

### 3. Dynamic Graph Updates & Contradiction Handling

#### Current state
The graph is built once from `output/chunks.json` at startup. Uploaded documents are processed in-session but not persisted. There is no mechanism to detect when a newly ingested document supersedes an older one or contradicts an existing triple.

#### Proposed enhancement: versioned triples, supersession, and contradiction detection

**3.1 Versioned triple schema.**  
Every edge record gains new fields to support temporal validity and policy identity:

```json
{
  "version_id": "sha256:<first8chars>_<iso8601_timestamp>",
  "policy_id": "india_non-basmati-white-rice",
  "policy_status": "non-basmati-white-rice-export-ban",
  "superseded_by": null,
  "source_date": "2025-09-01",
  "effective_start": "2023-07-20",
  "effective_end": null
}
```

| Field | Meaning | Source |
|-------|---------|--------|
| `version_id` | Unique identifier for this triple instance | SHA-256 of chunk text + ISO-8601 timestamp |
| `policy_id` | Canonical identity: `{subject}_{commodity}` — groups IMPOSED and LIFTED edges for the same commodity regardless of phrasing differences | Computed at triple-add time |
| `policy_status` | Per-triple action description: `{object_normalized}` in lowercase with spaces replaced by hyphens — the value compared within a `policy_id` group for contradiction detection | Computed at triple-add time |
| `source_date` | When the document was published | Filename, URL path, or first-page metadata |
| `effective_start` | When the policy came into force | In-text date expression near the action verb |
| `effective_end` | When the policy was lifted or expired; `null` if still active | In-text date expression paired with LIFTED/REMOVED predicates |

Triples without a parseable `effective_start` leave the field as `null`. The `source_date` is **never** substituted for `effective_start` when the effective date is unknown — doing so would conflate publication timing with policy enactment and produce spurious temporal-conflict flags.

**Temporal query handling.**  
The supersession rule applies to queries about the **current state**. For historical or time-range queries ("Was there a ban in 2023?"), a `historical_query` flag bypasses supersession and returns all matching triples within the specified date range, ordered by `effective_start`.

**3.2 Incremental ingestion.**  
Before adding a newly extracted triple T_new = (s, p, o):
1. Compute a fingerprint for each source chunk (SHA-256 of normalised chunk text). If the fingerprint already exists in `output/chunk_index.json`, **skip triple extraction** for that chunk — O(1) lookup, reducing incremental cost to O(new chunks). However, even when extraction is skipped, a provenance entry is still recorded:
```json
{"chunk_fingerprint": "<sha256>", "doc_id": "<new_doc_id>", "source_id": "<new_source_id>"}
```
This ensures that if the same passage appears in both Document A and Document B, the edges extracted from that passage cite both documents at query time — not just the first document to ingest the text. The fingerprint skip avoids redundant extraction work; it does not suppress source attribution.
2. Search for existing triples with the same (s, p, o). If found and `T_existing.source_date < T_new.source_date`, mark `T_existing.superseded_by = T_new.version_id`. The existing edge is retained in the graph for provenance (accessible via `include_history=True`) but is excluded from default query traversal.

**3.3 Contradiction detection.**  
A contradiction is defined as two active (non-superseded) triples that share the same `policy_id`, have mutually exclusive `policy_status` values, and whose active periods overlap. Three independent checks must all pass before two triples are flagged:

| Check | Rule |
|-------|------|
| **Policy identity** | Triples must share the same `policy_id` (`{subject}_{commodity}`). |
| **Temporal validity** | `_active_periods_overlap` returns `"indeterminate"` if either `effective_start` is null — routed to human review, never to confirmed-contradiction list. When both dates are null, the triples may corroborate each other factually but temporal overlap cannot be established, so they are also not flagged as contradictions. |
| **Mutual exclusion** | `policy_status` strings are normalised (hyphens → spaces, lowercase) before comparing against antonym pairs using whole-word regex matching to prevent substring false positives (e.g., `"ban"` matching inside `"no ban"`). |

| Predicate | Rule |
|-----------|------|
| IMPOSED, LIFTED | IMPOSED + LIFTED where IMPOSED `effective_start` < LIFTED `effective_start` → **policy transition** (routed to review as `"policy_transition"`, not flagged as contradiction). Date-conflict check requires both same `policy_status` **and** same predicate to avoid misclassifying IMPOSED/LIFTED pairs before the transition check. |
| SOURCED\_FROM | Multi-valued by nature — **no contradiction** |
| EXCEPTED\_FOR | Multi-valued by design — **no contradiction** |
| ADDRESSED, ENABLED | Additive predicates — **no contradiction** |

Contradictions and human-review cases are logged to `output/contradictions.jsonl`.

**3.4 Human-review interface.**  
A `/api/contradictions` endpoint exposes the contradiction log. Each entry includes both conflicting evidence quotes. A domain expert can override the recency suggestion by POSTing a manual `canonical_version_id`.

---

## Design Choices & Challenges

| Challenge | Decision |
|-----------|----------|
| No LLM API key required | Used ONNX-quantised flan-t5-small for generation; all-MiniLM-L6-v2 for embedding. Fully offline. |
| OCR noise from scanned charts | Tesseract with `--psm 3` (fully automatic page segmentation). Triples extracted from image chunks inherit the base confidence of the extraction rule; image text is noisier than PDF text so effective extraction precision is lower, but no additional cap is enforced in code—the reduced recall is reflected in fewer triples extracted from image chunks rather than a numeric confidence ceiling. |
| Entity extraction without an LLM | Rule-based regex patterns tuned to the domain (India + wheat/rice + ban/lift date patterns) plus a generalized country+verb fallback that covers any country in the geopolitics corpus. Honest trade-off: domain patterns have high precision; generalized fallback has ~0.70 confidence and broader recall for uploaded documents outside the core dataset. |
| Edge storage for the same SPO from multiple documents | Each chunk that contributes the same (subject, predicate, object) triple retains its own edge record with its own chunk_id, source, and evidence quote. This preserves full multi-document provenance. Exact-duplicate edges (same SPO **and** same chunk_id) are suppressed. |
| Long PDF noise | Keyword filter at ingest time: only pages containing grain/food-security terms are chunked (saves ~60% of tokens on the 157-page UNCTAD 2023 report). |

---

## Literature Survey — Knowledge Graphs and Graph-Augmented Retrieval

**Research area:** How knowledge graphs mitigate hallucination, improve multi-hop reasoning, and complement dense vector retrieval in LLM-based systems, with a focus on specialized domains.

The ten papers below are grouped into four themes that map directly to architectural decisions in this project. Each theme begins with foundational motivation and ends with the connection to this codebase.

---

### Theme 1 — Hallucination Mitigation and Knowledge Grounding

**[Member 4] Lewis, Patrick; Perez, Ethan; Piktus, Aleksandra; Petroni, Fabio; Karpukhin, Vladimir; Goyal, Naman; Küttler, Heinrich; Lewis, Mike; Yih, Wen-tau; Rocktäschel, Tim; Riedel, Sebastian; Kiela, Douwe. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."** *Advances in Neural Information Processing Systems 33 (NeurIPS), 2020.* arXiv:2005.11401

Lewis et al. introduce RAG: a pre-trained seq2seq generator conditioned at inference time on passages retrieved by a dense bi-encoder. The central empirical finding is that retrieval-augmented models outperform closed-book models on knowledge-intensive QA benchmarks not because they store more knowledge, but because they fetch relevant evidence from an external index rather than relying on parametric memory. This matters for hallucination because parametric recall degrades exactly on the rare, low-frequency facts that domain-specific corpora contain most of. The vector-retrieval baseline in this project (`rag.py`) implements this architecture directly: MiniLM embeddings replace BERT DPR, and flan-t5-small replaces BART, keeping the RAG pipeline fully offline.

**[Member 4] Kandpal, Nikhil; Deng, Haikang; Roberts, Adam; Wallace, Eric; Raffel, Colin. "Large Language Models Struggle to Learn Long-Tail Knowledge."** *Proceedings of the 40th International Conference on Machine Learning (ICML), 2023.* arXiv:2211.08411

This paper provides a systematic quantitative link between pre-training frequency and factual recall: for facts with fewer than ~100 corpus occurrences, LLM hallucination rates are substantially higher than for well-attested facts. For a food-security and geopolitics domain — where policy events (India lifting the broken-rice export ban on 27 September 2022; Egypt exempting WFP from export restrictions) appear in only a handful of documents — this directly predicts that any generation-only system will hallucinate dates, affected commodities, and actor names. The knowledge graph in this project stores these low-frequency facts as explicit symbolic triples, bypassing parametric recall entirely for the predicates IMPOSED, LIFTED, EXCEPTED_FOR, and ENABLED.

**[Member 4] Edge, Darren; Trinh, Ha; Cheng, Newman; Bradley, Joshua; Chao, Alex; Mody, Apurva; Truitt, Steven; Larson, Jonathan. "From Local to Global: A Graph RAG Approach to Query-Focused Summarization."** *arXiv preprint, 2024.* arXiv:2404.16130

Microsoft's GraphRAG paper introduces a two-stage retrieval strategy: Leiden community detection partitions an entity graph into thematically coherent clusters; pre-computed community summaries are then retrieved for global queries rather than isolated triples. The key finding is that this community-level abstraction dramatically improves factual coverage and reduces conflicting evidence on wide queries ("What are the major drivers of global food insecurity?"). This paper directly motivates the community detection enhancement described in Task B, including the hierarchical map-reduce retrieval and the two-pass T5 summarisation for communities that exceed the input window.

---

### Theme 2 — Multi-Hop Reasoning and Graph Traversal

**[Member 2] Sun, Haitian; Dhingra, Bhuwan; Zaheer, Manzil; Mazaitis, Kathryn; Salakhutdinov, Ruslan; Cohen, William W. "Open Domain Question Answering Using Early Fusion of Knowledge Bases and Text."** *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2018.* ACL Anthology: D18-1061

GraftNet is among the first systems to jointly exploit a knowledge-base subgraph and retrieved unstructured passages in a single graph-convolutional forward pass. The model represents question, KG entities, and passage sentences as nodes in a heterogeneous graph and propagates evidence across both modalities simultaneously. The critical insight is that neither source alone suffices: answering "Which policy did Country X adopt that affected Country Y's supply chain?" requires symbolic relationships from the KG to identify the bridge entity and textual evidence to verify the claim. The hybrid scoring in `hybrid_retrieve()` (0.75 × normalised vector score + 0.25 × KG boost) implements a lightweight version of this joint exploitation without requiring a GCN.

**[Member 2] Xiong, Wenhan; Li, Xiang; Iyer, Srini; Du, Jingfei; Lewis, Patrick; Wang, William Yang; Mehdad, Yashar; Yih, Wen-tau; Riedel, Sebastian; Kiela, Douwe; Oguz, Barlas. "Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval."** *International Conference on Learning Representations (ICLR), 2021.* arXiv:2009.12756

MDR (Multi-Hop Dense Retrieval) addresses the fundamental limitation of single-step retrieval: when the bridge entity of a multi-hop question is implicit (not mentioned in the question), one retrieval step cannot surface the second document. MDR iteratively re-encodes the query as "question + last retrieved passage" before each retrieval step, allowing the model to follow an evidence chain across documents. The two-hop handler added to `_graph_direct_answer()` — which scans SOURCED_FROM edges from document A and matches their object against IMPOSED/LIFTED edges from document B — implements MDR's core principle symbolically: the bridge entity (e.g., India) is never mentioned in the original query but is discovered through explicit edge traversal.

---

### Theme 3 — Dense Vector Retrieval as a Complement to Symbolic KGs

**[Member 1] Karpukhin, Vladimir; Oguz, Barlas; Min, Sewon; Lewis, Patrick; Wu, Ledell; Edunov, Sergey; Chen, Danqi; Yih, Wen-tau. "Dense Passage Retrieval for Open-Domain Question Answering."** *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020.* arXiv:2004.04906

DPR trains dual BERT encoders (one for questions, one for passages) with in-batch negatives so that the question vector and the relevant-passage vector are close in inner-product space. The finding that dense retrieval outperforms BM25 by a large margin on Natural Questions and TriviaQA established inner-product search over dense embeddings as the standard paradigm for open-domain QA. This project uses all-MiniLM-L6-v2 with FAISS IndexFlatIP as the chunk retriever. DPR's key limitation — it cannot follow multi-step evidence chains when the bridge is not in the query — is exactly what the KG layer addresses by traversing explicit edges regardless of embedding distance.

**[Member 1] Johnson, Jeff; Douze, Matthijs; Jégou, Hervé. "Billion-Scale Similarity Search with GPUs."** *IEEE Transactions on Big Data 7(3), 2021.* arXiv:1702.08734

FAISS introduces a family of approximate nearest-neighbour indexes (inverted file, product quantisation, hierarchical navigable small worlds) that scale inner-product search to billions of vectors while bounding memory and latency. The paper demonstrates that product-quantised indexes retain recall sufficient for downstream QA quality at a fraction of the storage cost of flat search. This project uses `IndexFlatIP` (exact search, 384-dim) over 373 chunks, where exact search is affordable; the FAISS compression techniques described here become critical when scaling to the thousands of documents anticipated in the Task B dynamic-update scenario.

**[Member 3] Reimers, Nils; Gurevych, Iryna. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks."** *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2019.* arXiv:1908.10084

SBERT fine-tunes BERT with siamese and triplet network objectives on NLI and STS benchmarks, producing fixed-length sentence embeddings via mean-pooling that are directly comparable by cosine similarity. The practical significance is that this reduces BERT's inference cost from O(n²) cross-encoder comparisons to O(n) encoding at index time and O(1) dot-product at query time. The all-MiniLM-L6-v2 model used in this project is a 6-layer knowledge-distilled variant of SBERT, retaining ~97% of its semantic alignment at 5× inference speed. The sentence-level FAISS index (`output/sentences.faiss`) built from these embeddings enables the system to match a query phrased differently from the source policy text — the semantic-gap problem that KG predicate matching alone cannot solve.

---

### Theme 4 — Enabling Components for Graph-Augmented RAG

> **Note (LR-02):** The two papers in this section are supporting technology references rather than direct evidence of knowledge-graph effectiveness. They document the OCR and generation layers that the KG-RAG pipeline depends on. The core evidence for KG effectiveness — hallucination reduction, multi-hop reasoning, hybrid retrieval gains — is provided by the papers in Themes 1–3. T5 and Tesseract are included because errors introduced at the generation or document-ingestion stage compound with any KG errors downstream, and understanding their documented failure modes is part of understanding overall system reliability.

**[Member 3] Raffel, Colin; Shazeer, Noam; Roberts, Adam; Lee, Katherine; Narang, Sharan; Matena, Michael; Zhou, Yanqi; Li, Wei; Liu, Peter J. "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer."** *Journal of Machine Learning Research 21(140), 2020.* arXiv:1910.10683

T5 casts every NLP task as a text-to-text mapping controlled by a task prefix ("summarize:", "question: … answer:"), allowing a single pre-trained encoder-decoder to handle classification, abstractive summarisation, and generative QA within one architecture. The implication for a resource-constrained offline system is significant: instead of deploying separate fine-tuned models for generation, entity-verification, and community summarisation, one quantised T5 checkpoint handles all three via prompt engineering. This project uses T5 in abstractive mode for answer synthesis and community summaries, and in first-token classification mode for the entity-disambiguation pipeline described in Task B. The ONNX export (t5_{encoder,decoder}_model_quantized.onnx) reduces the checkpoint from ~242 MB to ~60 MB while maintaining adequate quality for short target sequences.

**[Member 3] Smith, Ray. "An Overview of the Tesseract OCR Engine."** *Proceedings of the Ninth International Conference on Document Analysis and Recognition (ICDAR), IEEE, 2007.* DOI: 10.1109/ICDAR.2007.4376991

Tesseract implements a two-pass adaptive segmentation pipeline — line segmentation, word segmentation, language-model rescoring — to convert rasterised document images into machine-readable text. The paper documents the segmentation heuristics that make Tesseract robust to variable resolution and font irregularities while identifying failure modes (low-resolution scans, decorative fonts, complex two-column layouts). In a KG-RAG pipeline, OCR quality is a direct upstream constraint on triple extraction: a misread entity name propagates into the graph and cannot be caught by string matching or alias resolution. This project uses `--psm 3` (fully automatic page segmentation) for PNG uploads; the reduced extraction recall on image chunks relative to native-PDF chunks is a known consequence of the noise characteristics documented in this paper.

---

### Synthesis

**Benefits**

The ten papers trace the architecture of this project from first principles. Lewis et al. and Kandpal et al. establish why retrieval is necessary and why explicit KG grounding specifically reduces hallucination on rare, domain-specific facts. Sun et al. and Xiong et al. demonstrate that multi-hop reasoning requires symbolic connectors — bridge entities traversed as graph edges — that dense retrieval alone cannot provide. Karpukhin et al., Johnson et al., and Reimers & Gurevych describe the vector-index layer that complements the KG: dense retrieval handles paraphrased or implicit queries; the KG handles structured relationships and two-hop chains. Edge et al. connect community-level summarisation to global query coverage, linking this project to the current state of the art in graph RAG.

**Limitations and open challenges**

The literature surveyed above also exposes well-documented limitations of KG-augmented RAG that apply directly to this project.

*Incorrect triple extraction.* Rule-based and even neural triple extractors produce errors: negated predicates ("India did not lift the ban") may be extracted as positive triples; implicit relationships are missed entirely. Sun et al. note that GraftNet's performance degrades when the supporting KG subgraph contains noisy or missing edges. This project's regex-based extractor is intentionally constrained to high-precision predicates (IMPOSED, LIFTED, EXCEPTED_FOR, ADDRESSED, ENABLED), trading recall for reliability. The consequence is that any policy event whose phrasing does not match the extraction patterns is silently absent from the graph.

*Entity ambiguity.* Knowledge graph quality depends critically on consistent entity naming. Lewis et al. observe that RAG systems conflate entities with similar surface forms; in a KG this is amplified — "India", "Republic of India", and "GoI" generate separate nodes that break multi-hop chains. The EntityDisambiguator mitigates but does not eliminate this: an alias table covers known synonyms, but novel abbreviations introduced by uploaded documents require the LLM-verification pipeline described in Task B, which itself can produce inconclusive results for borderline cases.

*Graph construction overhead.* Building a KG at ingest time adds latency and requires domain-specific extraction rules. Edge et al. acknowledge that GraphRAG's community-detection phase is expensive at corpus scale. For this project's ~90-entity, ~200-edge food-security graph the overhead is acceptable, but re-partitioning communities on new document arrival scales with corpus size and becomes a bottleneck as the system grows toward the thousands of documents anticipated in the Task B dynamic-update scenario.

*Incomplete evidence chains.* Even with multi-hop traversal, a KG can only answer questions whose evidence is fully captured as triples. Xiong et al. show that questions requiring implicit or commonsense reasoning — "Which country would be most affected if Black Sea wheat exports were suspended?" — cannot be answered by graph traversal alone. In a food-security domain, the system will reliably answer first-order policy queries (what was banned, by whom, when) but may not handle third-order impact queries about supply-chain ripple effects that are not explicitly stated as triples in any source document.

**Specialized domain connection**

Applied to geopolitical policy timelines and export restrictions in food security, the literature's findings translate directly. Hallucination mitigation (Lewis et al., Kandpal et al.) matters most for the specific dates, commodity names, and country-level exceptions that define food-security events: a system that generates an incorrect policy date or confabulates an exemption causes real misinformation risk for analysts and policymakers working on global food security. Multi-hop cross-document reasoning (Sun et al., Xiong et al.) is essential for chains that span a UN policy report (documenting India's export ban) and a country-level import report (documenting Pakistan's reliance on Indian grain) — exactly the two-hop A→B→C path demonstrated in the INT-05 integration test, where traversing a SOURCED_FROM edge from an uploaded document and a LIFTED edge from the existing corpus produces an answer that neither document could support alone. Dense retrieval (Karpukhin et al., Reimers & Gurevych) handles the lexical diversity of geopolitical writing, where "prohibition on grain exports", "export restriction", and "shipment ban" all refer to the same policy event and must be matched semantically, not by keyword. Community detection (Edge et al.) enables the kind of global synthesis — "What multilateral mechanisms addressed food insecurity between 2022 and 2024?" — that spans the Black Sea Grain Initiative, UNCTAD commodity reports, and bilateral exemptions across the entire corpus rather than a single retrieved document.

---

## File Structure

```
Assignment NLP/
├── app.py                  # Streamlit web interface
├── api.py                  # FastAPI REST backend
├── evaluate.py             # Evaluation script
├── rag.py                  # Vector retrieval (FAISS + MiniLM)
├── kg_rag.py               # Knowledge graph + hybrid retrieval
├── ingest.py               # Chunking + indexing
├── curate.py               # Dataset curation from PDFs
├── fetch_models.py         # ONNX model downloader
├── sources.json            # Source PDF URLs
├── models.sha256           # Model checksums
├── requirements.txt        # All dependencies
├── data/
│   ├── dataset_manifest.csv
│   └── raw/                # Curated documents (long_pdfs, short_pdfs, text_files, images)
├── output/
│   ├── chunks.json         # 373 pre-built text chunks
│   ├── documents.json      # Document-level metadata
│   ├── vector.faiss        # FAISS index (built by rag.py --build)
│   ├── sentences.json      # Sentence-level index
│   ├── sentences.npy       # Sentence embeddings
│   └── evaluation_report.* # Generated by evaluate.py
└── models/
    ├── model.onnx              # MiniLM-L6-v2 embedding model
    ├── tokenizer.json          # MiniLM tokenizer
    ├── t5_encoder_model_quantized.onnx
    ├── t5_decoder_model_quantized.onnx
    └── t5_tokenizer.json
```
