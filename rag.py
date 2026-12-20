"""CPU-only dense retrieval and local FLAN-T5 generation."""

import re
import json, sys, hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np, faiss, onnxruntime as ort
from tokenizers import Tokenizer

base = Path("output")
data = (base / "chunks.json").read_bytes()
chunks = json.loads(data)
digest = hashlib.sha256(data).hexdigest()
tok = Tokenizer.from_file("models/tokenizer.json")
tok.no_truncation()
tok.enable_padding()


@lru_cache(None)
def model(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(
        "models/" + name + ".onnx", options, providers=["CPUExecutionProvider"]
    )


def embed(texts):
    batch = tok.encode_batch(texts)
    ids = np.array([e.ids for e in batch], dtype=np.int64)
    if ids.shape[1] > 256:
        raise ValueError("Please shorten the input to 256 tokens.")
    mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
    states = model("model").run(
        None,
        dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids)),
    )[0]
    vectors = (states * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    vectors = vectors.astype("float32")
    faiss.normalize_L2(vectors)
    return vectors


def build():
    index = faiss.IndexFlatIP(384)
    for i in range(0, len(chunks), 16):
        index.add(embed([c["text"] for c in chunks[i : i + 16]]))
    faiss.write_index(index, "output/vector.faiss")
    (base / "index.sha256").write_text(digest)
    # Index sentences separately so a short answer can point back to its full passage.
    candidates = {}
    for h in chunks:
        for sent in re.split(r"(?<=[.!?])\s+|•", h["text"]):
            sent = sent.strip()
            if len(sent) >= 35:
                candidates.setdefault(sent, h)

    sentences = list(candidates)
    vectors = np.vstack(
        [embed(sentences[i : i + 16]) for i in range(0, len(sentences), 16)]
    )
    np.save(base / "sentences.npy", vectors)
    ids = {h["chunk_id"]: i for i, h in enumerate(chunks)}
    (base / "sentences.json").write_text(
        json.dumps([(s, ids[h["chunk_id"]]) for s, h in candidates.items()])
    )
    print(index.ntotal, "vectors", len(sentences), "sentences")


def search(q, k=5):
    if not q.strip():
        raise ValueError("Empty question")
    if (base / "index.sha256").read_text() != digest:
        raise ValueError("Rebuild index")
    index = faiss.read_index("output/vector.faiss")
    scores, rows = index.search(embed([q]), min(k, index.ntotal))
    return [dict(chunks[i], score=float(s)) for s, i in zip(scores[0], rows[0])]


def generate(q, hits):
    tokenizer = Tokenizer.from_file("models/t5_tokenizer.json")
    prompt = (
        "Read this and answer the question. "
        + hits[0]["passage"]
        + " Question: "
        + q
        + " Answer:"
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids[:510]
    x = np.array([ids + [1]], dtype=np.int64)
    mask = np.ones_like(x)
    hidden = model("t5_encoder_model_quantized").run(
        None, dict(input_ids=x, attention_mask=mask)
    )[0]
    result = [0]
    for step in range(48):
        logits = model("t5_decoder_model_quantized").run(
            ["logits"],
            dict(
                input_ids=np.array([result], dtype=np.int64),
                encoder_attention_mask=mask,
                encoder_hidden_states=hidden,
            ),
        )[0]
        nxt = int(logits[0, -1].argmax())
        if nxt == 1:
            break
        result.append(nxt)
    return tokenizer.decode(result)


def ask(q):
    hits = search(q, 5)
    if hits[0]["score"] < 0.32:
        return dict(answer="Insufficient evidence — no closely-matching passages found in the corpus for this query. The vector similarity score is below the retrieval threshold. Try Graph RAG mode, which can reason across multiple documents for multi-hop questions.", evidence=hits[:5], context_ids=[])
    rows = json.loads((base / "sentences.json").read_text())
    sentences = [r[0] for r in rows]
    candidates = {sent: chunks[i] for sent, i in rows}
    scores = np.load(base / "sentences.npy") @ embed([q])[0]
    ranked = []
    for idx in np.argsort(-scores):
        sent = sentences[idx]
        hit = candidates[sent]
        if not any(a["chunk_id"] == hit["chunk_id"] for a in ranked):
            ranked.append(
                dict(
                    hit,
                    score=float(scores[idx]),
                    passage=sent,
                    sentence_score=float(scores[idx]),
                )
            )
        if len(ranked) == 5:
            break
    for h in hits:
        if not any(r["chunk_id"] == h["chunk_id"] for r in ranked):
            ranked.append(h)
    if ranked[0]["score"] < 0.65:
        return dict(answer="Insufficient evidence — the retrieved passages do not contain a high-confidence answer for this query. The best-matching passage scored below the confidence threshold. Graph RAG mode may answer this question using knowledge-graph reasoning.", context_ids=[], evidence=ranked)
    passage = ranked[0]["passage"]
    draft = generate(q, ranked).strip()
    supported = (
        len(draft.split()) >= 3
        and len(re.findall(r"\b(?:19|20)\d{2}\b", passage)) < 2
        and len(draft) >= 3
        and draft.lower() in passage.lower()
    )
    return dict(
        answer=draft if supported else passage,
        mode="model excerpt" if supported else "source fallback",
        draft=draft,
        context_ids=[ranked[0]["chunk_id"]],
        evidence=ranked,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    else:
        print(json.dumps(ask(" ".join(sys.argv[1:])), indent=2))
