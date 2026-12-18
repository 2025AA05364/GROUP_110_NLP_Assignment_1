import csv, fitz, subprocess, re, json, hashlib
from pathlib import Path
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("models/tokenizer.json")
tokenizer.no_truncation()
tokenizer.no_padding()
docs = []
chunks = []
out = Path("output")
out.mkdir(exist_ok=True)
for row in csv.DictReader(open("data/dataset_manifest.csv")):
    path = Path(row["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    if path.suffix == ".pdf":
        pages = [p.get_text() for p in fitz.open(path)]
    elif path.suffix == ".txt":
        pages = [path.read_text(encoding="utf8")]
    else:
        pages = [
            subprocess.check_output(
                ["tesseract", str(path), "stdout", "-l", "eng"], text=True
            )
        ]
    record = dict(row, pages=[])
    for page, s in enumerate(pages, int(row["first_page"])):
        s = " ".join(re.sub(r"[\x00-\x1f\ue000-\uf8ff]", " ", s).split())
        record["pages"].append(dict(page=page, text=s))
        # Limit broad market reports to pages with grain or food policy evidence.
        if row["category"] == "long_pdfs" and not re.search(
            r"\b(wheat|rice|grains?|cereals?|food security|export (restrictions?|bans?))\b",
            s,
            re.I,
        ):
            continue
        offsets = tokenizer.encode(s, add_special_tokens=False).offsets
        start = 0
        while start < len(offsets):
            end = min(start + 220, len(offsets))
            if end < len(offsets):
                for j in range(end, start + 149, -1):
                    if s[offsets[j - 1][1] - 1] in ".!?":
                        end = j
                        break
            a, b = offsets[start][0], offsets[end - 1][1]
            chunk_id = (
                f"{row['doc_id']}-p{page:03}-{a:05}-"
                + hashlib.sha256(s[a:b].encode()).hexdigest()[:10]
            )
            chunks.append(
                dict(
                    chunk_id=chunk_id,
                    doc_id=row["doc_id"],
                    source_id=row["source_id"],
                    page=page,
                    start=a,
                    end=b,
                    text=s[a:b],
                    url=row["url"],
                )
            )
            if end == len(offsets):
                break
            start = end - 32
    docs.append(record)
for name, data in [("documents", docs), ("chunks", chunks)]:
    (out / (name + ".json")).write_text(
        json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8"
    )
print(len(docs), len(chunks))
