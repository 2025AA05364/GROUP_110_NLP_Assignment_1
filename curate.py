"""Recreate the corpus from publisher PDFs. Numbers refer to physical pages."""

from pathlib import Path
import json, csv, subprocess, shutil, hashlib
import fitz

sources = json.load(open("sources.json"))
rows = []
for key, url in sources.items():
    src = Path("raw", key + ".pdf")
    src.parent.mkdir(exist_ok=True)
    if not src.exists():
        subprocess.run(["curl", "-fLsS", url, "-o", str(src)], check=True)
groups = {
    "long_pdfs": ["oecd", "bank", "sea", "trade2023", "unctad2023"],
    "short_pdfs": [
        "crisis 3 4",
        "unctad2022 44 45",
        "unctad2024 35 36",
        "trade2024 38",
        "unctad2022 100 101",
    ],
    "text_files": [
        "unctad2022 22",
        "unctad2022 24",
        "unctad2022 43",
        "unctad2024 90",
        "unctad2024 28",
    ],
    "images": [
        "crisis 5",
        "unctad2022 96",
        "unctad2025 25",
        "unctad2022 41",
        "unctad2022 126",
    ],
}
for group, items in groups.items():
    folder = Path("data/raw", group)
    folder.mkdir(parents=True, exist_ok=True)
    for spec in items:
        key, *pages = spec.split()
        src = Path("raw", key + ".pdf")
        doc = fitz.open(src)
        start, end = (int(pages[0]), int(pages[-1])) if pages else (1, len(doc))
        ext = {"images": "png", "text_files": "txt"}.get(group, "pdf")
        name = spec.replace(" ", "_")
        path = folder / (name + "." + ext)
        if not pages:
            shutil.copyfile(src, path)
        elif ext == "pdf":
            part = fitz.open()
            part.insert_pdf(doc, from_page=start - 1, to_page=end - 1)
            part.save(path, no_new_id=True)
        elif ext == "png":
            doc[start - 1].get_pixmap(dpi=220).save(path)
        else:
            path.write_text(doc[start - 1].get_text(), encoding="utf8")
        rows.append(
            dict(
                doc_id=name,
                path=str(path),
                category=group,
                source_id=key,
                url=sources[key],
                first_page=start,
                last_page=end,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
with open("data/dataset_manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
