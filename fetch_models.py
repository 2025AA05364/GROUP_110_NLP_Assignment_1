"""Download the two ONNX models and verify the exact baseline weights."""

from pathlib import Path
import hashlib, subprocess

for line in Path("models.sha256").read_text().splitlines():
    digest, name = line.split()
    path = Path(name)
    path.parent.mkdir(exist_ok=True)
    t5 = path.name.startswith("t5_")
    repo = "Xenova/flan-t5-small" if t5 else "sentence-transformers/all-MiniLM-L6-v2"
    remote = ("onnx/" if path.suffix == ".onnx" else "") + path.name.removeprefix("t5_")
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                f"https://huggingface.co/{repo}/resolve/main/{remote}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    print("Verified", name)
