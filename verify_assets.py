"""Check downloads before training. Never download or execute model code."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENCODER = "613ba851d5767e239cca822d443974fbe2e0e9a12da17ba66168bd66d0d804ba"


def verify(path, expected, blob=False):
    with path.open("rb") as f:
        if blob:
            h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
            h.update(f.read())
        else:
            h = hashlib.file_digest(f, "sha256")
    if h.hexdigest() != expected:
        raise ValueError(f"File failed verification: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, default=ROOT / "videos")
    p.add_argument("--encoder", type=Path, default=ROOT / "models/vbts_encoder/vbts_encoder.pt")
    p.add_argument("--skip-base", action="store_true", help="Check tactile assets only")
    args = p.parse_args()
    videos = (ROOT / "spec/videos.tsv").read_text().splitlines()
    for item in videos:
        name, sha = item.split("\t")
        verify(args.videos / name, sha)
    verify(args.encoder, ENCODER)
    print(len(videos), "videos and encoder verified")
    if args.skip_base:
        return
    directory = ROOT / "models/Qwen2.5-7B"
    ref = ROOT / "spec/base-model-reference.json"
    for name, record in json.loads(ref.read_text())["files"].items():
        if "lfs" in record:
            verify(directory / name, record["lfs"]["sha256"])
        else:
            verify(directory / name, record["blobId"], True)
    (directory / "download_reference.json").write_bytes(ref.read_bytes())
    print("Base model verified")


if __name__ == "__main__":
    main()
