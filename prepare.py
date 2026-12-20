"""Rebuild the pinned training sources and four frozen QA pools without a GPU."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "spec"
UP = ROOT / "upstream"
TRAIN = ROOT / "training"
REV = "31b9e090adfa880b5f21f121cfb82a8e35f9c566"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def create(path, text):
    if path.exists() and path.read_text(encoding="utf8") != text.replace("\r\n", "\n"):
        raise FileExistsError(f"Refusing to overwrite modified {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text, encoding="utf8", newline="\n")


def sources():
    rev = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    if rev != REV or subprocess.check_output(["git", "-C", str(UP), "status", "--porcelain", "-uno"]):
        raise RuntimeError(f"Expected clean upstream at {REV}")
    edits = read(SPEC / "edits.json")
    for path in [UP / "train_llm.py", *(UP / "utils").rglob("*.py")]:
        rel = path.relative_to(UP).as_posix()
        text = path.read_text(encoding="utf8")
        if rel in edits:
            plan = edits[rel]
            if digest(text) != plan["before"]:
                raise ValueError(f"Unexpected upstream version of {rel}")
            lines = text.splitlines(True)
            for start, end, new in reversed(plan["changes"]):
                lines[start:end] = new
            text = "".join(lines)
            if digest(text) != plan["after"]:
                raise ValueError(f"Reconstruction failed for {rel}")
        create(TRAIN / rel, text)
    create(ROOT / "configs/videomae/preprocessor_config.json",
           (SPEC / "preprocessor_config.json").read_text(encoding="utf8"))


class Replay:
    """Replay sampled choices through upstream templates, in their original order."""
    def __init__(self, rows, split):
        self.queue = iter(self.decisions(rows, split))

    @staticmethod
    def decisions(rows, split):
        for key, prop, _, *videos in rows:
            task = next(t for t in ("tactile_feature_assessment", "surface_feature_distinction",
                                    "surface_optimality_identification", "object_sensation_correlation")
                        if key.startswith(t + "_"))
            yield split + "_" + task
            yield key
            yield from (Path(v).stem.rsplit("_", 1)[0] for v in videos)
            if prop:
                yield prop
            yield from videos

    def choice(self, candidates):
        result = next(self.queue)
        if result not in candidates:
            raise ValueError(f"Invalid choice {result} in frozen plan")
        return result

    def sample(self, candidates, k):
        return [self.choice(candidates) for _ in range(k)]


def questions():
    sys.path.insert(0, str(TRAIN))
    from utils import generate_qa_video as generator
    objects = read(SPEC / "objects.json")
    splits = {"objects": objects, "videos": {}}
    files = [row.split("\t")[0] for row in (SPEC / "videos.tsv").read_text().splitlines()]
    for split, names in objects.items():
        splits["videos"][split] = {n: [v for v in files if v.rsplit("_", 1)[0] == n] for n in names}
    create(ROOT / "data/splits.json", json.dumps(splits, indent=2))
    prompt = ("A chat between a curious user and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n")
    for filename, audit in read(SPEC / "data-audit.json").items():
        split = "train" if filename.startswith("stage") else Path(filename).stem
        rows = [x.split("\t") for x in (SPEC / Path(filename).with_suffix(".tsv")).read_text().splitlines()]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "videos.json"
            src.write_text(json.dumps(splits["videos"][split]))
            generator.random = Replay(rows, split)
            with contextlib.redirect_stdout(io.StringIO()):
                generator.generate_one_step_qa(prompt, [src], tmp, split, len(rows), False, True)
            qa = read(next(Path(tmp).glob("*_qa*.json")))
        for item, (key, prop, direction, *videos) in zip(qa, rows, strict=True):
            item[0].update(question_key=key, property=prop or None, direction=direction or None)
        text = json.dumps(qa, ensure_ascii=False, indent=2) + "\n"
        if digest(text) != audit["source_sha256"]:
            text = text.replace("\n", "\r\n")
        if digest(text) != audit["source_sha256"]:
            raise ValueError(f"QA mismatch in {filename}")
        create(ROOT / "data" / filename, text)
        print(filename, len(qa), "verified")


if __name__ == "__main__":
    sources()
    questions()
