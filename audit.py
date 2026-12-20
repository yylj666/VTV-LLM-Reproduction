"""CPU-only audit of every saved generation. No training dependencies."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))
from metrics import score_tfa
from summarize_predictions import score_conclusion

TFA = "tactile_feature_assessment"
OTHERS = ["surface_feature_distinction", "surface_optimality_identification",
          "object_sensation_correlation"]
# Attribute hits, joint hits, then number of correct conclusions on SFD, SOI, OSC.
EXPECTED = {
    ("stage2", "validation"): [118, 5, 28, 35, 5],
    ("stage3", "validation"): [81, 1, 29, 29, 8],
    ("stage2", "test"): [276, 16, 69, 67, 29],
    ("stage3", "test"): [326, 14, 93, 66, 50],
    ("stage2", "blank_video"): [110, 0],
    ("stage3", "blank_video"): [109, 20],
    ("stage2", "wrong_video"): [80, 0],
    ("stage3", "wrong_video"): [52, 0],
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit():
    objects = json.loads((ROOT / "spec/objects.json").read_text())
    names = [name for split in objects.values() for name in split]
    check(len(names) == len(set(names)) == 100, "Overlapping object splits")
    pools = {}
    for name, n in [("stage2_train", 10000), ("stage3_train", 10000), ("val", 200), ("test", 500)]:
        lines = (ROOT / "spec" / (name + ".tsv")).read_text().splitlines()
        pools[name] = set(lines)
        check(len(lines) == len(pools[name]) == n, name)
        allowed = objects["train" if name.startswith("stage") else name]
        for line in lines:
            check(all(v.rsplit("_", 1)[0] in allowed for v in line.split("\t")[3:]), line)
    check(pools["stage2_train"].isdisjoint(pools["stage3_train"]), "Duplicate QA plan")
    groups = defaultdict(lambda: defaultdict(list))
    for line in (ROOT / "evidence/predictions.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        groups[r["stage"], r["split"]][r["task"]].append(r)
    check(set(groups) == set(EXPECTED), "Unexpected stage/condition")
    print("stage   condition      TFA mean   all four     SFD     SOI     OSC")
    for key, expected in EXPECTED.items():
        g = groups[key]
        n = 125 if key[1] == "test" else 50
        tasks = OTHERS if len(expected) == 5 else []
        check(set(g) == {TFA, *tasks} and all(len(rows) == n for rows in g.values()), key)
        check(sorted(r["index"] for rows in g.values() for r in rows) == list(range(n * len(g))), key)
        if not tasks:
            paired = groups[key[0], "validation"][TFA]
            check(all((a["videos"], a["target"]) == (b["videos"], b["target"])
                      for a, b in zip(paired, g[TFA], strict=True)), key)
        scores = [score_tfa(r["generation"], r["target"]) for r in g[TFA]]
        hits = [sum(s["correct_by_property"].values()) for s in scores]
        counts = [sum(hits), hits.count(4)]
        for task in tasks:
            counts.append(sum(score_conclusion(task, r["generation"], r["target"])["correct"]
                              for r in g[task]))
        check(all(x == y for x, y in zip(counts, expected, strict=True)), (key, counts))
        print(f"{key[0]}  {key[1]:12s}  {mean(hits)/4:8.1%}   {counts[1]/n:8.1%}",
              "".join(f"{x/n:8.1%}" for x in counts[2:]))
    print("\nInput controls: distinct answer strings among 50 validation questions")
    for stage in ("stage2", "stage3"):
        normal = groups[stage, "validation"][TFA]
        names = [r["videos"][0].rsplit("_", 1)[0] for r in normal]
        planned = Counter(next(other for other in names if other != target) for target in names)
        print(stage, "first-other replacement objects reconstructed from row order:", dict(planned))
        for condition in ("validation", "blank_video", "wrong_video"):
            answers = Counter(r["generation"] for r in groups[stage, condition][TFA])
            print(f"  {condition:12s} unique={len(answers):2d}, most common={max(answers.values())}/50")
    print("\nTest TFA by object (same 125 questions per stage)")
    for obj in sorted(objects["test"]):
        values = []
        for stage in ["stage2", "stage3"]:
            rows = [r for r in groups[stage, "test"][TFA] if r["videos"][0].rsplit("_", 1)[0] == obj]
            values.append(mean(score_tfa(r["generation"], r["target"])["mean_accuracy"] for r in rows))
        print(f"{obj:12} n={len(rows):2d}   {values[0]:6.1%}  {values[1]:6.1%}  delta {(values[1]-values[0])*100:+5.1f} pp")


if __name__ == "__main__":
    audit()
