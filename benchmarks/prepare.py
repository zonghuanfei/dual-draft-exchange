"""Prepare local inputs from pinned public files. Downloads are opt-in."""

from pathlib import Path
import hashlib
import argparse
import json
import re
import random
import urllib.request
import shutil

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
IN = WORK / "inputs"
MODELS = WORK / "models"
SPEC = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
GSM = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def fetch(path, url, allowed):
    if not path.exists():
        if not allowed:
            raise FileNotFoundError(
                f"Missing {path}. Supply locally or enable the corresponding download option."
            )
        print("Downloading", url, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=90) as stream, tmp.open("wb") as out:
            shutil.copyfileobj(stream, out)
        tmp.replace(path)
    return path


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(ok, file):
    if not ok:
        raise RuntimeError(
            f"Unexpected hash or content in {file}. Check the dataset revision and encoding."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-data", action="store_true")
    ap.add_argument("--download-models", action="store_true")
    ap.add_argument(
        "--data-only",
        action="store_true",
        help="Requires the local 135M tokenizer. Skip model weights.",
    )
    args = ap.parse_args()
    from tokenizers import Tokenizer

    IN.mkdir(parents=True, exist_ok=True)
    (WORK / "results").mkdir(exist_ok=True)
    spec = fetch(IN / "question.jsonl", SPEC, args.download_data)
    gsm = fetch(IN / "test.jsonl", GSM, args.download_data)
    verify(
        digest(spec) == "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04", spec
    )
    raw = gsm.read_bytes()
    verify(
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        == "e4c2ff4942b9a78bd74f04141224c11e28d12dc9",
        gsm,
    )
    models = json.loads((HERE / "models.json").read_text())
    for name, entry in models.items():
        dst = MODELS / name
        if not args.data_only:
            for f in ["config.json", "model.safetensors"]:
                fetch(dst / f, entry["url"] + f, args.download_models)
            verify(digest(dst / "model.safetensors") == entry["weights_sha256"], dst)
        if name == "135M":
            tok = fetch(
                dst / "tokenizer.json", entry["url"] + "tokenizer.json", args.download_models
            )
            verify(digest(tok) == TOKENIZER_SHA, tok)
    tokenizer = Tokenizer.from_file(str(tok))
    domains = ["MT", "Translation", "Summary", "QA", "Math", "RAG"]
    rows = [json.loads(t) for t in spec.read_text("utf8").splitlines()]

    def encode(ix, label, text):
        ids = tokenizer.encode(text.strip(), add_special_tokens=False).ids
        return dict(id=ix, group=label, length=len(ids), tokens=ids)

    data = [encode(r["question_id"], domains[i // 80], r["turns"][0]) for i, r in enumerate(rows)]
    normalize = lambda x: re.sub("[^a-z0-9]", "", x.lower())
    seen = {normalize(r["turns"][0]) for r in rows}
    questions = [json.loads(t)["question"] for t in raw.decode("utf8").splitlines()]
    free = [i for i, q in enumerate(questions) if normalize(q) not in seen]
    verify(len(data) == 480 and len(free) == 1239, gsm)
    indices = random.Random(38183).sample(free, 160)
    extra = [encode(i, "GSM8K", questions[i]) for i in indices]
    verify(len({tuple(x["tokens"]) for x in extra}) == 160, gsm)
    for name, x in [("bench", data), ("gsm_tokens", extra)]:
        (IN / (name + ".json")).write_text(json.dumps(x), "utf8")
    shutil.copyfile(HERE / "validation.json", IN / "validation.json")
    print("Prepared", len(data), "first prompts and", len(extra), "extra math prompts.")


if __name__ == "__main__":
    main()
