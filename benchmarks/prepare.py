"""Prepare the public Spec-Bench first turns and requested model pairs."""

import argparse, hashlib, json, shutil, urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
SPEC = (
    "https://raw.githubusercontent.com/hemingkx/Spec-Bench/main/data/spec_bench/question.jsonl"
)
SPEC_SHA = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
FAMILIES = {"qwen": ("0.5B", "1.5B"), "smol": ("135M", "1.7B")}


def digest(path):
    out = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            out.update(block)
    return out.hexdigest()


def fetch(path, url, expected, allow):
    if not path.is_file():
        if not allow:
            raise FileNotFoundError(
                f"{path.name} missing. Provide it locally or use --download."
            )
        print("Downloading", url, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as fp:
            shutil.copyfileobj(response, fp)
        if digest(tmp) != expected:
            raise ValueError(f"Unexpected checksum for {url}")
        tmp.replace(path)
    elif digest(path) != expected:
        raise ValueError(f"Unexpected checksum for {path.name}")
    return path


def encode(rows, family, tokenizer):
    domains = ["MT", "Translation", "Summary", "QA", "Math", "RAG"]
    if len(rows) != 480:
        raise ValueError("Expected 480 source rows")
    for i, item in enumerate(rows):
        prompt = item["turns"][0].strip()
        if family == "qwen":
            prompt = (
                "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                + prompt
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
        tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
        yield dict(
            id=item["question_id"], group=domains[i // 80], length=len(tokens), tokens=tokens
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=BASE.parent / "work")
    ap.add_argument(
        "--download", action="store_true", help="Opt in to public dataset and model downloads."
    )
    ap.add_argument("--family", choices=(*FAMILIES, "both"), default="both")
    args = ap.parse_args()
    from tokenizers import Tokenizer

    config = json.loads((BASE / "models.json").read_text(encoding="utf8"))
    folder = args.work / "inputs"
    spec = fetch(folder / "question.jsonl", SPEC, SPEC_SHA, args.download)
    rows = list(map(json.loads, spec.read_text(encoding="utf8").splitlines()))
    for fam, sizes in FAMILIES.items():
        if args.family not in ["both", fam]:
            continue
        for k in sizes:
            entry = config[k]
            for name, sha in entry["sha256"].items():
                fetch(args.work / "models" / k / name, entry["url"] + name, sha, args.download)
        tok = Tokenizer.from_file(str(args.work / "models" / sizes[0] / "tokenizer.json"))
        name = "qinput.json" if fam == "qwen" else "bench.json"
        (folder / name).write_text(json.dumps(list(encode(rows, fam, tok))), encoding="utf8")
        print("Prepared", fam, len(rows), "prompts")


if __name__ == "__main__":
    main()
