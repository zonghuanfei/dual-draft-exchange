"""Prepare v2 inputs under benchmarks/work. All downloads are opt-in."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import IN, MODELS, digest, fetch, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--only", choices=("qwen", "code", "smol"))
    args = parser.parse_args()
    cfg = HERE / "config"
    IN.mkdir(parents=True, exist_ok=True)
    for key in ("qtune", "tune", "router_control", "task"):
        shutil.copyfile(cfg / (key + ".json"), IN / (key + ".json"))
    if args.only in (None, "code"):
        task = json.loads((cfg / "task.json").read_text())
        source = fetch(IN / "HumanEval.jsonl.gz", task["source"], args.download_data)
        verify(digest(source) == task["sha256"], source)
        with gzip.open(source, "rt", encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        prompts = [{"id": r["task_id"], "text": r["prompt"]} for r in rows]
        verify([r["id"] for r in prompts] == [f"HumanEval/{i}" for i in range(164)], source)
        (IN / "humaneval_prompts.json").write_text(json.dumps(prompts), "utf8")
        print("Prepared 164 prompts. No code is executed.")
    if args.only in (None, "qwen"):
        specs = json.loads((cfg / "qwen.json").read_text())
        for size, spec in specs.items():
            for name, sha in spec["sha256"].items():
                path = fetch(MODELS / size / name, spec["url"] + name, args.download_models)
                verify(digest(path) == sha, path)
        from prepare import SPEC

        fetch(IN / "question.jsonl", SPEC, args.download_data)
        from new_inputs import prepare_qwen

        prepare_qwen()


if __name__ == "__main__":
    main()
