from pathlib import Path
import json, hashlib
from tokenizers import Tokenizer


def prepare_qwen():
    root = Path(__file__).resolve().parents[1] / "work"
    src = root / "inputs/question.jsonl"
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
    )
    models = root / "models"
    for f in ["tokenizer.json", "tokenizer_config.json"]:
        assert (models / "0.5B" / f).read_bytes() == (models / "1.5B" / f).read_bytes()
    tok = Tokenizer.from_file(str(models / "0.5B/tokenizer.json"))
    domains = ["MT", "Translation", "Summary", "QA", "Math", "RAG"]
    data = []
    for i, line in enumerate(src.read_text("utf8").splitlines()):
        ob = json.loads(line)
        user = ob["turns"][0].strip()
        text = (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + user
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        tokens = tok.encode(text, add_special_tokens=False).ids
        data.append(
            dict(
                i=i,
                id=ob["question_id"],
                group=domains[i // 80],
                length=len(tokens),
                tokens=tokens,
            )
        )
    assert len(data) == len({v["id"] for v in data}) == 480
    (root / "inputs/qinput.json").write_text(json.dumps(data, separators=(",", ":")), "utf8")
    print(
        "Spec-Bench",
        len(data),
        min(len(x["tokens"]) for x in data),
        max(len(x["tokens"]) for x in data),
    )


if __name__ == "__main__":
    prepare_qwen()
