"""Build paired engine and HTTP workloads from bounded WildChat row requests."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--old-pilot", type=Path, required=True)
    parser.add_argument("--old-text", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--rate", type=float, default=1)
    parser.add_argument("--seed", type=int, default=1207)
    args = parser.parse_args()
    if args.count < 1 or args.rate <= 0:
        parser.error("count and rate must be positive")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    old = json.loads(args.old_pilot.read_text(encoding="utf-8"))
    old_text = json.loads(args.old_text.read_text(encoding="utf-8"))
    excluded_rows = {row["wildchat_row_index"] for row in old}
    excluded_rows.update(row["row_index"] for row in old_text)
    seen_tokens = {tuple(row["ids"]) for row in old}
    seen_text = {" ".join(row["text"].casefold().split()) for row in old_text}
    seen_conversations = set()
    selected = []
    rng = random.Random(args.seed)
    offsets = rng.sample(range(10, 900), 72)
    for page in offsets:
        query = urlencode(dict(dataset="allenai/WildChat-1M", config="default", split="train",
                               offset=100 * page, length=20))
        url = "https://datasets-server.huggingface.co/rows?" + query
        try:
            with urlopen(url, timeout=15) as response:
                examples = json.load(response)["rows"]
        except (URLError, TimeoutError) as exc:
            print(f"page {page} unavailable: {exc}", flush=True)
            continue
        for example in examples:
            index = example["row_idx"]
            row = example["row"]
            conversation = row.get("conversation") or []
            identity = row.get("conversation_hash") or index
            if index in excluded_rows or identity in seen_conversations or row.get("toxic") or len(conversation) < 2:
                continue
            user, assistant = conversation[:2]
            if user.get("role") != "user" or assistant.get("role") != "assistant":
                continue
            prompt = user["content"].strip()
            normalized = " ".join(prompt.casefold().split())
            if not normalized or normalized in seen_text:
                continue
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if not 16 <= len(ids) <= 2048 or tuple(ids) in seen_tokens:
                continue
            length = len(tokenizer.encode(assistant["content"], add_special_tokens=False))
            if not length:
                continue
            selected.append((index, prompt, ids, min(length, 256)))
            seen_text.add(normalized)
            seen_tokens.add(tuple(ids))
            seen_conversations.add(identity)
            if len(selected) == args.count:
                break
        print(f"page {page}: {len(selected)}/{args.count}", flush=True)
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise RuntimeError(f"found {len(selected)} of {args.count} eligible rows")
    rng.shuffle(selected)
    offsets_s = [0.0]
    for _ in selected[1:]:
        offsets_s.append(offsets_s[-1] + rng.expovariate(args.rate))
    args.out.mkdir(parents=True, exist_ok=True)
    engine = dict(prompts=[x[2] for x in selected], gen_lengths=[x[3] for x in selected],
                  arrival_offsets_s=offsets_s)
    (args.out / "engine.json").write_text(json.dumps(engine), encoding="utf-8")
    with (args.out / "http.jsonl").open("w", encoding="utf-8") as output:
        for (index, prompt, _, length), offset in zip(selected, offsets_s, strict=True):
            output.write(json.dumps(dict(id=str(index), prompt=prompt, max_tokens=length,
                                         arrival_s=offset), ensure_ascii=False) + "\n")
    files = ("engine.json", "http.jsonl")
    manifest = dict(count=len(selected), seed=args.seed, arrival="synthetic_poisson",
                    rate=args.rate, arrival_span_s=offsets_s[-1], model=args.model,
                    dataset="allenai/WildChat-1M/default/train",
                    row_indices=[x[0] for x in selected],
                    input_tokens=[len(x[2]) for x in selected], output_limits=engine["gen_lengths"],
                    sha256={name: hashlib.sha256((args.out / name).read_bytes()).hexdigest() for name in files})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
