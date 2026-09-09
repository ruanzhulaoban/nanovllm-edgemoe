"""Build bench_serving.py --pool files for the 4090 reproduction.

Pool format: {"prompts": [[token_id, ...], ...], "gen_lengths": [int, ...]}

* longbench_pool.json  -- real LongBench prompts (context + input), gen = tokenized answers[0]
                          length (min 1).  Rows filtered to prompt tokens in [2048, 8192] so the
                          pool matches the 3090 doc's prefill-heavy shape (p50 ~4.2k).
* burstgpt_pool.json   -- BurstGPT_1.csv trace (request/response token counts).  The trace has
                          NO text, so prompts are slices of REAL text (a reservoir built from
                          LongBench contexts) cut to each row's request-token length; random
                          offsets keep prefixes distinct (no cross-request prefix-cache sharing).
                          gen = response tokens from the trace.

Both sampled with fixed seeds; stats printed for comparison against the 3090 doc tables
(burstgpt p50=366/mean=477 out=261; longbench p50=4224/mean=4324 out=113).
"""
import csv
import glob
import json
import random
import sys

from tokenizers import Tokenizer

MODEL = "/root/models/qwen3-30b"
OUT_DIR = "/root/data"

tok = Tokenizer.from_file(f"{MODEL}/tokenizer.json")


def encode(text: str) -> list[int]:
    return tok.encode(text).ids


# ---------------------------------------------------------------- LongBench pool
def build_longbench() -> None:
    rows = []
    for path in sorted(glob.glob("/root/data/longbench/data/*.jsonl")):
        if path.endswith("_e.jsonl"):            # skip the balanced-subsample duplicates
            continue
        for line in open(path):
            rows.append(json.loads(line))
    print(f"longbench: {len(rows)} rows (non-_e)")
    rng = random.Random(0)
    rng.shuffle(rows)
    prompts, gens, kept = [], [], 0
    for row in rows:
        text = row["context"] + "\n\n" + row["input"]
        ids = encode(text)
        if not (2048 <= len(ids) <= 6144):       # match the 3090 pool's ~4.3k prefill-heavy shape
            continue
        answer = max(row["answers"], key=len) if row["answers"] else " "
        gen = max(1, len(encode(answer)))
        prompts.append(ids)
        gens.append(gen)
        kept += 1
        if kept >= 200:
            break
    lens = sorted(len(p) for p in prompts)
    json.dump({"prompts": prompts, "gen_lengths": gens}, open(f"{OUT_DIR}/longbench_pool.json", "w"))
    print(f"longbench pool: n={len(prompts)} prompt p50={lens[len(lens)//2]} "
          f"mean={sum(lens)/len(lens):.0f} gen mean={sum(gens)/len(gens):.0f} "
          f"gen p50={sorted(gens)[len(gens)//2]}")


# ---------------------------------------------------------------- BurstGPT pool
def build_text_reservoir() -> list[int]:
    """All LongBench contexts concatenated = a big real-text token reservoir."""
    reservoir: list[int] = []
    for path in sorted(glob.glob("/root/data/longbench/data/*.jsonl")):
        if path.endswith("_e.jsonl"):
            continue
        for line in open(path):
            reservoir.extend(encode(json.loads(line)["context"]))
            reservoir.append(198)                # \n\n separator
    print(f"reservoir: {len(reservoir)/1e6:.1f}M tokens")
    return reservoir


def build_burstgpt(reservoir: list[int]) -> None:
    rows = []
    with open("/root/data/BurstGPT_1.csv") as f:
        for rec in csv.DictReader(f):
            if rec["Log Type"] != "Conversation log":
                continue
            req, resp = int(rec["Request tokens"]), int(rec["Response tokens"])
            if 64 <= req <= 1024 and 1 <= resp <= 1024:   # matches the 3090 pool shape (p50~366)
                rows.append((req, resp))
    print(f"burstgpt: {len(rows)} usable conversation rows")
    rng = random.Random(0)
    rng.shuffle(rows)
    rows = rows[:200]
    n = len(reservoir)
    prompts, gens = [], []
    for req, resp in rows:
        off = rng.randrange(0, n - req)
        prompts.append(reservoir[off:off + req])
        gens.append(resp)
    lens = sorted(len(p) for p in prompts)
    json.dump({"prompts": prompts, "gen_lengths": gens}, open(f"{OUT_DIR}/burstgpt_pool.json", "w"))
    print(f"burstgpt pool: n={len(prompts)} prompt p50={lens[len(lens)//2]} "
          f"mean={sum(lens)/len(lens):.0f} gen mean={sum(gens)/len(gens):.0f} "
          f"gen p50={sorted(gens)[len(gens)//2]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "longbench"):
        build_longbench()
    if which in ("all", "burstgpt"):
        build_burstgpt(build_text_reservoir())
