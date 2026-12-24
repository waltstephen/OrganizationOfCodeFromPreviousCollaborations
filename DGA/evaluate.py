"""Countdown evaluation with the d1 protocol: greedy decoding, gen length 256, 128 diffusion steps, block 32,
batch 8 with left padding, '<reasoning>' prefill, d1 answer parser. Writes generations + accuracy to JSON."""

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel

from dga import tasks
from dga.llada import generate, load_base_model, load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="path to a saved LoRA policy adapter (empty = base model)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--gen_length", type=int, default=256)
    ap.add_argument("--block_length", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()
    steps = args.gen_length // 2  # d1 eval: diffusion_steps = gen_length / 2

    torch.manual_seed(42)
    tok = load_tokenizer()
    model = load_base_model()
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    examples = tasks.test_examples()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{args.name}_countdown_{args.gen_length}"
    partial = out_dir / f"{stem}.partial.jsonl"  # one line per finished example; lets a killed eval resume
    records = [json.loads(l) for l in partial.read_text().splitlines()] if partial.exists() else []
    assert len(records) % args.batch_size == 0, "resume must start at a batch boundary"
    if records:
        print(f"resuming after {len(records)} finished examples", flush=True)
    t0 = time.time()
    with partial.open("a") as pf:
        for b in range(len(records), len(examples), args.batch_size):
            batch = examples[b : b + args.batch_size]
            prompts = [tasks.eval_prompt(tok, ex["numbers"], ex["target"]) for ex in batch]
            ids = tok(prompts, padding_side="left", padding="longest", return_tensors="pt",
                      add_special_tokens=False).input_ids
            out = generate(model, ids.cuda(), args.gen_length, steps, args.block_length, temperature=0.0)
            texts = tok.batch_decode(out[:, -args.gen_length :], skip_special_tokens=False)
            new = []
            for ex, text in zip(batch, texts):
                ok, eq = tasks.eval_correct(text, ex["numbers"], ex["target"])
                new.append({**ex, "generation": text, "extracted": eq, "correct": ok})
            records += new
            pf.write("".join(json.dumps(r) + "\n" for r in new))  # whole batch in one write
            pf.flush()
            correct = sum(r["correct"] for r in records)
            print(f"[{len(records)}/{len(examples)}] acc so far {100 * correct / len(records):.2f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)

    correct = sum(r["correct"] for r in records)
    summary = {"name": args.name, "adapter": args.adapter, "task": "countdown", "gen_length": args.gen_length,
               "diffusion_steps": steps, "block_length": args.block_length, "n": len(records),
               "correct": correct, "accuracy": 100 * correct / len(records)}
    (out_dir / f"{stem}.json").write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    partial.unlink()
    print("FINAL", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
