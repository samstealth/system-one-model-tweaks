"""One-pass System One: the situation and every option go into one prompt, and one forward pass of a small
causal LM gives one score per option.

CLM-8B embeds the situation and each option separately (a bi-encoder), so the situation never sees the
options and the options never see each other. Here the model reads them together:

    Situation:
    <state>

    Options:
    A. <option 0>
    B. <option 1>
    ...

    Answer:

and the score of option i is the next-token logit of its letter (" A", " B", ...). A softmax over those
letters is the choice distribution. No text is generated, so one prefill is the whole cost. The idea is the
single-token listwise reranker of FIRST (Reddy et al., 2024, arXiv 2406.15657), used here as a System One.

Rows are the {source, state, options, gold} rows of build_choice_data.py / build_heldout_choice.py.

    # zero-shot, CPU, 100 rows per held-out source
    python -m innovations.onepass eval --model Qwen/Qwen3-0.6B --data heldout/choice_test.jsonl --per-source 100
    # train (LoRA), then score
    python -m innovations.onepass train --model Qwen/Qwen3-0.6B --data choice/choice_train.jsonl --out runs/op
    python -m innovations.onepass eval --model Qwen/Qwen3-0.6B --adapter runs/op --data heldout/choice_test.jsonl
"""
import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

LETTERS = "ABCDEFGHIJKLMNOPQRST"  # up to 20 options


def prompt(state, options):
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"Situation:\n{state}\n\nOptions:\n{lines}\n\nAnswer:"


def letter_ids(tok, n):
    ids = []
    for c in LETTERS[:n]:
        t = tok(" " + c, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, f"' {c}' is {len(t)} tokens for this tokenizer"
        ids.append(t[0])
    return ids


def load_rows(path, per_source=0, seed=0, sources=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if sources:
        rows = [r for r in rows if r["source"] in sources]
    if per_source:
        by = defaultdict(list)
        for i, r in enumerate(rows):
            by[r["source"]].append(i)
        rng = random.Random(seed)
        keep = sorted(i for v in by.values() for i in rng.sample(v, min(per_source, len(v))))
        rows = [rows[i] for i in keep]
    return rows


def shuffled(row, rng):
    """A copy of the row with its options in a random order, so the model can't learn a position."""
    order = list(range(len(row["options"])))
    rng.shuffle(order)
    return {**row, "options": [row["options"][j] for j in order], "gold": order.index(row["gold"])}


def load_model(name, adapter="", dtype="auto", device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"auto": torch.bfloat16 if device != "cpu" else torch.float32, "bf16": torch.bfloat16,
          "fp32": torch.float32}[dtype]
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).to(device)
    return tok, model.eval()


def option_logits(model, tok, rows, device, max_len=1024):
    """One forward pass per batch. Returns, per row, the logits of its option letters at the last position."""
    import torch
    texts = [prompt(r["state"], r["options"]) for r in rows]
    # truncate from the left of the situation only when a prompt is too long: keep the options intact
    enc = tok(texts, add_special_tokens=False, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len).to(device)
    try:  # only the last position's logits: a full 151k-vocab logit tensor per token would dominate memory
        out = model(**enc, logits_to_keep=1)
    except TypeError:
        out = model(**enc)
    last = out.logits[:, -1, :]
    res = []
    for b, r in enumerate(rows):
        ids = letter_ids(tok, len(r["options"]))
        res.append(last[b, ids])
    return res


def evaluate(a):
    import torch
    tok, model = load_model(a.model, a.adapter, a.dtype, a.device)
    tok.truncation_side = "left"
    rows = load_rows(a.data, a.per_source, a.seed)
    if a.shuffle:
        rng = random.Random(a.seed + 1)
        rows = [shuffled(r, rng) for r in rows]
    hit, n, preds = defaultdict(int), defaultdict(int), []
    lat = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            t = time.perf_counter()
            logits = option_logits(model, tok, chunk, a.device, a.max_len)
            lat.append((time.perf_counter() - t) / len(chunk))
            for r, lg in zip(chunk, logits):
                p = int(lg.argmax())
                preds.append({"source": r["source"], "pred": p, "gold": r["gold"],
                              "probs": [round(x, 4) for x in torch.softmax(lg.float(), -1).tolist()]})
                hit[r["source"]] += p == r["gold"]
                n[r["source"]] += 1
            if (i // a.batch) % 20 == 0:
                done = sum(n.values())
                print(f"{done}/{len(rows)}  acc so far {sum(hit.values()) / done:.3f}", flush=True)
    acc = {s: hit[s] / n[s] for s in sorted(n)}
    res = {"model": a.model, "adapter": a.adapter, "data": a.data, "per_source": a.per_source, "seed": a.seed,
           "shuffle": a.shuffle, "device": a.device, "rows": len(rows), "acc": acc, "n": dict(n),
           "acc_all": sum(hit.values()) / max(1, len(rows)),
           "seconds": round(time.perf_counter() - t0, 1),
           "ms_per_row_batched": round(1000 * sum(lat) / max(1, len(lat)), 1)}
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        with open(a.out.replace(".json", "_preds.jsonl"), "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
    return res


def latency(a):
    """Batch-1 latency of one decision: one prefill of the full prompt, no generation."""
    import torch
    tok, model = load_model(a.model, a.adapter, a.dtype, a.device)
    rows = load_rows(a.data, a.per_source or 20, a.seed)[: a.n]
    sync = torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None)
    ts, lens = [], []
    with torch.no_grad():
        for r in rows[:3]:
            option_logits(model, tok, [r], a.device, a.max_len)
        for r in rows:
            sync(); t = time.perf_counter()
            option_logits(model, tok, [r], a.device, a.max_len)
            sync(); ts.append(1000 * (time.perf_counter() - t))
            lens.append(len(tok(prompt(r["state"], r["options"]), add_special_tokens=False)["input_ids"]))
    ts.sort()
    res = {"model": a.model, "device": a.device, "dtype": a.dtype, "n": len(ts), "prompt_tokens_mean": sum(lens) / len(lens),
           "ms_median": ts[len(ts) // 2], "ms_p90": ts[int(0.9 * (len(ts) - 1))]}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return res


def train(a):
    """LoRA fine-tune with cross-entropy over the option letters only. Options are reshuffled every time a
    row is seen, so position carries no signal."""
    import torch
    from peft import LoraConfig, get_peft_model
    tok, model = load_model(a.model, "", a.dtype, a.device)
    tok.truncation_side = "left"
    model.train()
    if a.full:
        params = [p for p in model.parameters()]
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
        params = [p for p in model.parameters() if p.requires_grad]
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rows = load_rows(a.data, a.per_source, a.seed)
    rng = random.Random(a.seed)
    steps = a.steps or math.ceil(len(rows) * a.epochs / (a.batch * a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, a.warmup)) * max(0.0, 1 - s / max(1, steps)))
    order, k = [], 0
    log = []
    t0 = time.perf_counter()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.accum):
            batch = []
            while len(batch) < a.batch:
                if k >= len(order):
                    order, k = rng.sample(range(len(rows)), len(rows)), 0
                batch.append(shuffled(rows[order[k]], rng)); k += 1
            logits = option_logits(model, tok, batch, a.device, a.max_len)
            loss = sum(torch.nn.functional.cross_entropy(lg.float()[None], torch.tensor([r["gold"]], device=a.device))
                       for lg, r in zip(logits, batch)) / (a.batch * a.accum)
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % a.log_every == 0 or step == steps - 1:
            el = time.perf_counter() - t0
            print(f"step {step + 1}/{steps} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e} {el:.0f}s", flush=True)
            log.append({"step": step + 1, "loss": round(tot, 4), "seconds": round(el, 1)})
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    json.dump({"args": vars(a), "steps": steps, "rows": len(rows), "log": log,
               "seconds": round(time.perf_counter() - t0, 1)}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["eval", "train", "latency"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", default="")
    p.add_argument("--data", required=True)
    p.add_argument("--per-source", type=int, default=0, help="sample this many rows per source (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle", action="store_true", help="eval: reshuffle each row's options first")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--out", default="")
    p.add_argument("--n", type=int, default=100, help="latency: rows to time")
    # training
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--full", action="store_true", help="train all weights instead of LoRA")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    a = p.parse_args(argv)
    {"eval": evaluate, "train": train, "latency": latency}[a.cmd](a)


if __name__ == "__main__":
    main()
