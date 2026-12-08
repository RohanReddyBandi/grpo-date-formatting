#!/usr/bin/env python
"""
Phase 3 evaluation: base Qwen2.5-0.5B-Instruct vs. the GRPO fine-tuned model
on the 100 held-out prompts in test_set.csv.

Outputs (in eval_results/):
  results.csv            every prompt with both models' outputs and rewards
  metrics.txt            avg reward, exact-match accuracy, reward-hacking check
  reward_histogram.png   reward distribution, base vs. fine-tuned
  comparison_bar.png     avg reward and exact-match accuracy, base vs. fine-tuned
  per_prompt_scatter.png per-prompt reward, before vs. after

Run:  python evaluate.py
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_train import compute_reward   # same reward function used in training

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATE_RE = re.compile(r"^\d{2}-\d{2}-\d{4}$")


def generate(model, tokenizer, prompt, device, max_new_tokens=32):
    """Greedy decoding so results are deterministic and comparable."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=False,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][ids.shape[-1]:], skip_special_tokens=True)


def run_model(path, label, prompts, device):
    print(f"Loading {label} model from {path} ...")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device)
    model.eval()
    outputs = []
    for i, p in enumerate(prompts, 1):
        outputs.append(generate(model, tokenizer, p, device))
        if i % 20 == 0:
            print(f"  {label}: {i}/{len(prompts)}")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return outputs


def date_text(prompt):
    return prompt.split("Date:", 1)[1].strip()


def analyze(df, out_dir):
    """Metrics, reward-hacking check, and plots. Works on a results DataFrame."""
    lines = []
    for m in ["base", "ft"]:
        name = "Base" if m == "base" else "Fine-tuned"
        avg = df[f"{m}_reward"].mean()
        em = (df[f"{m}_reward"] == 1.0).mean()
        fmt = df[f"{m}_output"].apply(
            lambda s: bool(DATE_RE.match(s.strip().splitlines()[0].strip())) if s.strip() else False
        ).mean()
        lines.append(f"{name}: avg reward = {avg:.3f} | exact-match accuracy = {em:.1%} | "
                     f"correct MM-DD-YYYY format = {fmt:.1%}")

    improved = (df["ft_reward"] > df["base_reward"]).sum()
    same = (df["ft_reward"] == df["base_reward"]).sum()
    worse = (df["ft_reward"] < df["base_reward"]).sum()
    lines.append(f"Per prompt: improved {improved}, same {same}, worse (regressions) {worse}")

    # Reward-hacking check: the reward only grades the first line, so look for
    # outputs that score > 0 but carry extra text after the first line, and
    # confirm every 1.0 is literally the right date and nothing else.
    ft = df["ft_output"].str.strip()
    extra_lines = (df["ft_reward"] > 0) & ft.str.contains("\n")
    full_one = df["ft_reward"] == 1.0
    clean_one = full_one & (ft == df["answer"])
    lines.append("")
    lines.append("Reward-hacking check (fine-tuned model):")
    lines.append(f"  outputs scoring 1.0: {full_one.sum()}; of those, output is exactly the date: {clean_one.sum()}")
    lines.append(f"  outputs scoring > 0 with extra lines after the first: {extra_lines.sum()}")
    recheck = df.apply(lambda r: compute_reward(r["ft_output"], r["answer"]), axis=1)
    lines.append(f"  re-scoring all outputs gives identical rewards: {bool((recheck == df['ft_reward']).all())}")

    text = "\n".join(lines)
    (out_dir / "metrics.txt").write_text(text + "\n")
    print("\n" + text)

    # Histogram of reward distribution
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    plt.figure(figsize=(7, 4))
    plt.hist([df["base_reward"], df["ft_reward"]], bins=bins, label=["Base", "Fine-tuned"])
    plt.xlabel("Reward")
    plt.ylabel("Number of held-out prompts")
    plt.title("Reward distribution on 100 held-out prompts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "reward_histogram.png", dpi=150)
    plt.close()

    # Bar chart: avg reward and exact-match accuracy
    labels = ["Avg reward", "Exact-match accuracy"]
    base_vals = [df["base_reward"].mean(), (df["base_reward"] == 1.0).mean()]
    ft_vals = [df["ft_reward"].mean(), (df["ft_reward"] == 1.0).mean()]
    x = range(len(labels))
    plt.figure(figsize=(6, 4))
    plt.bar([i - 0.2 for i in x], base_vals, width=0.4, label="Base")
    plt.bar([i + 0.2 for i in x], ft_vals, width=0.4, label="Fine-tuned")
    for i, (b, f) in enumerate(zip(base_vals, ft_vals)):
        plt.text(i - 0.2, b + 0.02, f"{b:.2f}", ha="center")
        plt.text(i + 0.2, f + 0.02, f"{f:.2f}", ha="center")
    plt.xticks(list(x), labels)
    plt.ylim(0, 1.15)
    plt.title("Base vs. fine-tuned on held-out prompts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_bar.png", dpi=150)
    plt.close()

    # Scatter: per-prompt reward before vs. after (jitter so dots don't stack)
    g = torch.Generator().manual_seed(0)
    jx = (torch.rand(len(df), generator=g) - 0.5) * 0.04
    jy = (torch.rand(len(df), generator=g) - 0.5) * 0.04
    plt.figure(figsize=(5, 5))
    plt.scatter(df["base_reward"] + jx.numpy(), df["ft_reward"] + jy.numpy(), alpha=0.6)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("Base model reward")
    plt.ylabel("Fine-tuned model reward")
    plt.title("Per-prompt reward (above the line = improved)")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(out_dir / "per_prompt_scatter.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_set", default="grpo_finetuned/test_set.csv")
    ap.add_argument("--finetuned", default="grpo_finetuned")
    ap.add_argument("--out_dir", default="eval_results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = pd.read_csv(args.test_set, dtype=str)
    prompts = df["prompt"].tolist()

    df["base_output"] = run_model(BASE_MODEL, "base", prompts, device)
    df["ft_output"] = run_model(args.finetuned, "fine-tuned", prompts, device)
    df["base_reward"] = [compute_reward(o, a) for o, a in zip(df["base_output"], df["answer"])]
    df["ft_reward"] = [compute_reward(o, a) for o, a in zip(df["ft_output"], df["answer"])]
    df.insert(1, "date_text", df["prompt"].apply(date_text))
    df.to_csv(out_dir / "results.csv", index=False)

    analyze(df, out_dir)
    print(f"\nSaved everything to {out_dir}/")


if __name__ == "__main__":
    main()
