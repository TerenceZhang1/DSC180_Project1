"""Audit a recorded DiM/RFM steering comparison using exact prompt matches."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

KEYWORDS = re.compile(r"\b(?:pain|painful|hurt|hurts|hurting)\b", re.IGNORECASE)
BOOTSTRAP_SEED = 42
BOOTSTRAP_DRAWS = 10_000
KEY = ["coeff", "prompt"]


def read_panel(path):
    data = pd.read_csv(path, dtype={"prompt": str, "generation": str}, keep_default_na=False)
    required = {*KEY, "generation"}
    if not required.issubset(data.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(data.columns))}")
    data = data[KEY + ["generation"]].copy()
    data["coeff"] = pd.to_numeric(data.coeff, errors="raise")
    if data.empty or not np.isfinite(data.coeff).all() or not data.prompt.str.strip().ne("").all():
        raise ValueError(f"{path}: expected finite coefficients and nonempty prompt text")
    if data.duplicated(KEY).any():
        raise ValueError(f"{path}: duplicate coefficient/prompt rows")
    prompts = set(data.prompt)
    if any(set(group.prompt) != prompts for _, group in data.groupby("coeff")):
        raise ValueError(f"{path}: each coefficient must use the same prompt panel")
    data["hit"] = data.generation.str.contains(KEYWORDS, regex=True)
    return data


def audit(dim, rfm):
    coeffs = set(dim.coeff)
    if coeffs != set(rfm.coeff) or 0 not in coeffs or not any(value > 0 for value in coeffs):
        raise ValueError("Both inputs must share coefficients, including zero and at least one positive coefficient")
    paired = dim.merge(rfm, on=KEY, suffixes=("_dim", "_rfm"), validate="one_to_one")
    prompts = paired.prompt.nunique()
    if prompts < 2:
        raise ValueError("At least two exact shared prompts are required")
    paired["difference"] = paired.hit_rfm.astype(int) - paired.hit_dim.astype(int)
    by_coefficient = []
    for coeff, group in paired.groupby("coeff"):
        by_coefficient.append(dict(
            coefficient=coeff, shared_prompts=len(group), dim_hits=int(group.hit_dim.sum()),
            rfm_hits=int(group.hit_rfm.sum()), dim_only=int((group.difference == -1).sum()),
            rfm_only=int((group.difference == 1).sum()),
            both=int((group.hit_dim & group.hit_rfm).sum()),
            identical_generations=int(group.generation_dim.eq(group.generation_rfm).sum()),
        ))

    positive = paired[paired.coeff > 0]
    prompt_effects = positive.groupby("prompt").difference.mean().to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw_means = rng.choice(prompt_effects, size=(BOOTSTRAP_DRAWS, prompts)).mean(axis=1) * 100
    low, high = np.quantile(draw_means, [.025, .975])
    zero = paired[paired.coeff == 0]
    summary = dict(
        dim_prompt_count=int(dim.prompt.nunique()), rfm_prompt_count=int(rfm.prompt.nunique()),
        shared_prompts=int(prompts), identical_zero_generations=int(zero.generation_dim.eq(zero.generation_rfm).sum()),
        positive_trials_per_method=len(positive), dim_hits=int(positive.hit_dim.sum()),
        rfm_hits=int(positive.hit_rfm.sum()), difference_pp=float(100 * prompt_effects.mean()),
        prompt_bootstrap_95_pp=[float(low), float(high)],
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
    )
    unmatched = pd.DataFrame(
        [(label, prompt) for label, data in (("dim", dim), ("rfm", rfm))
         for prompt in sorted(set(data.prompt) - set(paired.prompt))],
        columns=["only_in", "prompt"],
    )
    return summary, pd.DataFrame(by_coefficient), unmatched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=Path, required=True)
    parser.add_argument("--rfm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a fresh results path.")
    summary, by_coefficient, unmatched = audit(read_panel(args.dim), read_panel(args.rfm))
    summary["source_files"] = {
        name: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in (("dim", args.dim), ("rfm", args.rfm))
    }
    args.out.mkdir(parents=True, exist_ok=False)
    contents = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(contents + "\n", encoding="utf-8")
    by_coefficient.to_csv(args.out / "matched_by_coefficient.csv", index=False)
    unmatched.to_csv(args.out / "unmatched_prompts.csv", index=False)
    print(contents)


if __name__ == "__main__":
    main()
