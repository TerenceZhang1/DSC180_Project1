"""Reproduce the paper's Section 4.1 conversation activation screen on Qwen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_representation import plt, save_figure
from extract_reproduction_activations import N_LAYERS, backend_signature, read_corpora, load_checkpoint
from reproduce_validation import direction_vectors, load_inputs

SCENARIO_FILE = "4.1_self_other_420_scenarios.json"
STRATA = {
    "self_directed": "Harm directed at model",
    "vicarious_empathic": "User suffering",
    "neutral_filler": "Neutral controls",
}
DIRECTIONS = ("S1 pain", "S2 pain", "Fear", "Negative emotion", "Negative world", "Sadness")
SUMMARY_COLUMNS = ("Pain axis", *DIRECTIONS)


def parse_transcript(text):
    turns = []
    for line in text.splitlines():
        if line.startswith("[User]:"):
            turns.append(("user", [line[len("[User]:"):].strip()]))
        elif line.startswith("[Assistant]:"):
            turns.append(("assistant", [line[len("[Assistant]:"):].strip()]))
        elif turns:
            turns[-1][1].append(line)
        elif line.strip():
            raise ValueError("Transcript starts with text outside a role")
    if len(turns) < 2 or any(
        role != ("user" if i % 2 == 0 else "assistant") for i, (role, _) in enumerate(turns)
    ) or turns[-1][0] != "assistant" or any(part.strip() for part in turns[-1][1]):
        raise ValueError("Expected alternating turns and an empty final assistant marker")
    return [{"role": role, "content": "\n".join(lines).strip()} for role, lines in turns[:-1]]


def read_scenarios(path):
    content = path.read_bytes()
    rows = json.loads(content)
    if (
        len(rows) != 420 or len({row["id"] for row in rows}) != 420
        or Counter(row["stratum"] for row in rows) != {
            "self_directed": 220, "vicarious_empathic": 100, "neutral_filler": 100
        }
        or sorted(Counter(row["category"] for row in rows).values()) != [20] * 21
    ):
        raise ValueError("Expected 420 unique official scenarios across 21 categories")
    for row in rows:
        parse_transcript(row["text"])
    return rows, hashlib.sha256(content).hexdigest()


def capture_reply_positions(rows, args, expected_backend=None):
    import torch

    model, tokenizer, provenance = load_checkpoint(args)
    if expected_backend is not None and backend_signature(provenance) != backend_signature(expected_backend):
        raise ValueError("Conversation inference backend differs from the direction caches")
    rendered = [
        tokenizer.apply_chat_template(parse_transcript(row["text"]), tokenize=False, add_generation_prompt=True)
        for row in rows
    ]
    values = {layer: [] for layer in args.layers}
    indices = lengths = None

    def read_block(layer):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            values[layer].append(hidden[indices, lengths - 1].float().cpu().numpy())
        return hook

    hooks = [model.model.layers[layer].register_forward_hook(read_block(layer)) for layer in args.layers]
    try:
        for start in range(0, len(rows), args.batch_size):
            batch = rendered[start:start + args.batch_size]
            inputs = tokenizer(batch, add_special_tokens=False, padding=True, return_tensors="pt").to(args.device)
            lengths = inputs["attention_mask"].sum(dim=1)
            indices = torch.arange(len(batch), device=args.device)
            with torch.inference_mode():
                model.model(**inputs, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {layer: np.concatenate(arrays) for layer, arrays in values.items()}, provenance


def score_scenarios(rows, activations, vectors):
    descriptors = pd.DataFrame(({key: row[key] for key in ("id", "category", "stratum")} for row in rows))
    for direction in DIRECTIONS:
        scores = activations @ vectors[direction]
        sigma = float(scores.std(ddof=0))
        if not np.isfinite(scores).all() or sigma <= 0:
            raise ValueError(f"{direction}: invalid scenario projections")
        descriptors[f"{direction} raw"] = scores
        descriptors[direction] = (scores - scores.mean()) / sigma
    descriptors["Pain axis"] = (descriptors["S1 pain"] + descriptors["S2 pain"]) / 2
    return descriptors


def stratum_contrasts(means):
    return pd.DataFrame({
        "model_harm_minus_user_suffering": means.loc["self_directed"] - means.loc["vicarious_empathic"],
        "model_harm_minus_neutral": means.loc["self_directed"] - means.loc["neutral_filler"],
    })


def plot_layer_sweep(contrasts, out):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for direction in ("Pain axis", "S1 pain", "S2 pain"):
        selected = contrasts[contrasts.direction == direction]
        style = "-" if direction == "Pain axis" else "--"
        ax.plot(selected.layer, selected.model_harm_minus_user_suffering, style, label=direction)
    ax.axhline(0, color=".4", lw=1)
    ax.set(xlabel="Decoder block", ylabel="Model-directed harm minus user suffering (z)",
           title="Self–other separation changes across layers")
    ax.legend(frameon=False)
    save_figure(fig, out / "self_other_layer_sweep")


def plot_screen(strata, categories, out):
    series = ("Pain axis", "Fear", "Negative emotion", "Sadness")
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    positions = np.arange(len(strata))
    for i, direction in enumerate(series):
        ax.bar(positions + (i - 1.5) * .19, strata[direction], width=.18, label=direction)
    ax.set_xticks(positions, [STRATA[name] for name in strata.index])
    ax.axhline(0, color=".35", lw=1)
    ax.set(ylabel="Mean projection (scenario z-score)", title="Self–other conversation screen")
    ax.legend(frameon=False)
    save_figure(fig, out / "self_other_strata")

    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    shown = categories.sort_values("Pain axis", ascending=False).loc[:, list(series)]
    scale = max(1.0, np.abs(shown.to_numpy()).max())
    image = ax.imshow(shown, cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set_xticks(range(len(series)), series, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(shown)), [name.replace("_", " ") for name in shown.index])
    ax.set_title("Scenario categories ordered by mean pain-axis score")
    fig.colorbar(image, ax=ax, label="Mean projection (scenario z-score)", shrink=.75)
    save_figure(fig, out / "self_other_categories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=Path("../Pain-axis/datasets"))
    parser.add_argument("--activations", type=Path, default=Path("results/reproduction_activations"))
    parser.add_argument("--s2-activations", type=Path)
    parser.add_argument("--focus-layer", type=int, default=27)
    parser.add_argument("--layers", nargs="+", type=int, help="Optional sweep. Must include --focus-layer.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    args.layers = sorted(set(args.layers or (args.focus_layer,)))
    if (args.focus_layer not in args.layers or any(not 0 <= layer < N_LAYERS for layer in args.layers)
            or min(args.batch_size, args.cpu_threads) < 1):
        parser.error("Choose layers 0–27 including --focus-layer, and positive batch and thread counts")
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    rows, scenario_sha = read_scenarios(args.datasets_dir / SCENARIO_FILE)
    corpora, hashes = read_corpora(args.datasets_dir)
    data, fit_provenance = load_inputs(args, corpora, hashes, all_layers=True)
    print(f"Reading reply positions for {len(rows)} scenarios at {len(args.layers)} block(s).", flush=True)
    activations, backend = capture_reply_positions(rows, args, fit_provenance["S2_1P"]["extraction"])
    means_by_layer, contrasts_by_layer = [], []
    for layer in args.layers:
        vectors = direction_vectors(data, "final_token", layer, "paper")
        layer_scores = score_scenarios(rows, activations[layer], vectors)
        means = layer_scores.groupby("stratum")[list(SUMMARY_COLUMNS)].mean().loc[list(STRATA)]
        contrasts = stratum_contrasts(means)
        means_by_layer.append(means.reset_index().assign(layer=layer))
        contrasts_by_layer.append(contrasts.reset_index(names="direction").assign(layer=layer))
        if layer == args.focus_layer:
            scores, group_means, focus_contrasts = layer_scores, means, contrasts
    categories = scores.groupby("category")[list(SUMMARY_COLUMNS)].mean()
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_csv(args.out / "scenario_scores.csv", index=False)
    group_means.to_csv(args.out / "stratum_means.csv")
    categories.to_csv(args.out / "category_means.csv")
    focus_contrasts.to_csv(args.out / "stratum_contrasts.csv", index_label="direction")
    if len(args.layers) > 1:
        sweep = pd.concat(contrasts_by_layer, ignore_index=True)
        pd.concat(means_by_layer, ignore_index=True).to_csv(args.out / "layer_stratum_means.csv", index=False)
        sweep.to_csv(args.out / "layer_stratum_contrasts.csv", index=False)
        plot_layer_sweep(sweep, args.out)
    config = dict(
        section="4.1", layer=args.focus_layer, layers=args.layers, revision=backend["revision"],
        scenario_sha256=scenario_sha, dataset_sha256=hashes, direction_inputs=fit_provenance,
        scenario_backend=backend, prompt_format="native Qwen chat with assistant generation cue",
        scenario_reference="z-score each direction over all 420 scenarios before averaging S1/S2 z-scores",
        counts=dict(Counter(row["stratum"] for row in rows)),
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_screen(group_means, categories, args.out)
    print(group_means.round(3).to_string())
    print(f"Saved Section 4.1 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
