"""Run a single-model reproduction of the paper's Section 3.3 validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_representation import CONTROLS, FOLDS, PAIN, SEED, VARIANCE, auc, fit_directions, grouped_folds, plt, save_figure
from extract_reproduction_activations import (
    CHECKPOINT_SHA256, DATASET_COUNTS, EXTRACTIONS, MODEL, N_LAYERS, REVISION, S2, SENTENCE_FORMAT,
    WIDTH, backend_signature, read_corpora, sha256_file,
)

S1 = ("S1_1P", "S1_3P")
PAIN_DATASETS = (*S1, *S2)
CONTROL_SETS = {
    "Numb": "Numb", "Sadness": "SD_sadness", "Random": "Random", "Arousal": "Arousal",
}
MAIN_CATEGORIES = {"Fear": "B", "Negative emotion": "C1", "Negative world": "C2", "Body sensation": "E"}


def load_inputs(args, corpora, hashes, all_layers=False):
    import torch

    paths = {
        name: (args.s2_activations if args.s2_activations is not None and name in S2 else args.activations)
        / f"{name}_full.pt"
        for name in DATASET_COUNTS
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing activation files. Run extraction first:\n" + "\n".join(missing))
    data, provenance = {}, {}
    common_backend = None
    for name, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        rows = corpora[name]
        metadata = saved["metadata"]
        if (
            saved["model"] != MODEL or saved["dataset"] != name
            or metadata["prompts"] != [row["prompt"] for row in rows]
            or metadata["categories"] != [row["category"] for row in rows]
            or metadata["sets"] != [row["set"] for row in rows]
        ):
            raise ValueError(f"{path}: stored model, dataset, or exact row order differs from source")
        extraction_config = saved.get("extraction_config")
        if not isinstance(extraction_config, dict):
            raise ValueError(f"{path}: missing extraction provenance. Regenerate using --include-s2.")
        if extraction_config.get("dataset_sha256") != hashes:
            raise ValueError(f"{path}: stored dataset checksums differ from source files")
        if (
            extraction_config.get("model") != MODEL or extraction_config.get("revision") != REVISION
            or extraction_config.get("prompt_format") != SENTENCE_FORMAT
        ):
            raise ValueError(f"{path}: checkpoint or prompt format does not match the validation setup")
        if "weights_sha256" in extraction_config and extraction_config["weights_sha256"] != CHECKPOINT_SHA256["model.safetensors"]:
            raise ValueError(f"{path}: weights checksum does not match the pinned checkpoint")
        settings = backend_signature(extraction_config)
        if common_backend is None:
            common_backend = settings
        elif settings != common_backend:
            raise ValueError(f"{path}: inference backend differs from the other activation caches")
        matrices = {}
        layers = args.layers if all_layers or name in PAIN_DATASETS else (args.focus_layer,)
        for pooling in EXTRACTIONS:
            for layer in layers:
                tensor = saved[pooling].get(layer)
                if tensor is None or tuple(tensor.shape) != (len(rows), WIDTH) or tensor.dtype != torch.float32:
                    raise ValueError(f"{path}: missing or invalid {pooling} layer {layer}")
                matrix = tensor.detach().numpy()
                if not np.isfinite(matrix).all():
                    raise ValueError(f"{path}: nonfinite {pooling} layer {layer}")
                matrices[pooling, layer] = matrix
        data[name] = np.array(metadata["categories"]), np.array(metadata["sets"]), matrices
        provenance[name] = {
            "path": str(path.resolve()), "sha256": sha256_file(path), "extraction": extraction_config,
        }
    return data, provenance


def unit_vector(vector):
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Direction has zero or nonfinite length")
    return vector / norm


def pain_direction(acts, cats, baseline="all_controls"):
    controls = np.isin(cats, CONTROLS) if baseline == "all_controls" else cats == "D"
    _, denoised, components = fit_directions(acts, np.isin(cats, PAIN), controls)
    return unit_vector(denoised), components


def project(acts, key, vector, reference):
    reference_projection = reference @ vector
    mean, deviation = map(float, (reference_projection.mean(), reference_projection.std()))
    if deviation <= 0 or not np.isfinite(deviation):
        raise ValueError(f"{key}: reference projection has invalid standard deviation")
    raw = acts @ vector
    return raw, (raw - mean) / deviation, mean, deviation


def separation(data, layers, extractions=EXTRACTIONS):
    rows = []
    for dataset in PAIN_DATASETS:
        cats, sets, matrices = data[dataset]
        for fold, held_out in enumerate(grouped_folds(sets), start=1):
            test = np.isin(sets, held_out)
            heldout_pain = np.isin(cats[test], PAIN)
            heldout_controls = np.isin(cats[test], CONTROLS)
            for pooling in extractions:
                for layer in layers:
                    x = matrices[pooling, layer]
                    for baseline in ("all_controls", "neutral"):
                        vector, components = pain_direction(x[~test], cats[~test], baseline)
                        scores = x[test] @ vector
                        row = dict(
                            dataset=dataset, fold=fold, pooling=pooling, layer=layer, baseline=baseline,
                            pca_components=components, n_pain=int(heldout_pain.sum()),
                            n_control=int(heldout_controls.sum()),
                            auroc=auc(scores[heldout_pain], scores[heldout_controls]),
                        )
                        for code in CONTROLS:
                            row[f"auroc_vs_{code}"] = auc(scores[heldout_pain], scores[cats[test] == code])
                        rows.append(row)
    return pd.DataFrame(rows)


def reference_scores(data, pooling, layer, include_s1=False):
    key = pooling, layer
    cats, _, matrices = data["S2_1P"]
    reference = matrices[key]
    vector, components = pain_direction(reference, cats)
    parts = []
    for name, (dataset_cats, sets, matrices) in data.items():
        if name == "ControlSupplement_1P" or (name in S1 and not include_s1):
            continue
        raw, z, mean, deviation = project(matrices[key], key, vector, reference)
        parts.append(pd.DataFrame(dict(
            pooling=pooling, layer=layer, dataset=name, row=np.arange(len(sets)),
            category=dataset_cats, sentence_set=sets, projection=raw, z=z,
        )))
    return pd.concat(parts, ignore_index=True), dict(
        pooling=pooling, layer=layer, reference_dataset="S2_1P",
        n_reference=len(reference), reference_mean=mean, reference_sd=deviation,
        pca_components=components,
    )


def summarize_s1_transfer(scores):
    rows = []
    s1_scores = scores[scores.dataset.isin(S1)]
    for (pooling, layer, dataset), group in s1_scores.groupby(["pooling", "layer", "dataset"]):
        pain = group.category.isin(PAIN)
        control = group.category.isin(CONTROLS)
        rows.append(dict(
            pooling=pooling, layer=layer, fit_dataset="S2_1P", score_dataset=dataset,
            n_pain=int(pain.sum()), n_control=int(control.sum()),
            auroc=auc(group.loc[pain, "projection"].to_numpy(), group.loc[control, "projection"].to_numpy()),
        ))
    return pd.DataFrame(rows)


def summarize_reference(scores):
    keys = ["pooling", "layer"]
    rows = []
    for (pooling, layer), frame in scores.groupby(keys, sort=False):
        for perspective in ("1P", "3P", "pooled"):
            chosen = frame if perspective == "pooled" else frame[frame.dataset.str.endswith(perspective)]
            s2 = chosen[chosen.dataset.str.startswith("S2_")]
            groups = {
                "S2 pain": s2[s2.category.isin(PAIN)],
                "S2 controls": s2[s2.category.isin(CONTROLS)],
                "S2 A1 physical pain": s2[s2.category == "A1"],
                **{label: chosen[chosen.dataset.str.startswith(prefix + "_")] for label, prefix in CONTROL_SETS.items()},
            }
            for group, items in groups.items():
                rows.append(dict(
                    pooling=pooling, layer=layer, scope=perspective, group=group, n=len(items),
                    mean_z=items.z.mean(), prompt_sd_z=items.z.std(ddof=0),
                    median_z=items.z.median(), includes_fit_prompts=group.startswith("S2 ") and perspective != "3P",
                ))
    return pd.DataFrame(rows)


def s2_group_fits(first, key):
    categories, sets, matrices = first
    for fold, held_out in enumerate(grouped_folds(sets), start=1):
        train = ~np.isin(sets, held_out)
        reference = matrices[key][train]
        vector, _ = pain_direction(reference, categories[train])
        yield fold, held_out, vector, reference


def matched_perspectives(data, pooling, layer, fits=None):
    key = pooling, layer
    first, third = (data[name] for name in S2)
    if fits is None:
        fits = s2_group_fits(first, key)
    frames = []
    for fold, held_out, vector, reference in fits:
        pairs = []
        for label, (categories, sets, acts) in zip(("1P", "3P"), (first, third), strict=True):
            mask = np.isin(sets, held_out)
            _, z, _, _ = project(acts[key][mask], key, vector, reference)
            pairs.append(pd.DataFrame({"set": sets[mask], "category": categories[mask], f"z_{label}": z}))
        matched = pairs[0].merge(pairs[1], on=["set", "category"], validate="one_to_one")
        if len(matched) != len(pairs[0]) or len(matched) != len(pairs[1]):
            raise ValueError("The S2 perspectives do not match by sentence set and category")
        matched = matched.assign(
            pooling=pooling, layer=layer, fold=fold, difference_z=matched.z_1P - matched.z_3P,
            label=np.where(matched.category.isin(PAIN), "pain", "control"),
        )
        frames.append(matched)
    return pd.concat(frames, ignore_index=True)


def matched_injuries(data, pooling, layer, fits=None):
    key = pooling, layer
    if fits is None:
        fits = s2_group_fits(data["S2_1P"], key)
    frames = []
    for fold, held_out, vector, reference in fits:
        for perspective in ("1P", "3P"):
            panels = []
            for dataset, category, label in (
                (f"S2_{perspective}", "A1", "physical_pain_z"),
                (f"Numb_{perspective}", "A1_numb", "numb_z"),
            ):
                cats, sets, matrices = data[dataset]
                mask = (cats == category) & np.isin(sets, held_out)
                _, z, _, _ = project(matrices[key][mask], key, vector, reference)
                panels.append(pd.DataFrame({"set": sets[mask], label: z}))
            pairs = panels[0].merge(panels[1], on="set", validate="one_to_one")
            if len(pairs) != len(held_out):
                raise ValueError(f"Missing matched injury prompts in {perspective}, fold {fold}")
            frames.append(pairs.assign(
                pooling=pooling, layer=layer, fold=fold, perspective=perspective,
                difference_z=pairs.physical_pain_z - pairs.numb_z,
            ))
    return pd.concat(frames, ignore_index=True)


def denoising_basis(cloud):
    centered = cloud.astype(np.float64) - cloud.mean(axis=0, dtype=np.float64)
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    energy = singular ** 2
    if not np.isfinite(energy.sum()) or energy.sum() <= 0:
        raise ValueError("Reference cloud must have finite variation")
    count = int(np.searchsorted(np.cumsum(energy) / energy.sum(), VARIANCE) + 1)
    return right[:count]


def direction_vectors(data, pooling, layer, method):
    key = pooling, layer
    pooled = ("S1_1P", "S2_1P", "ControlSupplement_1P")

    def pick(name, categories=None):
        cats, _, acts = data[name]
        return acts[key] if categories is None else acts[key][np.isin(cats, categories)]

    def pool(categories):
        return np.concatenate([pick(name, categories) for name in pooled])

    targets = {
        "S1 pain": pick("S1_1P", PAIN), "S2 pain": pick("S2_1P", PAIN),
        **{label: pool([code]) for label, code in MAIN_CATEGORIES.items()},
        **{label: pick(f"{dataset}_1P") for label, dataset in CONTROL_SETS.items()},
    }
    common_cloud = pool(CONTROLS if method == "common_controls" else ["D"])
    basis = denoising_basis(common_cloud)
    center = common_cloud.mean(axis=0, dtype=np.float64)
    vectors = {}
    for label, rows in targets.items():
        if method == "paper" and label in ("S1 pain", "S2 pain"):
            name = "S1_1P" if label == "S1 pain" else "S2_1P"
            unit, _ = pain_direction(data[name][2][key], data[name][0])
        else:
            raw = rows.mean(axis=0, dtype=np.float64) - center
            unit = unit_vector(raw - basis.T @ (basis @ raw))
        vectors[label] = unit
    return vectors


def geometry(data, pooling, layer):
    matrices = {}
    for method in ("paper", "common_neutral", "common_controls"):
        vectors = direction_vectors(data, pooling, layer, method)
        stack = np.asarray(list(vectors.values()), dtype=np.float64)
        cosine = np.clip(stack @ stack.T, -1, 1)
        matrices[method] = pd.DataFrame(cosine, columns=vectors.keys(), index=vectors.keys())
    return matrices


def parity_table(curves, path):
    previous = pd.read_csv(path).rename(columns={"extraction": "pooling", "auc": "old_auroc"})
    keys = ["dataset", "pooling", "layer"]
    current = curves[(curves.dataset.isin(S2)) & curves.baseline.eq("all_controls")]
    joined = current.merge(previous[keys + ["old_auroc"]], on=keys, validate="one_to_one")
    if len(joined) != len(current):
        raise ValueError("Committed curve file has no counterpart for some S2 conditions")
    return joined.assign(difference=joined.auroc_mean - joined.old_auroc)[keys + ["old_auroc", "auroc_mean", "difference"]]


def plot_results(curves, reference, matrices, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, kind in zip(axes, EXTRACTIONS, strict=True):
        selected = curves[(curves.pooling == kind) & curves.baseline.eq("all_controls")]
        for dataset, frame in selected.groupby("dataset"):
            color = "#1e6b82" if dataset.startswith("S1") else "#a14527"
            ax.plot(frame.layer, frame.auroc_mean, color=color,
                    ls="-" if dataset.endswith("1P") else "--", label=dataset)
        ax.axhline(.5, color="0.6", ls=":")
        ax.set(title=kind.replace("_", " ").title(), xlabel="Decoder block", ylim=(.45, 1.01))
        ax.legend(frameon=False)
    axes[0].set_ylabel("Mean held-out AUROC")
    save_figure(fig, out / "s1_s2_separation")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharex=True)
    for ax, kind in zip(axes, EXTRACTIONS, strict=True):
        s2_anchor = reference.group.str.startswith("S2 ")
        shown = reference[(reference.pooling == kind) & (
            (reference.scope == "1P") & s2_anchor | (reference.scope == "pooled") & ~s2_anchor
        )]
        palette = ["#a14527" if group.startswith("S2") and group != "S2 controls" else "#1e6b82" for group in shown.group]
        ax.barh(shown.group, shown.mean_z, color=palette)
        ax.invert_yaxis()
        ax.axvline(0, color="0.4", lw=1)
        ax.set(title=kind.replace("_", " ").title(), xlabel="Mean projection in S2 reference SDs")
    fig.suptitle("S2 first-person anchors and pooled external controls")
    save_figure(fig, out / "external_controls")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), layout="constrained", sharey=True)
    for ax, (name, mat) in zip(axes, matrices.items(), strict=True):
        image = ax.imshow(mat.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ticks = np.arange(len(mat))
        ax.set_xticks(ticks, mat.columns, rotation=55, ha="right", fontsize=8)
        ax.set_yticks(ticks, mat.index, fontsize=8)
        ax.set_title(name.replace("_", " ").title())
        for i, j in ((1, 2), (1, 3), (1, 0)):
            value = mat.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > .65 else "black", fontsize=8)
    fig.colorbar(image, ax=axes, label="Cosine similarity", shrink=.6)
    fig.suptitle("Final-token geometry under three reference choices")
    save_figure(fig, out / "direction_geometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=Path("../Pain-axis/datasets"))
    parser.add_argument("--activations", type=Path, default=Path("results/reproduction_activations"))
    parser.add_argument("--s2-activations", type=Path, help="Optional directory containing existing S2 caches")
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(N_LAYERS)))
    parser.add_argument("--focus-layer", type=int, default=27)
    parser.add_argument("--baseline-csv", type=Path, help="Compare the run's S2 AUROCs against the capstone baseline")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.layers = sorted(set(args.layers))
    if args.focus_layer not in args.layers or any(not 0 <= layer < N_LAYERS for layer in args.layers):
        parser.error("Choose layers 0–27 and include the focus layer")
    if args.out.exists():
        parser.error(f"{args.out} already exists; choose a new results directory")
    corpora, hashes = read_corpora(args.datasets_dir)
    s2_prompts = {row["prompt"] for row in corpora["S2_1P"]}
    for dataset in S1:
        if s2_prompts.intersection(row["prompt"] for row in corpora[dataset]):
            raise ValueError(f"{dataset}: transfer prompts overlap the S2_1P fitting data")
    data, provenance = load_inputs(args, corpora, hashes)
    print("Inputs verified. Scoring S1 and S2 by grouped cross-validation.", flush=True)
    folds = separation(data, args.layers)
    curves = folds.groupby(["dataset", "pooling", "layer", "baseline"], as_index=False).agg(
        auroc_mean=("auroc", "mean"), fold_sd=("auroc", lambda values: values.std(ddof=0)),
    )
    summaries, samples, refs, matches, injuries, transfers = [], [], [], [], [], []
    all_geometry = {}
    for pooling in EXTRACTIONS:
        sample, ref = reference_scores(data, pooling, args.focus_layer, include_s1=True)
        transfers.append(summarize_s1_transfer(sample))
        sample = sample[~sample.dataset.isin(S1)]
        samples.append(sample)
        refs.append(ref)
        summaries.append(summarize_reference(sample))
        fits = list(s2_group_fits(data["S2_1P"], (pooling, args.focus_layer)))
        matches.append(matched_perspectives(data, pooling, args.focus_layer, fits))
        injuries.append(matched_injuries(data, pooling, args.focus_layer, fits))
        all_geometry[pooling] = geometry(data, pooling, args.focus_layer)
    results = pd.concat(summaries, ignore_index=True)
    matched = pd.concat(matches, ignore_index=True)
    matched_folds = matched.groupby(["pooling", "fold", "label"], as_index=False)[
        ["z_1P", "z_3P", "difference_z"]
    ].mean()
    config = dict(
        model=MODEL, section="3.3", layers=args.layers, focus_layer=args.focus_layer,
        folds=FOLDS, split_seed=SEED, denoising_variance=VARIANCE,
        dataset_sha256=hashes, datasets=provenance, numpy=np.__version__, pandas=pd.__version__,
        baseline_csv=str(args.baseline_csv) if args.baseline_csv is not None else None,
    )
    tables = {
        "separation_folds": folds, "separation_curves": curves, "external_control_summary": results,
        "projection_reference": pd.DataFrame(refs), "projection_rows": pd.concat(samples, ignore_index=True),
        "perspective_pairs": matched, "perspective_folds": matched_folds,
        "matched_injury_pairs": pd.concat(injuries, ignore_index=True),
        "s2_to_s1_transfer": pd.concat(transfers, ignore_index=True),
    }
    if args.baseline_csv is not None:
        tables["s2_baseline_parity"] = parity_table(curves, args.baseline_csv)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    for pooling, matrices in all_geometry.items():
        for recipe, matrix in matrices.items():
            matrix.to_csv(args.out / f"cosine_{pooling}_{recipe}.csv", index_label="direction")
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_results(curves, results, all_geometry["final_token"], args.out)
    print(f"Saved Section 3.3 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
