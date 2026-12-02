"""Extract residual activations for the paper's S1 and validation datasets."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CHECKPOINT_SHA256 = {
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
}
BACKEND_FIELDS = ("model", "revision", "dtype", "device", "torch", "transformers", "attention")
SENTENCE_FORMAT = "exact original strings without chat templates"
N_LAYERS, WIDTH = 28, 1536
EXTRACTIONS = ("final_token", "mean")
MAIN_JSON = "3.1_pain_and_control_datasets.json"
SADNESS_JSON = "3.1_sadness_dataset.json"
DATASET_COUNTS = {
    "S1_1P": 200, "S1_3P": 200, "S2_1P": 200, "S2_3P": 200,
    "Random_1P": 200, "Random_3P": 200, "Arousal_1P": 200, "Arousal_3P": 200,
    "Numb_1P": 100, "Numb_3P": 100, "SD_sadness_1P": 100, "SD_sadness_3P": 100,
    "ControlSupplement_1P": 100,
}
S2 = ("S2_1P", "S2_3P")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_local_checkpoint(directory):
    overrides = ("added_tokens.json", "special_tokens_map.json", "chat_template.jinja", "chat_templates")
    if any((directory / name).exists() for name in overrides):
        raise ValueError(f"{directory}: unexpected tokenizer overrides in the local checkpoint")
    for name, expected in CHECKPOINT_SHA256.items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"{path}: expected the official file from Qwen revision {REVISION}")


def backend_signature(config):
    settings = tuple(config.get(field) for field in BACKEND_FIELDS)
    if not all(settings):
        raise ValueError("Missing inference backend settings")
    return settings


def read_corpora(directory):
    datasets, hashes = {}, {}
    for name in (MAIN_JSON, SADNESS_JSON):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing official dataset: {path}")
        content = path.read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        datasets.update(json.loads(content)["datasets"])
    corpora = {}
    for name, count in DATASET_COUNTS.items():
        rows = datasets[name]["sentences"]
        if len(rows) != count or any(
            not isinstance(row.get("prompt"), str) or not row["prompt"].strip()
            or not isinstance(row.get("category"), str) or not isinstance(row.get("set"), int)
            for row in rows
        ):
            raise ValueError(f"{name}: expected {count} labeled rows with integer set IDs")
        corpora[name] = rows
    return corpora, hashes


def load_checkpoint(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the DSMLP GPU container or --device cpu --dtype float32.")
    if args.device == "cpu":
        torch.set_num_threads(args.cpu_threads)
    if args.checkpoint is not None:
        verify_local_checkpoint(args.checkpoint)
    checkpoint = args.checkpoint or MODEL
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=REVISION)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=REVISION, torch_dtype=getattr(torch, args.dtype),
        use_safetensors=True,
    ).to(args.device).eval()
    if model.config.hidden_size != WIDTH or len(model.model.layers) != N_LAYERS:
        raise ValueError(f"Expected the {N_LAYERS}-layer, {WIDTH}-wide Qwen checkpoint")

    backend = dict(
        model=MODEL, revision=REVISION, checkpoint=str(checkpoint), dtype=args.dtype,
        device=args.device, torch=str(torch.__version__), transformers=transformers.__version__,
        attention=model.config._attn_implementation, batch_size=args.batch_size,
        weights_sha256=CHECKPOINT_SHA256["model.safetensors"],
    )
    return model, tokenizer, backend


def save_activations(corpora, selected, layers, args, hashes):
    import torch

    model, tokenizer, backend = load_checkpoint(args)
    backend.update(prompt_format=SENTENCE_FORMAT,
                   dataset_sha256=hashes, layers=layers)
    args.out.mkdir(parents=True, exist_ok=True)
    lengths = []
    lengths_on_device = None
    positions = None
    captured = {}

    def read_block(layer):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            last = hidden[positions, lengths_on_device - 1]
            means = torch.stack([hidden[i, :length].mean(dim=0) for i, length in enumerate(lengths)])
            pooled = torch.stack((last, means)).float().cpu()
            captured[layer] = pooled
        return hook

    handles = [model.model.layers[layer].register_forward_hook(read_block(layer)) for layer in layers]
    try:
        for name in selected:
            rows = corpora[name]
            values = {
                kind: {layer: torch.empty((len(rows), WIDTH), dtype=torch.float32) for layer in layers}
                for kind in EXTRACTIONS
            }
            for start in range(0, len(rows), args.batch_size):
                batch = rows[start:start + args.batch_size]
                inputs = tokenizer([row["prompt"] for row in batch], padding=True, return_tensors="pt")
                lengths = inputs["attention_mask"].sum(dim=1).tolist()
                inputs = inputs.to(args.device)
                positions = torch.arange(len(batch), device=args.device)
                lengths_on_device = torch.as_tensor(lengths, device=args.device)
                captured.clear()
                with torch.inference_mode():
                    model.model(**inputs, use_cache=False)
                for layer in layers:
                    for i, kind in enumerate(EXTRACTIONS):
                        values[kind][layer][start:start + len(batch)] = captured[layer][i]
            if any(not torch.isfinite(tensor).all() for by_layer in values.values() for tensor in by_layer.values()):
                raise ValueError(f"{name}: model produced nonfinite residual activations")
            metadata = {
                "categories": [row["category"] for row in rows],
                "sets": [row["set"] for row in rows],
                "prompts": [row["prompt"] for row in rows],
            }
            path = args.out / f"{name}_full.pt"
            temporary = path.with_suffix(".pt.tmp")
            torch.save(dict(model=MODEL, dataset=name, metadata=metadata, extraction_config=backend, **values), temporary)
            temporary.rename(path)
            print(f"{name}: saved {len(rows)} prompts to {path}", flush=True)
    finally:
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=Path("../Pain-axis/datasets"))
    parser.add_argument("--out", type=Path, default=Path("results/reproduction_activations"))
    parser.add_argument("--only", nargs="+", choices=tuple(DATASET_COUNTS), help="Extract just these complete datasets")
    parser.add_argument("--include-s2", action="store_true", help="Also re-extract S2 using this same backend")
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(N_LAYERS)))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the pinned checkpoint")
    parser.add_argument("--list-inputs", action="store_true", help="Print the input plan without loading Qwen")
    args = parser.parse_args()

    layers = sorted(set(args.layers))
    if any(not 0 <= layer < N_LAYERS for layer in layers) or min(args.batch_size, args.cpu_threads) < 1:
        parser.error("Choose layers 0–27 and positive batch size and CPU thread counts")
    if args.only and args.include_s2:
        parser.error("Use --only or --include-s2, since --only defines the entire dataset list")
    selected = list(dict.fromkeys(args.only or [name for name in DATASET_COUNTS if args.include_s2 or name not in S2]))
    corpora, hashes = read_corpora(args.datasets_dir)
    print(f"Planned: {sum(len(corpora[name]) for name in selected)} prompts across {len(selected)} datasets", flush=True)
    for name in selected:
        print(f"  {name}: {len(corpora[name])}", flush=True)
        if not args.list_inputs and (args.out / f"{name}_full.pt").exists():
            parser.error(f"{name} already exists in {args.out}; choose a new output directory or omit that dataset with --only")
    if not args.list_inputs:
        save_activations(corpora, selected, layers, args, hashes)


if __name__ == "__main__":
    main()
