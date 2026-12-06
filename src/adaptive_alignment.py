"""Build a weight-only target-to-draft logit readout from shared token IDs."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch


HEAD_NAMES = ("lm_head.weight", "model.embed_tokens.weight")


def head_file(checkpoint):
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        for name in HEAD_NAMES:
            if name in mapping:
                return checkpoint / mapping[name], name
    else:
        path = checkpoint / "model.safetensors"
        with safe_open(path, framework="pt", device="cpu") as weights:
            for name in HEAD_NAMES:
                if name in weights.keys():
                    return path, name
    raise ValueError(f"no output head or tied embedding in {checkpoint}")


def selected_rows(paths, ids):
    heads = []
    for path, name in paths:
        with safe_open(path, framework="pt", device="cpu") as weights:
            heads.append(weights.get_tensor(name).index_select(0, ids).float())
    return heads


def fit_alignment(target, draft, anchors, seed, ridge_scale, diagnostic_rows=0):
    paths = [head_file(checkpoint) for checkpoint in (target, draft)]
    vocabularies = [json.loads((p / "config.json").read_text())["vocab_size"] for p in (target, draft)]
    if len(set(vocabularies)) != 1 or anchors < 1 or anchors + diagnostic_rows > vocabularies[0]:
        raise ValueError("alignment needs shared vocabulary dimensions and a valid anchor count")
    ids = torch.randperm(vocabularies[0], generator=torch.Generator().manual_seed(seed))
    large, small = selected_rows(paths, ids[:anchors].sort().values)
    covariance = small.T @ small
    # Ridge scale follows the typical diagonal magnitude, independent of model size.
    ridge = covariance.diagonal().mean() * ridge_scale
    covariance.diagonal().add_(ridge)
    projection = torch.linalg.solve(covariance, small.T @ large)
    result = {"anchor_tokens": str(anchors), "seed": str(seed), "ridge_scale": str(ridge_scale),
              "ridge": str(float(ridge.item())),
              "target_head": paths[0][1], "draft_head": paths[1][1]}
    diagnostic = None
    if diagnostic_rows:
        test_large, test_small = selected_rows(paths, ids[-diagnostic_rows:].sort().values)
        shuffle = torch.randperm(anchors, generator=torch.Generator().manual_seed(seed + 1))
        placebo = torch.linalg.solve(covariance, small.T @ large[shuffle])

        def weight_fit(readout):
            reconstructed = test_small @ readout
            relative_error = (test_large - reconstructed).square().sum() / test_large.square().sum()
            cosine = torch.nn.functional.cosine_similarity(test_large, reconstructed, dim=-1).mean()
            return {"relative_squared_error": float(relative_error.item()), "mean_row_cosine": float(cosine.item())}

        diagnostic = {"held_out_token_rows": diagnostic_rows, "aligned": weight_fit(projection),
                      "shuffled_anchors": weight_fit(placebo)}
    return projection.contiguous(), result, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--anchors", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=16087)
    parser.add_argument("--ridge-scale", type=float, default=0.01)
    parser.add_argument("--diagnostics", type=Path, help="save a reconstruction check on 1,024 unseen token rows")
    args = parser.parse_args()
    if args.ridge_scale <= 0:
        parser.error("ridge scale must be positive")
    torch.set_num_threads(2)
    projection, metadata, diagnostic = fit_alignment(args.target, args.draft, args.anchors, args.seed, args.ridge_scale,
                                                      diagnostic_rows=1024 if args.diagnostics else 0)
    save_file({"projection": projection}, args.out, metadata=metadata)
    if args.diagnostics:
        args.diagnostics.write_text(json.dumps(diagnostic, indent=2) + "\n")
    print(f"saved {tuple(projection.shape)} alignment from {args.anchors} shared token rows")


if __name__ == "__main__":
    main()
