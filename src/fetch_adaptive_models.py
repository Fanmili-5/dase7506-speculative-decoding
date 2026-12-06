"""Fetch public, pinned checkpoints for the single-GPU adaptive study."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


CHECKPOINTS = {
    "target": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "draft": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "target14": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--include-14b", action="store_true")
    args = parser.parse_args()
    for role, (model, revision) in CHECKPOINTS.items():
        if role == "target14" and not args.include_14b:
            continue
        snapshot_download(repo_id=model, revision=revision, local_dir=args.root / role,
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"])


if __name__ == "__main__":
    main()
