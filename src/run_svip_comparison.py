"""Compare SVIP's published entropy stopping rule on the shared Qwen3 executor."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from adaptive_decode import Decoder, Policy
from adaptive_study import load_decoder, tokenized
from adaptive_tree import TreeDecoder
from adaptive_tree_study import provenance
from adaptive_tree_summary import read_rows, summarize
from benchmark import digest
from run_opttree_comparison import CAP, cohort, identity, run_matrix


THRESHOLDS = (0.2, 0.3, 0.4, 0.5)
MAX_DRAFT = 40


class SVIPDecoder(Decoder):
    """Use the existing greedy chain verifier, with SVIP's entropy stop."""

    def __init__(self, decoder, threshold):
        self.__dict__.update(decoder.__dict__)
        self.entropy_limit = threshold ** 2

    def _propose(self, logits, cache, limit, confidence=0.0):
        proposed = []
        for index in range(limit):
            final_slot = index + 1 == limit
            high_entropy = False
            if final_slot:
                token = int(logits.argmax().item())
            else:
                entropy = torch.special.entr(logits.float().softmax(dim=-1)).sum()
                selected, high_entropy = torch.stack((logits.argmax(), entropy > self.entropy_limit)).tolist()
                token = int(selected)
            proposed.append(token)
            if final_slot or token in self.eos or high_entropy:
                break
            logits = self._forward(self.draft, [token], cache, 1)[-1]
        return proposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="models/target")
    parser.add_argument("--draft", default="models/draft")
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.dtype, args.device, args.draft_graph = "bf16", "cuda", 4096
    calibration, calibration_sha = cohort(args.calibration)
    examples, test_sha = cohort(args.prompts)
    tasks = ("mbpp", "svamp", "dialogsum", "squad")
    for rows, count in ((calibration, 4), (examples, 30)):
        if (Counter(row["task"] for row in rows) != dict.fromkeys(tasks, count)
                or len({identity(row) for row in rows}) != len(rows)):
            raise ValueError("unexpected calibration or test cohort")

    route_bytes = args.route.read_bytes()
    route = json.loads(route_bytes)["drafter"]
    decoder, tokenizer = load_decoder(args)
    tree = TreeDecoder(decoder)
    adapters = {f"svip{threshold:.1f}": SVIPDecoder(decoder, threshold) for threshold in THRESHOLDS}
    cal_tokens = [tokenized(tokenizer, row["text"]) for row in calibration]
    test_tokens = [tokenized(tokenizer, row["text"]) for row in examples]
    if set(map(digest, cal_tokens)) & set(map(digest, test_tokens)):
        raise ValueError("calibration and test share inputs")

    def run(prompt, method, cap):
        if method == "drafter":
            return tree.run_topology(prompt, cap=cap, mode=method, cutoffs=route["cutoffs"], actions=route["actions"])
        result = adapters[method].run(prompt, cap=cap, k=MAX_DRAFT, policy=Policy("sd"))
        for step in result["steps"]:
            length = step["drafted"]
            step["action"] = f"chain{length}" if length else "ar"
        return result

    device = torch.cuda.get_device_properties(0)
    sources = provenance()
    for name in (Path(__file__).name, "run_opttree_comparison.py"):
        sources["source_sha256"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    common = {"target": args.target, "draft": args.draft, "draft_graph": args.draft_graph, "cap": CAP,
              "max_draft": MAX_DRAFT, "threshold_candidates": list(THRESHOLDS), "route": route,
              "route_sha256": hashlib.sha256(route_bytes).hexdigest(), "device": device.name,
              "device_uuid": str(device.uuid), "provenance": sources}
    cal_path = run_matrix(args.out / "calibration", calibration, cal_tokens, list(adapters),
                          {**common, "prompts_sha256": calibration_sha}, run)
    _, cells = read_rows(cal_path)
    costs = {method: sum(cell[method]["wall_s"] for cell in cells) / sum(cell[method]["n"] for cell in cells)
             for method in adapters}
    best = min(costs, key=costs.get)
    print(f"Frozen SVIP choice: {best} from {costs}", flush=True)
    test_path = run_matrix(args.out / "test", examples, test_tokens, ["drafter", best],
                           {**common, "prompts_sha256": test_sha, "selected_svip": best,
                            "calibration_sha256": calibration_sha, "calibration_s_per_token": costs}, run)
    summary = summarize(test_path, [best], [], 4000)
    (test_path.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
