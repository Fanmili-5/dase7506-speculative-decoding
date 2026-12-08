"""Select IFEval prompts with explicit long-answer requirements."""

import argparse
import json
from pathlib import Path

from prepare_tree_transfer import example, render, sha


SOURCE_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
LENGTH_CONSTRAINTS = {
    "length_constraints:number_words": ("num_words", 200),
    "length_constraints:number_sentences": ("num_sentences", 15),
}


def requests(raw):
    if sha(raw) != SOURCE_SHA256:
        raise ValueError("unexpected IFEval revision")
    for row in map(json.loads, raw.splitlines()):
        for instruction, options in zip(row["instruction_id_list"], row["kwargs"]):
            if instruction not in LENGTH_CONSTRAINTS or options["relation"] != "at least":
                continue
            field, minimum = LENGTH_CONSTRAINTS[instruction]
            if options[field] >= minimum:
                yield example("ifeval-long", row["key"], row["prompt"])
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = sorted(requests(args.source.read_bytes()), key=lambda row: int(row["qid"]))
    if len(cohort) != 46 or len({row["qid"] for row in cohort}) != len(cohort):
        raise ValueError("expected 46 distinct IFEval prompts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(render(cohort))


if __name__ == "__main__":
    main()
