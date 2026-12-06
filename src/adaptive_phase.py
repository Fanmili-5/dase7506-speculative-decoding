"""Filter a request's break-even draft state between verification rounds."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import statistics


PHASE_POLICIES = ("phase_state", "phase_target", "phase_history")


def target_score(signals):
    return signals["margin"] + signals["layer_score"]


class PhaseTracker:
    def __init__(self, profile, mode):
        self.profile = profile
        self.use_target = mode != "phase_history"
        self.use_acceptance = mode != "phase_target"
        self.probability = profile["prior"]

    def should_draft(self, signals, lag, cold):
        profile = self.profile
        if self.use_target and signals is not None:
            bucket = bisect_right(profile["cutoffs"], target_score(signals))
            low = (1 - self.probability) * profile["emission"][0][bucket]
            high = self.probability * profile["emission"][1][bucket]
            self.probability = high / (low + high)
        committed = ((1 - self.probability) * profile["mean_committed"][0]
                     + self.probability * profile["mean_committed"][1])
        index = -1 if cold else min(lag, profile["max_lag"])
        return profile["draft_ms"][index] / committed < profile["target_ms"]

    def advance(self, count, accepted):
        if self.use_acceptance and accepted is not None:
            self.probability = float(accepted >= self.profile["break_even_accepted"])
        from_low, from_high = self.profile["transition"][count]
        self.probability = ((1 - self.probability) * from_low + self.probability * from_high)


def fit(rows, width):
    from adaptive_horizon import costs, longest_match

    usable = [r for r in rows if r["ar_matches_trace"] and r["n"] > width + 1]
    if not usable:
        raise ValueError("no exact target calibration paths")
    _, warm = costs(usable)
    cold = [m["step_ms"] for r in usable for m in r["measured_actions"]
            if m["lag"] == -1 and m["equal_reference"]]
    if not cold:
        raise ValueError("no exact cold calibration rounds")
    target_ms = statistics.median(statistics.median(r["ar_step_ms"]) for r in usable)
    break_even = int(warm[0] / target_ms)
    sequences = []
    for row in usable:
        samples = []
        for position in range(row["n"] - width):
            signals = row["signals"][position]
            count = longest_match(row["teacher_forced_matches"], position, width)
            samples.append((int(count >= break_even), count + 1, target_score(signals) if signals else None))
        sequences.append(samples)
    scores = sorted(score for seq in sequences for _, _, score in seq if score is not None)
    cutoffs = sorted({scores[len(scores) // 3], scores[2 * len(scores) // 3]})
    emissions = [Counter(), Counter()]
    committed = [[], []]
    transitions = [Counter() for _ in range(width + 2)]
    for seq in sequences:
        for index, (state, count, score) in enumerate(seq):
            committed[state].append(count)
            if score is not None:
                emissions[state][bisect_right(cutoffs, score)] += 1
            for displacement, row in enumerate(seq[index + 1:index + width + 2], start=1):
                transitions[displacement][state, row[0]] += 1
    if not all(committed) or not all(emissions):
        raise ValueError("calibrated target paths need both break-even states")
    buckets = len(cutoffs) + 1
    emission = [[(counts[b] + 1) / (sum(counts.values()) + buckets) for b in range(buckets)]
                for counts in emissions]
    transition = [[0.0, 1.0]]
    for counts in transitions[1:]:
        transition.append([(counts[state, 1] + 1) / (counts[state, 0] + counts[state, 1] + 2)
                           for state in (0, 1)])
    return {"width": width, "break_even_accepted": break_even, "target_ms": target_ms,
            "draft_ms": [*warm, statistics.median(cold)], "max_lag": len(warm) - 1, "cutoffs": cutoffs,
            "prior": len(committed[1]) / sum(map(len, committed)), "mean_committed": list(map(statistics.mean, committed)),
            "emission": emission, "transition": transition, "calibration_requests": len(usable),
            "calibration_state_counts": list(map(len, committed))}


def main():
    from adaptive_horizon import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    args = parser.parse_args()
    if args.width < 1:
        parser.error("draft width must be positive")
    args.out.write_text(json.dumps(fit(load(args.calibration), args.width), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
