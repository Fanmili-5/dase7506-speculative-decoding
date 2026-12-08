# Follow-up routing controls

The [protocol](../../paper/adaptive-tree-followup-protocol.md) defines a
disjoint 120-prompt greedy evaluation and one-step checks. Each target uses a
frozen task-level mixture recorded in `mix-*.json`. The fitted probabilities
use only the earlier 200-prompt transfer cohort. The measured fractions are
in each follow-up test summary.

- `test-*` contains manifest, paired raw request records, summary and task
  scores.
- `native-*.json` records native and padded target-only timing at the same
  six input prefixes, including raw pairs and token agreement.
- `feedback-assignment-*.json` compares the observed feedback shape to an
  assignment with the exact same frequencies on fixed prefixes. In these
  runs, no retained stratum has both routed actions because cache lag records
  whether the preceding round accepted its entire draft. The unit ratio is
  a consequence of duplicating the original assignment.
- `matched-prefix.json` uses the existing archived prefix interventions and
  the frozen target-gap and draft-gap assignments. It also compares draft-gap
  with the cache-only action pooled over confidence in each calibration lag
  bucket. This comparison measures one-round throughput at fixed prefixes.
- `draft-mix-*` compares live draft confidence to a task-specific random
  mixture with the same confidence-computation overhead. The source recorded
  in those manifests is available at commit `ad30858`.
- `cache-control-*` pairs the complete selector with a policy that chooses
  by cache lag alone. Both compute confidence, start from the same cold-cache
  fork, and use the actions calibrated before either runs. The source pinned
  by these timing manifests is available at commit `eccdb0a`.

Recompute the timing tables on CPU from the repository root. The checks leave
the archived results unchanged.

```bash
(cd results/tree-followup && shasum -a 256 -c SHA256SUMS)
work=$(mktemp -d)
for size in 8b 14b; do
  test_dir="results/tree-followup/test-$size"
  prefix="results/tree-followup/feedback-assignment-$size.json"
  python src/analyze_tree_followup.py test "$test_dir/observations.jsonl" \
    --out "$work/test-$size.json"
  cmp "$test_dir/summary.json" "$work/test-$size.json"
  for control in draft-mix cache-control; do
    run_dir="results/tree-followup/$control-$size"
    cp -R "$run_dir" "$work/"
    python src/run_draft_mix_control.py --out "$work/$control-$size" --reduce-only
    cmp "$run_dir/summary.json" "$work/$control-$size/summary.json"
  done
  cp "$prefix" "$work/"
  python src/profile_feedback_assignment.py --out "$work/feedback-assignment-$size.json" --reduce-only
  cmp "$prefix" "$work/feedback-assignment-$size.json"
done
python src/analyze_matched_route.py results/adaptive-tree --out "$work/matched-prefix.json"
cmp results/tree-followup/matched-prefix.json "$work/matched-prefix.json"
```
