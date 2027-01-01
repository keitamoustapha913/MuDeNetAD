# Does the gap detector depend on which healthy photos it sees?

The [practice rule](CONTEXT_TRIAL.md) chooses whether to look for missing material by testing a network on simulated damage. A useful check should still work when we change the healthy examples used to train it or to choose its settings.

Number sorted healthy training photos starting from zero. Group each by its remainder after division by six. Fit on group 0 or 2 and select settings on group 1 or 3. This gives four combinations. Each uses seeds 42 and 7 together to choose one method. Thresholds still come from the usual healthy validation set. Groups 4 and 5 are reserved for counting false alarms after selection. Only the gap detector observes this separation. The rest of the system can have seen these photos.

The [runner](context_split.py) saves practice results, healthy alarms and test pixel counts. The [report](context_split_report.py) recomputes the selection, checks the original bag run against its saved counts and adds new warnings only on previously unmarked bags. These are repeated measurements on the same development benchmark. They do not measure performance on new products.

## Reproduction

Run in the vision environment with the existing data and earlier results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for offset in 0 2
do
    tag=""
    if [ "$offset" = 0 ]; then tag=ref_; fi
    python -B -m context_split "$offset" ~/Downloads/juice_bottle .artifacts/five/pushpins | cmp - "context_split_${tag}0.txt" || exit 1
    python -B -m context_split "$offset" .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors | cmp - "context_split_${tag}1.txt" || exit 1
    python -B -m context_split "$offset" .artifacts/cross/screw_bag | cmp - "context_split_${tag}2.txt" || exit 1
done
python -B -m context_split_report
python -B -m unittest tests.test_context_split
```

## Results

All four choices enabled the check only for bags. Bottles and boxes fell below the practice requirement. Pushpins and connectors failed the initial contrast check. All choices expanded the outline by two pixels. Each pair below gives seed 42 followed by seed 7.

| Fit | Practice | Vote | Healthy audit alarms / 120 | Healthy test alarms / 122 | Physical overlaps / 82 | Structural Dice |
|---|---|---|---:|---:|---:|---:|
| 0 | 1 | Mean | 1 / 1 | 0 / 0 | 37 / 38 | 50.16% / 52.32% |
| 0 | 3 | Majority | 3 / 1 | 2 / 0 | 39 / 38 | 51.61% / 52.33% |
| 2 | 1 | Mean | 1 / 3 | 0 / 4 | 42 / 38 | 51.50% / 52.90% |
| 2 | 3 | Mean | 1 / 3 | 0 / 4 | 42 / 38 | 51.50% / 52.90% |

The last two rows reuse identical predictions. Changing the healthy training photos alone introduced four test alarms for seed 7 even with the same voting method. Every fit flagged at least one of the 120 extra healthy bags. The original observation of zero test alarms therefore does not hold reliably.

On this experimental bag pipeline logical Dice ranged from 84.24% to 84.35% and combined Dice from 83.65% to 83.79%. Mean physical Dice per damaged photo was only 29.52% to 32.17%. The best coverage still missed 40 damaged bags. The major remaining problem is finding more kinds of damage. The [full hybrid evaluation](SURFACE_JOINT.md) uses additional engineered checks and remains a separate comparison.
