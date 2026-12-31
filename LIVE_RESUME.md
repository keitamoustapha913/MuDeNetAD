# Resuming a fresh evaluation between collections

Long evaluations previously fitted all five detectors before producing any measurements. A stopped process could lose all of its work. The optional checkpoint mode measures one product at a time and saves it only after every test photograph in that collection has been measured.

Use the environment and ordered roots in [the five-product setup](LIVE_INVENTORY.md). Choose a separate empty directory for each run. After an interruption repeat the same command with the same directory.

```bash
for seed in 42 7
do
    python -m normal_parts.live_evaluate "$seed" "${roots[@]}" \
        --checkpoint ".artifacts/five/resume-support-$seed"
done
```

Progress appears on standard error. The final JSON report appears on standard output after all requested products have been measured. Omit the option for the original joint fitting path.

## What is reused

For each completed product we save its annotated, overlapping and predicted pixel counts by photograph. These counts enter the report only. We also save the coordinates and scores discovered on healthy training photos, with their original array type. This lets unfinished products use the completed collections as transfer sources. Neither test counts nor validation landmarks are transfer inputs.

The first run still fits healthy landmark detectors for every product before it can train the first transferred scorer. Each target excludes its own collection. The remaining layout, inventory, scene and localization stages use the same fitting and measurement functions as the joint run. An interrupted product starts again from its own healthy data. A run interrupted before finishing its first product must repeat the initial fitting.

## Keeping runs separate

The manifest records the seed, ordered paths, library versions, Python sources in the detector package, localization metrics, and input file contents including annotations. The input check reads the annotations only to fingerprint files. A separate checksum binds each completed product to its manifest and position. The reader verifies the exact test photograph list and rejects changed inputs and damaged records. Writes use temporary files and an atomic replacement. Keep the directory local to one writer and leave the source and input files unchanged during measurement.

This is a measurement cache. It stores neither reusable trained networks nor predicted masks. Repeating a finished run in its directory verifies and summarizes saved counts. Use a new directory for an independent fit. The detailed verification tests simulate a failure after the first product, check the unchanged transfer tensors and exercise rejection of swapped records, altered data, seed changes and path reordering.

```bash
python -m unittest tests.test_live_resume tests.test_live_evaluate
```
