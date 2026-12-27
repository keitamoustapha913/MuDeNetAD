# How much of the component changed colour?

The [previous detector](SLOT_BOUNDARY.md) covered all 367 marked pixels on damaged tray 039, but highlighted 719 and 628 pixels across two runs. The earlier colour and insertion detectors could expand a small stain to include normal material around it. This contributed to a gap between the two runs.

## Using component context

Reuse the [normal colour comparison](COLOUR_SUPPORT.md) before expanding the mask. Only shrink an existing warning if the largest unfamiliar patch lies mostly on the learned foreground, leaves some of the component intact, and joins a component of normal size. Require the expected number of candidates with no undersized body. This last check protects broken components. An early version selected a separate 33-pixel colour change on tray 004 and missed the break entirely.

The normal validation range was 534 to 737 pixels per body. The largest unexpected colour patch in validation covered two pixels. The foreground and colour distributions come from normal images. The majority rule, minimum area and colour distance are engineered. This step uses no new neural training.

## Results

Pairs show seeds 42 and 7.

| Prediction | Structural Dice | Mean Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|
| Previous | 83.32% / 82.45% | 77.62% / 75.66% | 1 / 1 |
| Shrink on colour evidence alone | 77.27% / 77.10% | 73.55% / 73.21% | 4 / 4 |
| Require intact component context | 84.03% / 84.26% | 78.84% / 78.87% | 1 / 1 |

The final check improved Dice on all four and nine changed photographs. On tray 039 it retained 354 marked pixels among 403 predicted pixels. The tighter outlines sacrifice some correct coverage. No logical or good-image predictions changed. The 85% structural target remains open. Test failures informed development, so these results need independent validation.

## Reproduction

The first command replays all five collections. The earlier slot model selected only pushpins. Fresh fits on that collection produced byte-identical candidate archives to using the cached normal component models at both seeds.

```sh
python -m normal_parts.slot_tint_results
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_tint_check .artifacts/five/pushpins "$folder" "$seed"
done
python -m normal_parts.slot_tint_results "$folder"
python -m unittest tests.test_slot_tint tests.test_slot_boundary tests.test_slot_profile tests.test_slot_repair tests.test_slot_pair tests.test_slot_surface tests.test_axis_completion
```
