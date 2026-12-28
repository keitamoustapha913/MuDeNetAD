# Finding cuts, stains and overlaps along a learned connection

[Checking link continuity](SITE_CONTINUITY.md) removed many false alarms, but the detector still missed 42 and 41 of 85 damaged connectors. Small marks can leave both the connection and the overall color distribution intact. Conversely, two disconnected pieces can look like one connection when their ends touch or overlap.

## What changed

1. Reuse the learned support locations, direction and width from the bridge model. Follow the center of the material between the supports and straighten its appearance into a narrow strip. This yielded samples from all 360 healthy training photos.
2. Train the existing StripNet on artificial changes in color, brightness and noise. Learn separate normal score limits at different distances from the supports, where material from the housing can enter the strip. Use the existing bridge surface confidence rule and widened outlines.
3. When the material separates into two long pieces, estimate the gap from their facing ends. For long gaps, interpolate between the end positions with the learned width. This follows an inclined gap more closely than a rectangle covering both ends.
4. Check for local doubling of material. The largest smoothed width in measurable healthy validation examples was 13 pixels. When a short section exceeds that limit, mark the extent of the overlap. Long runs can correspond to separate parallel connections and are left to other checks.
5. Keep broad existing predictions covering more than a quarter of the image. Preserve larger warnings covering most of a local proposal unless the existing warning is elongated along the span and over four times larger. This helps keep foreign objects while trimming warnings that follow most of the wire.

The network and the geometric checks make different contributions. The rules for combining predictions, the confidence margins and the geometry of the gap estimator remain hand-designed. Test errors informed these decisions. The new stage activates through the discovered link model without using a product name.

## Connector replay

Each pair gives seeds 42 and 7. Pooled Dice includes healthy alarms. A complete miss means zero pixels in common with the annotation.

| Stage | Logical Dice (%) | Mean per logical photo (%) | Logical misses | Structural Dice (%) | Mean per damaged photo (%) | Physical misses |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 93.72 / 93.65 | 74.40 / 74.47 | 15 / 14 | 77.49 / 75.13 | 35.26 / 35.34 | 42 / 41 |
| Neural strip check | 93.72 / 93.65 | 74.75 / 74.90 | 14 / 13 | 78.93 / 78.46 | 49.16 / 51.94 | 26 / 22 |
| Also mark rectangular gaps | 93.79 / 93.74 | 80.81 / 80.80 | 4 / 4 | 78.96 / 78.41 | 50.70 / 52.48 | 24 / 21 |
| Follow slopes and check overlaps | 93.83 / 93.78 | 82.21 / 82.15 | 4 / 4 | 79.04 / 78.49 | 50.89 / 52.67 | 24 / 21 |

The network recovered most of the newly located physical defects. Explicit gap reasoning made the largest difference for logical defects. Connector combined Dice reached 93.10% and 93.03%. Each run retained one healthy alarm. No previously overlapping prediction became a complete miss, although individual outlines can still get worse.

## Verification and limitations

Two training passes reproduced the network state and normal limits. Repeating the three variants with a refitted bridge gave identical masks on all 312 connector photos for each seed. The earlier predictions were cached. Including the other four products' previous counts, pooled logical Dice reached 90.28% and 90.00%, structural Dice 82.45% and 82.07%, and combined Dice 89.55% and 89.27%. Mean logical Dice across 561 logical photos reached 80.33% and 80.30%. Both runs still missed 15 logical photos and 81 or 82 damaged photos. Both passed 12 of 15 pooled targets.

The [earlier strip checkpoint](SITE_STRIP.md) passed a separate full rerun. A fresh fit and evaluation of the five-product wire checkpoint at `6d5a686` reproduced the replay counts for all 1,568 photos per seed. The comparison covers annotated, overlapping and predicted pixel counts per photo. It does not establish pixel-for-pixel equality of outlines or verify subsequent stages. All comparisons use the same retrospective benchmark. Independent blind evaluation is still needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --filaments
python -m unittest tests.test_site_wire_review tests.test_bridge_surface
```

For each seed the fresh and replay dictionaries for `filament_adaptive` gave the same SHA-256 digest of `json.dumps(records, sort_keys=True).encode()` using the single-seed, single-stage dictionary as `records`.

| Seed | SHA-256 |
|---|---|
| 42 | `df4d78b3522baa15609ced152d15dcb6d07b9c17f4cf03a9d83a5220e2c3af53` |
| 7 | `20d0a7c440e838f3441140360cce1d7c83adc07f2eba9d0508fd3d37b79e001f` |
