# Does an unusual color cover an entire familiar shape?

The [surface patch model](SITE_SURFACE_PATCH.md) localized stains well. On eight other trays, the plastic body was a different color throughout. Its broad color warning included background and missed the attached metal point. On tray 060, 797 of 1,409 marked pixels were correct, with 979 pixels in the reference mask.

## Predicting the quality of an outline

We start with the median silhouette and bright extension estimated from aligned healthy views. For every eighth healthy training photo we randomly select one of the recurring parts. A directional contrast check supplies an approximate extension direction when the evidence is strong. The observed body and projected extension form a provisional training target. We dilate the body to imitate the broad warning produced by a color change.

We try different translations and rotations. Each candidate receives two measurements, the agreement between its expanded body and the warning, and the strength of the local brightness contrast along the extension. A small neural network predicts Dice against the provisional target from these measurements. Training samples include randomly selected poses and those with high overlap. The model never sees real defect annotations during fitting.

During inspection we reconsider only a mask identical to the output of the unfamiliar color detector. We select the pose with the highest predicted overlap and require at least 0.75 before replacing a warning. A poor match leaves a foreign object for separate inspection. The search, auxiliary target generation, contrast settings and score cutoff are engineered.

## Pushpin comparison

Each pair lists seeds 42 and 7, evaluated on the same 310 photos.

| Method | Pooled structural Dice | Mean structural Dice per damaged photo |
|---|---:|---:|
| Previous | 71.614 / 72.139% | 69.535 / 70.092% |
| Fixed scoring rule | 76.026 / 76.793% | 71.348 / 71.973% |
| Learned overlap | 75.966 / 76.745% | 71.322 / 71.951% |

The fixed comparison added 0.35 times the extension response to the body score and required a body score above 0.75. Its pooled scores were slightly higher. We retained the learned predictor to test whether healthy views could teach the ranking. The experiment shows that it can closely match this direct rule on the benchmark. Independent generalization remains untested.

The replay changed only structural cases 045, 051, 052, 054 and 060–063. It did not recover any of the four and six remaining complete misses. Healthy and logical masks were unchanged. Test errors informed development.

Run the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on pushpins without `--unassigned`, comparing runs with and without `--recolored`. Only the fixed layout route uses this option.

Fresh fits at both seeds reproduced the replay's pooled and mean Dice, misses, healthy alarms and aggregate pixel counts. The other four products retain their prior counts.
