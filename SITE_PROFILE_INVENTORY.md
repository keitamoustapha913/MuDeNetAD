# Did the camera see another part, or the same part twice?

The [previous standalone experiment](SITE_CELL_CENTERLINE.md) left screw bags below the structural target. Three large warnings on healthy bags in the second run came from finding the same long object twice. Sometimes the detector started at opposite ends. Dismissing every repeated view would be risky because a separate extra object can still be present elsewhere in the bag.

## How the check works

The optional [inventory review](normal_parts/site_profile_inventory.py) runs on existing warnings when the profile model has learned two distinct lengths and the compact object count looks normal. It compares both ends of each proposed object in both directions. Two distinct objects can touch at one end.

The [network trained with synthetic additions](normal_parts/site_blended_parts.py) looks for material outside the two main objects. If it finds little evidence, the review can clear a strong third detection that retraces one of the first two. This requires the first two to represent different expected lengths.

When the network finds a separate elongated region, the review estimates its length in image pixels and compares it with the median lengths measured on normal training photos. It outlines both examples of the type that occurs twice. An uncertain length or shape leaves the previous decision in place. Earlier, more specific damage checks retain priority.

The lengths, normal outlines and validation scores come from healthy photos. The two-length inventory assumption, matching tolerances and outline expansion are engineered. This experiment uses benchmark feedback and does not establish blind generalization.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-inventory "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--cell-centerline` for the preceding configuration.
