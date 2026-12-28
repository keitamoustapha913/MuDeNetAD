# Is a component missing or is its opening blocked?

A damaged part can look unfamiliar enough that the inventory predictor reports a missing part and highlights almost the entire package. For seed 42, nine damaged screw bags received warnings larger than 120,000 pixels each after the partial component and unseen color checks. Even a warning that overlaps the defect can have very low Dice when most of it covers healthy material.

## Learning from normal parts

The optional `--interior` experiment uses the existing mobile inventory detector. It ranks candidate crops in each healthy image and uses its learned count to separate likely parts from other patches. On the median of likely parts it looks for an enclosed dark area containing the center. A crop without this structure is ineligible. This is an engineered shape assumption. Neither the location in the original image nor the size of the opening is supplied.

Two networks see different portions of the same 24 by 24 crop.

* The first learns whether a part is present using only pixels outside the entire opening. Training labels come from the ranking.
* The second sees everything except the inner portion of the opening and predicts the hidden intensities. It minimizes absolute error on likely healthy parts. The inner portion is obtained by eroding the opening with a five by five square.

A broad warning must exceed the area of one crop per expected part. For these warnings only, the combined check first tests whether the existing [color detector](SITE_COLOR_DENSITY.md) finds a strong local stain. Otherwise a part must have positive exterior classification and mean excess brightness above twice the largest positive residual on healthy training and validation crops. The prediction covers the learned opening. A true absence can also produce a large prediction error, which is why the exterior check matters.

The margin and shape assumptions reflect exploratory work on benchmark failures. This experiment tests a limited type of damage and does not address broken screws or general surface damage.

## Reproduction

```bash
python -m unittest tests.test_site_compact_core tests.test_site_partial_component
python -m normal_parts.site_compact_core_check "$BAGS"
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior
```

The comparison command evaluates the original masks, the learned check alone, color alone and both checks on the same images for each training seed. The two controls change only the treatment of broad warnings. The original predictor already checks unseen colors on empty masks.
