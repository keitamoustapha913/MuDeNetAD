# Do the missed defects produce a useful candidate?

Searching for [similar patches](PEAK_MEMORY.md) could only veto warnings. That left a more basic question. When the original inspector returns an empty mask, do any of the strongest local responses actually land inside a defect?

The [diagnostic](texture_candidates.py) works on the 640-pixel long edge inspection grid before the earlier three-pixel tile averaging. We compare raw appearance and three texture scales. Texture measures local root mean squared deviations from a Gaussian blur using the same smoothing scale for both operations. Gaussian widths are 1, 4 and 12 pixels. Each field is standardized separately at each position using normal training photographs and a minimum spread of one intensity level. We separate brightness from the sum of two color difference responses.

For each of eight fields we smooth the absolute standardized response at two pixels and keep up to eight strongest local maxima in 25 by 25 pixel neighborhoods. Tied peaks can be adjacent. The [checker](texture_candidates_check.py) records the first rank whose center falls in a defect and whether that score exceeds the largest peak on good validation photos. A healthy image counts as a false alarm for a field if any peak exceeds this limit. Annotation masks enter only after computing all peaks. A hit is a point inside the marked area. It gives no estimate of the quality of an eventual outline.

The [report](texture_candidates_report.py) checks the union of defective photos with empty predictions in the two integrated exports. The one bottle with a misplaced nonempty prediction is outside this review. A photo may have several hits across fields.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m texture_candidates_check "${roots[4]}" "${roots[3]}" "${roots[@]:0:3}" | cmp - texture_candidates_results.txt
python -B -m texture_candidates_report texture_candidates_results.txt
python -B -m unittest tests.test_texture_candidates
```

## Results across five products

Of 18 damaged photographs with an empty prediction in at least one run, **eight had a peak inside the damage** in at least one of the eight fields. Three had a top-ranked peak. Only connector 044 exceeded its normal limit at an annotated location. The [measurements](texture_candidates_results.txt) include the best matching rank and response for each field.

| Field | First peak inside | Any of eight inside | Inside and above limit | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Raw brightness | 0 | 2 | 0 | 49 |
| Raw color differences | 1 | 1 | 1 | 12 |
| Texture 1 brightness | 0 | 2 | 0 | 4 |
| Texture 1 color differences | 0 | 4 | 0 | 26 |
| Texture 4 brightness | 1 | 2 | 0 | 5 |
| Texture 4 color differences | 1 | 2 | 1 | 6 |
| Texture 12 brightness | 1 | 2 | 0 | 17 |
| Texture 12 color differences | 0 | 0 | 0 | 13 |

On breakfast box 009 and bottle 018, an appropriate texture scale put the strongest peak on damage but below the threshold. On five of the seven breakfast boxes even the union of all these candidates missed the marked area. Across all products, ten empty predictions had no candidate center inside the damage. A different cutoff cannot put a center there with this fixed candidate list. A region grown from a nearby point could still overlap. The next priority is to learn a richer local representation or search in component coordinates, while keeping false alarms measurable on all good images.
