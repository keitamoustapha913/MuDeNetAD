# Can the detector distinguish quantity from area?

The [earlier quantity experiment](OCCUPANCY_COMPLETION.md) used isolated one-cell dots. A system that only measures red area could solve that task. We therefore took the same 60 held-out scenes with two or three dots in the second square and rearranged all 16 cells inside it. One permutation keeps the dots separate. Another joins them, preserving every cell value including noise. We also deleted one dot in a separate control.

The original encoder averages appearance assignments within each zone. Permuting cells changes those averages by at most 1.2 × 10⁻⁷ in our tests. A predictor cannot reliably recover the arrangement once it has been averaged away.

## Preserve evidence of contact

For each learned appearance, split a cell's weight into a supported share and a remainder. The supported share is the weight multiplied by the strongest matching weight among the four neighbors inside the same zone. This preserves total mass. Excluding neighbors across zone boundaries keeps the hidden zone out of the visible inputs. The neighborhood rule is engineered and uses no product coordinates. The appearance encoder and the masked prediction network are trained on healthy examples.

All pairs below show seed 42 followed by seed 7. We use single-zone masking throughout. A site hit means the modified zone was flagged. Other zones exclude both squares involved in the relationship.

| Synthetic result | Area only | With neighbors | With neighbors and filtered context |
|---|---:|---:|---:|
| Joined site hits out of 60 | 1 / 0 | 60 / 60 | 60 / 60 |
| Relocated separate site alerts out of 60 | 1 / 0 | 0 / 0 | 0 / 0 |
| Deleted site hits out of 60 | 43 / 56 | 58 / 59 | 58 / 60 |
| Joined scenes with alarms in other zones out of 60 | 0 / 0 | 58 / 41 | 0 / 1 |
| Healthy scenes with any alarm out of 90 | 1 / 0 | 0 / 1 | 0 / 1 |
| Exchanged scenes with any alarm out of 90 | 90 / 90 | 90 / 90 | 90 / 90 |

The new representation also made the predictor sensitive to unusual visible inputs. When a visible zone differs from its training average beyond the healthy validation limit, we now substitute that average while predicting other zones. We still score the actual observations. This sharply reduced unrelated warnings. The partner square still triggered in 30 of 60 joined scenes at both seeds.

A simple comparison against the mean with neighbor evidence also found all joined sites, while finding zero deleted sites. Detecting contact alone does not demonstrate learned counting. A [counterexample](tests/test_adjacent_inventory.py) shows that two pairs and one long run can still produce identical descriptors when every cell has a matching neighbor.

## Reproduction

Run in the vision environment. The two control commands print the records in [quantity_results.txt](quantity_results.txt) and [robust_control.txt](robust_control.txt).

```bash
python -B -m quantity_control
python -B -m robust_occupancy
python -B -m unittest tests.test_adjacent_inventory tests.test_occupancy_completion tests.test_moving_groups
```
