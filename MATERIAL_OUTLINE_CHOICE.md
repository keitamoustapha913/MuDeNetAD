# Learning when to expand a defect outline

The [local texture detector](MATERIAL_PATCH.md) proposes two masks. One covers a cluster of unusual patches. The second follows nearby pixels with similar color and texture. The old rule accepted the second mask only when it covered less than half the discovered region. This experiment replaces that decision with a prediction of how much Dice would change.

## Training without real defect labels

We insert patches into discovered material regions on 351 healthy training photos. The four edits copy a patch, add a uniform color, darken an area or blur it and change its brightness. Their shapes are known. On 702 edits the detector produced 572 proposals. We measure how well each of the two masks covers the inserted area. A small neural network predicts the difference using mask size, overlap, boundary length, brightness variation and local contrast. It sees neither the old rule's choice nor any real annotation during training.

The first version usually preferred the rough outline after large expansions. That worked well on simulated validation edits but underlined a weakness on the real biscuit in box 004. Only 1,728 of its 13,863 pixels stood out strongly. Only eight of the 572 training proposals benefited from expanding to more than three times the rough area.

We added 351 training examples where only a small interior disk of the insertion produces a strong signal. The artificial mask defines the disk during training. At inference the detector supplies the real response. A positive predicted change selects the expanded outline. The live inspector skips the area rule entirely and preserves existing predictions.

## Evaluation on edited healthy photos

Each validation run uses four new edits on each of 62 healthy photos. The area detector had already used these healthy photos to calibrate its alarm levels. No validation edits trained the selector. Missed insertions score zero. Both runs use the same source photos and different random edits.

| Mean Dice over 248 edits | Edit seed 7 | Edit seed 111 |
|---|---:|---:|
| Always rough | 54.09% | 55.35% |
| Always expand | 27.07% | 27.79% |
| Half-area rule | 50.44% | 48.95% |
| Ordinary training, model seeds 42 / 7 | 54.86% / 54.97% | 55.86% / 55.83% |
| With partial responses, model seeds 42 / 7 | 54.68% / 54.48% | 55.47% / 55.37% |

Resampling whole source photos 5,000 times gave 95% intervals of +2.69 to +5.85 and +2.56 to +5.59 percentage points over the area rule for the first set of edits. Both intervals also stayed positive on the second set. Intervals against always using the rough mask included zero. Adding partial responses slightly lowered the simulated average compared with ordinary training. Its value here was preserving the real biscuit outline.

## Real images and limits

Both models chose the expanded outline on 004 and the rough one on 038, retaining 85.23% and 74.87% Dice respectively. Regenerating the 351 partial training examples with seed 111 preserved those choices and produced 54.63% / 54.74% on the first validation edits. Two separate fits reproduced all four model scores for the 87 test proposals and the original validation summary exactly. Only two proposals reached empty masks. Earlier stages used archived measurements. The final overlap and predicted area stayed unchanged on all 1,568 photos, with all 15 pooled thresholds passing.

This replaces one manually selected size cutoff in an experimental inspector. The material discovery and candidate outline algorithms still contain designed rules. Only breakfast boxes qualified, and the decision to simulate partial responses followed inspection of the biscuit case. These two examples cannot establish transfer to new products. The validation archive contains the primary edit seed. The two optional commands below reproduce the sensitivity checks.

## Reproduction

Run in the project environment with the extracted product folders. The optional edit seed changes the simulated validation examples only.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.material_outline_choice "${roots[@]}" | cmp - normal_parts_material_outline_choice_results.json
python -B -m normal_parts.material_outline_choice --edit-seed 111 .artifacts/cross/breakfast_box
python -B -m normal_parts.material_outline_choice --partial-seed 111 .artifacts/cross/breakfast_box
python -B -m normal_parts.material_outline_choice_results "${roots[@]}"
```
