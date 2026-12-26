# Does training on incomplete pasted objects recover better boundaries?

In the [aligned surface runs](STRIP_PRACTICE.md), already overlapping damaged bags accounted for 49,478 and 47,827 incorrect pixels. Complete misses accounted for 6,763 and 1,932. Improving existing outlines has more potential than filling empty masks alone.

We pasted automatically extracted normal material into another normal image. For some trials we used a random convex region. We changed exposure and scale and varied the softness of the edge. The network received a rough mask with part cut off or with extra pixels around the outside. Its target was the original pasted region. The network saw no real defective training photographs. We averaged four orientations at inference.

We trained at starts 42, 7, 13 and 31. Each network saw the same two sets of 341 verified incoming masks. The table pairs each incoming run with its matching network start at a probability threshold of 0.5. We retain disjoint warnings unchanged.

| Method | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Unchanged | 79.91% | 82.00% |
| Replace overlapping mask | 73.09% | 74.97% |
| Add proposed pixels | 78.30% | 79.32% |
| Retain only shared pixels | 74.62% | 77.75% |
| Replace if IoU reaches 0.5 | 73.88% | 75.40% |

On 062 at start 42, replacing the partial warning reduced the number of correct pixels from 2,051 to 1,534. On 075 at start 7 it fell from 9,382 to 5,966. The fitted network often reproduced only part of an already incomplete warning. We excluded this method from the shared inspector.

Run `python -m normal_parts.paste_prompt_check SEED ROOT STRIP_CACHE OUT` for all four starts. Group reports by seed in `normal_parts_paste_prompt.json.xz`. Use `python -m normal_parts.paste_prompt_results` and `python -m unittest tests.test_paste_prompt`.
