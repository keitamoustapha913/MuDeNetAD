# How much of a component is stained?

After the [break experiment](SITE_BREAK.md), the detector found all 146 stained pixels on tray 029 but marked 610 pixels in total. The color detector counts unfamiliar pixels in a neighborhood. Marking the whole neighborhood makes a small stain look larger. Shrinking every warning to the unfamiliar pixels would also discard much of a foreign object.

## Teaching the difference

We use the existing material model and the size of its median component. On every eighth healthy training photo, sample elliptical patches centered on the recurring material or on its surroundings. Expand the patches to simulate the neighborhood used by the color check. We also simulate isolated specks in warnings mostly covered by normal material.

A small neural network receives two fractions of the warning area. One describes the familiar material remaining outside the rare colors. The second describes the largest connected patch of unusual color. The model learns whether the change is on the material. We balance the two classes in the training loss. The simulated patch sizes, incidental specks and smoothing rules are engineered.

We only reconsider existing warnings with more rare pixels than twice the healthy concentration limit. For a predicted surface change we smooth the largest patch with a three-pixel box filter and keep responses above 0.3. We retain the original mask if smoothing removes all evidence. Tray 029 now has 158 predicted pixels, with 138 correct.

## Comparison on 310 pushpin photos

| Approach | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous | 66.657 / 67.236% | 61.288 / 61.980% |
| Largest patch alone | 71.425 / 71.968% | 69.552 / 70.143% |
| Largest patch with one-pixel dilation | 71.530 / 72.052% | 69.196 / 69.755% |
| Smoothed patch | 71.614 / 72.139% | 69.535 / 70.092% |

Seeds 42 and 7 changed the same 16 masks, structural cases 029 through 044. The smoothed version traded a small amount of mean Dice for the highest pooled Dice among these outlines. It removed 5,181 and 5,063 predicted pixels while losing 83 and 88 correct pixels. Complete misses stayed at 4 and 6 of 81 damaged photos. Healthy and logical masks were unchanged.

A direct control limited warnings to twice the component area and required at least 10% rare pixels and 20% material coverage. It selected the same cases. The neural experiment therefore demonstrates a learned decision with equivalent results here. It does not show superiority over that control. We explored the minimum simulated patch radius, loss balancing and mask smoothing with benchmark feedback. These results remain retrospective.

Run the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) without `--recolored`, comparing runs with and without `--surface-patch` on the pushpins directory. The other four products use different routes and retain their previous counts.

Two fresh fits reproduced the counts and scores reported above. The fallback that preserves the prior mask if smoothing removes all evidence was then checked on all 310 replay masks per seed and changed none. The 1,160 tests matching `test_site*.py` passed. The largest remaining errors include two partially outlined metal objects and several whole discolored components.
