# Can a normal component teach us to find a foreign object?

The five-product replay missed seven damaged breakfast boxes. Photo 009 contains a small pale object among food pieces. Its shape resembles one of the repeated items in another collection. We investigated whether the model could recognize an unfamiliar object from its shape even when its color changes. Looking at this missed case informed the experiment.

## Learning without real defect masks

The [collection scan](component_transplant_check.py) looks for a regular array in healthy images using the [learned axis estimator](RECURRING_AXES.md). The first 20 healthy training views of each qualifying source provide candidate objects. We use a saturation threshold estimated separately on each view and retain connected regions near the typical large component size. In this experiment we recovered 300 shapes from pushpin trays. Color-based extraction misses the thin metal points.

Collections with separate material regions and no regular grid can receive the objects. Only breakfast boxes qualified in the seed 7 scan. We use the discovered material locations to sample healthy training patches. The [segmentation model](component_transplant.py) receives practice examples with randomly rotated, resized and recolored objects, plus unchanged patches. It learns to mark pixels belonging to an insertion.

The network sees grayscale and local contrast at two scales. This removes direct reliance on the donor color. We average logits over a three-by-three neighborhood and require a stronger response than any healthy training or validation view. The proposal follows the connected positive region at the selected point. The check measures the proposals separately from the five-product detector.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md).

```bash
python -B -m component_transplant_check "${roots[@]}"
python -B -m unittest tests.test_component_transplant
```

## Why raw confidence did not work

An exploratory color network placed the strongest response on box 009 in a different compartment. With grayscale and local contrast, seed 42 gave the foreign object a local score of 3.684. A food patch elsewhere in the image scored 3.768. That was below both the healthy training maximum of 4.836 and the validation maximum of 5.010. One healthy test box scored 5.37, above the alarm limit. Lowering the threshold would worsen false positives.

The independent seed 7 run selected the same source and destination types, with training and validation maxima of 5.699 and 5.451. It issued zero proposals across 102 healthy, 83 logical and 90 structurally defective boxes. The two fits do not support deploying the raw proposal rule. These results leave the main detector unchanged.
