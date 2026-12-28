# Which of two objects is unfamiliar?

In the [fixed layout experiment](SITE_AXIS_DAMAGE.md), several large errors came from compartments containing an intact component and another object with a similar color. On pushpin tray 046, the first model highlighted 1,291 pixels. The two predicted pieces had areas of 634 and 657 pixels. Only the latter overlapped the foreign object. Simply removing a familiar shape from every pair could erase part of a logical anomaly when both objects are genuine pins.

## Learning from good trays

The existing material model and median silhouette supply examples without manual boxes. Every eighth healthy training photo supplies recurring components between half and one and a half times the learned typical area. We rotate each silhouette to align its longest rectangle edge and resize it to 24 by 24 pixels. We create an artificial foreign shape by filling its indentations with its convex hull. A small convolutional network learns to distinguish these examples from the original shapes. Its score must exceed zero and every healthy validation score.

At inspection we reconsider only material warnings roughly the size of two components. We search rotations at five-degree intervals for the best match to the median silhouette, then remove that match. If the largest remaining piece exceeds half the usual area and the network recognizes an unfamiliar solid shape, we highlight that piece with a one-pixel margin. Otherwise we keep the warning. The size limits, synthetic changes, matching and margin are engineered. No product names or supplied positions enter the model.

## What made a difference?

* Without alignment the first network missed several diagonal foreign objects. With alignment, all eight solid additions scored above the validation maximum in both fits. All twelve pairs of familiar components retained their original warnings.
* A direct control divided the remaining piece's area by its filled convex hull area. Requiring a value above the largest healthy validation ratio (0.725 and 0.661) selected the same eight cases. These results provide no evidence that the network outperforms this simpler measurement.
* We compared zero, one and two pixels of margin on the development benchmark. One pixel gave the best mean Dice per damaged photo at both starts. Two pixels gave a slightly higher pooled score in the first run, 60.165%, and a lower one in the second, 60.217%.

| Pushpin evaluation | Pooled structural Dice | Mean structural Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 54.536 / 55.300% | 46.489 / 47.286% | 90.744 / 90.986% |
| Largest remaining piece without margin | 58.573 / 59.109% | 49.123 / 49.860% | — |
| With one-pixel margin | 60.093 / 60.471% | 49.768 / 50.398% | 90.874 / 91.112% |

Seeds 42 and 7 use the same 310 photos. The paired replay changed only structural cases 046, 047, 048, 049, 053, 055, 057 and 064. Logical Dice stayed at 91.390% and 91.620%. Neither run recovered a complete miss. There are still 16 and 18 of 81 damaged trays with zero overlap, including many partial components. Healthy alarms stayed at one and two of 138. Test feedback informed the design, so independent evaluation remains necessary.

Use the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with the pushpins directory and omit `--break-check` and `--surface-patch`. Compare runs with and without `--extra-shape`. Only the fixed layout route uses this option.

Two fresh training processes reproduced the replay's aggregate predicted, annotated and overlapping pixel counts, mean Dice, misses and false alarms at their respective seeds. The other four products use different routes and their prior counts were retained.
