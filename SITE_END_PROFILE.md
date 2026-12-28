# Does either end still have an attachment?

The [earlier check](SITE_BARE_ENDS.md) looked for missing attachments only after a large inventory alarm. On screw bag 030 the detector highlighted the wrong end and a strip of packaging. It had zero overlap with the actual damage. The network had already found the shortened part, but the warning was too small to trigger a review.

Simply relaxing the size requirement risked losing correct pixels on logical anomalies. The original network normalizes each patch, so it can overlook a bright attachment against a bright shaft. Moving the crop farther outward still gave high free-tip scores to both ends on logical cases 096 and 097 in seed 42.

## A second view of each end

We reuse the normal training pairs that teach the original network which end is attached. For each end, average brightness in eight strips along its axis, starting outside the endpoint and moving inward. Keep the absolute brightness information. A small neural network learns to distinguish the two ends from these eight values.

After the [rim color review](SITE_RIM_COLOR.md), we reconsider nonempty warnings. The original network must find two agreeing proposals above its validation limit. The proposed replacement must be smaller and overlap the existing mask by more than a quarter of the replacement area. Both ends must score above the fifth percentile of healthy free tips under the new network. The detector still marks both possible attachment sites because it cannot reliably identify which end was damaged.

## Paired replay on screw bags

| Metric | Before, seed 42 | After, seed 42 | Before, seed 7 | After, seed 7 |
|---|---:|---:|---:|---:|
| Structural Dice | 72.837% | 74.020% | 72.109% | 73.154% |
| Mean structural Dice per damaged photo | 63.908% | 64.733% | 63.012% | 63.913% |
| Structural misses out of 82 | 10 | 9 | 10 | 9 |
| Combined Dice | 88.659% | 88.687% | 89.892% | 89.915% |

Refitting both endpoint networks on the existing upstream span models and replaying all 341 photos changed only structural cases 030 and 040 in both runs. Correctly covered pixels on 030 rose from zero to 940 and 902. On 040 they rose from 770 to 882 and from 569 to 934. Healthy alarms and logical masks stayed unchanged.

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--patch-memory`, with and without `--end-profile`, keeping `--bare-ends` enabled. The other four products retain the previous counts. The crop, overlap rule, quantile and two possible attachment locations are engineered. We inspected benchmark errors to design this check. Two improved photos do not establish independent generalization.

## What did the second network contribute?

Keeping the size and overlap rules while skipping the second network gave the same structural scores. Mean logical Dice per defective photo fell from 72.520% to 72.314% and from 74.386% to 74.144%. Pooled logical Dice moved in opposite directions, reaching 89.012% and 90.247%. The new network preserved individual logical masks. The broader review of existing alarms accounts for the structural gain.
