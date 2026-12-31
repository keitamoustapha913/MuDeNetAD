# Learning how far a connection extends inside a component

The [earlier partner experiment](PARTNER_OUTLINE.md) assumed that a loose tip should line up with a particular color boundary inside the absent body. That assumption made the result depend on how much of a bright core happened to be visible. We wanted to learn the reference position from intact pairs.

## What normal photographs teach us

A connection enters each body at a visible row. If the connection leaves a visible trace inside, that row should look different from plausible alternative rows. We collect alternatives from similarly sized bodies, then sample those rows in the **same photograph**. This keeps lighting and background fixed.

We turn the two bodies inward in a common coordinate system. A small neural network scores the observed row against alternatives at each of 32 distances from the entry edge. It receives standardized color values and shares weights across distances. Three quarters of training photographs fit the ranking network. The other quarter selects the strongest contiguous interval of above-chance preference using Otsu's threshold. The initial paired-body detector uses all healthy training photographs. A second network predicts the partner dimensions and vertical displacement with the old horizontal color offset set to zero.

Both seeds picked bins 11 through 19 counting from zero. The end of that interval falls at **62.5% of the body width**. We use this learned fraction to place the missing body around the free tip. We still assume the end of the strongest visual signal is a useful anchor. We lack direct measurements of physical insertion depth.

## Independent healthy photographs

Of 60 validation photos, 58 supplied both measurements. Both seeds recovered the same interval on those 116 bodies. We kept the training interval fixed when scoring validation. The preference score averages the sigmoid of the difference between observed and alternative scores. Equal scores give 0.5. It is not a classification accuracy.

| Seed | Observed preference | Mean over 50 row shuffles | Largest shuffled value |
|---|---:|---:|---:|
| 42 | 0.688 | 0.500 | 0.526 |
| 7 | 0.680 | 0.499 | 0.528 |

The control shuffles measured row fractions across the validation bodies. Rows may repeat and two bodies can share a photograph. These comparisons are descriptive.

## Missing partners

Both seeds proposed changes on the same 12 logical photographs out of 312 connectors. There were no healthy validation triggers. The same training procedure declined the four other products in both runs. The centered control uses the identical surviving body, tip, network and dimensions, changing only the horizontal anchor.

| Mean per-photo Dice on 12 missing partners | Seed 42 | Seed 7 |
|---|---:|---:|
| [Baseline replay](partner_baseline_counts.txt) | 82.45% | 81.28% |
| Copy with engineered color boundary | 90.79% | 90.79% |
| Neural prediction with engineered color boundary | 90.37% | 90.41% |
| Centered control | 81.53% | 81.60% |
| Learned attachment depth | **91.57%** | **91.68%** |

The learned anchor improved all 12 photos against the centered control and 10 of 12 against the replay for each seed. The lowest individual scores were 80.05% and 79.12%. Replacing only these counts in the replay gives 95.83% and 95.94% pooled logical Dice across connectors. The comparisons are retrospective. Benchmark failures guided the choice of experiment. The model still relies on paired-body discovery, a color-based trace, an axis-aligned rectangle and the rule for choosing a contiguous interval.

## Reproduction

Run `python -B -m attachment_depth_check` followed by all five dataset directories. The [records](attachment_depth_results.txt) contain the validation controls, both depth profiles, and annotated, overlapping and predicted pixel counts. A null result means the pair detector or depth fit declined that collection.

The separate `python -B -m learned_composition CHECKPOINT_DIRECTORY SEED ROOT1 ROOT2 ROOT3 ROOT4 ROOT5` command fits one inspector per collection with the same procedure. It combines learned divider presence, material changes and missing-part placement. The partner step requires an existing alert and a quiet healthy validation set. It operates after restoring the image orientation. Completed product counts are checksummed against the code, inputs and runtime versions. On resume the runner rebuilds healthy training landmarks before measuring unfinished collections. The [paired live evaluation](PAIRED_LIVE.md#connectors-at-seed-42) reproduced all 12 changed counts at seed 42. The full five-product comparison is pending.
