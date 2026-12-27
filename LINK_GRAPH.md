# Can one network learn how much to trust a relationship?

An orange icon can help predict the liquid color. The neighboring pixels of
the icon can also help predict it. A model that copies from nearby pixels
might predict a normal bottle very accurately and still accept the wrong
icon. This experiment separates normal prediction accuracy from the ability
to find a logical defect.

## What the network sees

Every photo supplies a 16 by 16 grid of color means and standard deviations.
For each of those 1,536 measurements, we use the normal reference set to find
the 12 measurements in other cells with the largest absolute covariance after
scaling. Several may come from the same cell. The sign of each link says
whether the source usually rises or falls with the target.

One neural network assigns weights to those links. It sees their strength,
the variability of both ends, how much the sources repeat one another,
whether the channels match and the distance between cells. It compares each
link with the average representation of the selected links. It receives
neither product names nor manually marked parts. It learns by predicting the
target from the other cells. The whole target cell is excluded.

We built the graph on the first two thirds of each normal training set and
trained the shared weights on the remaining third. At evaluation each product
supplies a graph fitted on all its normal training photos. The transfer check
trains the weighting network on the other four products. The target still
supplies normal references and calibration photos.

## What the controls test

* Position alone predicts the typical value at each cell.
* Averaging uses the same signed links with weights proportional to strength
  divided by the number of links.
* Shuffling independently reorders normal photos at each cell before building
  the graph. The six measurements within each cell stay together.
* Distant links exclude the entire five by five neighborhood, including the
  target. This changes which links the trained network sees at inference.
* Whitening reduces repeated information among the six measurements inside
  a cell. It uses a separate covariance matrix estimated on normal references
  at each location.
* Reliability weights a channel by the fraction of normal prediction error
  removed compared with position alone. Negative gains receive zero weight.
  Every validation photo is scored using statistics from the others.

We measure squared prediction error on good validation photos. For test
localization we divide squared residuals by their normal second moment and
average across channels. The calibrated mask contains interpolated scores
above the highest validation peak. A separate proposal uses half the test
photo's peak, even on photos with weak evidence. A point hit means the center
of the highest-scoring cell lies in the logical defect. We total hits and
false alarms across products and give each product equal weight for averages.
Dice here averages defective photos within each product.

## Normal prediction transfers across products

| Product | Position MSE | Weighted average MSE | Neural MSE, seed 42 | Neural MSE, seed 7 | Other four products, seed 42 |
|---|---:|---:|---:|---:|---:|
| Breakfast box | 1.318 | 0.710 | 0.597 | 0.613 | 0.607 |
| Juice bottle | 0.487 | 0.109 | 0.090 | 0.093 | 0.088 |
| Pushpins | 1.022 | 0.657 | 0.546 | 0.552 | 0.551 |
| Screw bag | 0.755 | 0.392 | 0.318 | 0.326 | 0.317 |
| Splicing connectors | 0.993 | 0.481 | 0.337 | 0.347 | 0.336 |
| Mean | 0.915 | 0.470 | 0.377 | 0.386 | 0.380 |

Lower mean squared error (MSE) means more accurate prediction. The network
trained on the other four products reduced error relative to averaging on
every product. When we broke the relationships by shuffling, the shared
network's MSE rose to 0.983 and 0.964. These numbers use the original color
channels throughout. Whitening changes the units of prediction error.

## Logical localization on 561 defective and 575 normal photos

| Method | Point hits | Image AUROC % | Proposal Dice % | Calibrated Dice % | False alarms |
|---|---:|---:|---:|---:|---:|
| Position | 232 | 63.77 | 11.83 | 3.79 | 26 |
| Weighted average | 233 | 66.29 | 11.64 | 3.75 | 22 |
| Shared network, 42 / 7 | 231 / 232 | 66.77 / 66.67 | 9.70 / 10.35 | 2.58 / 3.07 | 16 / 18 |
| Other four products | 226 | 66.53 | 9.63 | 2.58 | 19 |
| Distant, 42 / 7 | 245 / 250 | 67.52 / 67.19 | 12.18 / 12.34 | 3.25 / 3.59 | 14 / 15 |
| Whitened position | 266 | 67.43 | 12.61 | 6.01 | 21 |
| Whitened average | 275 | 67.01 | 11.92 | 8.03 | 22 |
| Whitened distant, 42 / 7 | 266 / 265 | 67.72 / 67.74 | 11.62 / 11.69 | 7.76 / 7.64 | 17 / 16 |
| Whitened distant with reliability, 42 / 7 | 239 / 236 | 67.07 / 67.29 | 7.77 / 7.69 | 5.33 / 5.00 | 5 / 7 |

The distant network at seed 42 gained 13 point hits over position alone.
Bottles accounted for 17 additional hits, with a net loss of four across
the other products. Whitened averaging did best on point hits here, but
still located only 27 of 137 logical screw-bag defects and 19 of 91 pin
defects. Weighting by prediction gains reduced false alarms at a substantial
cost in localization. The existing five-product inspector remains unchanged.

The evidence supports transfer of normal prediction. It does not show
discovery of semantic components or reliable inventory reasoning. A useful
next comparison would let matching parts move between cells, then test
whether an incorrect count can still be located when all the individual
patches look normal. Benchmark feedback informed this research direction.

## Reproduce

Run `python -m normal_parts.link_check` followed by all five dataset roots
to refit. Use `python -m normal_parts.link_results` to read the saved summary.
Each row prints method, MSE, point hits, image AUROC, proposal Dice,
calibrated Dice and false alarms. The archive stores aggregate measurements
for each product, including structural and combined Dice. Reconstructing
masks requires running inference again. We checked that all nine original
methods matched exactly across three fits and that the nine whitening
controls matched across two fits.
