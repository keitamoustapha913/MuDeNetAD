# Five-product localization experiment

A normal example can tell us that a compartment should contain one object, or that two parts should agree. Those expectations survive a change in pose. Looking for the same pixels at fixed coordinates misses both kinds of evidence.

This is a retrospective, normal-only training experiment. The same command fits each product separately. It chooses among hand-designed strategies from image measurements. The original frozen Teacher–Autoencoder–Reconstruction architecture remains separate.

See the [shared component results](#shared-component-results-at-seed-42) for the later experiment using neural landmarks and learned material regions. The earlier hybrid results below use the separate `--composition` command.

See the [registered-patch experiment](#learning-type-shortages-and-surplus-masks-from-registered-patches) for the later attempt to remove circular type descriptors, including the comparison to explicit counts.

## Where the previous method failed

On pushpins the [three-product pipeline](TRANSFER.md) scored 0.23% logical, 0.30% combined and 2.52% structural Dice. On splicing connectors it could not find a stable foreground. Neither case provided a reliable representation of the objects that had to be compared. Changing a detection threshold could not recover those objects.

PaletteNet learns eight color classes from pairs of nearby pixels in normal photographs. During training it sees random exposure changes. Its objective rewards agreement between neighbors and reconstruction of their original colors. This discourages putting every pixel in a single class. RecurrenceNet ranks the proposed groups from their position and count errors after matching centers across images. SharedSize tests whether the size of one region predicts the sizes of the others. If it finds several shared sizes, the system tests a linked layout. Otherwise, or if that fit fails, persistent color boundaries between regions suggest individual compartments. When neither pattern fits, the earlier motion, material and inventory methods remain available. No paths, category names, annotations or test images reach the fitting function.

* **Juice bottles.** The [motion model](NORMAL_PARTS.md) groups pixels that move together and predicts a hidden label or appearance from the other components. A second masked predictor compares a detail with the frame around it.
* **Breakfast boxes.** SpatialNet learns whether a patch looks normal at its location. Its training examples include real patches, patches paired with other coordinates and synthetic changes to color and texture. The encoder sees appearance before the classifier receives coordinates. A learned quadratic boundary divides each proposed compartment when two spatial groups explain the pooled features better than one. The fit accepts a division when it explains at least a quarter of the embedding variation, with at least a tenth of the area on each side. The initial compartment proposals still come from recurring saturation. MultiplicityNet estimates how many compact interiors recur in a compartment. GapColor learns what the surrounding material looks like as those components move.
* **Screw bags.** Aligned matches to recurring templates provide provisional lengths for elongated parts. MultiplicityNet found two elongated parts from recurring texture and four compact parts from gradient votes. The modal combination occurred in 340 of 359 usable training pairs. ExtentNet learns to follow each part along its axis, using only pairs with that combination. ContextNet learns to predict one part's length from the other. LandmarkNet finds recurring points that help resolve conflicting endpoint and length alarms. When two objects look individually normal but their lengths conflict, the detector highlights the difference between expected and observed extent on both candidates. Where one clearly ends before either known length, it highlights that object's missing section.
* **Pushpins.** The fit discovered 15 cells. A neural classifier learns occupancy from normal cells and synthetic transfers or removals of their measured features. The local model aligns individual bodies, estimates a typical silhouette and learns to predict the direction of a straight extension from a body profile. A ridge tracker follows the visible extension. Comparing the expected and observed paths helps locate both broken and bent tips. A foreign object that resembles a normal pin can reuse the same silhouette.
* **Splicing connectors.** The fit found two supports, several typical heights and associated connecting colors. ContextNet hides one observation and predicts it from the other two. PositionNet finds where one support predicts the other. PathNet learns the range of plausible connections from each end. The detector also looks for breaks within a support and checks for material outside the expected footprints.

The code still assumes particular types of geometry, colors, scales and damage. Examples include the two-support layout, a connecting band along the dominant axis, fixed sampling distances around elongated objects and manual alarm precedence. Some outputs are binary decisions encoded at a high score. Their magnitudes are not calibrated probabilities. These choices constrain transfer to new products.

The network supplies candidate pixels, counts and centers for the two new layouts. A conventional color threshold refines the edges using the selected pixels. In a pushpin experiment with the grid held fixed, the coarse neural masks alone gave 81.86% structural Dice. Refining the edges gave 85.12%. Replacing the earlier color-based discovery step with PaletteNet and retaining refinement reproduced the earlier seed-42 maps across all five products. This change moved part of discovery into the network without improving the scores. The latest selector learns to score group reliability. Candidate extraction and boundary refinement still use hand-designed rules.

## Hybrid results at seed 42

Dice pools pixels from each anomaly group and the normal test images. Combined Dice pools all three groups once. It is not the arithmetic mean of the other scores. Targets are strictly above 80% logical, 80% combined and 85% structural. The [audited results](normal_parts_composition_results.json) include overlap counts, precision, recall, IoU, AUROC, AUPRO and mean Dice per defective image.

| Product | Test images | Logical | Combined | Structural | Mean logical | Mean structural |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 330 | 89.31% | 88.87% | 86.10% | 88.46% | 72.63% |
| Breakfast box | 275 | 87.43% | 87.65% | 87.93% | 82.14% | 53.62% |
| Screw bag | 341 | 94.82% | 94.63% | 85.34% | 84.98% | 74.57% |
| Pushpins | 310 | 92.18% | 92.06% | 85.12% | 86.39% | 79.31% |
| Splicing connectors | 312 | 95.84% | 95.44% | 88.17% | 85.96% | 63.24% |

All 15 pooled thresholds passed on 1,568 images. Across 993 defective images, the number with zero overlap fell from 204 to 133 after the material and length changes, to 110 after the boundary and surface changes, to 98 after the screw-bag inventory changes and to 89 after the shared counting and material changes. The component surface model reduced that count to 75. Learning the recurring regions inside supports brought it to 67. Checking the range of learned patch features in stationary compartments reduced it to 62. Following the moving connection brought it to 55. Predicting texture from color and position brought it to 53. Comparing the motion of the label and its interior brought it to 48. Learning the expected color between moving components brought it to 46. Correcting a disputed endpoint brought it to 45. The weakest individual results were breakfast-box structural defects (20 of 90 with zero overlap) and connector structural defects (9 of 85). Large masks can dominate the aggregate. A small positive overlap also counts as a hit even if most defect pixels were missed.

## What changed during evaluation

For the two added categories a fixed permutation within each test group divided the images into development and reserved portions. The first full run exposed large differences between them. Development then used error analysis and ground-truth overlays from both portions. The later scores are retrospective. The split names preserve the original assignment only.

| Structural Dice | First development | First reserved | First full | Later full |
|---|---:|---:|---:|---:|
| Pushpins | 81.25% | 64.87% | 72.93% | 85.12% |
| Splicing connectors | 87.27% | 74.83% | 80.93% | 88.17% |

A foreign object could trigger a large connection-position alarm. Isolating unexplained material first raised connector structural Dice to 83.81%. A gap check recovered one large split support, bringing the result to 85.67%. This last change illustrates why pooled improvement alone says little about small defects. On pushpins, distinguishing a solid extra object from a second normal object reduced false positives. Further changes to fragment alignment and extension reconstruction raised structural Dice from 79.75% to 85.12%. These are cumulative development results.

A small neural network then learned the expected color profile across the connecting strip from normal examples. Local deviations revealed short interruptions. Separating a detached strip from a complete connection prevented one defect from implicating both. Mean structural Dice on connectors rose from 37.81% to 48.32%. The number of structural images with no overlap fell from 47 to 29, with two false alarms among 119 normal images.

## Why local appearance alone was insufficient

For screw bags, the first detector checked compact component counts but could accept two screws of the same length. Adding a local patch detector to previously unflagged images recovered zero missed logical defects. The length model recovered 50, reducing logical misses from 67 to 17 out of 137. Mean logical Dice rose from 43.16% to 68.72%. The structural pixel counts stayed identical.

For breakfast boxes, 69 of 90 structural defects initially had no overlap. Broad changes were detected much more reliably than small foreign objects or damage. The first local model raised alarms on 47 of 102 clean boxes. It used the same validation images to estimate variation and set the threshold. Separating those two tasks and imposing a minimum scale on the patch scores reduced that to three in the seed-42 run. The same patch fallback produced 60 false alarms on 138 normal pushpin images, where parts can change orientation. Consequently the fallback is enabled only in the material model. This decision used benchmark feedback.

The learned material split moved the boundary by one row on the quarter-resolution grid. A fixed coverage threshold then misclassified a widespread mixture as a local shift. To detect mixing, the classifier now checks whether one material has both lost coverage in its home region and gained it elsewhere, relative to validation ranges. Structural Dice rose from 83.79% to 87.29% with this change. Compared with the initial model, mean structural Dice rose from 19.42% to 36.08%, with 22 fewer misses. Logical Dice fell from 81.82% to 80.67%, including one additional complete miss. Combined Dice fell from 82.90% to 82.37%. The newer model keeps the learned boundary and makes this trade-off explicit.

The historical portion called reserved is not a blind test. In that portion, breakfast-box logical and combined Dice were 87.37% and 87.18%. Screw-bag structural Dice was 83.71%. Full-set success does not imply that every subset clears the targets.

## Learning the same counting task inside different products

Most of the remaining logical misses in breakfast boxes involved the correct number of fruits in the correct compartment. Their types were wrong. Grouping by color alone was unreliable because different examples of one fruit could be yellow, red or almost purple. The next experiment asked which visual differences repeatedly explain the inventory of a whole product.

CountNet receives one description per object. For the breakfast box, the detector looks inside a material region for compact patches far from background pixels. The earlier experiment used a sharp drop in median radius to rank the first three candidates above the others. The current model learns the number of candidates before fitting CountNet. The descriptors summarize color and texture inside each candidate. For the screw bag, the descriptors summarize changes in appearance with distance from a detected center. The two products share the same neural training objective and group selection procedure.

* Each object should receive a confident type prediction.
* The expected number of objects of each type should vary little across normal images.
* The network should use several types across the training batch. This discourages putting every object in one class.

The fit tries candidate class counts from the observed object count down to two. It retains the finest grouping whose counts recur in at least 95% of the training observations, with every class represented. The fruit network found a two-to-one inventory in 351 normal boxes. In screw bags it found a two-to-two inventory in all 360 normal images. Neither input includes type names. These are counts of the learned groups. They do not independently verify every object's semantic identity.

The detector checks whether candidates are within the training size range and whether the least certain assignment clears the tenth percentile of training margins. It highlights all interchangeable members of an overrepresented class. If every object belongs to one class, it highlights the compartment. The choice of confidence cutoff used benchmark feedback. At a more permissive fifth-percentile cutoff, seed 7 also implicated the wrong compartment on one mixed-material example.

CountNet alone raised breakfast-box pooled logical Dice from 80.64% to 86.98% at seed 42. Mean logical Dice rose from 71.78% to 79.82%. It recovered the same seven previously missed boxes at both seeds. No structural or normal box map changed at this stage. A synthetic test also changes the layout to four objects in two rows, randomizes their type order and verifies which objects are marked after a substitution.

In screw bags, the first integration lowered structural Dice to 84.72%. One unfamiliar object received an uncertain class prediction that suppressed the alarm. When the expected inventory is present, the revised model checks an extra object's distance to every learned type before deciding whether it is foreign. This check is separate from recognizing a surplus of an existing type.

After this correction all 341 binary screw-bag predictions matched the earlier predictions at each seed, including the foreign object. Two raw score maps differed below the decision threshold. Moving compact grouping into the shared network preserved localization performance.

## Checking for misplaced material

The material classifier already recognized cereal in the fruit compartment. The decision rule only used that evidence in compartments with several expected materials. During calibration the revised model measures the area assigned to other materials in each single-material region. It ignores background. An area above the largest normal validation area plus three standard deviations triggers a mask of the misplaced material.

| Breakfast-box stage at seed 42 | Logical Dice | Mean logical Dice | Logical misses | Clean boxes flagged |
|---|---:|---:|---:|---:|
| Earlier compartment model with surface checks | 80.64% | 71.78% | 10/83 | 5/102 |
| Shared count learning | 86.98% | 79.82% | 3/83 | 5/102 |
| Added misplaced-material check | 87.06% | 81.64% | 1/83 | 6/102 |

The added check localized two cereal spills. It also flagged one additional clean box and lowered pooled structural Dice slightly from 87.35% to 87.33%. The remaining logical miss had banana slices without the usual nuts. At seed 7 the two changes reduced logical misses from nine to zero, with ten of 102 clean boxes flagged. A positive overlap can still be partial. Structural misses remained at 43 of 90 for both seeds.

The shared objective learns an inventory from different input descriptions. Candidate extraction, confidence cutoffs, the spatial masks used to display violations and the choice of which regions to inspect remain hand-designed. Both products influenced development. An independent product and a blind test would be needed to establish transfer.

## Learning which parts belong in a bag

The first length model left 17 logical misses. Nine involved pairs of the same length. When a washer touched a screw, the brightness profile could continue past the true endpoint. Averaging across the shaft discarded evidence about the shape and spacing of the threads.

ContinuationNet looks at two-dimensional strips aligned with each candidate. Normal template matches provide provisional training masks. Blurring some samples along their length creates negatives with similar brightness but much less texture. At inference, the model checks several angles around the proposed pose. A continuation must have support across four consecutive sections at a single angle. ContextNet then compares the inferred type of each part with its prediction from the other parts.

The next limitation was a fixed cutoff after the second match. A third matching screw could look like unexplained damage, and a foreign screw with a different pitch could look like extra inventory. The revised fit ranks nonoverlapping proposals and measures the strength of the recurring frequencies at each rank. On 360 training images the median strengths at the first three ranks were 4.92, 5.83 and 0.13. The largest drop selected two. A synthetic count test varied this number across one, two, three and five objects with extra noisy candidates.

PeriodNet learns to recognize normal texture spectra. Its negative examples move energy into different frequency bands. The detector checks one candidate beyond the expected count and uses normal validation bags to measure how convincing a false candidate can be. When an extra part passes this check, its length identifies the overrepresented class. Every interchangeable member of that class is marked using the aligned silhouette from normal images. RadialSupport handles extra compact objects using distances between TypeNet features and class-specific inner and outer radii measured from normal images.

| Screw-bag stage at seed 42 | Pooled logical Dice | Mean logical Dice | Logical misses |
|---|---:|---:|---:|
| Original length model | 93.91% | 68.72% | 17 |
| Two-dimensional continuation | 93.99% | 73.17% | 8 |
| Extra elongated parts | 94.45% | 77.20% | 6 |
| Class-specific compact support | 94.52% | 78.55% | 5 |

At seed 7 the final model also missed five logical defects. Before the shared CountNet experiment, the earlier and revised normal and structural test maps were identical at both seeds. The length check alone flagged three of 60 clean validation bags at seed 42 and two at seed 7. These validation errors matter even though it added no false alarms on the 122 clean test bags. The five remaining logical misses involved unusually short parts, including cases where a different alarm took precedence.

The count test only checks the rank-based estimator. The full inventory branch still assumes two distinct length classes and relies on manually designed pose proposals. More than one surplus elongated part at a time has not been evaluated. These experiments used retrospective benchmark feedback.

## Learning which boundaries should be present

In all 13 missed pushpin cases the object count could look normal even though one or two walls separating neighboring cells were missing. The original model used the walls to locate objects and then discarded that information.

BoundaryNet learns from the inferred grid. For each shared edge it compares a strip across the edge with two parallel strips inside the adjacent cells. Taking a median along each strip suppresses isolated objects. The network learns to tell the cross-section of an intact boundary from the interior of a cell. It estimates the typical visible width separately for each edge from the normal profiles.

At first, sampling exactly at the inferred grid lines detected all 13 omissions but also flagged ten normal images and four structurally damaged images. The resulting structural Dice was 72.30%. Small differences in perspective moved intact edges away from their expected center. Searching five nearby offsets before declaring a boundary missing resolved these false alarms at seed 42. The only maps that changed were the 13 missed cases. Both seeds recovered all 13, with 12,402 correct pixels out of 15,372 predicted. Mean logical Dice at seed 42 rose from 74.90% to 86.39%. A synthetic test also removes horizontal and vertical boundaries from a smaller grid.

## Learning surface damage from normal crops

A foreign patch, a cut or a damaged corner can leave both the inventory and the surrounding material unchanged. SurfaceNet learns a pixel mask from 64-pixel square crops of normal images. It blends a patch with a reflected copy, a different color or a change in brightness and trains on the known blend weights. One in five crops stays clean. The network combines fine detail with a wider view of the surrounding texture. The 97th percentile of peak scores on normal validation images sets the alarm threshold.

The material and linked-support models run this same detector when their earlier checks find no anomaly. In an exploratory connector run, a connected patch spread across 37,896 pixels without touching the actual defect. Limiting growth to the largest synthetic radius prevents a single peak from activating a long textured edge. Choosing where to enable this additional check and how to limit its extent involved test feedback.

At seed 42 the additional check recovered four breakfast-box defects and six connector defects. It also raised two additional alarms on 102 clean boxes and one on 119 clean connectors. Mean structural Dice rose from 36.08% to 38.12% on boxes and from 48.32% to 51.63% on connectors. Pooled logical Dice fell slightly on both products because the logical evaluation includes clean images. At seed 7 the same check recovered two structural defects on boxes and nine on connectors, plus one connector logical defect. One clean connector triggered an additional alarm. The number of additional detections depends on which images the preceding checks already localized.

## Can a network find small cuts inside a moving component?

At seed 42 the detector missed 43 of 90 structural defects in breakfast boxes. For 28 of those misses the center of the annotated pixels fell inside one of the first three proposed disks. This diagnostic used the test masks. It pointed to a problem with scale and context. A small cut can leave both the material and the object count unchanged.

The new check uses the objects already discovered for counting. It resizes each object to a 128 × 128 crop. A second SurfaceNet sees color, distance from the center and the class inferred by CountNet. To generate training examples, the procedure draws irregular curved marks with light and shadow on normal crops. The network predicts the affected pixels. Each class gets its own threshold from the largest smoothed score observed inside its normal validation objects. When the earlier checks stay silent, the detector maps any connected high-scoring patches back to the original photograph.

A first version used the 98th percentile of validation peaks for each class. It recovered 15 previously missed structural defects at seed 42 and 16 at seed 7. It also raised 5 and 16 additional alarms respectively on 102 clean boxes. Each box gives several chances for a false alarm. I tested a stricter threshold to reduce that cost.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses out of 90 | False alarms out of 102 |
|---|---|---:|---:|---:|---:|
| 42 | Before | 87.33% | 38.51% | 43 | 6 |
| 42 | 98th percentile | 87.49% | 49.02% | 28 | 11 |
| 42 | Validation maximum | 87.55% | 48.20% | 29 | 9 |
| 7 | Before | 87.41% | 39.65% | 43 | 10 |
| 7 | 98th percentile | 87.28% | 49.76% | 27 | 26 |
| 7 | Validation maximum | 87.52% | 45.08% | 35 | 13 |

I retained the validation maximum. It recovered 14 and eight previously missed defects while adding three false alarms at each seed. No logical defect map changed. The additional clean-image predictions reduced pooled logical Dice by about 0.02 percentage points at each seed. The choice followed a comparison on this benchmark and needs independent validation.

The observed change combines object alignment, type information and simulated cuts. The comparison cannot isolate their individual contributions. The fallback runs only when earlier checks raise no alarm. It cannot repair an earlier prediction in the wrong place. The shape of the synthetic damage and the size of the crop are design choices.

## Learning where to measure a spatial relationship

The previous connector model measured a fixed strip at each end and compared the two offsets directly. That test assumes the offsets should agree. It also drew a single solid region between them. The annotated defect can cover two separate places where a correct connection could have run. Inspection of those annotations motivated this experiment.

PositionNet searches across each detected support. It measures the vertical center of colored material in overlapping windows in the local frame. ContextNet hides one support at a time and predicts its measurements from the others. The search favors positions with low reconstruction error relative to their variation and penalizes missing measurements. It rejects constant measurements. A second fit predicts just the selected position. Normal validation examples can raise the alarm threshold. The two fits selected the same window at both seeds, starting 56 pixels inward from the support center. At seed 42 the selected coordinates explained about 96.7% of one another's training variation.

A [synthetic test](tests/test_normal_composition.py) moves the relevant patch to either side of a support and adds a distractor whose position varies independently. In one version the patches move together. In another they move in opposite directions. Each run fits on 240 normal images and calibrates on 40 more. Across both seeds and all four settings, the learned test accepted 800 valid pairs and flagged 800 mismatches. This isolates spatial learning with supplied support boxes.

PathNet learns from the centerlines of normal connections. It uses each endpoint separately to predict a range of plausible paths at 65 positions along the span. The training loss estimates the first and 99th percentiles. When the ends disagree, the detector includes both predicted regions and allows for the measured thickness of the connecting material. It can leave the gap between the regions unmarked. The quantiles are design choices. The support detector, candidate measurements and assumption of a connection between two supports remain hand-designed.

| Seed | Method | Logical Dice | Mean logical Dice | Mean Dice on 24 displacement cases |
|---|---|---:|---:|---:|
| 42 | Fixed positions and solid region | 90.86% | 74.80% | 66.74% |
| 42 | Learned positions and solid region | 90.89% | 74.89% | 67.09% |
| 42 | Learned positions and paths | 92.67% | 78.82% | 84.80% |
| 7 | Fixed positions and solid region | 90.87% | 75.54% | 66.74% |
| 7 | Learned positions and solid region | 90.90% | 75.62% | 67.09% |
| 7 | Learned positions and paths | 92.68% | 79.55% | 84.75% |

Both seeds improved 22 of the 24 displacement masks relative to the fixed method. These are the cases that the earlier detector flagged as displaced. The new measurement also shifted eight missing-support predictions because the estimated position of the absent part uses the surviving endpoint. All alarm labels stayed the same. Structural scores and the number of flagged clean images were unchanged, with three of 119 clean images flagged at seed 42 and two at seed 7. Most of the gain came from estimating the possible paths more accurately. The two-seed comparison uses the same retrospective benchmark.

## Learning the parts inside a support

The earlier detector estimated how many tabs to expect from the support height divided by a fixed spacing estimate. It inspected a manually positioned square in each row. That missed partial damage and could treat part of a clipped support as foreign material.

The revised detector reuses PaletteNet's learned color class. It aligns normal views in each support's local frame and looks for connected regions present in at least 99% of examples. These stable interiors define the expected count and positions. Pixels present in a majority of observations estimate the broader extent of each region. The three support sizes yielded two, three and five regions at both seeds. The largest observed gap between the regions provides a reference for detecting a split. The tests also exercise four unevenly spaced regions.

At inference, matching the observed mask against the normal frequency map estimates the remaining translation. If the measured width falls below the training range, this alignment corrects the center and restores the typical width. A final check compares smoothed pixel colors with their normal variation at each aligned location. It runs only if the earlier checks were silent. The largest score on normal validation images sets the threshold.

| Seed | Method | Logical Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---|---:|---:|---:|---:|---:|
| 42 | Fixed sampling | 92.67% | 86.69% | 51.63% | 23/85 | 3/119 |
| 42 | Learned regions | 92.97% | 88.00% | 58.05% | 16/85 | 3/119 |
| 7 | Fixed sampling | 92.68% | 87.44% | 54.66% | 20/85 | 2/119 |
| 7 | Learned regions | 92.98% | 88.49% | 58.86% | 16/85 | 2/119 |

The clipped support in logical example 084 previously caused a foreign-material alarm with zero overlap. Alignment recovered the displaced connection at both seeds, with Dice above 85% on that image. The final appearance check recovered seven structural defects at seed 42 and four at seed 7. Earlier checks had already found some of those defects in the second run. No additional clean images were flagged. The new region boundaries improved nine of the 13 existing local appearance masks at both seeds. Four worsened. One recovered structural image had only 13.4% Dice.

The benchmark informed the choice of alignment and scoring methods. The network supplies pixel classes. The recurrence threshold, registration, gap measurement and color residual are still hand-designed. The region tests cover columns, rows and a small grid with supplied masks. They do not establish that the system can find those supports in a new product.

## Learning alternative normal arrangements

The largest remaining logical errors at this stage came from two groups. In 59 screw bags, the system detected a length conflict but a coarse angle often put its predicted tip beside the actual defect. In 21 incompatible connectors, the detector used the color of the connection to choose a single size and drew a centered difference. That choice could blame the wrong end or miss a second valid explanation.

CompletionNet trains on the normal configurations that each fit discovers. It hides every slot except one and learns to predict a probability distribution over complete arrangements. Each example supplies its own target. At inference each reliable observation proposes alternatives with at least a tenth of the most likely state's probability. Among those, the detector keeps the closest configurations by absolute difference on the visible features, including ties. This lets two observations support conflicting explanations without averaging them into a configuration that never occurred.

* **Connectors.** The inputs describe the number of learned regions on either side of each attachment and the appearance class of the connecting material. An alternative can change either end of either support. The map includes the changed regions projected at the spacing measured from the normal examples, along with the connecting material.
* **Screw bags.** The inputs describe the length class of each proposed elongated object. Permuting the slots prevents detection order from revealing the answer. A truncated object supplies no reliable class. When all objects are truncated, the model retains all observed arrangements. Each candidate contributes the interval between the measured and expected endpoint.

PoseNet then refines the geometry of the screw proposals. A convolutional network sees randomly shifted and rotated crops from normal inventories. It predicts the translation and rotation needed to reconstruct a median appearance for the corresponding length class. A differentiable resampling step makes the reconstruction error train the pose estimator directly. The first drop below median texture energy on the cross-section estimates the half-width. The model keeps the earlier width if that measurement fails. Refinement affects only the projected mask after the detector has identified a mismatch.

| Product | Seed | Cases | Mean Dice before | Mean Dice after | Improved | Worsened |
|---|---:|---:|---:|---:|---:|---:|
| Screw bag | 42 | 59 | 69.67% | 83.07% | 55 | 4 |
| Screw bag | 7 | 59 | 69.87% | 83.16% | 56 | 3 |
| Splicing connectors | 42 | 21 | 57.44% | 90.11% | 21 | 0 |
| Splicing connectors | 7 | 21 | 57.44% | 90.11% | 21 | 0 |

Across both seeds the alarms stayed identical. Only masks for the two groups above changed. All 21 incompatible connectors improved at both seeds. The changes to how the system counts regions, predicts alternatives and draws masks were tested together, so the improvement cannot be attributed to CompletionNet alone. Refitting on quarter-turned images reproduced all 312 connector maps after reversing the rotation.

For screw bags, replaying the 59 cached sets of proposals with CompletionNet alone changed just 47 pixels at seed 42 and 25 at seed 7. Mean Dice moved by less than 0.01 percentage points at each seed. The large improvement came from refining the pose and width. A second full run at each seed produced identical screw-bag maps and reports. Four cases worsened at seed 42 and three at seed 7.

To test pose sensitivity separately, I shifted and rotated proposals ten times per object on 60 normal validation images at seed 42. For translations up to three pixels and rotations up to three degrees, average tip displacement fell from 4.46 to 0.82 pixels. Refinement reduced displacement in 1,175 of 1,200 trials. This measures stability relative to the unperturbed estimate. Absolute tip accuracy would require an independent reference.

These changes improved the boundaries of detected defects. The count of defective images with zero overlap stayed at 67 of 993 at seed 42. The detector still relies on hand-designed input features, proposal search, rendering and alarm precedence. Evaluation remains retrospective.

## Learning which appearances are unusual at a fixed location

After the component checks, breakfast boxes still accounted for 29 of 67 defective images with no overlap at seed 42. Some missed defects fell outside any tracked object. For example, a broken tray edge can expose an ordinary patch of dark background in a place where the network has only seen light packaging.

SpatialNet already compares a patch with its location. Its last layer reduces 48 hidden features to three scores for the training tasks. A novel patch can still produce familiar scores. I tested a second check that retains the full hidden representation. Each location records the minimum, maximum and standard deviation of each feature across the 351 normal training images. The check measures how far a patch lies outside those ranges. It scales that distance by the variation seen during training, with a noise floor derived from the typical variation of each feature.

The check averages the distance over a seven by seven patch neighborhood. Peaks above the 95th percentile of the 62 normal validation image maxima trigger an alarm. The mask includes connected neighbors above 45% of that threshold. These settings were chosen after comparing several smoothing widths and cutoffs on the development benchmark. The check runs only when earlier stages produced no alarm. It uses no supplied compartment coordinates.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses out of 90 | False alarms out of 102 |
|---|---|---:|---:|---:|---:|
| 42 | Before | 87.55% | 48.20% | 29 | 9 |
| 42 | Learned feature ranges | 87.59% | 50.84% | 24 | 9 |
| 7 | Before | 87.52% | 45.08% | 35 | 13 |
| 7 | Learned feature ranges | 87.17% | 46.04% | 31 | 15 |

The two runs recovered five and four previously missed defects. The strongest new overlap at seed 42 reached 79.78% Dice. At seed 7 one of the four recovered defects scored only 3.74%, and another prediction missed the defect entirely. Both runs improved mean per-image structural Dice and structural image AUROC. At seed 7 the added false positives reduced pooled scores in all three groups. No logical defect mask changed at either seed.

For a control, I repeated the range check on the 36 raw color and texture features. It recovered three defects at seed 42 and two at seed 7, with one extra clean alarm in each case. The seeds change which images reach the final check. The results file records predicted pixels, overlapping pixels and Dice for each changed map. Dice is undefined on clean images in the main report. The control records zero for false positives there.

I also tried applying fixed-location ranges to moving connectors. In an exploratory replay with a previously fitted encoder, 15 images triggered the check and only three masks overlapped an anomaly. The current implementation restricts this check to the stationary material layout. Learning a reliable frame of reference for a moving part remains an open problem.

## Following small defects along a moving connection

Eight of the 16 remaining connector structural misses at seed 42 showed damage along the connecting material. The earlier Ribbon network predicts the typical cross-section from the observed color. It averages the error across the width before looking for breaks along the length. A small affected region can have little influence on that average. The largest errors on some clean examples also occurred near the attachments.

StripNet reuses the measured centerline and width. It sees each pixel's difference from the median cross-section of that image, the median colors and distance from the nearest end as a fraction of length. On normal strips, random local shifts in color, brightness and texture provide synthetic masks. A convolutional network learns to segment these changes. It never sees a real defect mask during fitting.

I averaged the output over three pixels across and seven along the strip. A single threshold proved sensitive to ordinary variation near attachments. I therefore measured the largest response on normal training and validation strips in four distance bands, measured in strip widths from the nearer endpoint. The fourth band includes the remaining interior. A peak must exceed both the corresponding maximum and a logit of one. Connected positive logits around that peak project back to individual pixels along the path. This final check only runs when the previous stages raised no alarm.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses out of 85 | False alarms out of 119 |
|---|---|---:|---:|---:|---:|
| 42 | Before | 88.00% | 58.05% | 16 | 3 |
| 42 | Following the curve | 88.17% | 63.24% | 9 | 3 |
| 7 | Before | 88.49% | 58.86% | 16 | 2 |
| 7 | Following the curve | 88.65% | 63.53% | 10 | 3 |

At seed 42 the seven changed masks added 775 predicted pixels with 762 correct. At seed 7 six structural masks gained overlap, and one clean image acquired a 37-pixel alarm. Across all seven changed maps at that seed, 748 of 793 new pixels overlapped annotations. Every logical defect map stayed identical at both seeds. Some masks still covered only part of the damage. For example, the new prediction on structural image 026 covered 98 of 436 annotated pixels at seed 42.

I tested the sampling geometry by retraining the same network along the straight segment between the same endpoints. The earlier alarms, sample width, loss and calibration procedure stayed fixed. On the 60 validation images the straight segment deviated from the estimated curve by more than half the sampling width in an average of 40.8% of columns. This measures a difference between two estimates. There is no independent centerline annotation. The straight control reproduced the original 312 maps at each seed, recovering no new defects. The result supports following local motion when sampling a flexible component.

A fresh seed-42 fit reproduced the maps and report exactly. A quarter-turn refit also reproduced all 312 maps after reversing the rotation. The current model still depends on color-based path proposals, a pair of detected supports, manually selected calibration bands and alarm order. Development used benchmark feedback. Transfer to other flexible components requires independent evaluation.

## Can a material boundary change direction?

The earlier partition stage asked whether a single row or column separated patches with different normal appearances. That assumption allowed a change in camera angle to change the meaning of a compartment. It also excluded a material surrounded by another material.

The revised stage pools the normal features learned by SpatialNet and fits a two-way assignment at each location inside the proposed compartment. A sigmoid neuron receives the two normalized coordinates, their squares, their product and a constant. The weights start from the strongest association between position and appearance. Training rewards assignments that explain differences between normal patch features, penalizes curvature and gradually sharpens the assignment. A proposed split must explain at least a quarter of the variation, with each side covering at least a tenth of the compartment. One group remains intact when these conditions fail.

I rotated all 351 normal breakfast-box photographs by 45 degrees and scaled them to fit a square canvas without cropping. I then retrained SpatialNet and rediscovered the compartments and material regions from scratch. For each method I transformed the original masks into the new view and paired them with the refitted masks by maximum total intersection over union (IoU). Each region can match only once. Unmatched regions receive zero.

| Seed | Method | Regions before and after | Mean region IoU |
|---|---|---:|---:|
| 42 | Row or column | 3 → 3 | 78.35% |
| 42 | Learned boundary | 3 → 3 | 94.56% |
| 7 | Row or column | 3 → 3 | 78.43% |
| 7 | Learned boundary | 3 → 3 | 95.19% |

This measures consistency under a change of view. A consistently wrong boundary could still score well. The synthetic tests separately check known diagonal, curved and enclosed regions. Each exceeds 97% mean IoU. The rotation test uses only normal images and does not measure anomaly Dice on rotated products.

The initial foreground still comes from saturation. Each proposed compartment can split into at most two materials, and the coordinate model limits the boundary to a quadratic curve. The acceptance thresholds and the choice of features remain design decisions.

On the original views I reran the complete detector, including downstream material classification, validation and mask generation.

| Seed | Boundary | Logical Dice | Combined Dice | Structural Dice | Mean logical | Mean structural | Clean alarms out of 102 |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Row or column | 87.04% | 87.28% | 87.59% | 81.64% | 50.84% | 9 |
| 42 | Learned | 87.43% | 87.62% | 87.81% | 82.14% | 50.97% | 9 |
| 7 | Row or column | 87.65% | 87.69% | 87.17% | 82.99% | 46.04% | 15 |
| 7 | Learned | 87.71% | 87.76% | 87.20% | 82.93% | 46.08% | 16 |

All six pooled scores increased. The logical alarm decisions stayed identical. At seed 42, 32 logical masks improved and 25 worsened. At seed 7, 27 improved and 32 worsened. Mean logical Dice per image slipped slightly at seed 7, and one additional clean box triggered an alarm. The number of defective boxes with zero overlap stayed at 25 at seed 42 and 31 at seed 7. These are small, retrospective localization changes. The clearest gain was more consistent region discovery when the camera angle changed.

A repeat at seed 42 reproduced all 275 maps and the full report byte for byte.

## Can a layout survive a missed detection?

The original selector required the same count in at least 94% of the sampled images. If a single region disappeared in a fifth of the views, it rejected the entire layout. Adding an unrelated spot could cause the same failure. A swapped detection could preserve the count while pointing to the wrong place.

RecurrenceNet scores the reliability of the positions proposed by PaletteNet. For each color and smoothing scale, the sample median supplies a candidate count. One-to-one matching updates the centers from all views, including incomplete ones. Medians keep a stray point from pulling the match away from its neighbors. The final estimate averages observations less than one local spacing from the median. A count below two, or a proposed count with no complete example, cannot seed a layout.

The network receives typical and worst-slot deviations, typical and worst-slot missing rates, and the extra detection rate. Each deviation is relative to the distance to the closest other center. A missing match or a deviation of at least one local spacing counts as a miss. The signs of the weights constrain the score to decrease or stay fixed as these errors increase. This matters because an unrestricted prototype assigned a high score to hundreds of pieces of background texture.

The scoring network trains on simulated errors in sets of 2 to 19 positions. Stable examples include jitter and occasional dropped or extra observations. Other examples simulate unreliable positions, frequent count changes or one repeatedly lost position. The synthetic training distribution is a design choice. The actual component locations and palette are learned from the normal photographs for each fit. The model accepts scores over one half and ranks proposals by score times count. These scores are not calibrated probabilities.

### Controlled proposal errors

The experiment uses the original selector's clean proposals as a reference. It changes one point in a fifth of the views, rounded up, then reruns matching and acceptance for that proposal. A successful recovery must retain the count and match each reference point uniquely within a quarter of its nearest-neighbor spacing. A separate control replaces every point by a uniformly scattered point and counts rejections. Neither stage uses defect annotations.

Each row aggregates 32 trials for each combination of two seeds and two products, pushpins and splicing connectors. Both seeds use the same perturbation seed. These are repeated stress tests of the same scenes.

| Trial | Original rule | RecurrenceNet |
|---|---:|---:|
| Recover after dropping one point | 0/128 | 128/128 |
| Recover after adding one point | 0/128 | 128/128 |
| Recover after replacing one point | 67/128 | 128/128 |
| Reject uniformly scattered points | 128/128 | 128/128 |

An earlier simulation made negatives too easy to recognize. The prototype accepted four of 20 randomly scattered connector sets in a development run. Training on more closely spaced negatives corrected that failure in the reported trials, which use a different perturbation seed. This comparison tests the entire matching and scoring change together.

### Occlusion before proposal generation

I froze the palette learned from the training set and reran all competing proposals on the 69 normal pushpin and 60 normal connector validation images. In a separate pass I covered one randomly selected reference position with a black disk in 14 and 12 images respectively. The disk radius was 18% of the shorter image dimension. Both methods recovered the corresponding palette class and layout on the clean views. With the covered views the original rule failed in all four product and seed combinations. RecurrenceNet recovered the original class and positions in all four. This measures robustness of the proposed layout to partial visibility. It does not show that an individual occluded product passes inspection.

The new scorer also accepted a pair of stable regions near the outer edges of breakfast boxes. The compartment grid and linked-support checks rejected that interpretation. The material model still handled the boxes. Neither juice bottles nor screw bags produced accepted fixed anchors. This illustrates why recurrence is insufficient to identify a semantic component. The checks that choose the downstream architecture still use hand-designed rules.

For seed 42 the complete pushpin, connector and breakfast-box runs reproduced the earlier reports and all 897 maps exactly. The other two categories used their previous audited predictions after confirming that both selectors passed them to the same fallback. The new evidence concerns resistance to proposal errors. Pooled anomaly Dice and the number of missed defects stayed unchanged.

## Learning whether recurring regions share a size

Recurrence alone selected two breakfast tray edges as well as two connector supports. The old height rule looked for gaps larger than 9% of the median height. That rule could miss small, consistent changes and could not establish whether the two sides changed together.

SharedSize takes the square root of each region's area, subtracts its usual size and learns to predict the average change in the other regions. It fits radial basis networks with different numbers of groups on half of the sampled normal views. On the other half it measures prediction error, disagreement within a photo and sensitivity to a one-pixel change. It selects the smallest model within one standard error of the best score. These selection criteria and the two-support geometry are still hand-designed.

At seeds 42 and 7, the model selected three groups from 45 connector photos. Both sides agreed on all 360 normal training photos and all 60 validation photos, with 120 and 20 examples per group respectively. This measures agreement without external group labels. Independently shuffling each side preserved its size distribution. All ten shuffles at each seed selected one group. The same ten permutations were used at both seeds. The tray edges and pushpins also selected one group. Bottles and bags produced no stable anchors.

A synthetic test used 96 examples with three square regions each. Side lengths started at 130 pixels with eight pixels between successive sizes and 0.35 pixels of Gaussian noise. Across trials with one through five true sizes, the old rule always returned one group. SharedSize recovered each count at both seeds using the same measurements squared to obtain areas.

The improvement was confined to this controlled test. Refitting connectors preserved all 312 test maps and the report byte for byte at each seed. A quarter-turn refit at seed 42 also preserved all 312 maps after reversing the rotation. For the other four products we checked the selector and reused existing maps. Recounting all 1,568 maps reproduced all 15 pooled results, including the 55 defective images with zero overlap.

## Learning how much texture to expect

Breakfast boxes accounted for 24 of the 55 remaining structural and logical misses at seed 42. A crack in a smooth tray can be much less textured than ordinary food in the same photo. At a given position, a normal image might show either food or the tray. A single range of acceptable texture at that position can therefore hide damage.

ConditionalTexture learns how much fine detail to expect given the position and average color at three scales. It predicts the mean and uncertainty of log texture at three resolutions from patches sampled in every third normal training image. It measures excess texture in units of predicted standard deviation. A separate local maximum from every fifth normal training image discounts edges that repeatedly produce high scores. The detector smooths the excess over a five by five grid, excludes centers where the widest color window would extend beyond the image, and requires a peak above the maximum on the 62 normal validation photos. A connected region near that peak supplies the mask. Only photos with no prior alarm reach this step.

I tried several smoothing widths, color representations and discounts on this benchmark. The first version frequently triggered at the borders. Excluding border measurements alone still produced false alarms. The final settings reflect that development feedback. A control replaces the network with the average and standard deviation at each position, keeping the same texture features, local maximum correction, calibration and mask growth.

| Seed | Texture check | Structural Dice | Mean structural Dice | Structural misses / 90 | Clean alarms / 102 |
|---|---|---:|---:|---:|---:|
| 42 | Off | 87.812% | 50.97% | 24 | 9 |
| 42 | On | 87.821% | 52.25% | 22 | 9 |
| 7 | Off | 87.196% | 46.08% | 31 | 16 |
| 7 | On | 87.204% | 46.97% | 30 | 16 |

I compared all 275 saved maps at each seed. The crack in structural image 000 reached 81.44% Dice at seed 42 and 80.63% at seed 7. Structural image 056 reached 33.81% at seed 42. Every other map was identical to its previous version. The position-only control recovered no missed defects and added one false alarm at seed 42. The archived results include both controls. For the five-product summary I recounted the new breakfast-box maps alongside the existing maps for the other four products.

For a separate control, I added one two-pixel-wide line at a random angle and location in each of 102 clean test images. The line brightens dark patches or darkens light patches by up to 80 intensity levels. All methods received the same edited photos. Splitting by the original patch's grayscale standard deviation gives two equal groups. These counts measure the texture check alone on every photo, including those normally handled by earlier stages.

| Predictor | Smoother hits / 51 | Rougher hits / 51 | Mean Dice, smoother | Mean Dice, rougher | Clean alarms / 102 |
|---|---:|---:|---:|---:|---:|
| Position only | 4 | 0 | 3.71% | 0.00% | 1 |
| Color and position, seed 42 | 8 | 2 | 5.72% | 1.11% | 1 |
| Color and position, seed 7 | 8 | 2 | 5.41% | 1.09% | 1 |

The network recovered six additional synthetic cases by count at each seed, but still missed 92 of 102. Normalizing texture by expected appearance helped most on smoother surfaces. The low mean overlap also shows that detecting a peak provides limited evidence about the extent of the damage. This experiment covers a single type of artificial damage in a stationary layout.

## Can a useful relationship survive unrelated features?

ContextNet hides a component and predicts its measurements from the others. Previously a single decision covered all measurements of that component. A relationship only triggered an alarm if predictions explained more than half of the total training variation. An accurate prediction of one feature could be lost among many unrelated features.

The new check fits a preliminary network on two thirds of the normal source photos. It keeps all orderings of a screw bag on the same side of the split and evaluates one randomly chosen ordering per held-out bag. Each retained feature must beat a constant training mean on the remaining photos. Its correlation with predictions must also exceed the strongest correlation across all features in shuffled controls, with one permutation per held-out source. The final model refits on all normal observations and scores only retained measurements. A component with no retained features produces no relationship alarm. The same selection informs the connector's spatial search. The number of shuffles, split, score margin and pooling rule are design choices.

I tested the prediction step separately with codes from the normal seed-42 fits. The upstream component discovery had already seen these photos. I set aside a quarter of the source photos before fitting either relationship predictor, then exchanged the last component with a different inferred identity. For bottles this exchanges the fruit label, for bags a length class, and for connectors the link color. A second test appended 12 independent uniform random measurements to every component. Each comparison used identical network weights for the original and revised scoring rules.

| Product | Held-out exchanges | Whole component, seed 42 | Selected features, seed 42 | Whole component, seed 7 | Selected features, seed 7 |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 83 | 0 | 83 | 0 | 83 |
| Screw bags | 85 | 0 | 85 | 0 | 85 |
| Splicing connectors | 90 | 0 | 90 | 90 | 90 |

These counts include the extra measurements. Each detected exchange also triggered the modified component. Across the 258 intact examples with extra measurements, the original rule produced zero alarms at seed 42 and three at seed 7. The new rule produced zero and one respectively. It selected none of the added measurements. With the original compact codes, both rules detected every exchange without alarming on intact examples. This was an intervention on codes, so the improvement concerns robustness to irrelevant channels. It does not show that the network can segment those channels from new photographs.

Full fits with the revised selector preserved all 983 bottle, bag and connector test maps at each seed. The other two layouts do not use ContextNet. The comparison used the existing bottle seed-7 maps from the motion experiment. Hand-designed proposal methods and spatial search still constrain which components the predictor can examine.

## Learning whether a detail moved inside a component

The fruit on a bottle can match the liquid and still be in the wrong place. Five of the six missed bottle logical defects at seed 42 showed the same failure. The template followed the fruit icon, so the surrounding border appeared damaged while the misplaced icon received no overlap. On other examples the displacement looked like a missing or incompatible label.

For a component whose identity is predictable from context, the detector examines the normal crops aligned to that component. It finds an enclosed region that varies across the discovered appearances and masks that region out of the average edge pattern. Matching the remaining edges independently gives a second location for the surrounding frame. The method uses no supplied icon coordinates or fruit names.

ContextNet learns to predict each location from the other, using the same feature selection as for appearance and length. It rejects a measurement if either template matches less confidently than in training. When the two locations disagree, the mask covers the learned detail at its observed location and where it would sit relative to the frame. The footprint comes from the edges in the corresponding normal appearance, with closed outlines filled in.

The first version sometimes interpreted a shift of the entire label as internal motion. The revised check leaves frames outside their training range to the existing detector. It also tests opposite one-pixel offsets of the two integer peaks on training pairs when setting the normal error limit. Both versions use normal validation for calibration. These choices followed examination of test failures.

| Seed | Method | Logical Dice | Mean logical Dice | Combined Dice | Logical misses / 142 |
|---|---|---:|---:|---:|---:|
| 42 | Whole component only | 87.11% | 82.47% | 86.98% | 6 |
| 42 | First relative check | 88.30% | 87.23% | 88.00% | 2 |
| 42 | Calibrated relative check | 89.31% | 88.46% | 88.87% | 1 |
| 7 | Whole component only | 84.74% | 79.54% | 84.82% | 6 |
| 7 | First relative check | 84.82% | 83.54% | 84.89% | 1 |
| 7 | Calibrated relative check | 86.44% | 85.26% | 86.28% | 1 |

All ten shifted-icon masks improved at both seeds. The other 320 maps at each seed, including all clean and structural examples, were byte-identical to the whole-component baseline. The first uncalibrated version changed three additional images at each seed, including an extra clean alarm at seed 42. A synthetic test also moved the inner marking independently along either axis and checked that a joint translation of the frame and marking stayed normal.

The results establish an improvement from adding a second frame of reference in this setting. They do not isolate the effect of the neural predictor from the edge matching or prove the same behavior on a different product. The method assumes a repeatable outer pattern and an enclosed, variant-dependent detail. It checks these before other alarms, so a detected internal shift can obscure a simultaneous defect elsewhere.

## Learning how many proposals represent objects

Before CountNet can learn the inventory of each type, it needs to know how many candidates in an image represent objects. The earlier fit chose the largest gap between successive ranks. It used the mean gradient vote for compact hardware, median texture strength for elongated hardware and median interior radius for fruit. One exceptionally strong first candidate could make a set of several objects look like a single object.

MultiplicityNet learns the same binary decision on all three sets of measurements. Its only input at each candidate is a scalar. It receives no rank, location, product name or expected count. For each training split it computes the geometric mean of positive responses and maps a response x to 2x / (x + mean). This bounds the influence of a very strong measurement. The network learns two groups whose averages reconstruct the measurements. The loss also encourages confident assignments and consistent counts between normal photographs. The strongest and weakest measurements in a view orient the two groups. That assumption can fail when all proposals in a view are genuine or all are spurious.

The fit takes the most frequent predicted count on two thirds of the normal views. The remaining third must reproduce that count on a majority of views and more often than expected if the same positive and negative assignments were redistributed randomly across photographs. The chance calculation uses a hypergeometric distribution. The split applies to the count predictor only. Some upstream proposal measurements already use all normal training images.

| Measurement | Learned count | Agreement at seed 42 | Agreement at seed 7 | Chance at seed 42 |
|---|---:|---:|---:|---:|
| Fruit radius | 3 | 116/117 | 114/117 | 26.3% |
| Compact hardware votes | 4 | 120/120 | 120/120 | 25.2% |
| Repeating shaft texture | 2 | 109/120 | 111/120 | 31.9% |

The normal training counts agreed with the original method. For a negative control I shuffled the measurements across images, preserving the full set of values, then sorted each new row. The fit declined to assign a count in all three cases at both seeds. The same shuffles were used for each seed.

### Does the network add anything beyond rescaling?

I multiplied the first ranked measurement in every row by 2, 4, 8 or 16 and refit the count model. The annotation and photo files were untouched. These trials test sensitivity to disproportionate candidate strength. They do not simulate a physical defect. A preliminary log transform still undercounted compact and elongated hardware at 8× and 16×. The table compares the original rule, that rule with the final bounded transform, and the complete learned check. It counts how often the inferred number stayed unchanged over the four perturbations. Both seeds gave the same totals.

| Measurement | Original gap | Gap with bounded inputs | MultiplicityNet |
|---|---:|---:|---:|
| Fruit radius | 0/4 | 4/4 | 4/4 |
| Compact hardware votes | 0/4 | 4/4 | 4/4 |
| Repeating shaft texture | 1/4 | 3/4 | 4/4 |

Rescaling explained most of the improvement. The remaining difference appeared at 16× on the shaft proposals. These comparisons concern the count estimate before any subsequent type or geometry checks.

### Can a frozen count predictor transfer?

I trained a fresh predictor on two measurement sources and applied its unchanged weights to the third. Only the input scale was estimated from the target measurements. The most frequent predicted count was correct in each direction. The table shows how many individual normal photos received that count.

| Excluded from fitting | Seed 42 | Seed 7 |
|---|---:|---:|
| Fruit radius | 267/351 | 262/351 |
| Compact hardware votes | 360/360 | 360/360 |
| Repeating shaft texture | 307/360 | 319/360 |

The fruit experiment transfers from two hardware measurements to a different product. Each hardware experiment still includes the other measurement from the same bags. The experiment measures one stage of counting. Candidate generation, type recognition and pixel localization were outside this transfer test. In the full detector each fit still learns its own count network. The detector also retains separate rules for tolerating weak detections on damaged hardware and deciding which crops are reliable enough to train the downstream classifiers.

### What changed on the benchmark?

At seed 7 the preliminary log transform and exact-count filter excluded two normal breakfast boxes from training the fruit models. That version changed 23 breakfast-box masks. It recovered seven structural defects and raised mean structural Dice from 46.97% to 51.42%, with clean alarms rising from 16 to 18 out of 102. No seed-42 mask changed. This sensitivity to a small change in the training examples warrants further study.

The final bounded version keeps a normal image when the expected leading candidates qualify, even if a weaker additional candidate also passes. It reproduced every breakfast-box and screw-bag map at both seeds, 616 maps per seed. The performance improvement was in count stability under the controlled distortions. Pixel localization on the benchmark remained unchanged. I recounted the 1,568 seed-42 maps using the new runs for those two products and the existing runs for the other three.

## Learning divider contrast from occupied cells

The grid finder used to look for bright lines. Reversing the brightness of normal pushpin photographs made it lose the grid even with the same component centers. With no cells, the occupancy and missing-divider networks cannot run.

The fit now averages color along rows and columns. It subtracts the typical color of lines through component centers, then fits a single color direction by singular value decomposition. It tries both signs and accepts a grid only when exactly one sign gives one center per cell. If grayscale reproduces every inferred line, the model can use it for local alignment. Otherwise it carries the fitted projection through alignment and BoundaryNet. This step uses linear dimensionality reduction. The peak spacing, prominence and occupancy checks remain hand-designed.

I held the original centers fixed and divided the 372 normal training views into five interleaved groups. Each estimate uses every fifth view in its group, about 15 photos. Success required recovering every row and column boundary within two pixels of the full training fit. Both seeds gave the same counts.

| Normal views | Bright grayscale | Either grayscale sign | Learned color direction |
|---|---:|---:|---:|
| Original | 3/5 | 3/5 | 4/5 |
| Reversed brightness | 0/5 | 3/5 | 4/5 |
| Color variation at constant grayscale | 0/5 | 0/5 | 3/5 |

This checks grid stability with previously discovered centers. The reference comes from the same training pool. It does not measure end-to-end anomaly detection on recolored products. A separate synthetic test covers alignment and missing-divider localization on dark and equal-luminance grids. On the original 310 pushpin test images, seed 42 reproduced every saved map byte for byte. The seed 7 evaluation matched the earlier audited metrics. This change improves grid recovery under controlled conditions and leaves benchmark Dice unchanged.

Run `python -m normal_parts.grid_check /path/to/pushpins --seed 42` and repeat with `--seed 7`.

## What should be visible between moving components?

After the texture check, 22 of 90 structural breakfast-box images still had no overlap at seed 42. A review of the missed masks showed a recurring problem. The detector could recognize the fruit and count it correctly while overlooking an extra piece of material between the fruit and the wall of the tray. A fixed pixel location can show fruit, a shadow or the tray in different normal photographs. The component surface network checks only the interior of a proposed object.

I first tried training a second surface classifier on artificial irregular spots. On the earlier silent cases, a seven-pixel smoothing window recovered one structural defect at each seed and added six and two clean alarms, respectively. I dropped this experiment.

GapColor learns the appearance of the surroundings of the discovered components. Its inputs are image position, brightness, displacement from the closest component in units of its radius, distances to the two closest components and the nearest component's inferred type. Given these measurements it predicts the mean and uncertainty of two color differences, red minus green and green minus blue. Training uses only normal images. A large error in a consistently colored area carries more weight than the same error in a variable area.

The training samples span distances of 0.94 to 1.8 radii. At prediction time only pixels in the discovered compartment between 1.08 and 1.8 radii contribute evidence. Signed errors are clipped at eight standard deviations and averaged over seven by seven samples on a quarter-resolution grid. The average can extend into the neighborhood of that band. A region starts where either channel exceeds the larger of its normal validation maximum and one standard deviation. Connected pixels above half that threshold can join it. Earlier alarms take priority. I explored several choices of smoothing width and distance on this benchmark.

A control uses the same sampling, masking, calibration and neural architecture, with component-relative measurements and identity set to zero. It still sees brightness and absolute position. The counts below cover only images where all earlier checks were silent.

| Seed | Predictor | Additional structural images with overlap | Additional clean alarms |
|---|---|---:|---:|
| 42 | Position and brightness | 0 | 1 |
| 42 | With component context | 2 | 0 |
| 7 | Position and brightness | 2 | 4 |
| 7 | With component context | 3 | 1 |

Both full runs covered all 275 test images. Comparing saved maps with the preceding runs showed that only two maps changed at seed 42 and four at seed 7. A separate replay reproduced every changed image’s predicted and overlapping pixel counts. At seed 7 the additional clean alarm reduced logical Dice from 87.71% to 87.68%. No logical defect mask changed at either seed.

| Seed | GapColor | Structural Dice | Mean structural Dice | Structural misses / 90 | Clean alarms / 102 |
|---|---|---:|---:|---:|---:|
| 42 | Off | 87.82% | 52.25% | 22 | 9 |
| 42 | On | 87.93% | 53.62% | 20 | 9 |
| 7 | Off | 87.20% | 46.97% | 30 | 16 |
| 7 | On | 87.27% | 48.86% | 27 | 17 |

A separate synthetic test swaps two types of objects between two locations. The surrounding color normally travels with the object. When just one of these relationships is broken, the conditional model identifies the affected side in both arrangements. The control accepts both. This experiment supplies the centers and identities and checks whether the network can use them.

The extra material in structural image 017 was the only additional hit common to both seeds. Seed 42 located 4,321 of its 5,580 annotated pixels and selected 5,600 pixels. On image 021 it covered all 499 annotated pixels but selected 1,648. The model still overestimates the extent of some small defects. The findings depend on the existing component detector, the chosen distance band and the earlier alarms. Training used normal images, and development used feedback from the test set. Transfer to other layouts remains unverified.

## Discovering landmarks from repeated counts

A low-contrast end can trigger a damage alarm before the detector checks whether two lengths belong together. In screw-bag logical image 100, both templates started near the same visible head. The detector marked that end as damaged and missed the annotated length difference entirely. This raised two questions. Can the images themselves reveal repeatable landmarks? Can the detector use those points to check which way an object faces?

### How the landmarks are learned

LandmarkNet sees up to 42 normal photographs. It receives no centers, shapes, counts, product names or template matches. It measures color and grayscale variation in four neighborhoods on a grid with a 96-sample long side. A bank of 1,536 random linear projections proposes candidate response maps. At each rank from two through twenty, the search compares the tenth percentile of the last included peak with the ninetieth percentile of the next one. A positive gap means the two ranks are usually separable across views. The search ranks gaps in units of each projection's standard deviation. It rejects candidates concentrated on the frame or showing too little movement between photographs.

The chosen peaks provide provisional positive examples. A small neural classifier learns to distinguish those points from other locations outside their three-sample neighborhoods. It gives extra weight to the strongest false responses in each training batch. This is weak supervision from the images themselves. The search space, peak suppression, movement filter and loss are design choices. The first prototype often selected tray corners. An attempt to regenerate positive locations during training let the detector drift onto multiple details of the same object. The retained model fixes the provisional positives.

### Does the same search find useful parts?

The comparison runs exactly the same search on every training set. It asks how many predicted points on normal validation images can be paired one-to-one with independent estimates within three grid spacings. The references come from the earlier palette regions for pins and connectors and the starts of oriented template matches for bags. These are proxy measurements. There are no annotated component centers in this check. A high agreement score does not establish semantic identity.

| Product | Seed | Selected count | Initial projection | Neural classifier |
|---|---:|---:|---:|---:|
| Screw bag | 42 | 2 | 109/120 | 110/120 |
| Screw bag | 7 | 2 | 110/120 | 110/120 |
| Pushpins | 42 | 15 | 1,029/1,035 | 1,035/1,035 |
| Pushpins | 7 | 15 | 1,035/1,035 | 1,029/1,035 |
| Splicing connectors | 42 | 2 | 114/120 | 100/120 |
| Splicing connectors | 7 | 2 | 0/120 | 0/120 |

Neither seed found a qualifying group for juice bottles or breakfast boxes. On connectors, two peaks could occur on the same support. Count agreement alone cannot verify component discovery. The neural step helped most consistently on screw bags under increased brightness. After multiplying pixel intensities by 1.2 and clipping them to the image range, matches increased from 102 to 108 at seed 42 and from 108 to 110 at seed 7. The results archive also includes the 0.8 exposure control.

### Resolving a disputed endpoint

Only the elongated inventory model currently uses these landmarks for anomaly decisions. It checks that the landmark count matches the independently learned number of elongated objects. At least 90% of expected endpoints must match distinct landmarks within one estimated component radius on normal validation views. When a low-contrast alarm covers a landmark of at least median matched strength, the detector checks the length relationship before accepting that alarm.

For orientation, the model pairs landmarks and axes by minimizing total distance to either end. Every selected response must exceed the 95th percentile of the strongest extra response on validation photos. A match farther away than the object length invalidates the reassignment. The model then reads each axis from its associated landmark. The learned continuation test estimates the class of an intact neighbor even when another object ends early. Previously, a nearby object could make the local surface measurement run past the actual endpoint. This matters because the intact neighbor determines how long the truncated object should have been.

### Controlled reversals

I reversed one proposed axis at a time in each of 122 clean screw-bag test images, giving 244 trials. The check runs the orientation step directly. Success requires restoring the full original set of template proposals. The unedited control tests how often a correct-looking original set is left alone.

| Seed | Method | All axes restored | Original sets unchanged |
|---|---|---:|---:|
| 42 | Linear projection | 216/244 | 119/122 |
| 42 | LandmarkNet | 234/244 | 118/122 |
| 7 | Linear projection | 230/244 | 118/122 |
| 7 | LandmarkNet | 234/244 | 118/122 |

The comparison measures the entire neural refinement step. It cannot isolate the loss term. At both seeds the network changed four original sets. The anomaly detector therefore uses the correction only when an endpoint alarm conflicts with strong landmark evidence. The test compares with template directions, which may themselves be wrong.

### Effect on real anomalies

The first version used landmark presence to revisit a low-contrast decision. It kept the original template directions and estimated the neighboring length from the local surface measurement. The final version adds the one-to-one orientation correction and uses learned continuation to recognize the intact neighbor. Both changes contribute to the comparison. The following percentages are for screw bags.

| Seed | Method | Dice on logical image 100 | Pooled logical Dice | Mean logical Dice | Logical misses / 137 |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 0.00% | 94.79% | 84.32% | 5 |
| 42 | Presence only | 53.84% | 94.81% | 84.71% | 4 |
| 42 | With orientation and continuation | 90.67% | 94.82% | 84.98% | 4 |
| 7 | Previous | 0.00% | 94.77% | 84.33% | 5 |
| 7 | Presence only | 55.00% | 94.79% | 84.73% | 4 |
| 7 | With orientation and continuation | 90.53% | 94.79% | 84.99% | 4 |

Of 2,204 annotated pixels in this image, the detector found 2,021 at seed 42 and 2,031 at seed 7. It selected 2,254 and 2,283 pixels, respectively. All other 340 maps at each seed matched the previous run byte for byte. The structural result stayed at 85.34%. This is one recovered example on a benchmark that informed the changes. The two seeds show reproducibility on this example. They cannot establish generalization. The controlled comparisons also show that a simple linear projection can succeed in many of the same scenes.

## Can a common landmark finder recover broad components?

Point peaks missed both bottle labels and the group of fruits in breakfast boxes. Two bright spots on a single connector also passed the count test. This suggested a problem with the definition of a candidate. A broad region can contain several sharp details, and the most prominent detail can change between images.

The new experiment tests the same alternative on all five training sets. It searches 18 normal views for distinct regions with large interiors. On a grid with a 96-pixel long side, it projects color, saturation, texture and local contrast onto a fixed bank of directions and thresholds each image at seven percentiles. A distance transform estimates how large a circle fits inside each region. The search rewards a recurring gap in size between the last retained circle and the next one. It penalizes peaks that remain connected after erosion and rejects groups with too little movement or too many points near the border.

A disjoint subset of the training photographs checks the winning count. The tenth percentile of the last retained radius must exceed the ninetieth percentile of the next. Bags and pins failed this check and used the original point method. On the other three products, AreaNet learned to predict a heat map from the image. Its targets were soft peaks at confident provisional centers. The network trained for 400 steps with reflections and exposure changes. The two seeds vary the CNN initialization and training batches while keeping the region search bank fixed.

### Validation on normal photographs

Each entry gives the number of matches within 20 pixels under one-to-one assignment, first for seed 42 and then for seed 7. The reference locations come from motion templates for bottles, compartment interiors for breakfast boxes, oriented templates for bags and palette centers for pins and connectors. The reference choice affects evaluation only. All references are estimates. Some share color or distance cues with the candidate finder.

| Product | Method | Selected count | Reference points | Before neural training | After neural training |
|---|---|---:|---:|---:|---:|
| Juice bottle | AreaNet | 2 | 108 | 72 / 72 | 78 / 78 |
| Breakfast box | AreaNet | 3 | 186 | 167 / 167 | 186 / 186 |
| Screw bag | LandmarkNet | 2 | 120 | 109 / 110 | 110 / 110 |
| Pushpins | LandmarkNet | 15 | 1,035 | 1,029 / 1,035 | 1,035 / 1,029 |
| Splicing connectors | AreaNet | 2 | 120 | 52 / 52 | 89 / 92 |

The clearest improvement was on breakfast boxes. The initial proposals matched every fruit in 44 of 62 images. Both neural fits matched every fruit in all 62. At 1.2 times brightness, they matched 185 and 186 of 186 points. The previous connector point model scored 100 and zero matches. The region model improved the weaker seed and lost matches on the stronger one.

### Does the point follow the object?

A stationary guess can look accurate when a label barely moves. For each bottle, the evaluation estimates a constant vertical offset between prediction and reference from the other 53 validation photographs. It compares the corrected error with predicting the average reference height from those same photographs. This diagnostic uses validation references and does not feed back into the detector.

| Label | Fixed mean absolute error | AreaNet seed 42 | AreaNet seed 7 |
|---|---:|---:|---:|
| Lower text | 5.60 px | 3.00 px | 3.36 px |
| Upper fruit | 7.40 px | 24.10 px | 21.28 px |

On some bottles the upper response landed well above the icon. A separate diagnostic moved each proposed center toward saturated colors within a radius of 10% of the long image side. It matched all 120 connector palette centers at both seeds, but upper-label errors remained 20.11 and 17.44 pixels. This check shares color evidence with the connector reference and was explored after viewing validation errors.

AreaNet remains a discovery experiment. It returns a ranked set at a learned normal count, so this check cannot establish that it detects missing or extra parts. The five-product anomaly maps still use the earlier detector. The results archive keeps these center measurements under `area_check` separately from Dice.

## Learning a consistent point across appearance changes

The earlier bottle model learned inconsistent training targets. In some normal images the strongest response was on the upper edge of the label. In others it was near the icon. Training longer would reward that inconsistency. The main evidence was the 24.10-pixel upper-label error, more than three times the error of a stationary guess.

The revised training procedure first matches the unordered regions across normal photographs. Each region starts at its mean position across those photographs. In each photograph it then moves three times toward the center of the dark details nearby. A detail is weighted by its squared contrast with the local average. The search radius is the smaller of 1.4 times the typical interior radius and 45% of the closest distance between mean positions. This gives the network one common rule for choosing a point across changes in color. Only the provisional training targets change. At inference the CNN sees the image alone.

A constraint matters here. Forcing this procedure on every broad region moved many points away from their components. In exploratory runs with seeds 42 and 7, breakfast-box matches fell to 48 and 47 of 186, and connector matches to zero and two of 120. The retained version checks the scatter of each slot on training images. The 95th percentile of displacement must shrink by more than 20% for every slot while remaining at least one grid cell. The procedure also rejects ambiguous assignments, empty neighborhoods, excessive drift and collapsed pairs. These choices were informed by the exploratory results. They need validation on new products.

| Bottle measurement | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Matched centers out of 108 | 78 | 108 | 78 | 108 |
| Lower-label vertical error | 3.00 px | 2.13 px | 3.36 px | 2.36 px |
| Upper-label vertical error | 24.10 px | 2.21 px | 21.28 px | 1.77 px |

Both seeds also matched all 108 reference centers at 0.8 and 1.2 times brightness. The reference locations come from the earlier motion templates. They enter only the evaluation. The archive stores this experiment under `refined_area_check`.

## What can landmark positions alone detect?

A separate experiment tests whether these learned points support anomaly decisions on real test images. It uses no product names, component coordinates or predefined counts. On normal validation images, the weakest expected peak must reliably exceed the strongest extra peak. The threshold is halfway between their tenth and ninetieth percentiles respectively. A model without that separation abstains. Inference retains up to one more peak than the normal count, so it can signal a surplus but cannot measure larger surpluses exactly.

The model estimates a typical location and a movement range per slot by matching the confident validation detections. It estimates each slot center again with one photograph omitted and asks whether the closest center agrees with the joint one-to-one assignment for that photograph. Below 95% agreement across the validation points, it can report a count discrepancy but abstains from localizing it. Otherwise it matches peaks to plausible slots one to one. An empty slot produces a disk around its expected location. An unmatched peak produces a disk around its observed location. The radius is the median training interior radius for broad regions or the three-cell peak suppression radius for the point model. This deliberately coarse shape lets us evaluate how much the position evidence contributes on its own.

### Standalone results on real logical defects

The two values in each cell are for seeds 42 and 7. A hit means that some predicted pixels overlapped the real defect. False alarms count good images with a nonempty mask. Dice pools logical and good images, including all abstentions. These results measure the landmark experiment by itself. The full five-product detector above is unchanged.

| Product | Logical images | Hits | Good images | False alarms | Logical Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle, earlier targets | 142 | 20 / 26 | 94 | 0 / 0 | 13.14% / 17.36% |
| Juice bottle, revised targets | 142 | 48 / 44 | 94 | 1 / 1 | 33.43% / 31.55% |
| Breakfast box | 83 | 20 / 13 | 102 | 1 / 2 | 20.26% / 17.13% |
| Screw bag | 137 | 0 / 0 | 122 | 0 / 0 | 0% / 0% |
| Pushpins | 91 | 74 / 73 | 138 | 3 / 10 | 18.17% / 17.71% |
| Splicing connectors | 108 | 27 / 28 | 119 | 0 / 2 | 24.76% / 24.64% |

The earlier spatial check required the closest pair of centers to be farther apart than twice the largest 95th-percentile displacement. That rule rejected all pushpin locations. Individual pins can move far in one direction while remaining closest to the same slot. The leave-one-out check accepted the pin layout at 98.55% and 97.51% agreement. It still rejected screw-bag locations at 65.45% and 64.15%. An absent free-moving part has no unique expected location under this model.

Better bottle centers recovered more real defects at both seeds. The gains came with one additional false alarm. The remaining gap is substantial. On pushpins at seed 42 the disks hit 74 defects but covered only 214,069 of 2,078,659 annotated pixels. The spatial model needs a better estimate of the affected area. It also lacks a way to distinguish compatible and incompatible parts in occupied slots. The archive keeps the standalone results under `landmark_inventory_check`, the earlier spatial test under `circular_inventory_check` and the earlier bottle targets under `unrefined_inventory_check`.

## Learning the area affected by a missing or extra component

The shared landmark model hit 74 of 91 logical pushpin defects at seed 42, yet covered only 10.3% of the annotated pixels. The evaluation marks the compartment when an object is missing and the visible objects when several share a compartment. A fixed disk around a peak substantially underestimates both. Improving the confidence threshold alone would leave this error in place.

### Two color models from the same training points

CenterColor learns to distinguish colors sampled near the discovered landmarks from colors sampled uniformly across an image. Two copies use the same learning objective on different inputs.

1. The first copy sees the median of normal photographs. Moving parts largely disappear, leaving the surfaces that usually surround them. The fit searches for distinct connected regions that retain the locations observed for each landmark. It receives no grid dimensions, axes or compartment coordinates.
2. The second copy sees the original photographs. Its colors describe the moving parts. The fit tries six score levels between 0.65 and 0.90. It keeps a level only if normal foreground covers 1% to 50% of each region and the 95th percentile of relative area error is below 25% in every region. Among similarly stable levels it favors wider coverage.

The location and color networks train on good images. The normal validation set calibrates landmark strength and checks whether points have stable assignments. The learned score levels were 0.80 and 0.85 for seeds 42 and 7. Both runs discovered 15 regions. The standalone experiment highlights the whole region below half the typical foreground amount and the visible foreground above one and a half times that amount. These ratios and the stability tests are manual choices.

| Standalone pushpin detector | Seed | Logical Dice | Images with overlap | Good images flagged |
|---|---:|---:|---:|---:|
| Landmark disks | 42 | 18.17% | 74/91 | 3/138 |
| Learned regions and foreground | 42 | 92.62% | 78/91 | 0/138 |
| Landmark disks | 7 | 17.71% | 73/91 | 10/138 |
| Learned regions and foreground | 7 | 91.28% | 78/91 | 0/138 |

The same fit ran on all five products. Only pushpins passed the new tests. The four others retained their previous standalone landmark results, including the screw-bag abstention. The new comparison changes both the alarm and the region it highlights. Mean per-image logical Dice for pushpins was 77.80% and 75.56%. The method alone still missed 13 images at each seed.

### Full detector experiment

Directly applying the half-area rule also marked whole compartments when a broken pin remained. The integrated version treats a region as empty only below 15% of its normal foreground, the residual allowance used for synthetic removals in the existing occupancy model. A single large patch can be foreign material. If several distinct regions show surplus foreground, the model also highlights their visible components. A local damage detector and the earlier occupancy and boundary models remain active.

A fixed region from the training set lost pixels when the tray shifted. The final variant runs the learned background classifier on the current photograph and matches connected regions to the empty slots by overlap. It accepts a match above 70% intersection over union, otherwise retaining the training region. It expands the resulting mask by one pixel. This variant and the repeated surplus check were developed with feedback from benchmark errors.

| Full pushpin run | Seed | Logical | Mean logical | Combined | Structural |
|---|---:|---:|---:|---:|---:|
| Original composition | 42 | 92.18% | 86.39% | 92.06% | 85.12% |
| Fixed learned absence regions | 42 | 89.86% | 85.10% | 89.78% | 85.12% |
| Followed regions and repeated surplus | 42 | **94.72%** | **89.82%** | **94.57%** | 85.12% |
| Original composition | 7 | 92.85% | 87.40% | 92.73% | 85.19% |
| Fixed learned absence regions | 7 | 89.84% | 85.70% | 89.76% | 85.19% |
| Followed regions and repeated surplus | 7 | **93.68%** | **89.07%** | **93.54%** | 85.19% |

The strongest gains came from 13 logical images with repeated surplus alarms. On that subset, pooled Dice rose from 48.20% to 87.54% and from 59.52% to 85.20%. On the 47 images with absence alarms, following each image improved the fixed-region scores to 95.97% and 95.06%, still below the earlier 96.36%. These subsets were defined by the model's events. They are descriptive and carry no claim of independent validation.

At seed 42, 30 logical images improved, 30 regressed and 31 were unchanged. At seed 7, 19 improved, 41 regressed and 31 were unchanged. All 138 good maps and 81 structural maps were byte-identical to their respective baselines at each seed. The two full runs covered 310 test images each. Training and evaluating the final variant again at seed 42 reproduced the complete output directory byte for byte, including all score maps and the report. The new option remains experimental because the gains concentrate on repeated surpluses and the existing full detector still uses geometric assumptions. The main table remains the default pipeline. See `landmark_support_check`, `independent_absence` and `followed_support` in the archive.

## Learning inventories when positions are interchangeable

The earlier landmark check detected two moving points on screw bags but could not give a missing part a position. It abstained on all 137 logical defects. Assigning a fixed slot to each moving object would make ordinary movement look abnormal. The larger issue was coverage. The two points represented only one family of parts. A bag could contain both expected points and still have the wrong contents.

The experimental `--shared-inventory` mode uses one fitting procedure on every category. It learns landmarks and checks whether their spatial assignments are predictable. Reliable assignments use the existing location or support model. When the points move freely, the fit searches for another recurring population and learns the normal combination of types. This choice uses normal photographs alone. The mode has no access to the earlier screw-bag templates, gradient votes, product name, masks or supplied component coordinates. It isolates inventory reasoning and has no dedicated structural detector.

### Finding a second family and learning its composition

The proposed detector compares intensity statistics on concentric circles at different scales. This is a manually chosen preference for compact shapes. It tries both contrast directions and several penalties for uneven responses. It measures the gap between the last recurring peak and the strongest extra response across 24 training views. The score rewards stable larger groups. The rest of the training set must confirm the separation. On screw bags this produced four centers at a characteristic radius of 16.67 pixels on the 640-pixel image scale.

A convolutional network learns to predict these centers directly from grayscale images. During training it sees random crops and changes in brightness, reflections across the image axes and small covered patches. The target still contains the center when part of an object is hidden. CountNet then groups radial appearance profiles without seeing position, provisional rank or type names. It searches for a repeatable multiset of types. Both seeds recovered two instances of each of two types. The earlier point model independently provided the other two landmarks.

The check below permutes the same predicted type labels across bags, preserving their overall frequency. It measures how many normal validation images still have the inferred inventory. A strong result supports a relationship between instances. It does not by itself establish the semantic identity of the classes.

| Seed | Original grouping out of 60 | Mean across 100 shuffles | Largest shuffled result |
|---|---:|---:|---:|
| 42 | 59 | 22.43 | 34 |
| 7 | 60 | 22.69 | 31 |

### What can be localized when an object is absent?

A missing free-moving object has no observed center. The detector uses CenterColor on a median normal image to estimate the shared movement area. It chooses the connected region containing most of the discovered points and takes its convex hull. A second fit on individual photographs identifies visible material to exclude. A shortage highlights the remaining plausible area. For a surplus it highlights material near instances of the overrepresented type. The latter search admits at most one extra candidate.

Large shortage masks account for 6,659,400 of 6,974,841 annotated logical pixels in the earlier detector's 48 missing-instance cases. That explains why pooled Dice can be high while the model misses most individual logical defects. The following controlled comparison uses the version before the additional damage checks. Suppressing a type-shortage alarm leaves the total-count and extra-part logic in place.

| Seed | Without type-shortage alarms | With type-shortage alarms | Mean per logical image | Good masks flagged |
|---|---:|---:|---:|---:|
| 42 | 61.99% | 92.26% | 37.93% | 0/122 |
| 7 | 62.19% | 91.78% | 37.85% | 0/122 |

Both fits still triggered an inventory alarm on seven of 82 structurally damaged images. Training without the covered patches gave 92.26% and 90.78% logical Dice. The augmentation helped only one seed on this metric. The archive keeps the two controls and their overlap counts under `mobile_control`.

### Checking a possible shortage before covering the whole bag

A damaged screw head can suppress a point even when the shaft remains. The fit measures the area of local texture outside the compact objects and the enclosure edge. It selects the most stable measurement from normal validation views. A weak point must coincide with a loss of at least half the texture attributed to one typical instance. For compact parts the method also checks rotated views. For a change in type counts, it verifies the assignments under small center shifts. These safeguards use manually chosen tolerance rules. They were developed after inspecting benchmark errors.

An initial rotation check treated any weak fourth peak in a rotated image as evidence that the object remained present. This rejected too many true shortages. The revised check requires a response inside the learned movement region above the midpoint of the normal peak and distractor bounds. A type conflict must persist on at least 80% of nine small coordinate shifts, with adequate confidence.

At seed 42 the safeguards reduced whole-region alarms on structurally damaged bags from six to zero. At seed 7 they reduced them from six to one. Structural image 074 still triggered a 138,244-pixel shortage mask at seed 7. Both runs also flagged a small region on structural image 072. Neither run flagged any of the 122 good test bags. Both detected 12 missing compact parts, 12 losses from the original point family, 12 surpluses and 22 type shortages. Their missed type cases differed. The stricter checks reduced logical Dice relative to the unchecked variant while improving combined Dice.

### One inventory procedure across the five products

The table uses the maps from `--shared-inventory --no-paired-profiles` and the independent pixel recount in `normal_parts.report`. Each category was fitted separately. The same source and options selected the route without a category identifier. Structural Dice here measures incidental overlap from inventory alarms. It is included to expose the limits of this experiment.

| Product | Seed | Route | Logical Dice | Logical images hit | Mean logical | Combined | Structural |
|---|---:|---|---:|---:|---:|---:|---:|
| Juice bottle | 42 | Landmarks | 33.43% | 48/142 | 26.23% | 29.79% | 0.00% |
| Breakfast box | 42 | Landmarks | 20.26% | 20/83 | 13.09% | 16.42% | 3.35% |
| Screw bag | 42 | Free movement | 90.37% | 58/137 | 36.58% | 89.39% | <0.01% |
| Screw bag | 7 | Free movement | 90.80% | 58/137 | 37.17% | 88.91% | <0.01% |
| Pushpins | 42 | Learned regions | 92.62% | 78/91 | 77.80% | 91.40% | 28.33% |
| Splicing connectors | 42 | Landmarks | 24.76% | 27/108 | 11.32% | 24.93% | 27.44% |

Repeating screw-bag training and evaluation at seed 42 reproduced all 343 output files byte for byte, including the 341 test maps and the report.

The shared inventory experiment clears the logical target on two products. It still misses many individual defects, especially length conflicts with a normal object count. The earlier hybrid detector remains the full benchmark. The archive stores this experiment separately under `shared_inventory`. The current method still includes hand-designed projection families, a convex enclosure assumption, confidence cutoffs and rules for choosing a mask. No blind evaluation has established generalization.

### Learning the difference between two moving parts

The count checks missed 79 of 137 logical defects at each seed. In many missed images both landmarks were present. Two parts of the same length can satisfy that count even when a normal bag requires one of each length. These masks cover relatively few pixels, so the high pooled score concealed the error.

The new check uses the two mobile landmarks as origins. It samples rays around each origin, chooses a direction with sustained brightness and texture, and rotates the local image into that frame. CountNet sees a one-dimensional brightness profile per part. It learns which assignments produce a consistent inventory across normal images. No length labels, endpoint coordinates or reference screw templates enter the fit.

For high-confidence normal pairs, the system compares the median aligned images of the two learned classes. Both seeds recovered the same contrast box in the sampled grid, starting at column 53 and row 15 with width 30 and height 18. When the two confident classes agree, either part could be the wrong one. The detector projects that contrast box onto both candidates. Earlier shortage and surplus alarms take precedence.

| Seed | Complementary training pairs | Complementary validation pairs | Expected with independent draws |
|---|---:|---:|---:|
| 42 | 356/360 | 55/60 | 49.65% |
| 7 | 358/360 | 56/60 | 49.78% |

For independent draws, a class with observed frequency p gives probability 2p(1 − p) of drawing different classes. In a separate control, randomly re-pairing the cached training profiles before fitting CountNet caused both seeds to reject the grouping. The learned relationship depends on which observations occur together.

| Seed | Paired check | Logical overlap | Mean logical Dice | Pooled logical Dice | Combined Dice | Structural Dice | Good images flagged |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Off | 58/137 | 36.58% | 90.37% | 89.39% | <0.01% | 0/122 |
| 42 | On | 96/137 | 54.34% | 90.70% | 89.68% | 1.28% | 1/122 |
| 7 | Off | 58/137 | 37.17% | 90.80% | 88.91% | <0.01% | 0/122 |
| 7 | On | 94/137 | 54.88% | 91.12% | 89.22% | 0.70% | 1/122 |

A fresh seed 42 fit reproduced all 341 maps byte for byte and all original report fields. Disabling only the new check reproduced the complete earlier seed 42 output directory. The independent recount found 39 new logical alarms per seed. Of these, 38 and 36 overlapped the annotation. All maps without a new alarm were byte-identical to their prior versions. Both seeds flagged good image 067. The additional alarms on structurally damaged images overlapped only one structural annotation per seed.

This experiment improves individual logical localization. It still assumes two freely moving landmarks, a directional bright texture, a fixed sampling range relative to the landmark radius and a rectangular contrast region. Some defects change only a fraction of that region. A pair with different classes can still have an abnormal length. The other four products used fixed landmarks and bypass this check. The benchmark remains retrospective. Results are archived under `screw_bag.paired_profiles`, with the previous baseline under `screw_bag.shared_inventory`.

### From landmark motion to component boundaries

The shared inventory model could locate two recurring landmarks on bottles. It still returned an empty mask for every logical test image from 120 through 141. Those images alone contain 1,050,306 annotated pixels. A count of two cannot distinguish a compatible fruit and liquid from an incompatible pair. The detector also needs the extent of each component to keep information from the surrounding liquid out of the local comparison.

The `--shared-components` experiment keeps the previous inventory machinery and adds a way to learn those extents. It uses only normal images for fitting and calibration. For stable landmarks without a learned cell layout, it looks for distinct appearance groups and checks that the landmarks sit on a reproducible foreground after image registration.

For each landmark, the system measures pixel variation within each appearance group. It then translates each normal image to put the neural landmark at its median position. A region whose appearance becomes more consistent after this translation is likely to move with the landmark. The algorithm takes the connected region around the landmark where variation falls, checks the size and stability of that region and fits a local appearance model. It reuses ContextNet, PixelNet and the existing relative motion and scoring procedures. This path does not require optical flow or MotionSlots.

The bottle fit recovered three appearance groups. The following table gives the two boxes as x, y, width and height in the registered image. The names are human interpretations.

| Seed | Upper label | Lower label | Regions after shuffling |
|---|---|---|---:|
| 42 | 104, 280, 117, 140 | 98, 473, 124, 83 | 0/2 |
| 7 | 105, 281, 116, 138 | 104, 472, 115, 84 | 0/2 |

The control randomly reassigned the observed landmark positions among training images within each appearance group. This preserved the distribution of positions and product variants. All four shuffled attempts failed to recover a region. This supports the role of image-specific movement in discovering the boundaries.

| Bottle experiment | Logical Dice | Logical images hit | Mean logical Dice | Combined Dice | Structural Dice | Structural images hit |
|---|---:|---:|---:|---:|---:|---:|
| Landmark inventory, 42 | 33.43% | 48/142 | 26.23% | 29.79% | 0.00% | 0/94 |
| Learned boundaries, relationship checks off, 42 | 71.49% | 124/142 | 66.97% | 73.15% | 82.18% | 86/94 |
| Learned boundaries, 42 | 88.66% | 136/142 | 85.07% | 87.80% | 82.40% | 86/94 |
| Learned boundaries, 7 | 88.01% | 141/142 | 86.85% | 87.47% | 83.93% | 93/94 |

Turning on the context and relative-motion checks together added 17.17 percentage points of logical Dice at seed 42. The larger gain over landmark inventory also includes template matching and surface scoring. Both seeds overlapped all 22 previously missed masks from 120 through 141. At least one pixel was flagged on 5 of 94 good images at seed 42 and 6 of 94 at seed 7.

Structural Dice remained below 85%. Both seeds interpreted damage on structural image 048 as a relationship conflict, causing about 20,000 incorrectly classified pixels in each run. Seed 42 missed eight structural masks including six consecutive examples from 038 through 043. Seed 7 missed one. The earlier motion-slot hybrid remains stronger on this benchmark.

The same invocation was evaluated on all five categories at seed 42. The independent audit reloaded all 1,568 maps. For the other four products the maps were byte-identical to their prior shared inventory runs with the paired check enabled.

| Product | Logical Dice | Combined Dice | Structural Dice |
|---|---:|---:|---:|
| Juice bottle | 88.66% | 87.80% | 82.40% |
| Breakfast box | 20.26% | 16.42% | 3.35% |
| Screw bag | 90.70% | 89.68% | 1.28% |
| Pushpins | 92.62% | 91.40% | 28.33% |
| Splicing connectors | 24.76% | 24.93% | 27.44% |

Results are stored under `shared_components`. Three categories meet the logical and combined targets. None meets the structural target in this experiment. Only the bottle fit enabled a dedicated structural model. The selection criteria, motion thresholds and scoring rules still involve manual design. All results are retrospective.

One remaining limitation is that individual anchor positions do not express the spacing constraint between them. Fourteen full-image annotations account for 2,308,693 of 3,897,584 missed logical pixels on connectors. Twelve of these images have a detected separation of about 120 to 161 pixels at seed 42. The smallest training separation was about 293 pixels. A spacing model needs to distinguish an actual change in scale from a weak, missing or incorrectly detected landmark. The annotation convention also makes a full-image alarm unusually valuable for pooled Dice, so local defects need a separate check.

### Learning the relationship between two ends and the material between them

A detector that checks each landmark separately can miss a relationship violation even when both detections are accurate. On connectors, two ends can have incompatible sizes, the middle can disagree with both ends, or the two attachment positions can disagree.

The shared component fit now tests this relationship when it has two stable landmarks and the earlier registration model does not apply. It sets a common coordinate frame from the normal centers. It groups normal images by appearance, learns colors concentrated around the landmarks and separately learns which colors between them predict the group. A small neural classifier, ViewNet, learns to predict the group from the height and area of each end independently. The 360 good training images yielded three groups of 120. The median heights of the detected colored regions were 61, 90 and 149 pixels. Both ends and the middle predicted the same group in all 60 validation images at both seeds.

The normal observations determine a lower spacing limit, a typical amount of connecting material and the expected relationship between the two attachment positions. A regression estimates how the shapes of the ends affect that relationship. The fit retains the correction only when it reduces validation error. An absent pair or an unusually contracted pair generates an image-wide alarm under the existing benchmark convention. A single missing landmark falls back to local inventory checks.

For inconsistent appearances the detector marks the middle material and the differences between possible endpoint sizes. For missing material or an abnormal attachment it marks the region between the ends. For surplus material it marks the observed material. These are manually designed localization rules. A normal-only fit determines which colors, classes, sizes and positions they operate on.

The first version missed all twelve small interruptions. The amount of visible material could remain nearly unchanged when two segments stopped meeting. ContinuityNet learns to recognize gaps and abrupt steps in a one-dimensional sequence of cross-sections. Its synthetic training examples remove material or shift part of a normal profile. Calibration uses the strongest response on intact normal profiles. No real defect masks enter training.

| Connector experiment | Logical Dice | Mean logical Dice | Logical images hit | Combined Dice | Structural Dice | Good images flagged |
|---|---:|---:|---:|---:|---:|---:|
| Individual landmarks, seed 42 | 24.76% | 11.32% | 27/108 | 24.93% | 27.44% | 0/119 |
| Joint views, seed 42 | 88.39% | 63.76% | 92/108 | 83.98% | 24.61% | 3/119 |
| Joint views, seed 7 | 88.40% | 63.41% | 91/108 | 84.51% | 29.33% | 3/119 |
| With ContinuityNet, seed 42 | 88.42% | 69.63% | 100/108 | 84.18% | 25.53% | 3/119 |
| With ContinuityNet, seed 7 | 88.41% | 67.47% | 99/108 | 84.52% | 29.55% | 3/119 |

The audit reloaded each saved map and checked pixel counts. For a second comparison, it excluded all 14 logical annotations that fill the entire image and retained all 119 good images, including false positives. A hit means at least one predicted pixel overlapped the annotation.

| Connector experiment | Local logical Dice | Local logical images hit | Full-image logical Dice |
|---|---:|---:|---:|
| Individual landmarks, seed 42 | 10.25% | 13/94 | 32.61% |
| Joint views, seed 42 | 67.09% | 78/94 | 100% |
| Joint views, seed 7 | 66.74% | 77/94 | 100% |
| With ContinuityNet, seed 42 | 67.22% | 86/94 | 100% |
| With ContinuityNet, seed 7 | 66.79% | 85/94 | 100% |

Both seeds recovered eight of the twelve small logical interruptions without additional alarms on good images. The repeated seed 42 run reproduced all 312 maps and the report byte for byte. The full-image convention has a substantial effect on the pooled result. At seed 42 structural Dice fell by 1.91 percentage points from the individual landmark baseline even though more structural images had some overlap. Many physical defects still trigger broad relationship masks. At seed 42, missing material and relative position alarms accounted for 233,437 of the 311,368 false-positive pixels on structurally defective images. The interruption network accounted for 1,086. The current model needs a way to separate physical damage from a genuine configuration change.

The archive preserves the earlier five-product run under `shared_components` and stores these comparisons under `splicing_connectors.joint_views`. The updated route was evaluated on connectors at both seeds. The earlier table describes the previous revision. The benchmark remains retrospective.

### Finding material that the landmarks missed

The point detector found three fruit centers in normal breakfast boxes. All three are in one compartment. A change to the cereal or dried fruit can leave every point intact. This is why improving the point matching alone would leave a large part of the box unchecked.

The new step looks for material missed by the point detector. It uses variation across normal images as a source of training examples. At each position it measures how much the color channels vary from one image to the next. It smooths this field and separates high and low variation with Otsu's method. CenterColor learns which colors are more common in the variable locations than at randomly selected pixels. The model then estimates how often each location contains these colors.

The fit keeps large connected regions if they cover the known landmarks, explain additional areas and recur on separate normal training images. The minimum region size comes from the estimated landmark radius. No product name, compartment count or boundary coordinates are supplied. The detector reuses SpatialNet and the existing material, nested inventory and surface models inside the learned regions. Saturation is still used in material statistics and in the nested object proposals. The earlier saturation threshold no longer defines the compartment boundaries in this route.

Of the 351 normal training images, 71 supplied the variation field and the color samples. The next 70 interleaved photographs checked occupancy. The remaining training set was available to the downstream learners. The 62 validation images were reserved for normal calibration.

| Seed | Region | Landmarks inside | Area in pixels | Area retained on held-out training images |
|---|---|---:|---:|---:|
| 42 | Fruit | 3 | 84,406 | 99.19% |
| 42 | Cereal and dried fruit | 0 | 118,072 | 99.79% |
| 7 | Fruit | 3 | 82,515 | 98.92% |
| 7 | Cereal and dried fruit | 0 | 116,827 | 99.71% |

Retention measures the fraction of the learned region also covered by the independently estimated occupancy mask. It does not measure overlap with a human annotation. As a control, I replaced the variable training locations with the same number of randomly chosen locations. At seed 42 the result fragmented the fruit region and missed one landmark. At seed 7 it produced one large connected region. Neither passed the selection checks.

| Breakfast-box fit | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Landmarks alone, 42 | 20.26% | 16.42% | 3.35% | 13.09% | 2.51% | 63/83 | 87/90 |
| Earlier hybrid, 42 | 87.43% | 87.65% | 87.93% | 82.14% | 53.62% | 1/83 | 20/90 |
| Variable regions, 42 | 87.22% | 87.36% | 87.52% | 81.71% | 49.65% | 1/83 | 25/90 |
| Variable regions, 7 | 86.82% | 87.07% | 87.29% | 82.34% | 47.48% | 0/83 | 30/90 |

The learned regions flagged 6 of 102 good breakfast boxes at seed 42 and 14 of 102 at seed 7. Both runs passed all three pooled targets. The earlier hybrid used saturation to draw regions. The variable-region model reuses its downstream detectors, so the change from landmarks alone measures the contribution of the full material analysis. The direct comparison with the hybrid isolates the change in region proposals. The results are archived under `shared_variable_regions`.

### Separating unfamiliar color from absence

The connector model checked for the colors it had seen between each pair of normal landmarks. A wire with an unfamiliar color could produce the same empty color mask as an absent wire. Six damaged examples generated 126,490 false-positive pixels at seed 42 because the detector highlighted the entire region where the material could have appeared.

ShapeSupport learns a second mask from grayscale images. During training, the middle color model supplies provisional masks on good examples. The network sees random changes in intensity within the visible material. A separate set of normal validation images determines how much of the space between landmarks the predicted shape should span. If the color evidence disappears but the shape persists, the system marks the visible shape. Otherwise it keeps the missing-material alarm.

| Seed | Structural Dice before | Structural Dice after | Mean structural after | Combined after | False-positive pixels on the six examples before | After |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 25.53% | 30.78% | 17.99% | 85.29% | 126,490 | 444 |
| 7 | 29.55% | 35.82% | 19.00% | 85.66% | 127,433 | 513 |

Disabling only ShapeSupport reproduced the prior seed 42 output directory byte for byte. Only six of the 312 maps changed at either seed, all structural images 067–072. The smaller masks also lost some true pixels. At seed 42 the overlap fell from 14,817 to 13,833 of 19,937 annotated pixels across those six examples. Seed 7 went from 14,943 to 13,926. The twelve genuinely missing middle sections, all other logical cases and all good images retained byte-identical predictions. Both seeds still miss most individual structural defects. The archive stores this comparison under `splicing_connectors.grayscale_support`.


## Learning where paired parts attach

The connector detector recognized 21 incompatible combinations at seed 42, yet their mean Dice was only 58.16%. It placed half the change above each component and half below. For example, when a wire enters the first row of both a short and a tall component, the extra rows are all below the wire. Centering the change marks intact material and misses part of the actual difference.

The endpoint network estimates each component's outline and pose. Aligned normal color profiles revealed families with two, three and five subdivisions. The model now encodes the attachment within each family and learns to predict the opposite attachment in both directions using the same neural compatibility model as the appearance check. Training used 360 normal images. The predictions agreed on 59 of 60 normal validation pairs at seed 42 and all 60 at seed 7.

For different endpoint families, the detector compares the numbers of rows on each side of the observed attachment with the partner prediction. When only the middle appearance disagrees, several placements can be equally plausible. The detector marks the union of the smallest changes consistent with that appearance. These repair rules and the assumption of equally spaced rows remain hand-designed. The refinement runs only in the common horizontal image frame. Unsupported layouts and missing observations retain the earlier mask.

| Seed | Mean Dice on 21 mismatches, before → after | Mean logical Dice, all 108 | Pooled logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| 42 | 58.16% → 87.35% | 72.02% → 77.70% | 89.41% → 92.12% | 89.25% → 91.81% |
| 7 | 57.73% → 87.59% | 70.31% → 76.11% | 89.42% → 92.21% | 89.26% → 91.91% |

Both full fits used the shared procedure. At each seed all 21 changed masks improved and the other 291 encoded maps matched the archived `link_surface` run byte for byte. An independent count compared each changed prediction with the union of its annotations and checked pooled and per-image Dice across all 312 images. The archive records the new runs under `attachment_layout`. Setting `model.joint.layout = None` after fitting disables this refinement for a controlled comparison. The other four products retain their previously audited results. The mismatch examples informed development, so this measures improvement on the development benchmark. The number of complete misses stayed the same.

## Learning where a missing or misplaced link could go

The earlier detector used the entire height of both ends to mark a missing wire or a position conflict. If only two rows of a five-row component explain the disagreement, that mask includes three unrelated rows. It also stops short of the attachment points. At seed 42 the 25 misplaced wires averaged 75.02% Dice, compared with 82.81% for the 12 missing wires.

The new model observes how far normal wire pixels stray from the straight line between occupied rows. It divides the gap into 32 intervals and estimates the 99th percentile of the absolute deviation in each interval after filtering distant color matches. The resulting region is wider near the middle, where a wire has more freedom to bend. For a missing wire the detector considers all mutually predicted row pairs. For a misplaced wire it retains the normal pairs that preserve either observed attachment. If the learned relationship cannot explain both attachments, it keeps the original prediction.

Each row also provides an automatic training example. The observed wire identifies the occupied row. The others supply empty examples. A single color classifier shared across all positions failed to find a reliable region. Fitting a separate logistic classifier at each aligned pixel lets the same color have different meanings in different places. The largest connected area with a strong difference in predictions on normal validation images supplies the contact mask.

| Seed | Event | Images changed | Original mean Dice | Learned paths only | With contact area | Improved over original |
|---|---|---:|---:|---:|---:|---:|
| 42 | Missing | 12 | 82.81% | 91.89% | 91.83% | 12 |
| 42 | Misplaced | 25 | 75.02% | 88.21% | 89.11% | 23 |
| 7 | Missing | 12 | 82.77% | 92.12% | 92.04% | 12 |
| 7 | Misplaced | 24 | 74.65% | 88.52% | 89.47% | 23 |

Each seed used 360 normal training images and 60 normal validation images. Both path-only fits were repeated at the same seed and reproduced their output maps and metrics. The contact ablation in the final fits matched the independent path-only pixel counts. For each of the 312 test images per seed we compared the encoded output with archived maps or their hashes and recounted changed masks against the union of annotations. The estimates for other products come from the earlier audits. Structural masks, clean-image predictions and complete miss counts stayed unchanged.

The archive stores these runs under `attachment_path`. After fitting, set `model.joint.layout.path.window = None` to remove only contact localization or `model.joint.layout.path = None` to restore the earlier masks. The procedure still assumes a pair of components with ordered subdivisions and a shared horizontal frame. The interval count, percentile and rules for combining candidate paths are manually chosen. These comparisons used benchmark feedback and do not establish blind generalization.

## Learning localized damage on paired components

At seed 42, 25 of the 26 missed structural defects on connectors produced no alert. Checking color across a whole subdivision allowed a small chip or a local crack to disappear in the average. A second problem emerged in the first trial. An object touching a component could enlarge the detected outline and misalign much of the patch with its expected appearance.

The new check uses the endpoint segmenter's oriented boxes and learned height groups. Each group supplies a mean view from normal training images. When a box differs too much from its typical dimensions, the detector searches for the best translation of a normal-sized view by normalized correlation. The patch includes a margin around the component. Both ends are oriented in the same direction.

SurfaceNet receives six channels, three for the observed view and three for the reference. Training creates local displacements, brightness changes and color changes. The target weights each edited pixel by the visible difference, so shifting a uniform area onto itself carries no penalty. Width calibration uses normal training and validation images. The network trains for 700 steps on normal training views with synthetic edits. The alert threshold is the larger of 2.7 and the 99.9th percentile of peak neighborhood scores on the unedited normal views. Connected pixels above 1.5 surrounding a strong prediction form the mask. Only images without an earlier alert are eligible.

| Seed | Model | Structural Dice | Mean per structural defect image | Structural misses | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Earlier detector | 86.44% | 52.31% | 26/85 | 94.51% |
| 42 | Constant reference channels | 86.73% | 55.23% | 20/85 | 94.52% |
| 42 | Learned reference | 87.20% | 58.50% | 18/85 | 94.55% |
| 7 | Earlier detector | 86.52% | 53.36% | 25/85 | 94.66% |
| 7 | Constant reference channels | 86.71% | 55.63% | 21/85 | 94.67% |
| 7 | Learned reference | 87.22% | 59.56% | 15/85 | 94.69% |

The archive records these results under `component_damage`. To reproduce the earlier detector, add `--no-component-damage` to the shared command. The constant-reference control retained registration and replaced channels 3 through 5 of every six-channel sample with 128 during training, calibration and prediction. It isolates the information supplied to the network by the reference after alignment.

Both end-to-end fits evaluated 312 connector images. A separate fit using cached component poses reproduced the changed image sets and all changed pixel counts. Eight previously missed images gained overlap at seed 42 and ten at seed 7. Every other prediction matched the earlier encoded map or its recorded hash. No clean or logical mask changed. A hit can still cover only part of a damaged region. In particular, at seed 7 the detector found just 221 of 1,390 annotated pixels for structural image 051.

This improvement uses the existing paired-component representation. It still depends on reliable poses, hand-selected synthetic edits, thresholds and the priority given to earlier alerts. Reviewing benchmark failures informed development. Transfer to unseen products remains unverified.

## Learning what changes in the spaces between objects

The earlier breakfast-box model missed 24 of 90 structural defects at seed 42. A six-channel trial transferred the connector network to normalized views of the discovered objects, using a mean view for each appearance class. It recovered no extra defects at either seed. Three of the largest missed masks covered 29,821 pixels in total. The affected surfaces were visible between the objects, outside the area inspected by the object crops.

The new check runs only after earlier checks are silent. It receives a region containing a learned inventory. It estimates the brightness split among low-saturation pixels with Otsu's method to exclude dark shadows. An edge response measures the difference between two smoothing scales at least eight pixels inside the visible surface. A 23-pixel square average must exceed the combined training and validation maximum by 10%.

SurfaceNet now also supports three output classes. Training uses normal crops with simulated shaded ellipses and larger partially transparent rectangles. The inputs describe brightness, distance to a visible boundary and local intensity differences. The network distinguishes background, compact damage and extended damage. Compact predictions grow only through connected neural responses touching a strong edge. For extended predictions, the model can mark an exposed region where objects usually appear, even if only a short section of the boundary is visible.

| Seed | Method | Structural Dice | Mean per structural defect image | Structural misses | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Earlier model | 87.53% | 50.39% | 24/90 | 87.36% |
| 42 | Always extend | 87.89% | 53.03% | 20/90 | 87.45% |
| 42 | Neural segmentation | 88.11% | 53.67% | 20/90 | 87.50% |
| 7 | Earlier model | 87.30% | 48.27% | 29/90 | 87.07% |
| 7 | Always extend | 87.67% | 50.92% | 25/90 | 87.16% |
| 7 | Neural segmentation | 87.88% | 51.56% | 25/90 | 87.22% |

Each full fit evaluated 275 images. The additional check changed four structural masks at each seed, all previously missed. The remaining 271 encoded predictions were identical to the earlier run. A separate fit reproduced the changed pixel counts. The control gave every exposed pixel a probability of one for extended damage, retaining the same edge test and spatial support. Both methods recovered the same four defects. The network changed only structural image 019. At seed 42 it reduced the prediction from 8,908 to 1,468 pixels for a 1,466-pixel annotation, raising Dice from 24.39% to 82.48%. The other three recoveries came from identifying unusual edges on exposed surfaces.

The archive stores this result under `gap_surface`. Use `--no-gap-surface` with `--shared-components` for the previous model. The region selection, synthetic edits, response thresholds and mask growth still rely on manual design. The four examples informed development. Their scores alone cannot establish generalization.


### Testing the compact mask on new shapes

Run `python -m normal_parts.gap_surface_check "$root" --seed 42` and repeat with seed 7. The check fits the landmark inventory using alternating normal validation images for calibration. It uses the other 31 for evaluation, adding one small shaded rotated rectangle to each image with sufficient space. Compact training examples were elliptical. The second candidate region had no room for an insert and supplies no evidence about compact masks.

The first version sometimes discarded strong edge evidence when the neural mask was empty. The revised detector keeps connected visible pixels above 75% of the normal limit if they touch a peak above 110% of that limit. The benchmark runs preceded this change. A separate replay of all eligible breakfast-box images reproduced the same changed counts with this fallback enabled.

| Seed | Method | Inserts with overlap | Mean Dice over all inserts | Clean alerts for final check |
|---|---|---:|---:|---:|
| 42 | Always extend | 25/31 | 5.57% | — |
| 42 | Network only | 4/31 | 10.57% | — |
| 42 | Network with local fallback | 31/31 | 49.33% | 0/31 |
| 7 | Always extend | 26/31 | 5.29% | — |
| 7 | Network only | 17/31 | 16.53% | — |
| 7 | Network with local fallback | 26/31 | 29.22% | 0/31 |

This diagnostic informed the fallback design. It measures the gap check alone. Real defects and new products still require independent evaluation.

## Predicting a missing component from its visible partner

Twelve logical connector images triggered the position or count alarm with only one detected end. The previous fallback drew circles around likely missing centers. That discarded two clues about the missing part's outline. The visible wire shows where the missing end would attach, and both ends of a normal pair tend to have similar heights.

For each normal pair, `MaskedGeometry` hides one end and trains `ContextNet` to predict its width, height and signed attachment offset from the visible end. A shuffled training comparison and a separate normal validation check select which predictions to trust. Width stays at its learned mean. At seed 42, validation height errors fell from 38.77 and 38.32 pixels to 2.46 and 1.97 pixels for the two ends.

When the existing alarm fires and one end remains visible, the detector follows the longest connected span of wire color across the learned divider. It places the predicted rectangle using the wire tip and the contact region learned from normal pairs. The wire tracing, rectangular shape, contact assumption and decision to use this fallback remain hand-designed. The change cannot raise a new alarm.

### Separating the effects of wire location and learned geometry

The middle column of predictions uses the same wire tip with average dimensions and offsets. Values are mean per-image Dice on the 12 changed logical images.

| Seed | Previous circles | Wire tip and averages | Wire tip and predicted geometry |
|---|---:|---:|---:|
| 42 | 60.42% | 72.37% | 88.74% |
| 7 | 63.49% | 72.65% | 88.65% |

At each seed, 11 of 12 improved over each control. Image `logical_anomalies/038` fell from 81.64% to 79.49% at seed 42 and 80.72% at seed 7. A fresh evaluation of all 312 connector images at each seed left the other 300 maps unchanged, including every normal and structural image. An independent pixel recount checked the changed masks. The number of completely missed defects stayed the same.

For the previous fallback, add `--no-partner-completion` to the shared run. For the wire-only comparison, call `normal_parts.partner_completion.recover(layout, surface, image, conditional=False)` on the same eligible images. The results archive stores the comparisons under `splicing_connectors.partner_completion`.

### Can the same network predict positions across products?

Run `python -m normal_parts.geometry_check "$root" --seed 42` for each product directory and repeat with seed 7. This separate diagnostic hides one discovered landmark at a time and predicts its center from the other centers. The reference predicts the average training position. The shuffled control mixes visible positions across photographs while keeping the original target. The table reports root mean squared distance in pixels on complete normal test photographs. Lower is better.

| Product | Seed | Mean position | Network | Shuffled context |
|---|---:|---:|---:|---:|
| Juice bottle | 42 | 14.71 | 9.91 | 18.96 |
| Juice bottle | 7 | 15.04 | 10.54 | 18.67 |
| Breakfast box | 42 | 28.64 | 14.59 | 41.17 |
| Breakfast box | 7 | 29.00 | 15.16 | 37.31 |
| Splicing connectors | 42 | 26.80 | 24.26 | 28.83 |
| Splicing connectors | 7 | 26.55 | 25.37 | 28.44 |
| Screw bag | Both | — | Abstained | — |
| Pushpins | Both | — | Abstained | — |

Each landmark independently chooses its nearest learned position. Collisions make assignments ambiguous. The check requires unique assignments in at least 90% of both training and validation photographs. Only 181/360 and 180/360 screw-bag training images passed at seeds 42 and 7 respectively. For pushpins the counts were 299/372 and 276/372. Both products therefore remain unresolved by this method.

The targets are detector-generated coordinates. Predicting them provides evidence of spatial dependence, but does not establish semantic identity or improve localization by itself. Only the connector detector uses the new geometry predictions for masks. The remaining four categories retain their earlier audited results. See `masked_landmark_check` for each product in the results archive.

## Shared component results at seed 42

The same `--shared-components` command fits one model per product from normal examples. The table combines the archived `moving_frame` evaluation for bottles and `gap_surface` for boxes with `partner_completion` for connectors, `type_completion` for screw bags and `zone_reach` for pushpins. The five original runs covered 1,568 maps. The subsequent audits recounted 312 connector maps and 341 screw-bag maps per run. The repeated-zone audit recounts 310 pushpin maps per run. The earlier edge check was evaluated on all five categories and changed only one breakfast-box image per seed.

| Product | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 88.81% | 88.53% | 86.63% | 87.71% | 73.30% | 1/142 | 0/94 |
| Breakfast box | 87.22% | 87.50% | 88.11% | 81.71% | 53.67% | 1/83 | 20/90 |
| Screw bag | 93.98% | 93.81% | 85.03% | 88.28% | 74.51% | 3/137 | 8/82 |
| Pushpins | 93.26% | 93.13% | 85.15% | 90.91% | 82.09% | 0/91 | 0/81 |
| Splicing connectors | 95.95% | 95.48% | 87.20% | 85.11% | 58.50% | 3/108 | 18/85 |

The saved-map audit counted 1,568 images. All 15 pooled targets passed at seed 42. Screw bags and pushpins cleared the structural threshold by only 0.034 and 0.148 percentage points respectively. Splicing connectors and breakfast boxes accounted for 38 of the 46 structural misses.

A second audit recounted the same 1,568 images at seed 7. All 15 pooled targets also passed at seed 7. The smallest margin was 0.022 percentage points for pushpin structural Dice.

| Product | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 88.01% | 87.84% | 86.55% | 86.84% | 73.21% | 1/142 | 1/94 |
| Breakfast box | 86.82% | 87.22% | 87.88% | 82.34% | 51.56% | 0/83 | 25/90 |
| Screw bag | 94.34% | 94.16% | 85.06% | 84.75% | 74.19% | 7/137 | 8/82 |
| Pushpins | 92.34% | 92.23% | 85.02% | 88.31% | 82.56% | 2/91 | 0/81 |
| Splicing connectors | 95.89% | 95.43% | 87.22% | 83.23% | 59.56% | 4/108 | 15/85 |

A zero-overlap count records complete misses. Even a single correctly localized pixel is sufficient to avoid that count. The shared procedure still chooses among manually designed checks. Benchmark feedback informed development, so these results cannot establish blind generalization or fully learned composition.

## Learning structural damage around moving parts

The screw-bag inventory model missed 80 of 82 damaged images at seed 42. A broken component can still have the expected identity and count. The model needed to inspect the component itself and the surrounding scene even when the inventory was correct. Grouping the annotated pixels by the earlier hybrid detector’s first alarm helped prioritize this change. Boundary intrusions, unexplained texture and unusual scale accounted for 31,931, 28,092 and 26,892 pixels respectively. These groups describe what the old detector reported. They are imperfect proxies for defect types.

The new branch uses the compact centers that the mobile inventory network finds in the 360 normal training photographs. It leaves out the spare candidate when making training crops.

- A scene network sees half-resolution color images and a grayscale reference made from normal images. It learns to outline rescaled, rotated copies of normal parts and patches with changed color or texture.
- A local network sees 64 × 64 crops centered on individual components. Training examples erase part of a component or cover its center. The model learns to mark the pixels affected by the edit. At inference, it places the predicted mask back at the detected center.
- The 60 normal validation images set limits for the strongest scene and local responses. Conventional checks still handle unusual colors, intrusions across the enclosure boundary and bright material blocking a normally dark center. The statistical control retains these checks and turns off both damage networks at inference.

A blocked center could make a damaged part look missing. In one seed-7 case the inventory model marked 138,244 pixels for a 471-pixel defect. Checking the spare center proposal reduced that prediction to 441 pixels, with 245 correct. The first version also replaced a correct type shortage with a tiny mask in a logical example. When the inventory model confidently counts all the parts and detects a wrong mix of types, that finding now takes precedence over a bright spare proposal.

| Screw-bag model | Logical | Combined | Structural | Mean structural | Structural misses |
|---|---:|---:|---:|---:|---:|
| Inventory only, seed 42 | 90.70% | 89.68% | 1.28% | 0.65% | 80/82 |
| Statistical checks added, seed 42 | 90.68% | 89.95% | 41.53% | 32.28% | 47/82 |
| Both networks enabled, seed 42 | 90.63% | 90.03% | 55.70% | 42.81% | 35/82 |
| Inventory only, seed 7 | 91.12% | 89.22% | 0.70% | 0.66% | 80/82 |
| Both networks enabled, seed 7 | 90.99% | 90.31% | 52.13% | 42.05% | 35/82 |

Two repeats at seed 42 reproduced all 341 maps and the report byte for byte. The independent audit reloaded the maps for both seeds and the statistical control. The results are archived under `screw_bag.mobile_surface` in `normal_parts_composition_results.json`.

Enabling the networks added 14.17 percentage points of structural Dice over the statistical control at seed 42. The scene network overlapped three structural defects and the local network overlapped ten. On the 122 normal test images the full detector raised one false alarm at seed 42 and five at seed 7. Both seeds remain below the 85% structural target.

The remaining errors point to a specific gap. At seed 42 the detector missed all ten images that the earlier hybrid system grouped under unexplained texture and all three grouped under novel apertures. Together they account for 42,407 missed defect pixels. A useful next experiment would train a network to predict the region occupied by each expected object and measure the unexplained foreground outside those regions. Synthetic edits, brightness cutoffs, enclosure fitting and alarm priority still incorporate human assumptions. No real defect masks entered training or calibration, but test failures guided these design decisions.

## Inspecting parts inside repeated zones

The occupancy detector could identify a missing or extra part, yet a stain or a bent end often preserved the amount of visible foreground. On pushpins it missed 65 of 81 structural cases at seed 42. Two broken components also triggered masks of 11,396 and 11,196 pixels. The corresponding annotated defects occupied only 466 and 473 pixels. These large false positives made it important to distinguish an empty zone from one containing a fragment.

The added surface network works on the zones learned from normal landmarks. It resizes a square view of each zone to 112 × 112 pixels and estimates the background from the temporal median. The largest connected change in each view supplies a candidate part. The training procedure uses uncut candidates near the typical area to generate examples. It erases one end along the principal axis, recolors some or all of a part, or inserts a textured patch. Each edit supplies a pixel mask. Clean views sampled without the area and edge filters provide negative examples, including parts touching the edge. Restricting clean examples to isolated components in the first prototype produced 15 false alarms on 138 normal test images.

At inference, the network selects the strongest zone only if its summed positive response exceeds the maximum on the 69 normal validation images. Multiple inventory alarms retain priority. A separate completion step examines unusually low foreground coverage. It learns a mean normal shape by centering and aligning observed parts and separating brighter and dimmer foreground. It searches over rotations and translations to match the visible fragment and highlights the expected material missing from that match. An empty zone provides no pose evidence and keeps the inventory prediction.

| Pushpin model | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inventory, seed 42 | 92.62% | 91.40% | 28.33% | 77.80% | 10.36% | 13/91 | 65/81 | 0/138 |
| Inventory and neural surface model, seed 42 | 92.62% | 91.65% | 43.45% | 77.80% | 29.77% | 13/91 | 47/81 | 0/138 |
| With shape completion, seed 42 | 92.61% | 92.07% | 57.67% | 77.80% | 34.57% | 13/91 | 38/81 | 1/138 |
| Inventory, seed 7 | 91.28% | 89.65% | 19.42% | 75.56% | 7.93% | 13/91 | 67/81 | 0/138 |
| Inventory and neural surface model, seed 7 | 91.20% | 89.97% | 34.74% | 73.86% | 27.35% | 15/91 | 46/81 | 0/138 |
| With shape completion, seed 7 | 91.17% | 90.54% | 48.92% | 73.86% | 31.36% | 15/91 | 41/81 | 5/138 |

The neural surface control measures the contribution of the network before adding shape completion. The archive uses `pushpins.shared_inventory`, `pushpins.zone_surface_only` and `pushpins.zone_surface`. Each audit reloads the PNG maps and checks overlap against the union of annotations. The archive also breaks down alarms by split. The control still uses neural landmark and foreground learning.

A second fit at seed 42 reproduced all 310 maps, the region visualization and the report byte for byte. The surface network added 15.12 structural Dice points at seed 42. Shape completion added another 14.22 points. The resulting masks overlapped 43 of 81 damaged images, up from 16. The normal-image false alarms from completion slightly lowered pooled logical Dice at seed 42 even though the predictions on logical anomalies were unchanged.

The average structural Dice per damaged image was still only 34.57%. Grouping errors by the older hybrid detector’s first alarm revealed zero overlap on all 24 cases labeled as interruptions and both cases labeled as bends. These are diagnostic groups, not human defect labels. A pose match can reverse an incomplete object, and the foreground model can drop thin extensions. The next experiment should test whether a network can predict the expected extension from the visible body and compare its path with the observed pixels.

The pipeline learns positions and reference shapes without named products or supplied coordinates. It still uses engineered choices for synthetic damage, brightness separation, pose search, mask thresholds and priority between alarms. Test overlays informed development. The results are retrospective and the structural target remains unmet.

## Separating a foreign object from an ordinary part

At seed 42 the earlier shared detector called eight damaged pushpin images extra inventory. It covered 5,896 of 6,459 annotated pixels, but it predicted 12,489 pixels. Inspection showed that the broad foreground mask often included an intact pin beside a foreign object. Removing these false positives offered a way to improve localization while keeping the count alarm for two complete pins.

The added network sees each learned zone as a whole. It combines local edges with a lower-resolution view using dilated convolutions. Normal images supply the training masks. For each moving component, the sign of the principal axis follows its longer tail. Synthetic edits remove an end, rotate a section, recolor a patch or insert a piece sampled from the component’s color distribution. A bend labels both the old and new positions. Each training batch includes unedited views. The strongest response on 69 clean validation images sets the threshold.

The network can refine a single extra-part alarm or add a small mark on an otherwise normal-looking part. Existing damage predictions, missing-part decisions and multiple inventory alarms keep priority. The detector compares the largest proposed region with normal components using the fraction of a rotated bounding rectangle that each mask occupies. The cutoff is halfway between full coverage and the 95th percentile of normal coverage. It measures the original proposal before morphological opening, which can erase a thin extension and make an ordinary pin look like a compact insertion. A proposed insertion has to overlap the original alarm. A small mark must lie mostly on visible foreground.

This design still depends on manually chosen edits and alarm priorities. The compactness test assumes the inserted object occupies more of its bounding rectangle than the usual component. It offers little separation when ordinary components are already compact. The benchmark informed these decisions.

| Pushpin detector | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Earlier shape completion, seed 42 | 92.61% | 92.07% | 57.67% | 34.57% | 38/81 | 1/138 |
| Full-zone context, seed 42 | 92.61% | 92.17% | 61.80% | 38.99% | 35/81 | 1/138 |
| Earlier shape completion, seed 7 | 91.17% | 90.54% | 48.92% | 31.36% | 41/81 | 5/138 |
| Full-zone context, seed 7 | 91.17% | 90.65% | 53.52% | 33.61% | 41/81 | 5/138 |

The first version evaluated compactness after opening. At seed 42 it reached 62.47% structural Dice, but on three logical images the number of correctly highlighted pixels fell from 4,695 to 1,913. Because logical localization has priority, the final version measures compactness first and limits the size of marks it can add in the absence of an inventory alarm. Comparing the final runs against the earlier shape completion runs showed byte-identical predictions on all 91 logical and 138 normal images at each seed.

At seed 42, ten structural maps changed. False-positive pixels across the structural evaluation fell from 12,132 to 7,525 while true-positive pixels fell by 172. Three previously missed defects gained overlap. At seed 7, seven structural maps changed. False positives fell from 13,377 to 9,130 and true positives increased by 370. There were no additional detections at that seed. The seed-42 repeat reproduced all 310 maps, the region visualization and the report byte for byte. The independent recounts and changed filenames are archived under `pushpins.zone_context` in `normal_parts_composition_results.json`. These runs provide the baseline for the silhouette and contrast experiments below.

**Thin extensions remain difficult.** An exploratory silhouette model detected about 96% of synthetic cuts at the broad end and 5% at the thin end on a sample of normal validation crops. A follow-up prototype increased the weight of small masks and combined overlap loss with pixel classification. Before calibration, its strongest region overlapped 14 of 16 bent-end examples. Only one cleared the maximum response on clean validation images. These development probes motivated further work on calibration. Neither prototype contributes to the table.

## Recovering broken and bent extensions

A thin tip occupies very few pixels. With equal weight per pixel, a network could outline large additions accurately while ignoring a missing tip. Small changes in orientation also moved predicted pixels away from the narrow target. The following experiments used the existing repeated zones and the same 372 normal photographs. No coordinates or names of product parts entered training.

**Training.** The silhouette model compares each zone to its median background at three contrast levels. This retains some of the faint material that the inventory model overlooks. Each simulated failure cuts a normal component along its measured axis or rotates a section around the cut. For a bend, the target covers both the old path and the displaced material. Translation augmentation puts fragments near the edges of the view. Four unedited examples accompany ten edits in each batch. A small expansion of each target on the output grid, a bounded inverse-area weight and a Dice loss make narrow changes matter during training.

**Scoring.** The model looks at the original zone and three reflected versions. It reverses each reflection before averaging the network outputs. To rank zones it sums positive evidence more than five pixels from visible foreground in the 112 × 112 input view. The alarm threshold is the maximum over the 69 normal validation images. In the winning zone it projects the full response above a logit of 1.5, including pixels near the visible part. This distinction allows a response in empty space to signal a gap while still marking the visible portion of a bend. An existing surface or count alarm retains priority unless shape completion has already identified a fragment.

**Large fragments.** Sometimes the tip survives and most of the broad section is missing. In these cases the network can extend the surviving tip in the wrong direction. A second check learns the strongest color-channel difference from normal moving foreground. It separates high and low contrast material, aligns components near the median area, and averages them into a two-layer template. When the original completion check finds a fragment with 10–80% of the typical contrast mask area, the detector searches over translations and rotations of that template. The weaker layer gets extra weight to distinguish opposite orientations. The projected missing pixels take priority over the silhouette estimate only in this case.

The contrast check is conventional template matching. Synthetic edit distributions, contrast thresholds, loss weights, pose search and alarm precedence remain engineered choices. These checks do not establish fully neural reasoning or generalization to unseen products.

### Isolating the contribution of mirrored views

The probe takes fully visible components near the typical area from normal validation images. It evaluates exactly the same synthetic changes with one view and four aligned views, calibrating each method separately on the unedited validation split. Overlap counts a detection only when at least one predicted pixel matches the simulated damage. The mean includes zero scores for missed edits.

| Edit | Seed | Single-view overlap | Mirrored overlap | Single-view mean Dice | Mirrored mean Dice |
|---|---:|---:|---:|---:|---:|
| Long-end cut | 42 | 155/303 | 273/303 | 18.89% | 34.50% |
| Opposite-end cut | 42 | 284/303 | 297/303 | 64.72% | 68.86% |
| Bend | 42 | 100/303 | 201/303 | 14.28% | 30.74% |
| Long-end cut | 7 | 46/312 | 152/312 | 5.52% | 19.14% |
| Opposite-end cut | 7 | 248/312 | 278/312 | 55.89% | 63.94% |
| Bend | 7 | 33/312 | 81/312 | 4.19% | 11.63% |

Both methods gave zero alarms on the unedited crops used for calibration. The crop sets differ between seeds because the learned regions differ. The comparison within each seed isolates the change in inference and calibration. The low scores on bends and large seed differences show how much work remains. The diagnostic uses synthetic damage and reuses validation images. The separate test results measure actual defects.

### Pushpin test results

| Pushpin detector | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Full-zone context, seed 42 | 92.61% | 92.17% | 61.80% | 38.99% | 35/81 | 1/138 |
| Silhouette replay, seed 42 | 92.61% | 92.21% | 65.13% | 48.90% | 23/81 | 1/138 |
| Silhouette and contrast, seed 42 | 92.61% | 92.24% | 67.83% | 51.35% | 21/81 | 1/138 |
| Full-zone context, seed 7 | 91.17% | 90.65% | 53.52% | 33.61% | 41/81 | 5/138 |
| Silhouette replay, seed 7 | 91.17% | 90.66% | 54.82% | 36.98% | 36/81 | 5/138 |
| Silhouette and contrast, seed 7 | 91.17% | 90.74% | 60.14% | 40.25% | 33/81 | 5/138 |

The standalone silhouette runs stopped while saving predictions. To recover this intermediate comparison, I applied the saved normal-only silhouette networks to the earlier context masks wherever the silhouette stage was eligible. The replay matched all available partial outputs, comprising 89 images at seed 42, 92 in its repeat and 83 at seed 7. At each seed all 299 maps outside the contrast branch also matched the completed full run. Each replay was audited against the union of ground-truth masks. The two full models and the seed-42 repeat trained and evaluated end to end. The repeated fit produced all 310 maps, the region visualization and the report byte for byte.

Contrast matching changed 11 structural masks at each seed. On image 002 at seed 42 the earlier pose estimate covered 2 of 499 annotated pixels and contrast matching covered 349. Orientation remains ambiguous in some cases. On image 015 the final mask covered just 27 of 473 pixels. The two new stages together recovered 14 previously missed structural images at seed 42 and eight at seed 7 on a net basis. All logical masks stayed unchanged relative to the context model at each seed. The seed-42 normal alarm moved to a smaller mask on the same image, slightly changing pooled scores. The archive uses `pushpins.silhouette_probe`, `pushpins.zone_silhouette` and `pushpins.zone_contrast`.

## Learning damage in an aligned component view

The previous model missed 11 of the 16 bent tips at seed 42. The bent tips accounted for only 3,520 of the 32,867 annotated structural pixels, yet they contributed more than half of all complete misses. Looking at normal and defective components side by side suggested an explanation. The broad section stays recognizable when the thin end bends. Estimating orientation from the whole component lets the bend itself influence the alignment.

The new step uses the high-contrast portion alone to estimate the main axis. The faint material determines which way the axis points. A common 80 × 64 view places the same end at the right of each crop regardless of where the component lies in the photograph. The detector estimates the end of the broad section, the reach of the faint extension and its typical area from normal images. It skips training when fewer than 16 suitable examples survive selection.

The network sees normal color crops and synthetic cuts and bends. Each edit moves or removes part of the extension and replaces the exposed region with nearby background. The target for a bend includes both the original and displaced paths. The network predicts the affected area in the aligned view. The inverse transformation returns the prediction to the input photograph. The detection threshold is the maximum normal validation score plus one standard deviation.

An existing count, contrast, surface or context decision retains priority. The extension network can respond to a previously silent image or refine an initial fragment estimate. The original silhouette model remains available when the new network abstains. The alignment, crop dimensions, example selection, synthetic edits and decision order are designed by hand. The network learns the damage prediction. These results cannot isolate the effect of orientation alone because the curriculum and input representation also changed.

### Results for the aligned extension network

The selector retained 1,634 of 2,783 aligned training views at seed 42 and 1,564 of 2,786 at seed 7. These views come from every second normal training photograph, with several components per photograph. The other views remain available as unedited examples.

| Pushpin model | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Contrast, seed 42 | 92.61% | 92.24% | 67.83% | 51.35% | 21/81 | 1/138 |
| Aligned extension, seed 42 | 92.61% | 92.30% | 72.15% | 65.04% | 9/81 | 1/138 |
| Contrast, seed 7 | 91.17% | 90.74% | 60.14% | 40.25% | 33/81 | 5/138 |
| Aligned extension, seed 7 | 91.17% | 90.82% | 65.87% | 54.34% | 20/81 | 5/138 |

The same 16 bent-tip images (065–080) were examined at each seed. At seed 42, overlap increased from 5 to 15 images and mean Dice rose from 17.83% to 72.56%. At seed 7, overlap increased from 2 to 14 images and mean Dice rose from 7.01% to 69.94%. These groups were identified retrospectively for diagnosis. Neither filenames nor defect labels are inputs to the detector.

The three end-to-end runs used the full 310-image test split. Repeating seed 42 reproduced the maps, region visualization and report byte for byte. Against the preceding contrast model, 21 structural maps changed at seed 42 and 18 at seed 7. All normal and logical maps stayed byte-identical at each seed. The seed-42 independent recount found 22,712 correctly localized pixels among 30,091 predicted and 32,867 annotated pixels. The two seed records, changed filenames and diagnostic groups are stored under `pushpins.zone_extension`.

Image 077 still has no overlap at seed 42. A nearby divider makes the direction ambiguous. The network also has little opportunity to help when the broad section itself is broken. Across structural images 000–028, mean Dice is only 46.66% at seed 42. The variation between seeds and remaining errors leave the structural target unmet.

## Learning which end is missing

The largest remaining pushpin localization error at seed 42 occurred on image 015. The visible fragment was near a divider. Background subtraction erased the faint extension, and the search aligned a complete component to the fragment in the wrong direction. The predicted mask covered only 27 of 473 annotated pixels. More generally, matching the intact shape rewards overlap with the surviving pixels, even if the implied break would remove disconnected pieces from both ends.

A first experiment regressed a direction and center from synthetic fragments. Averaging the estimates over rotations still confused opposite orientations. The revised approach separates the decision about a break from estimation of the missing area.

1. From normal examples, select intact components near their typical area. The principal axis and its skew identify two ends without specifying a product name, orientation or coordinates.
2. Make uneven cuts from either end. In a quarter of the synthetic edits, also hide faint material to simulate poor visibility. Train a convolutional classifier to distinguish intact examples and cuts from either side. Each batch contains 16 intact and 16 edited examples.
3. At prediction time, examine the zone with the least high-contrast material. Average the class scores across 12 rotations about the visible center. A predicted break prompts a second look at the color differences near the faint material, including pixels that were previously lost against bright dividers.
4. Compare the intact template with truncated versions sized to the remaining material. The classifier contributes a preference for the cut direction. The fit uses both contrast layers and a search over rotations. Project only the inferred missing section back to the photograph, allowing it to cross the crop edge. The score must exceed the maximum accepted fit improvement on normal validation images.

The network learns the distinction between intact and broken components and which end was cut. The shape template comes from normal images. The cut distribution, candidate area limits, alignment search and decision order remain manual choices. The system can still misinterpret a fragment whose center or faint material is obscured.

### Validation on synthetic fragments

The diagnostic retrains the classifier using the learned zones, then edits isolated normal validation components. Each component supplies one cut from each end. The target includes all removed material, including dropped faint pixels. The comparison uses the same edits for both methods. A rejected edit contributes zero to the final mean. The diagnostic operates on individual crops before the full-image decision rules and calibration.

| Seed | End | Components | Correct end | Intact-template mean Dice | Reconstruction mean Dice | Mean Dice after classification |
|---|---|---:|---:|---:|---:|---:|
| 42 | Long | 114 | 99.12% | 61.84% | 78.35% | 78.35% |
| 42 | Short | 114 | 86.84% | 74.80% | 79.92% | 79.92% |
| 7 | Long | 127 | 77.17% | 59.77% | 77.91% | 77.48% |
| 7 | Short | 127 | 96.85% | 73.18% | 78.00% | 76.05% |

Neither classifier raised an alarm on the selected intact validation crops. The count of eligible crops varies because each seed learns its own zones. The direction preference was then set to zero with every other part of the shape search unchanged. The four unguided reconstruction means were identical to the four guided means before classification. This control attributes the localization improvement on synthetic edits to comparing truncated shapes. It provides no evidence of an additional benefit from the learned direction preference. The classifier still controls which images reach reconstruction. At seed 7 it rejected two long-end cuts and four short-end cuts. The intact crop results alone cannot establish its effect on false alarms across full photographs.

### Full-image results and classifier control

| Pushpin model | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Aligned extension, seed 42 | 92.61% | 92.30% | 72.15% | 65.04% | 9/81 | 1/138 |
| Fragment model, seed 42 | 92.61% | 92.35% | 75.93% | 70.53% | 5/81 | 1/138 |
| Aligned extension, seed 7 | 91.17% | 90.82% | 65.87% | 54.34% | 20/81 | 5/138 |
| Fragment model, seed 7 | 91.17% | 90.87% | 69.88% | 59.27% | 17/81 | 5/138 |

All three runs trained and evaluated end to end. At each seed the same 15 structural masks changed relative to the aligned extension baseline. Every normal and logical mask stayed byte-identical. Repeating seed 42 reproduced all 310 maps, the region visualization and the report byte for byte. An independent recount at seed 42 found 24,184 correctly identified pixels, 30,832 predicted pixels and 32,867 annotated pixels. The two seed records, diagnostic subsets, synthetic controls and changed filenames are archived under `pushpins.zone_fragment`.

Among structural images 000–028, mean Dice rose from 46.66% to 62.00% at seed 42 and from 34.17% to 47.95% at seed 7. On image 015 the new mask covered 289 of 473 annotated pixels at seed 42. On image 017 it covered 342 of 492, down from 383. The change improved the aggregate while losing part of this individual defect.

The full-image control replays the shape search on the previous model’s eligible decisions. It removes both the neural break decision and the direction preference, then recalibrates the shape score on normal validation images. It uses the baseline predictions on all other images. This comparison measures the combined effect of classification and recalibration.

| Seed | Structural Dice without classifier | With classifier | Normal alarms without classifier | With classifier | Structural misses without classifier | With classifier |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 75.73% | 75.93% | 2 | 1 | 5 | 5 |
| 7 | 68.96% | 69.88% | 12 | 5 | 16 | 17 |

At seed 42 the control covered the same number of defective pixels and added 168 false positive pixels on normal images. At seed 7 classification prevented seven additional normal alerts at the cost of one additional missed defect. The strongest evidence for the neural contribution here concerns suppression of false alarms. The shape search still supplies most of the localization gain, and seed sensitivity remains material. These development results fall short of the 85% structural target.

## Refining the extent of a damaged component

At seed 42 the `zone_damage` decisions accounted for 5,373 pixels of disagreement on pushpins. On image 045 the predicted mask covered 525 of 936 defective pixels with no false positives. A network trained to recognize color changes can find the changed material and still miss an attached extension. Expanding every alert also extends small stains beyond their boundaries.

The refinement network takes a 112 × 112 color crop and the rough alert as a fourth channel. The training procedure extracts moving components from every third normal image. Each batch contains three examples based on a whole component, two inserted textures and four local recoloring examples. The procedure erodes or dilates the supplied alert independently of the target. For whole components, the input alert starts with high-contrast material and the target includes the faint material. The network learns to predict the target from the image and the incomplete or oversized alert together.

A separate check estimates whether enough ordinary material remains outside the alert to account for a normal component. It measures color distance from the median foreground color and uses twice the median distance as a radius. The fifth percentile of ordinary pixel counts in normal component views sets the minimum. The detector passes the most affected zone to the network when it meets this minimum. An empty or disjoint prediction keeps the original mask. Only existing surface and detail alerts are eligible. This design cannot recover a missed image on its own.

The normal color distribution, minimum coverage and segmentation weights come from normal images. The color statistic, percentile, synthetic changes and choice of eligible alerts remain manual decisions. The color check assumes a recurring appearance. A mixture of very different normal colors could violate that assumption.

### Controls on identical incoming masks

All rows include the normal test images in pooled structural Dice. The mean is over 81 structural images. The dilation control expands each eligible mask by one pixel in every direction. The unrestricted network processes every eligible mask without checking the remaining material.

| Method | Structural, seed 42 | Mean, seed 42 | Structural, seed 7 | Mean, seed 7 |
|---|---:|---:|---:|---:|
| Original | 75.93% | 70.53% | 69.88% | 59.27% |
| Dilation | 75.85% | 68.83% | 70.14% | 58.12% |
| Unrestricted network | 77.54% | 70.49% | 72.56% | 60.21% |
| Network with remaining-material check | 78.47% | 71.54% | 72.78% | 60.67% |

At seed 42, 17 of 20 changed structural masks improved. On image 050 Dice rose from 73.68% to 88.78%. On image 033 Dice fell from 56.79% to 49.40%. At seed 7, 16 of 17 changed structural masks improved. Two logical masks also changed, both retaining zero overlap. Structural misses remained at 5 and 17 respectively. No good image changed. The seed-42 refinement replay produced byte-identical maps and reports on a second fit. The archive key is `pushpins.zone_refinement`.

### Learning small color changes

The remaining local alerts included a large number of correct pixels surrounded by excess predictions. In the 16 structural images numbered 029 through 044, seed 42 missed 144 pixels and added 1,315 false positives. Image 037 had no prediction at all. The new network trains on normal components with soft elliptical edits confined to visible material. The edit reduces different color channels by different amounts. Training uses the affected area as its target.

The maximum response across normal validation crops sets the alert threshold. If no earlier decision fired, the network can add a mask in the strongest zone. For an existing local alert with insufficient material outside it, the network can trim the mask. Trimming requires a peak inside the alert more than log(4) above the normal threshold. Both paths use a logit cutoff of −1 for pixel support. The cutoff and confidence margin are development choices. The model never learns from a real anomaly mask, but test feedback guided these experiments.

| Color network use | Structural, seed 42 | Mean, seed 42 | Structural, seed 7 | Mean, seed 7 |
|---|---:|---:|---:|---:|
| Disabled | 78.47% | 71.54% | 72.78% | 60.67% |
| Only trim existing alerts | 79.31% | 73.21% | 73.78% | 62.62% |
| Only add new alerts | 78.51% | 72.43% | 74.50% | 64.98% |
| Both | 79.35% | 74.10% | 75.52% | 66.93% |

Relative to the refinement stage, all 14 changed masks at seed 42 and all 17 at seed 7 improved. All changes were on structural images. Image 037 went from zero overlap to 30 correctly identified pixels for 41 predicted and 42 annotated at seed 42. The structural miss count fell from 5 to 4 at seed 42 and from 17 to 12 at seed 7. The controls and per-seed audits are in `pushpins.zone_mark`.

## Learning stationary structure from normal views

All 13 logical misses at seed 42 had an important feature in common. A divider was missing, yet the expected number of moving objects was present. A network that learns only moving foreground can discard the very structure needed to recognize this violation.

The stationary network uses every third normal image to estimate a median grayscale reference. Freely moving parts tend to disappear from that reference. Otsu thresholding of absolute deviations from its median intensity identifies persistent contrast. The training code samples 64 × 64 patches around this contrast. In two thirds of the examples, a soft rectangular erasure replaces part of the photograph with an intensity near the typical background. The target covers only the reference structure inside the edit. A two-channel convolutional network sees the observed patch and reference patch. No center locations, number of dividers, line directions or grid coordinates enter this fit.

At inference, rigid image registration aligns the reference to the photograph. The detector averages clipped positive scores in a local window. Calibration compares the maximum response on clean validation photographs with the tenth percentile after synthetic erasure. If these overlap, the model abstains. Otherwise their midpoint sets the threshold. Only photographs without an existing decision can receive a new stationary-structure alert.

### What the controls show

A simple comparison of contrast missing from the aligned reference failed the same calibration test. Its maximum clean response was 0.5784, above the edited tenth percentiles of 0.3396 and 0.3429. The learned detector separated these cases at both seeds. Clean maxima were 0.0014 and 0.0186, with edited tenth percentiles of 0.8996 and 1.1535. These are within-method comparisons because the two scoring scales differ.

For the alignment control, the same network and threshold were applied to the unregistered reference. Both versions found the same 13 logical images at each seed. The table measures localization on these 13 images alone. The unregistered model also flagged good image 116 at both seeds. The registered model added no normal or structural alerts.

| Seed | Alignment | Correct pixels | Predicted pixels | Annotated pixels | Pooled Dice | Mean Dice |
|---|---|---:|---:|---:|---:|---:|
| 42 | Off | 10,252 | 13,849 | 15,464 | 69.95% | 68.86% |
| 42 | On | 12,354 | 13,857 | 15,464 | 84.27% | 84.64% |
| 7 | Off | 10,470 | 14,132 | 15,464 | 70.75% | 69.61% |
| 7 | On | 12,595 | 14,188 | 15,464 | 84.95% | 85.27% |

### Results across all pushpin images

| Seed and stage | Logical | Mean logical | Logical misses | Combined | Structural | Mean structural | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42, before stationary learning | 92.61% | 77.80% | 13/91 | 92.40% | 79.35% | 74.10% | 4/81 |
| 42, with stationary learning | 92.91% | 89.89% | 0/91 | 92.70% | 79.35% | 74.10% | 4/81 |
| 7, before stationary learning | 91.17% | 73.86% | 15/91 | 90.96% | 75.52% | 66.93% | 12/81 |
| 7, with stationary learning | 91.48% | 86.04% | 2/91 | 91.27% | 75.52% | 66.93% | 12/81 |

The new stages were fitted on normal images and replayed over previously saved upstream decisions for all 310 images. Repeating the new stages at seed 42 produced byte-identical maps and reports. A fresh end-to-end seed-42 fit also matched all 310 maps, the region visualization and the report byte for byte. Seed 7 used the previously saved upstream decisions. The audit under `pushpins.stationary` stores the calibrated thresholds and both sets of alignment counts. The five-product audit reused existing predictions on the other four products.

The 13 recovered images account for fewer than 1% of all annotated logical pixels. This explains why pooled Dice moved by only 0.30 points at seed 42 while the per-image mean rose by 12.09 points. Every logical image having some overlap does not imply perfect segmentation. This experiment still relies on stable camera positioning, a manually chosen removal process and the existing branch selection. It establishes performance on a development benchmark with test feedback. Generalization to unfamiliar arrangements remains untested.

### A separate test with curved shapes

The stationary model was fitted from scratch on synthetic scenes with an ellipse, a sloping line and a circle. Three moving distractors, image noise and small random camera shifts and rotations were included. Test removals used circular cuts. The same procedure was repeated with all intensities reversed. Each fit received 96 normal images and 32 normal validation images. Both runs used seed 42. Matching the seed keeps the underlying geometry and test masks identical across polarities.

| Condition | Alerts on clean images | Alerts on edited images | Pooled Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Light structures | 0/60 | 60/60 | 94.46% | 94.30% |
| Dark structures | 0/60 | 60/60 | 94.74% | 94.62% |

This controlled test shows that the stationary module can learn curved structures and reversed contrast after refitting. It bypasses the product selection and other detection steps. It provides no evidence of transfer to an unseen industrial category without training.

## Learning endpoint appearance and attachment position

The paired-landmark model used a similar color signal to find each endpoint and decide whether its appearance was normal. When a connector was flipped, the changed appearance could shift the landmark or hide it. That produced warnings about the wire, the count or the relative positions. Twelve images grouped by the earlier hybrid detector under appearance changes accounted for 146,893 annotated pixels. On these images alone the previous shared detector missed 89,359 pixels and predicted 82,813 false positives.

The new step uses the following evidence from normal images.

1. Estimate foreground regions from grayscale contrast and the scale of the learned landmarks. Use those candidate regions as training masks for a convolutional network that sees brightness-augmented grayscale crops. The procedure requires two candidate regions on at least 95% of the normal training images.
2. Fit an oriented box to each segmented region. Rotate, resize and mirror the two endpoint views into a common frame. Within each normal appearance group, learn the dominant color direction and find recurring dips in the mean color profile. These dips separate repeated internal parts. The training code receives neither the part count nor a target color.
3. Calibrate the weakest expected color response on 60 normal validation images. When one section loses its usual appearance, project its region back onto the image. When all sections lose it, mark the entire endpoint.
4. Measure the attachment height of the connecting material relative to the center and angle of each segmented endpoint. Calibrate their difference on normal validation images. With reliable attachment evidence, a consistent pair can override an uncertain landmark count. If three separated supports are visible, the detector treats the middle one as surplus.
5. Check the weakest five-row span between adjacent sections against normal validation examples. A gap can widen while both sections retain their normal color. When an adjacent object makes the estimated width unusually large, recheck the expected footprint at the median normal width, anchored at the outer edge.

| Connector model | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous shared model, seed 42 | 88.42% | 85.29% | 30.78% | 69.63% | 17.99% | 8/108 | 57/85 |
| Endpoint appearance, seed 42 | 88.42% | 87.98% | 73.62% | 69.63% | 39.22% | 8/108 | 41/85 |
| Appearance, pose and surplus checks, seed 42 | 89.41% | 89.16% | 84.66% | 71.76% | 42.49% | 4/108 | 39/85 |
| With gap and width checks, seed 42 | 89.41% | 89.25% | 86.44% | 72.02% | 52.31% | 3/108 | 26/85 |
| Previous shared model, seed 7 | 88.41% | 85.66% | 35.82% | 67.47% | 19.00% | 9/108 | 56/85 |
| Endpoint appearance, seed 7 | 88.41% | 87.84% | 71.47% | 67.47% | 39.29% | 9/108 | 41/85 |
| Appearance, pose and surplus checks, seed 7 | 89.41% | 89.04% | 82.52% | 70.02% | 42.73% | 5/108 | 39/85 |
| With gap and width checks, seed 7 | 89.41% | 89.25% | 86.33% | 70.02% | 43.63% | 5/108 | 39/85 |

The appearance-only evaluation at seed 42 changed 25 structural maps. It preserved all 119 normal maps and all 108 logical maps. Across those 25 changed images, the correct pixel count rose from 57,534 to 171,269 and false positives fell from 158,600 to 16,587. The pose experiment followed because three normal examples still triggered large relative-position masks totaling 45,296 pixels.

The pose and surplus checks removed the three false alarms and recovered four previously missed logical anomalies at seed 42. A split endpoint still went undetected. The final gap check recovered 8,384 of its 8,628 annotated pixels. Across the structural evaluation, 217,425 true positives, 244,230 predicted pixels and 259,765 annotated pixels give pooled Dice of 86.28%. Seed 7 reached 86.33%. The width check also suppressed an oversized seed-7 prediction that included a real foreign object. That image became a miss.

Repeated seed-42 training reproduced the 312 final maps, the region visualization and the report byte for byte. The earlier controls also reproduced the previous, appearance-only and pose outputs. Independent recounts checked the saved masks at both seeds.

The gain is concentrated in large defects. The detector still missed 38 of 85 structurally defective images at seed 42 and 39 at seed 7. Mean structural Dice per damaged image remained below 44% at both seeds. The six cases with an extra segmented support helped the pooled result, but the surplus rule also displaced a better logical mask in one seed-42 image.

The results archive stores the baseline under `grayscale_support`, the appearance experiment under `endpoint_surface`, the attachment and surplus checks under `endpoint_pose`, and the final gap and width checks under `endpoint_refinement`. The last two records include counts by alarm and list the maps changed since the preceding experiment. The segmenter learns from normal data, but its training masks still rely on a contrast heuristic. Oriented boxes, the repetition test, fixed mask margins and the interpretation of a third support remain manually designed. The benchmark informed development.

## Distinguishing moving details from their surroundings

The initial landmark-based bottle run at seed 42 missed eight structural masks entirely. In the upper label crop, a strip of liquid at the lower edge varied across juice types. Its 1,274 pixels outnumbered the 1,214 pixels in the largest connected part of the icon. The detector chose the larger region for an unfamiliar icon or a half-turn. At seed 7 the same strip was smaller and the detector usually selected the icon.

The first correction reuses the distinction learned by relative motion between an interior detail and its frame. For an atlas with a predictable relative position, an unfamiliar or half-turned detail now uses the largest varying region enclosed by the crop. The algorithm discards components touching its edge and excludes the background label even when a varying border encloses it. If there is no interior region, the original support remains available.

The second correction addresses a partial change in liquid color. On structural image 048 the two strongest global appearance scores were 0.242 and 0.237 at seed 42. A small difference decided the entire bottle’s type and produced a false relationship alarm. The revised method allows ContextNet to resolve a close decision only when no variant receives a majority of pixel votes. ContextNet hides the global observation and predicts it from the other components. Its proposed variant must have at least 90% of the strongest appearance score. The original conflict test remains in place for clear disagreements.

Finally, the local feature used for template matching can be off center within its enclosing label. The system estimates a stable frame from the aligned normal appearance groups and learns its displacement from the template origin. It rotates that displacement with the matched template. Oblique placements also mark the expected upright region. A half-turn still uses the interior detail because the outer frame can look unchanged.

| Bottle model | Logical | Combined | Structural | Mean logical | Mean structural | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned boundaries, seed 42 | 88.66% | 87.80% | 82.40% | 85.07% | 66.34% | 6/142 | 8/94 |
| Interior only, seed 42 | 88.81% | 88.16% | 84.01% | 87.71% | 72.51% | 1/142 | 0/94 |
| With context tie-breaker, seed 42 | 88.81% | 88.30% | 84.94% | 87.71% | 72.66% | 1/142 | 0/94 |
| With rotated frame, seed 42 | 88.81% | 88.53% | 86.63% | 87.71% | 73.30% | 1/142 | 0/94 |
| Learned boundaries, seed 7 | 88.01% | 87.47% | 83.93% | 86.85% | 72.45% | 1/142 | 1/94 |
| Interior only, seed 7 | 88.01% | 87.47% | 83.93% | 86.84% | 72.45% | 1/142 | 1/94 |
| With context tie-breaker, seed 7 | 88.01% | 87.61% | 84.89% | 86.84% | 72.60% | 1/142 | 1/94 |
| With rotated frame, seed 7 | 88.01% | 87.84% | 86.55% | 86.84% | 73.21% | 1/142 | 1/94 |

At seed 42 the interior check recovered overlap in eight structural and five logical images. At seed 7 the interior check changed little because the icon was already larger than the strip. The context step changed only structural image 048 at each seed. At seed 42 it reduced the predicted area from 40,982 to 19,945 pixels and the number of correctly marked pixels from 22,461 to 18,207. Precision improved enough for Dice to rise from 69.62% to 83.73%. The rotated frame changed seven structural maps at each seed. It preserved every logical and normal map from the context step.

Pooled structural Dice exceeded 85% at both seeds. The seed-42 model overlapped every annotated structural defect, with mean Dice of 73.30% per damaged image. Seed 7 missed a 144-pixel defect. Both models missed logical image 098. Overlap alone does not establish accurate boundaries.

A second seed-42 fit reproduced all 330 maps, the regions visualization and the report byte for byte. The interior-only control also reproduced its complete output on a separate run. The independent structural recount at seed 42 found 427,867 correctly marked pixels, 494,558 predicted pixels and 493,257 annotated pixels.

The results archive stores these cumulative experiments under `juice_bottle.shared_components`, `moving_interior`, `context_tie` and `moving_frame`. The latter three include lists of changed maps relative to the preceding stage. This method still uses a manually chosen tie margin, angle search and rules for constructing the mask. The same normal training and validation images were used throughout. Benchmark errors guided the design, so independent evaluation remains necessary.

## Learning which textures belong to moving components

Ten screw-bag structural examples accounted for 28,092 missed pixels in the earlier shared detector. They had triggered the hybrid detector’s unexplained-texture check. A bag can have the correct number of recognizable components and still contain a foreign object. To find one, the model needs to account for the visible surfaces of ordinary parts, including the long shafts attached to moving heads.

A first attempt followed a single direction from each detected landmark. When two objects touched, the direction could follow a neighboring part. The largest connected group of unexplained pixels on the normal validation split contained 835 pixels. A preliminary neural version reduced that number to 578 in the same fixed diagnostic window. These counts measure texture before the final alarm decision.

The integrated version uses the region learned from normal component positions. It estimates directions only to generate rough training masks. It excludes compact components and landmark centers, then trains a small convolutional network on 64 × 64 patches of brightness and local contrast. Half of the sampling attempts target the rough masks. At inference the network predicts normal texture from the image without tracing a direction. The detector removes predicted texture and the known centers, then groups nearby high-contrast pixels in the remaining interior. It measures the original evidence before filling gaps. The 98th percentile of the largest group sizes in 60 normal validation images sets the alarm threshold.

The extra check runs only when the inventory is consistent and the earlier color, center, boundary and scene checks have no alarm. It precedes the local damage and paired appearance tests. A convex hull estimates the affected area. It can cover empty space between fragments or fill a hole in a ring. The training proposals, contrast cutoff, grouping distances and alarm precedence remain engineered choices.

| Screw-bag run | Logical | Combined | Structural | Mean structural | Structural misses | Normal images flagged |
|---|---:|---:|---:|---:|---:|---:|
| Texture disabled, seed 42 | 90.63% | 90.03% | 55.70% | 42.81% | 35/82 | 1/122 |
| Texture enabled, seed 42 | 90.66% | 90.16% | 64.42% | 53.35% | 23/82 | 2/122 |
| Earlier surface model, seed 7 | 90.99% | 90.31% | 52.13% | 42.05% | 35/82 | 5/122 |
| Texture enabled, seed 7 | 90.99% | 90.39% | 60.18% | 52.50% | 23/82 | 6/122 |

The seed-42 repeat reproduced all 341 maps and the report byte for byte. Disabling texture after training also reproduced the earlier seed-42 surface run byte for byte. Independent pixel recounts for both new seeds are archived under `screw_bag.mobile_texture`, including the list of maps that changed. The other four products retain their earlier runs.

Both seeds flagged the same additional normal bag. Overfilling remains a problem. On structural image 069 the seed-42 prediction included all 2,504 annotated pixels but marked 5,503 pixels in total. Future experiments should measure whether a learned mask can preserve openings in parts. Across the five products, pushpin structural localization is now the largest remaining pooled deficit.

## Recovering large components with open centers

The largest screw-bag structural error in the earlier texture run came from an extra component covering 9,439 labeled pixels. Its opening was larger than the normal components. The single-scale center network missed it and a boundary alarm highlighted 1,236 unrelated pixels. In other images, filling the convex hull of unexplained texture covered the empty interior of an added ring. Both errors pointed to the need to estimate the full part at a different scale.

The updated model reuses the normal center network at five smaller image sizes, both with and without local contrast enhancement. It excludes already accounted-for centers. Nearby predictions vote for a shared center. Around this estimate the model samples 80 radial directions to locate an inner rise and outer fall in brightness. It scores the fit using the network response, edge agreement and the area between the boundaries relative to the learned component size. The threshold is the largest score on normal validation images.

This step only refines an existing boundary, scene damage or unexplained texture alarm. It cannot issue a new alarm when the earlier model is silent. It leaves the opening unmarked. A circular boundary can exclude protrusions, and an object with weak edges may fail the fit entirely. The scales, radial search and fit criteria are manual design choices. The model learns center recognition, component scale and calibration from normal images.

| Screw-bag model | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Texture, seed 42 | 90.66% | 90.16% | 64.42% | 53.35% | 23/82 | 2/122 |
| Multiscale, seed 42 | 90.66% | 90.29% | 71.10% | 55.61% | 22/82 | 2/122 |
| Texture, seed 7 | 90.99% | 90.39% | 60.18% | 52.50% | 23/82 | 6/122 |
| Multiscale, seed 7 | 90.99% | 90.58% | 68.54% | 55.18% | 22/82 | 6/122 |

The same seven structural maps changed at both seeds. Every normal and logical map remained byte-identical to the texture run at the corresponding seed. The seed-42 repeat reproduced all 341 maps, regions and report. The independent recounts and changed filenames are archived under `screw_bag.mobile_scale`.

For the largest miss, structural image 075, the new mask covered 8,975 of 9,439 annotated pixels at seed 42. For image 069, the previous mask covered all 2,504 annotated pixels but also highlighted 2,999 background pixels. The new mask covered only 1,744 annotated pixels and included 78 background pixels. This tradeoff increased pooled Dice but illustrates how the circular approximation can cut away damaged material. The new method recovered one additional defect at each seed, so the improvement in per-image coverage remains modest.

## Surface changes on moving parts

The texture network can still recognize a threaded shaft after its brightness changes. In structural image 045 it accepted the darkened section and the scene model highlighted 6,252 unrelated pixels. In images 020 and 031 the pipeline highlighted a healthy part while missing a bright patch. These three errors accounted for 9,606 false positive pixels and 3,244 missed defect pixels at seed 42. This made localization of existing alerts a useful problem to investigate.

The new network trains on normal color crops. It reuses the attachment masks inferred from normal landmarks to place synthetic changes in brightness, contrast and color. The model learns to segment the altered pixels even when their original texture remains visible. It also sees unmodified crops. The largest local response on normal validation images sets the threshold.

At inference, a confident disjoint patch can move an existing scene damage or unexplained detail alert. The detector keeps the original prediction when the two masks overlap. A small patch can confirm the location of a larger defect without describing its full extent. The refinement leaves inventory decisions alone and cannot recover a defect in an image with no existing alert. The corruption distribution and the rule for replacing a mask are manual choices. Inspection of benchmark failures informed both development and evaluation.

| Screw-bag model | Logical | Combined | Structural | Mean structural | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Multiscale, seed 42 | 90.66% | 90.29% | 71.10% | 55.61% | 22/82 | 2/122 |
| Surface changes, seed 42 | 90.66% | 90.37% | 74.71% | 58.63% | 19/82 | 2/122 |
| Multiscale, seed 7 | 90.99% | 90.58% | 68.54% | 55.18% | 22/82 | 6/122 |
| Surface changes, seed 7 | 91.00% | 90.67% | 72.48% | 58.43% | 19/82 | 6/122 |

Both seeds recovered the three disjoint defects. At seed 42 the patches covered 2,471 of their 3,244 annotated pixels. At seed 7 the model also moved the alert on logical image 056. Both predictions missed that defect completely. The small increase in logical Dice came from predicting fewer incorrect pixels.

The first version moved an alert even when the patch overlapped it. This reduced the correctly highlighted area on image 068 from 4,927 to 1,397 pixels at seed 42. Keeping the original alert increased pooled structural Dice from 73.46% to 74.71%. At seed 7 the overlap check changed no masks.

The first version was fitted twice at seed 42 and once at seed 7. Both seed-42 runs produced byte-identical maps and reports. The production overlap check was replayed on the saved candidate and multiscale masks for every replacement, verifying that all other maps matched the baseline. Both seed-42 replays matched byte for byte. Fresh end-to-end fits with the final code at seeds 42 and 7 each produced byte-identical maps, regions and reports to their corresponding replays. Independent recounts of all 341 maps per seed are archived under `screw_bag.mobile_finish`.

### Diagnostic for smooth elongated parts

Some foreign parts have a long smooth reflective edge. Packaging folds can also be long, so edge length alone produced false positives on normal bags. To test whether surface texture helps, run the following on the multiscale baseline after the mobile comparison below.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.smooth_probe "$WORK/screw_bag" "$WORK/mobile-scale-$seed"
done
```

The probe searches the learned movement envelope for the longest bright edge. It reduces the score when brightness varies along the edge, then compares it to the largest score in the normal training and validation images. It measures the width of the reflective band and merges it with an overlapping prediction. The probe reads each annotation only after making a proposal. It leaves all saved masks unchanged.

| Structural image | Seed 42 baseline | Seed 42 proposal | Seed 7 baseline | Seed 7 proposal |
|---|---:|---:|---:|---:|
| 062 | 50.14% | 81.31% | 46.38% | 81.02% |
| 064 | 0.00% | 85.63% | 0.00% | 87.61% |
| 081 | 63.27% | 82.16% | 73.46% | 75.96% |

Only these three images exceeded the normal maximum across 341 test images at each seed. The seed-42 score for image 081 was 114.25 against a normal maximum of 112.42. Such a narrow margin could disappear under a small shift in lighting. The diagnostic uses a manually chosen brightness threshold and a fixed smoothness formula. Its proposals are excluded from the pooled results. The following experiment uses the same width measurement with a learned scoring function.

## Learning surface profiles from normal images

On structural image 062, the detector previously highlighted a reflective end and missed most of the long smooth section. On image 064 it missed the entire object at seed 42. A first experiment pasted dimmed, stretched or smoothed material into normal crops. The pixel classifier repeatedly confused the new material with packaging reflections. Examining the same surfaces along their long edges revealed a more useful signal. Normal parts often have a repeating texture that the added objects lack.

The model uses the movement region learned from normal components. It finds line segments in the interior, samples each surface along the line, and measures length, peak brightness, contrast and two measures of variation along the edge. A small neural classifier learns to distinguish normal measurements from synthetic changes to brighter examples. The changes increase length, reduce local variation and vary brightness. The network receives no product names, absolute positions or real defect labels.

At inference, two nearby parallel edges with overlapping spans must both score above the normal validation limit. The weaker score determines whether the pair passes. The detector estimates the object's width by following the reflective band around the longer edge. If an earlier scene or texture mask overlaps this band, it retains both regions. If they are disjoint, the profile replaces that alert. It can also trigger a new alert on an otherwise silent image. Earlier inventory, color, boundary and component-specific decisions have priority.

The line detector, feature definitions, synthetic transformations, pairing criteria and mask construction remain manual choices. This step tests whether a learned classifier can use the surface measurements reliably. The previous fixed diagnostic already found three candidates. Finding those same candidates does not establish that the network outperforms that diagnostic or generalizes to other products.

| Screw bag run | Logical | Combined | Structural | Mean structural | Structural misses | Good images flagged |
|---|---:|---:|---:|---:|---:|---:|
| Previous, seed 42 | 90.66% | 90.37% | 74.71% | 58.63% | 19/82 | 2/122 |
| Learned profiles, seed 42 | 90.66% | 90.41% | 76.65% | 60.28% | 18/82 | 2/122 |
| Previous, seed 7 | 91.00% | 90.67% | 72.48% | 58.43% | 19/82 | 6/122 |
| Learned profiles, seed 7 | 91.00% | 90.73% | 75.34% | 59.95% | 18/82 | 6/122 |

Both seeds changed only structural masks 062, 064 and 081. Image 064 went from zero overlap to 1,862 correctly localized pixels at seed 42 and 1,912 at seed 7. At seed 42 the total structural overlap increased by 4,599 pixels, reaching 106,924 hits for 130,910 predicted and 148,078 annotated pixels. The two seed-42 fits produced byte-identical regions, maps and reports. Independent recounts of 341 maps at each seed are recorded under `screw_bag.mobile_profile` in `normal_parts_composition_results.json`. The five-product audit reused existing predictions for the four unaffected products.

### What the second edge contributes

The isolated control calibrates the strongest single edge and the strongest pair separately on the same 60 normal validation images. Both approaches proposed structural images 062, 064 and 081 at both seeds. Neither fired on any logical example. At seed 42 neither fired on a good test image. At seed 7 only the single-edge control also fired on good image 121 and structural image 067. Pairing made the candidate lists consistent across seeds, at the cost of losing a possible detection. A candidate alone says nothing about overlap with the actual defect.

### A missed dark component

On image 067 a dark object has a regular surface pattern. The separate `periodic_probe` diagnostic searches for a common spatial frequency and orientation across neighboring patches. It excludes bright patches using the 98th percentile of training brightness in the learned region. The maximum score across normal training and validation images sets the alert threshold. It then tests the same mask replacement or union rule as the smooth-edge diagnostic.

On the seed-42 `mobile_finish` maps, the diagnostic identified 2,949 of 4,957 defective pixels on image 067, with 4,035 predicted pixels and 65.59% Dice. Two other alerts highlighted packaging. Image 056 fell from 62.46% to zero and image 057 fell from 88.97% to 62.09%. No good or logical images triggered. This diagnostic remains separate from the detector. A useful next experiment would teach a model to distinguish surface texture from packaging by conditioning its prediction on nearby components.

## Checking whether a shortage is stable

The mobile inventory detector repeats classification with the estimated centers shifted by up to half a sampling cell in each direction. The previous check required agreement on every individual identity for at least eight of the nine positions. The detector could suppress an alarm when the exact number of missing parts was uncertain even though the same type was consistently short.

The new check compares the set of types below their learned counts at each position. It keeps the original eight-of-nine requirement and both confidence checks. For example, if normal bags contain two of each type, predicted counts of (0, 4) and (1, 3) agree on which type is missing. Predictions of (2, 2) or (3, 1) contradict that shortage. No product names or supplied counts enter this decision. The type assignments and expected counts are learned. The voting rule remains hand-designed.

| Screw bag check | Logical | Mean logical | Logical misses | Combined | Structural |
|---|---:|---:|---:|---:|---:|
| Individual labels, seed 42 | 90.66% | 55.08% | 35/137 | 90.41% | 76.65% |
| Shortage agreement, seed 42 | 92.55% | 56.43% | 34/137 | 92.26% | 76.65% |
| Individual labels, seed 7 | 91.00% | 55.80% | 37/137 | 90.73% | 75.34% |
| Shortage agreement, seed 7 | 91.97% | 56.48% | 36/137 | 91.68% | 75.34% |

In fresh end-to-end fits, only logical masks 132 and 135 changed at seed 42. Mask 132 rose from zero overlap to 92.32% Dice. Mask 135 rose from 0.35% to 93.13%. At seed 7 only mask 135 changed, from zero to 93.67%. Every good and structural mask stayed byte-identical to the corresponding earlier fit. The full recount includes 341 images per seed. The archive key `screw_bag.shortage_consensus` contains the results and before-and-after counts for all changed images.

These two annotations cover almost the entire usable area of their bags. Correcting them carries substantial weight in pooled Dice. At seed 42 the detector still misses 34 of 137 logical anomalies and averages 56.43% Dice on logical images. Many of the remaining failures involve incompatible lengths or shortened parts. A count check alone cannot determine how far a part should extend.

## Learning how far paired parts should extend

A bag can contain two screws and still have the wrong pair. The earlier classifier summarized each aligned part with 20 brightness averages. It could recognize two copies of the same type, but it had no estimate of where a shortened part actually ended. Placing the same difference mask on both parts could highlight the intact partner and miss part of the gap.

The new model starts from the two landmarks and the region where the two normal appearances differ. It searches for a direction with sustained texture and dimmer sides near each landmark. A second CountNet groups the resulting views. On confident complementary pairs, the group that looks brighter in the difference region gets a provisional endpoint at its far edge. The other group gets the near edge. A convolutional network learns which columns belong to the part from these approximate labels. It trains on 360 normal bags. The best endpoint maximizes cumulative support along a continuous segment, so an isolated bright object farther away has less influence.

On 60 normal validation bags the model sorts each pair of endpoints and takes the median at each rank. The tolerance uses the larger of the rounded-up 95th percentile of absolute errors and a quarter of the gap rounded down. The detector abstains if the two ranges overlap. The endpoint positions are columns in a normalized view, with two source pixels per column at a landmark radius of 20 pixels.

If one part ends early, its partner tells us which endpoint to expect. If both have the same normal length, either could be wrong, so the mask covers both possible corrections. If both end early, the mask covers both possible extensions to the longer endpoint. Ambiguous intermediate lengths fall back to the earlier classifier. Inventory and surface alarms keep priority.

Small angular errors can move the far end of a proposed repair off the part. The final step fits a line through brightness-weighted centers along the visible part, rejects outliers twice and projects the repair along that line. The mask extends one sixth of the learned contrast height on each side. The orientation search, confidence gates, projection and repair rules remain hand-designed.

| Screw bag run | Normal endpoints | Tolerance | Logical | Mean logical |
|---|---|---:|---:|---:|
| Initial axis, seed 42 | 54, 81 | 6 | 92.92% | 73.80% |
| Refit axis, seed 42 | 54, 81 | 6 | 93.17% | 78.18% |
| Initial axis, seed 7 | 53, 79 | 6 | 92.31% | 71.14% |
| Refit axis, seed 7 | 53, 79 | 6 | 92.50% | 74.56% |

The axis control reuses saved landmark detections and the shortage model’s earlier decisions. It retrains the extent network on normal views and recomputes masks with and without the line fit on the same eligible images. At seed 42, refitting added 17,672 correctly localized pixels while predicting 318 fewer pixels overall. At seed 7, it added 12,819 correctly localized pixels while predicting 489 fewer. The commands below also allow a full rerun of the initial-axis control.

| Full screw-bag run | Logical | Mean logical | Logical misses | Combined | Structural |
|---|---:|---:|---:|---:|---:|
| Previous, seed 42 | 92.55% | 56.43% | 34/137 | 92.26% | 76.65% |
| Learned extent, seed 42 | 93.17% | 78.18% | 8/137 | 92.87% | 76.65% |
| Previous, seed 7 | 91.97% | 56.48% | 36/137 | 91.68% | 75.34% |
| Learned extent, seed 7 | 92.50% | 74.56% | 13/137 | 92.21% | 75.34% |

Two independent seed-42 fits produced byte-identical reports, region images and all 341 maps. Both seeds matched the refitted control’s logical pixel counts exactly. The seed-42 recount gives 2 × 6,551,447 / (7,088,228 + 6,974,841) = 93.17%. All good and structural maps matched the previous run at each seed. The archive stores counts, changed filenames and the axis comparison under `screw_bag.paired_extent`.

At seed 42, Dice improved on 60 logical images and fell on two. At seed 7, it improved on 56 and fell on the same two, 006 and 029. Looking back at the seed-42 errors, misses fell from 11 to zero among images 000–040 and from 18 to three among 089–112. On 094 a nearby washer still pulls the direction estimate away from the shaft. These ranges describe errors observed during development. Neither filenames nor annotations enter model fitting or inference. The comparisons remain retrospective.

## Recovering a missing endpoint from visible texture

The length model needs two reliable landmarks. When a head breaks off, the shaft remains and one landmark disappears. Images 024, 030 and 037 together accounted for 4,283 missed structural pixels in the previous screw-bag run. Three of the 60 normal validation images at seed 42 and five at seed 7 also had a weak second landmark. A weak score alone would create false alarms.

I first trained a convolutional network to locate landmarks erased from normal images. At both seeds its strongest response missed the correct location in all three damaged examples. The erasure may have introduced visual shortcuts. A second experiment compared interior texture from opposite directions and chose the correct end on about 71% of intact validation pairs. The more useful observation was that the existing neural texture model still outlined the shafts in all three failures.

The new step uses the following evidence.

1. When normal training has already selected paired mobile parts, find elongated regions in the neural attachment mask. Fit each axis through the visible material and locate the two transitions from background to foreground.
2. On normal validation images, associate an end with the closest detected landmark. Learn whether that end tends to be wider or narrower than its partner. Require at least 16 matches and 75% agreement. Estimate a typical footprint by centering and rotating normal views, taking their median and measuring the bright region around the landmark using Otsu thresholding.
3. Compare the brightest terminal patch at either end with the brighter of the two neighboring interior regions. Store the lowest ratio on matched validation examples. Also reject candidates whose wider end has less than half the smallest observed bright fraction. This avoids assigning a direction to a nearly dark region.
4. During inspection, require exactly one confident landmark and no earlier alarm. Exclude support near the known landmark. If a candidate falls below the normal contrast range, project the learned footprint outward from the end selected by the width comparison.

The texture network was trained on normal photographs. The direction, contrast limit and footprint come from normal validation observations. Elongation filters, sampling windows, brightness cutoffs, a one-sixth margin per side and the decision order remain engineered. The learned footprint gave smaller masks than a hand-sized prototype, which reached about 90–94% Dice on these three images. The shared implementation uses the dimensions estimated from normal images.

### Direction and contrast controls

The independent `attachment_check` command refits the landmark and texture networks on normal data. It reuses the earlier run only to identify images without a previous alarm. Each control uses the same candidate geometry. The direction comparison below is pooled over the three recovered defects only, covering 4,283 annotated pixels.

| Seed | Matched normal views agreeing on direction | Learned end | Opposite end | Both ends |
|---|---:|---:|---:|---:|
| 42 | 108/109 | 82.10% | 0.00% | 56.69% |
| 7 | 113/116 | 82.10% | 0.00% | 56.56% |

The normal agreement figures include the visible landmark during calibration. They measure how consistently the width comparison identifies an intact end. On the three damaged examples, the reversed masks had no overlap. Marking both ends added 3,486 predicted pixels at seed 42 and 3,513 at seed 7 without adding a single correct pixel. Disabling the contrast check also raised alarms on two good test images per seed. The full check raised none on these eligible good images. The small number of observed failures and retrospective development limit the strength of this evidence.

### Full evaluation

| Screw bag run | Structural | Mean structural | Structural misses | Logical | Combined |
|---|---:|---:|---:|---:|---:|
| Previous, seed 42 | 76.65% | 60.28% | 18/82 | 93.17% | 92.87% |
| Learned endpoint, seed 42 | 77.96% | 63.29% | 15/82 | 93.17% | 92.90% |
| Previous, seed 7 | 75.34% | 59.95% | 18/82 | 92.50% | 92.21% |
| Learned endpoint, seed 7 | 76.65% | 62.95% | 15/82 | 92.50% | 92.23% |

Only structural masks 024, 030 and 037 changed in either run. The two seed-42 fits produced byte-identical region images, reports and 341 maps. Independent network refits reproduced all three changed pixel counts at both seeds. The seed-42 structural recount gives 2 × 110,116 / (134,403 + 148,078) = 77.96%. The archive entry `screw_bag.attachment_end` includes the controls, per-image changes and whole-split results.

### Investigating the remaining dark object

The texture network alone gave unstable evidence for structural image 067. The largest connected dark region within its predicted support had 767 pixels at seed 42 and 144 at seed 7. The corresponding maxima on normal training images were 881 and 591. An area threshold covering all observed normal training examples would miss the object at both seeds.

A separate `periodic_probe --verify-texture` diagnostic first requires a repeating pattern stronger than the maximum over normal training and validation images. It then counts pixels belonging to learned attachment texture inside the original proposal, before combining it with any older mask. Only three of the 341 test images exceeded that response at either seed. The two runs learned slightly different search regions. Their brightness ceilings were 180 and 181, and the maximum normal responses were 26.59 and 26.53 respectively.

| Structural image | Proposed pixels, seeds 42 / 7 | Texture support, seeds 42 / 7 | Ground-truth overlap, seeds 42 / 7 |
|---|---:|---:|---:|
| 056 | 2,981 / 3,064 | 0 / 0 | 0 / 0 |
| 057 | 4,527 / 4,444 | 0 / 0 | 7 / 9 |
| 067 | 4,035 / 3,971 | 1,784 / 1,150 | 2,949 / 2,939 |

The two packaging proposals explain why accepting every periodic response hurt the earlier detector. The dark object alone has substantial neural support in these examples. The diagnostic leaves the saved maps and the performance table unchanged.

## Completing dim parts from normal examples

The repeating pattern in the missed foreign object on screw-bag image 067 ends where its smooth head begins. The pattern helped locate the shaft, but it gave no direct evidence for the outline of the head. This was the largest single structural miss at seed 42. A detector accepting every periodic proposal also confused two packaging folds with foreign objects.

The new step runs only when normal learning has established a mobile pair with reliable length and endpoint models. Earlier alarms retain priority. A candidate must exceed the maximum periodic response on all normal training and validation images. The existing neural texture model must also support at least 10% of its pixels. The two packaging folds have zero overlap with the neural support at both seeds. Both already have color alarms, so the final comparison alone cannot isolate the effect of this second check.

### Learning the orientation and shape

The network learns a choice between two ends. For each normal part with a reliable measured length, the detector samples two patches facing inward from opposite ends. Its automatically located landmark identifies which patch should win. A small convolutional network scores both patches with the same weights. During training it sees shifts, reflections and pairs blended at a common opacity against different blurred normal patches. Each input has its local average subtracted and the remaining contrast normalized. This helps the network compare a faint outline under uneven lighting with high-contrast normal parts.

For reliable pairs the system learns a median silhouette from aligned normal validation views. It stretches only the middle section to a common length, preserving the scale of the ends. Otsu thresholding separates the typical foreground from its surroundings. At inference, the network chooses the orientation using both reflected views and small shifts. The detector maps the silhouette to the observed axis and adds one landmark grid cell around its boundary. The repeating-pattern search, evidence thresholds, alignment and margin are engineered. No image identifiers, annotated shapes or product names enter these decisions.

### Contrast control on normal pairs

The separate `periodic_direction_check` command refits the landmarks, extent model and orientation network from normal data using the earlier run’s calibration metadata. It tests orientation on held-out normal pairs at progressively lower opacity with a fixed random assignment of blurred backgrounds. Zero opacity removes the original pair entirely. These are agreements with automatically assigned orientation labels. They do not measure localization on real defective examples.

| Seed | Training pairs | Held-out pairs | 100% | 50% | 25% | 10% | 5% | 0% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 711 | 118 | 118 | 118 | 118 | 105 | 79 | 58 |
| 7 | 716 | 119 | 119 | 119 | 119 | 105 | 80 | 56 |

Both runs chose the expected end for every pair down to 25% opacity. With all signal removed, agreement fell close to the 50% chance rate. The network depends on visible evidence and becomes less reliable at low contrast. Several pairs come from the same bag, so these counts do not represent independent photographs.

### Full results and mask comparison

| Screw bag run | Structural | Mean structural | Structural misses | Logical | Combined |
|---|---:|---:|---:|---:|---:|
| Previous, seed 42 | 77.96% | 63.29% | 15/82 | 93.17% | 92.90% |
| Learned silhouette, seed 42 | 79.51% | 64.31% | 14/82 | 93.17% | 92.92% |
| Previous, seed 7 | 76.65% | 62.95% | 15/82 | 92.50% | 92.23% |
| Learned silhouette, seed 7 | 78.18% | 63.97% | 14/82 | 92.50% | 92.26% |

Only structural image 067 changed among the 341 saved maps at each seed. The seed-42 repeat produced byte-identical maps, region image and report. On this image a mask based on periodic response alone reached 65.59% Dice at seed 42 and 65.84% at seed 7. Completing the learned shape raised these to 84.28% and 83.93%. At seed 42 the detector recovered 3,863 of 4,957 defective pixels and predicted 4,210 pixels. Across the full structural evaluation, 2 × 113,979 / (138,613 + 148,078) gives 79.51%. The archive entry `screw_bag.periodic_attachment` includes the controls, changed mask counts and complete metrics.

The two seeds agree on this one newly detected defect. The gain comes from a single large annotation. Other dark objects remain missed, and the same benchmark informed development. This experiment provides limited evidence about unseen defect types.

### Two follow-up checks

The following observations use saved landmark detections and exploratory replays. Neither changes the reported results.

* In good test image 067, the length network measured 51 and 79 columns at seed 42, then 50 and 78 at seed 7. Both pairs lie inside their normal ranges. The earlier appearance classifier still raised a conflict because the length model returned the same empty answer for a valid pair and an uncertain measurement. This also happened on two normal validation bags at seed 42 and one at seed 7. An explicit distinction between confident agreement and uncertainty could prevent the fallback from overriding a valid pair.
* On structural image 032, a packaging fold drew the prediction away from a broken ring. The neural center detector still found the damaged component. I sampled radial contrast along 128 directions and looked for the longest arc below the 0.01st percentile of normal training contrast. The largest such gap in training and validation spanned seven directions at both seeds. Longer gaps also occurred in three good test images at seed 42 and one at seed 7. Requiring the longest gap to coincide with the least confident expected center removed those false alarms in the replay. Among images without an earlier alarm or with only unexplained detail, this selected 029 and 032 at both seeds. Raising the percentile to 0.1% lost 029. These are exploratory observations on a small sample. A more informative test would learn to reconstruct hidden sectors on normal components and compare against this ranking rule.

## Learning to localize missing sectors

The earlier detector found the center of the damaged ring on structural image 032 but highlighted 2,308 pixels of packaging elsewhere. It also missed a smaller damaged arc on image 029. Both failures suggest that finding a component and checking its count leave an important question unanswered. Does the component still contain all its expected material?

The new model uses coordinates and scale from the mobile component detector. It samples 18 brightness values in each of 128 directions around a center. The median profile across normal training views must contain a single bright band bounded on both sides. The detected band, expanded by one radial sample on either side, sets the width of the predicted material.

During training, a random angular interval is replaced with a dim, smooth signal and noise. One quarter of each batch stays intact. A convolutional network learns to predict the erased angles. Circular padding keeps neighboring directions connected across the start of the sampling grid. The network learns where a gap occurs. The model projects the selected directions through the radial band learned from normal products.

The maximum sum of predicted gap probabilities across normal training and validation components sets the alarm threshold. Two safeguards address false positives from reflections.

* The strongest gap must belong to the expected component with the weakest center confidence.
* Within the predicted gap, the run of low-contrast directions must exceed the longest observed in normal training and validation. The contrast cutoff is the 0.01st percentile of the training range across each ray.

Only a blank decision or an unexplained texture alarm can be replaced. The network uses normal images and synthetic erasures, with hand-selected sampling, corruption and confidence rules. This experiment assumes components whose median appearance contains a bright radial band. It cannot establish that the network can discover arbitrary shapes.

## Keeping a confident normal length decision

The length model used the same return value for a pair of normal lengths and an uncertain measurement. In both situations the older appearance classifier could raise an alarm. The revised model returns an empty mask for a confirmed normal pair. When either length is uncertain it still allows a fallback. Previous inventory and surface decisions retain priority.

On good image 067 the two estimates were 51 and 79 columns at seed 42, then 50 and 78 at seed 7. Both pairs lie inside their respective learned normal ranges. The earlier fallback marked 2,090 pixels in this image at both seeds. Good image 067 and structural image 067 are separate photographs.

### Independent checks

The `sector_check` command refits the mobile center detector, paired profiles, length network and sector model on normal data. The previous report identifies eligible decisions. The checker counts overlap only after generating the candidate masks.

On 240 validation component views per seed, the synthetic control compares predicted angles with the known erasures. It also rotates each prediction by half a turn to check whether the network identified the correct direction.

| Seed | Erased angles | Predicted angles | Correct angles | Angular Dice | Half-turn Dice |
|---|---:|---:|---:|---:|---:|
| 42 | 8,407 | 8,402 | 8,394 | 99.88% | 13.43% |
| 7 | 7,982 | 7,988 | 7,977 | 99.90% | 11.43% |

These scores apply only to synthetic corruptions drawn from the training corruption family. The much lower performance on real faults shows why synthetic recovery alone is insufficient. The following control counts test proposals on eligible images, including normal images. A proposal with zero overlap includes both false alarms on good images and masks that missed the actual defect on anomalous images.

| Checks after neural scoring | Proposals, seed 42 | Zero overlap, seed 42 | Proposals, seed 7 | Zero overlap, seed 7 |
|---|---:|---:|---:|---:|
| Neither | 9 | 7 | 3 | 1 |
| Center rank | 4 | 2 | 3 | 1 |
| Contrast gap | 3 | 1 | 2 | 0 |
| Both | 2 | 0 | 2 | 0 |

Without the safeguards, four good images at seed 42 and one at seed 7 received false alarms. Both checks retained structural images 029 and 032. The normal length decision suppressed the older fallback on validation images 030 and 036 at seed 42 and image 036 at seed 7. On test images it suppressed only good image 067.

### Full results

| Screw bag run | Structural | Mean structural | Structural misses | Logical | Combined |
|---|---:|---:|---:|---:|---:|
| Previous, seed 42 | 79.51% | 64.31% | 14/82 | 93.17% | 92.92% |
| Both corrections, seed 42 | 81.00% | 66.27% | 12/82 | 93.19% | 92.95% |
| Previous, seed 7 | 78.18% | 63.97% | 14/82 | 92.50% | 92.26% |
| Both corrections, seed 7 | 79.60% | 65.93% | 12/82 | 92.51% | 92.29% |

Only three of the 341 test maps changed at either seed. On structural image 029, Dice rose from zero to 77.13% at seed 42 and 85.11% at seed 7. On image 032 it rose from zero to 82.83% and 74.81%. The neural maps localized more area on image 029 than the exploratory contrast rule, which reached 70.2% and 82.0%. The contrast rule and network gave similar results on image 032.

Removing the false alarm on good image 067 explains the entire change in logical Dice. All logical anomaly masks stayed byte-identical. Good images with any false alarm fell from two to one at seed 42 and from six to five at seed 7. The following comparison recombines the disjoint changed maps to isolate the contribution of each correction to pooled structural Dice.

| Selected changes | Seed 42 | Seed 7 |
|---|---:|---:|
| Neither | 79.51% | 78.18% |
| Only the two structural masks | 80.41% | 79.03% |
| Only the good-image correction | 80.10% | 78.74% |
| Both | 81.00% | 79.60% |

Two seed-42 fits produced byte-identical reports, region images and saved maps. Independent refits confirmed the same changed images and sector pixel counts at both seeds. The seed-42 full structural recount gives 2 × 114,628 / (134,937 + 148,078) = 81.00%. The archive entry `screw_bag.mobile_sector` includes the controls and individual before-and-after measurements. The two recovered defects and one corrected good image are retrospective evidence. Neither seed has passed the structural target.

## Low-contrast insertions in mobile scenes

Two missed screw-bag objects, structural images 076 and 077, had median intensities of 39 and 61. The earlier texture detector used bright material to obtain training labels and required a large area of unexplained detail. To test whether a network could learn weaker signals, the new stage cuts pieces from normal crops and copies them onto other normal views at 9–65% brightness plus a random offset. The network receives grayscale and local contrast. It learns the copied mask alongside clean negative crops.

Scoring the full frame produced strong responses on normal packaging seams. The final procedure searches inside the learned mobile region with a margin of 2.5 learned radii. It pools positive responses away from bright material and requires a score above the maximum of 60 clean validation images. A connected region grows around the strongest nearby pixel. The network runs only when earlier stages return no alert. Its brightness cutoffs, margin and growth rule remain manual.

| Seed | Structural Dice before | After | Mean structural before | After | Structural misses |
|---|---:|---:|---:|---:|---:|
| 42 | 81.00% | 81.29% | 66.27% | 67.19% | 12 → 11 of 82 |
| 7 | 79.60% | 79.84% | 65.93% | 66.79% | 12 → 11 of 82 |

Only image 014 changed at each seed. The stage found 939 of 1,165 annotated pixels with 1,317 predicted at seed 42 and 1,085 with 1,878 predicted at seed 7. The respective scores of 1.538 and 3.099 barely exceeded validation maxima of 1.463 and 3.054. Both original motivating examples remained undetected. The benefit is one additional localized defect on a development benchmark.

A separate synthetic check used edited validation images with the clean originals used for calibration. A preliminary fixed crop range gave overlap on 2/60 and 0/60 images. The reproducible `transplant_check` samples coordinates from each fitted region and requires more than 300 pasted pixels. It gave overlap on 3/60 and 1/60 with mean Dice of 3.38% and 1.18%. These poor results suggest that the current threshold and representation rarely recover weak insertions. Future comparisons should report synthetic recall alongside false positives on clean views.

The audit under `screw_bag.mobile_transplant` replays the saved `mobile_sector` predictions across 341 images per seed. Refitting the new stage at seed 42 gave byte-identical maps and reports. The five-product recount verified 1,568 saved maps. The earlier models were reused. This comparison cannot establish performance on a blind benchmark.

## Finding dark objects with repeating surface texture

The previous insertion model missed structural images 076 and 077 at both seeds. To distinguish poor localization from overly cautious scoring, I compared the strongest response with the synthetic insertion mask before applying the alert threshold. The peak landed inside the edit in 28/60 and 38/60 cases at seeds 42 and 7. Only 3 and 1 passed calibration. Removing the bright-neighborhood exclusion and recalibrating yielded 2 and 1 alerts. Simply removing that exclusion did little.

A wider color network trained on crops from the learned mobile region recovered 41/60 and 31/60 synthetic insertions. It also alerted on clean bags and missed the two real examples. Copying patches can teach a model to recognize the editing process. The real examples shared another visible feature. Both contained repeating detail that was faint against the surrounding material.

The new stage uses the same multiscale convolutional architecture as the repeated-region context model. It receives intensity, local detail and detail divided by a local estimate of contrast. Training uses 96 × 96 crops from the automatically estimated region of motion. Two thirds of each batch contain synthetic patches with varied orientation, spacing, curvature, brightness and opacity. The network predicts the extent of the entire patch. This synthetic texture family is a design choice.

The stage runs only after the previous models abstain. A candidate must exceed the maximum pooled neural response on clean validation views. Some ordinary bright parts also exceed that limit. The final check requires median intensity below the median of the normal validation interiors, 67 at both seeds. Without this check the network also alerted on two previously clear good bags at seed 42 and one at seed 7.

| Screw bag run | Structural Dice | Mean structural Dice | Structural misses | Logical Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Prior, seed 42 | 81.29% | 67.19% | 11/82 | 93.19% | 92.96% |
| With texture learning, seed 42 | 82.01% | 69.06% | 9/82 | 93.19% | 92.97% |
| Prior, seed 7 | 79.84% | 66.79% | 11/82 | 92.51% | 92.29% |
| With texture learning, seed 7 | 80.56% | 68.68% | 9/82 | 92.51% | 92.30% |

The only changes were the two motivating images. Seed 42 recovered 711/1,552 annotated pixels on 076 and 1,165/1,197 on 077. Seed 7 recovered 748 and 1,169. The network still misses much of the first object's outline. Refitting the new stage at seed 42 produced identical maps and reports. The audit under `screw_bag.mobile_wave` reuses upstream `mobile_transplant` decisions for all 341 images. The five-product recount verified 1,568 saved maps. This is a retrospective comparison on two known errors.

The `wave_check` control uses elliptical patches on validation views. Each pair has identical boundaries and intensity histograms. One patch contains parallel sinusoidal stripes and the other shuffles those same pixels. The two fits localized all 60 striped patches with mean Dice of 90.98% and 90.26%. They also localized 49 and 59 shuffled patches with mean Dice of 74.89% and 88.90%. Both patches are artificial anomalies. This control supports sensitivity to dark inserted material but gives weak evidence for specifically learning periodicity, especially at seed 7.

A training control replaced half of the clean crops in each batch with shuffled insertions labeled as clean. Both seeds then recovered 60/60 striped validation edits and 0/60 shuffled edits. At seed 42 the scores on 076 and 077 fell to 2.98 and 3.35, both below the new validation maximum of 3.97. Seed 7 retained both. The control demonstrates that the synthetic distinction can be learned. It also shows why the synthetic result alone is insufficient to justify replacing the detector.

## Distinguishing an extra component from a touching fragment

An inventory alert identifies an overfilled zone. It leaves a localization question open. If two ordinary parts share the zone, both belong in the alert. If a foreign piece touches an intact part, only the foreign piece belongs in the damage mask. The earlier color model joined the two in structural image 055. It also missed faint edges on ordinary parts in logical images.

The new convolutional model trains on pairs made from the normal moving components. A pasted intact copy has an empty insertion target. A synthetic rectangular insertion colored like a normal component has a target covering the insertion. The network sees only the resulting image. For a single extra zone, a strong prediction can select one component after morphological opening separates narrow bridges. Multiple extra zones retain their inventory alerts. When no single insertion is selected, nearby pixels with sufficient contrast against the temporal median can extend the mask. The contrast cutoff is the 80th percentile of training residuals. The opening and recovery radii scale with the typical foreground area. These are designed rules. The network learns the insertion evidence.

| Seed and stage | Logical | Mean logical | Combined | Structural | Mean structural |
|---|---:|---:|---:|---:|---:|
| 42, stationary | 92.91% | 89.89% | 92.70% | 79.35% | 74.10% |
| 42, identity and edges | 93.26% | 90.91% | 93.06% | 80.32% | 74.49% |
| 7, stationary | 91.48% | 86.04% | 91.27% | 75.52% | 66.93% |
| 7, identity and edges | 92.32% | 88.31% | 92.09% | 75.52% | 66.93% |

Edge recovery improved all 31 changed logical maps at seed 42 and all 29 at seed 7. At seed 42 the additional 34,304 predicted pixels included 22,816 correct pixels. The only structural change was image 055 at seed 42. Selection reduced false positives from 846 to 29 while losing 21 correct pixels. Dice rose from 63.94% to 95.64%. At seed 7 the earlier context network had already separated this piece. Neither seed changed the zero-overlap count or any normal map. These data support a logical boundary improvement and provide only one example for the structural correction.

Each fit used normal images and replayed the saved `stationary` decisions over all 310 images. The new stage was trained twice at seed 42. The resulting maps and reports matched byte for byte. This repeat covers the new stage only. The five-product audit recounted 1,568 saved maps and matched the archived results, including `pushpins.zone_identity`. Inspection of benchmark errors and comparisons of boundary settings informed development. A blind test is still needed.

## Recovering the full outline of an inserted part

Ranking structural errors by false positives plus missed pixels across two seeds exposed a recurring problem. A strong response on a colored body often stopped before the thin metal extension. In image 062, the two runs found 646 and 373 of 928 annotated pixels. A similar partial response occurred on textured foreign objects. The previous network saw isolated recolored parts during training. During evaluation a neighboring intact part often remained visible.

The new network trains on normal components pasted into other occupied regions. Random changes to the body color preserve thin low-contrast features. Additional examples include noisy rectangular insertions and localized stains. The input combines the color image, a deliberately incomplete or oversized mask and the difference from a temporal median. The learning target covers the full insertion or just the stain. A crop centered on the proposed damage lets the network see across the edge of a learned region.

The first version sometimes selected an unrelated neighboring component and extended a stain across an entire part. The final version requires enough ordinary material outside the proposed damage in the same learned region. It keeps only the connected prediction with the greatest overlap with the original alert and requires agreement on more than half of the alert. These safeguards and the synthetic edit families remain hand designed.

| Pushpin experiment | Structural Dice, seed 42 | Structural Dice, seed 7 |
|---|---:|---:|
| Previous identity and edge model | 80.32% | 75.52% |
| Insertion training alone | 78.15% | 78.14% |
| With stain examples | 79.89% | 77.46% |
| With ordinary material and overlap checks | 81.76% | 78.84% |

At each seed, 15 structural images improved and five regressed. Mean structural Dice rose from 74.49% to 75.22% at seed 42 and from 66.93% to 68.52% at seed 7. Seed 42 recovered 521 more true pixels and removed 380 false positives. Seed 7 recovered 1,809 more true pixels and added 216 false positives. Neither run changed any normal image or recovered a previously missed defect. Seed 42 left logical predictions unchanged. Seed 7 added eight false pixels to an already missed logical image. Both seeds remain below the structural target.

The new stage was trained on normal images and evaluated by replaying the `zone_identity` decisions for all 310 images. A second fit of the stage at seed 42 produced identical maps and reports. The audit under `pushpins.zone_extent` records changed images, pixel counts and metrics. The five-product recount used 1,568 saved maps. Upstream models were reused. Benchmark feedback informed the checks and this comparison remains retrospective.

## Learning a missing silhouette from visible fragments

At seed 42 the fragment and contrast stages accounted for 3,587 erroneous pixels on 16 pushpin images. The original template often found the correct end but underestimated how much material was missing. On image 018 the inferred direction was reversed. A direct regression experiment estimated the center and direction of the whole part from a crop. Reversals and small position errors reduced the number of correctly localized pixels from 4,223 to 2,385 on these 16 images. That approach was discarded.

The new stage uses the existing alert to estimate a direction from the surviving material toward the break. Two networks learn from artificial cuts of components discovered in normal images.

1. A small network compares a visible silhouette aligned with the proposed direction against its reverse. Training rewards the correct orientation. The detector changes direction only when the relative score exceeds a fourfold preference for reversal.
2. A convolutional network learns the missing pixels from the visible contrast layers. Training perturbs the alignment angle. At inference it averages five nearby orientations in the original image coordinates. The detector keeps predictions above 0.30 and allows weaker support above 0.10 where the template agrees. These settings were compared on the development benchmark.

In a separate validation check, each intact component supplied one artificial cut from either end. Each cut was presented twice, once with a noisy correct direction and once reversed. At seed 42 the model retained 99.12% of correct directions and corrected 98.25% of reversed directions across 114 components. At seed 7 these rates were 100% and 98.03% across 127 components. Mean Dice for the network alone was 79.26% and 79.23%. This measures recovery after a proposed cut and bypasses scene-level detection.

| Pushpins | Structural Dice | Mean structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous, seed 42 | 81.76% | 75.22% | 93.08% | 4/81 |
| Learned silhouette, seed 42 | 82.79% | 76.82% | 93.09% | 4/81 |
| Previous, seed 7 | 78.84% | 68.52% | 92.13% | 12/81 |
| Learned silhouette, seed 7 | 79.57% | 69.94% | 92.14% | 12/81 |

At seed 42, 13 of the 16 changed masks improved and three regressed. At seed 7, ten improved and six regressed. On image 018 the new masks recovered 195 and 215 of the 237 annotated pixels, up from 10 and 1, but still extended too far. Neither seed changed a logical or normal prediction.

The `pushpins.zone_break` audit replays the upstream `zone_extent` decisions over all 310 images. Repeating the new training stage at seed 42 gave byte-identical maps and reports. The five-product recount verified 1,568 saved maps. Benchmark inspection informed the design and this remains a retrospective result.

## Localizing surplus parts in a learned inventory

The screw-bag detector already recognized 12 logical examples with an extra compact part. At seed 42 it highlighted only 17,004 of their 43,188 annotated pixels. Comparing the masks with the images showed that most predictions covered bright reflections. Because the parts are interchangeable, the annotation covers every member of the overrepresented type. On structural image 072, a physically different part had also been assigned to a familiar type. The original prediction overlapped one annotated pixel.

The new stage uses the existing inventory alert. For each learned type, it averages the brightness profiles of normal instances. It estimates the inner and outer edges at one third of the contrast between the dominant peak and each endpoint. At inference it adjusts each center locally to sharpen the profile. It then fills the learned extent of each interchangeable part, preserving the central hole.

To identify a distinct insertion, the detector compares the hidden features of the count network with 1,440 normal examples. The score is the distance to the third nearest neighbor. The highest score among 240 normal validation instances sets the cutoff. The detector singles out a part only if it alone exceeds the cutoff and removing it restores the expected counts of every type. In that case the part supplies its own edge estimates. If a necessary profile has no interior peak, the original prediction stands.

| Screw bags | Logical Dice | Mean logical Dice | Combined Dice | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|---:|
| Previous, seed 42 | 93.19% | 78.18% | 92.97% | 82.01% | 69.06% |
| Updated, seed 42 | 93.34% | 81.37% | 93.13% | 82.58% | 70.14% |
| Previous, seed 7 | 92.51% | 74.56% | 92.30% | 80.56% | 68.68% |
| Updated, seed 7 | 92.66% | 77.35% | 92.46% | 81.14% | 69.75% |

For both seeds, all 13 affected images improved and the other 328 maps stayed identical. At seed 42 the 12 logical masks recovered 39,084 pixels with 41,305 predicted pixels. Their pooled Dice rose from 56.29% to 92.51%. On image 072 both seeds recovered 794 of 984 pixels with 813 predicted. The number of completely missed defects stayed unchanged.

The feature comparison uses the same normal instances and distance calculation for both representations. On image 072 the learned feature distance reached 4.51 against a cutoff of 3.97 at seed 42 and 3.62 against 3.51 at seed 7. Standardized raw profiles stayed below their own cutoffs at both seeds (6.47 versus 6.91 and 6.44 versus 6.65). This single example provides limited evidence for distinguishing unfamiliar insertions. Most of the logical improvement came from estimating full boundaries.

The `screw_bag.mobile_excess` audit reuses the upstream `mobile_wave` decisions. It refits the inventory from normal data and verifies every original surplus mask before applying the correction. A second seed-42 fit produced identical reports and maps. All 1,568 saved maps were recounted across the five products. The radial shape assumption and decision rules remain hand-designed. Inspection of benchmark errors informed the design, so the results are retrospective.

## Learning which faint material belongs to an inserted component

The pushpin detector found the body of an extra pin in an unfamiliar color but often missed its metal point. A full-zone network trained on synthetic insertions also responded to the intact neighbor. Across 20 large structural alerts, adding its positive predictions increased the number of incorrect pixels from 4,029 to 4,263 at seed 42. A separate network predicting just the faint material in the same frame increased that count to 4,684. Neither approach was retained.

The new network trains on normal components with a high-contrast core and an extended region of lower contrast. It sees two crops per component, one along each direction of the principal axis. Randomly obscuring the body color during training encourages the network to follow the visible attachment. Angular perturbations simulate imperfect alignment. At inference each connected prediction receives a score based on the network output and its distance from the axis. Normal training components provide the typical lateral spread, about three pixels. The fifth percentile of intact validation scores supplies the minimum evidence for an attachment.

Only existing damage, detail or mark masks covering at least 65% of a typical component qualify. The network can add pixels where its output exceeds 1.5. The size, contrast, alignment and score rules remain manual choices. The training algorithm receives no product names or annotated defects.

| Pushpins | Structural Dice | Mean structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous, seed 42 | 82.79% | 76.82% | 93.09% | 4/81 |
| With attachments, seed 42 | 83.49% | 77.10% | 93.10% | 4/81 |
| Previous, seed 7 | 79.57% | 69.94% | 92.14% | 12/81 |
| With attachments, seed 7 | 80.70% | 70.41% | 92.16% | 12/81 |

Six structural masks improved at each seed and all other maps stayed unchanged. Seed 42 added 483 correct pixels and 126 false positives. Seed 7 added 649 correct pixels and 72 false positives. The method cannot recover a missed alert.

A control used the same intact validation components that calibrated the cutoff. It replaced the faint material with the normal background while keeping the core and its orientation fixed. At seed 42 the detector accepted 225 of 237 intact examples and zero after erasure. At seed 7 it accepted 234 of 247 intact examples and zero after erasure. Every score decreased. This tests reliance on visible material. The intact acceptance rate follows from calibration, and synthetic erasures cannot establish accuracy on unseen defects.

The `pushpins.zone_attachment` audit replays the upstream `zone_break` decisions over 310 images. Repeating the new training stage at seed 42 produced identical maps and reports. All 1,568 saved maps were recounted for the five-product comparison. The new stage was developed after inspecting benchmark errors, so this is a retrospective result.

## Learning the rough material around a gap

The 15 structural screw-bag images with a boundary alert accounted for 9,967 incorrectly labeled pixels at both seeds. This was the largest group of mistakes by alert type. The original detector looked for exposed background and expanded the resulting gaps by a fixed margin. That left out 6,317 pixels, including rough torn material around the gaps, and included 3,650 extra pixels. A classifier trained on patch statistics confused roughness with edges on nearby hardware.

A convolutional network now learns from 64-pixel square crops of normal training images. A quarter of each batch stays intact. The remaining crops receive a patch of random texture with varying contrast and smoothness inside a random polygon. The network predicts that polygon using grayscale intensity and the differences from two blurred versions of the crop. Normal regions around the synthetic edits provide examples of intact material.

At inference the network averages its predictions over four reflected views. The detector trims one pixel from the original alert and adds connected regions with logits above 0.5 that overlap the original mask by more than ten pixels. This still relies on the existing gap detector and manually chosen thresholds. It cannot initiate an alert.

| Screw bags | Original structural Dice | Trim alone | Trim and learned texture | Mean structural Dice before and after |
|---|---:|---:|---:|---:|
| Seed 42 | 82.58% | 82.54% | 83.65% | 70.14% → 71.22% |
| Seed 7 | 81.14% | 81.09% | 82.19% | 69.75% → 70.83% |

At seed 42, 13 structural images improved and two regressed. The new predictions recovered 1,633 additional correct pixels and removed 1,385 false positives overall. At seed 7, 12 improved and three regressed. The net change was 2,193 additional correct pixels and 568 fewer false positives. Both seeds lost accuracy on shallow tears 012 and 015. Seed 7 also regressed on 010. The only other changed prediction was logical image 092. Its mask shrank but still missed the annotated defect entirely. No normal prediction changed.

The `screw_bag.mobile_boundary` audit replays the upstream `mobile_excess` decisions over all 341 images. Repeating the new training stage at seed 42 reproduced the maps and report byte for byte. The independent recount covered 1,568 saved maps. Benchmark inspection and threshold comparisons informed the design, so these results remain retrospective.

## Learning the outline of a color change across two layouts

The next largest group of screw-bag structural errors contained 7,558 incorrect pixels on 17 color alerts. A stained surface could have a faint edge or a normal center. The previous color envelope sometimes missed the edge or filled in the center. Small changes on pushpins also produced inaccurate outlines, especially when only part of a component changed color.

The same refinement now follows both the moving inventory and repeated-zone detectors. Each fit draws local average colors from that product's normal training images. A small neural network distinguishes these observations from random perturbations of the three color channels. It sees brightness and two channel differences. No product name or component coordinates enter the network.

The surrounding procedure measures the 99.5th percentile of the difference between the strongest and weakest channels in normal pixels. A quarter of this value divided by 255 gives the fraction of a local peak required to include a pixel. This worked out to 3.92% for the mostly neutral screw bags and 20% for pushpins. Pixels already in the alert require 85% of that threshold. The procedure keeps only connected regions supported by the alert. Size and confidence checks preserve the previous result if the color evidence is weak or the proposed change is too large.

| Product and seed | Previous structural Dice | Same cutoff inside and outside | Lower cutoff inside | Mean structural Dice before and after |
|---|---:|---:|---:|---:|
| Screw bags, 42 | 83.65% | 84.70% | 84.68% | 71.22% → 73.61% |
| Screw bags, 7 | 82.19% | 83.18% | 83.23% | 70.83% → 73.29% |
| Pushpins, 42 | 83.49% | 83.70% | 83.71% | 77.10% → 77.72% |
| Pushpins, 7 | 80.70% | 80.68% | 80.73% | 70.41% → 70.57% |

The lower cutoff inside an alert improved pooled and mean structural Dice over the previous detector in all four comparisons. On screw bags, 14 images improved and one regressed at each seed. At seed 42 the detector recovered 1,934 additional correct pixels and removed 867 false positives. On pushpins eight images improved and seven regressed at each seed. One more outline changed at seed 42 with unchanged Dice. At seed 7 the detector lost 120 correct pixels and eliminated 205 false positives. The small pooled gain on pushpins therefore comes with a loss of recall at that seed. No normal or logical mask changed, and the number of complete misses stayed the same.

The two `color_evidence` audits replayed the upstream `mobile_boundary` and `zone_attachment` predictions across 341 and 310 images respectively. Repeating the new training step at seed 42 gave identical reports and masks for both products. The five-product audit recounted 1,568 saved maps. Each product used its own normal training set. The choice of alert types, cutoffs and size checks still reflects manual design and inspection of benchmark errors. This comparison tests a shared refinement on two known products. Transfer to a new product remains unverified.

## Learning whether a reflection covers an entire landmark

The largest completely missed structural defect on screw bags covered 1,545 pixels. The damaged head still had a bright highlight. After aligning the paired parts, the visible difference was how far that highlight extended across the head. An early network trained to find rough patches also reacted to nearby parts. An aligned texture classifier still missed the damaged head. This motivated testing whether a partial loss of reflectivity could be distinguished from an overall change in exposure.

The detector first checks that the two observed lengths agree with the learned pair. It aligns each landmark with its attached part and estimates the typical footprint from the median of intact training views. For each column near the landmark it records the strongest local reflection. It keeps as many of the brightest columns as the estimated core width and divides by the strongest response. The network learns to distinguish these normal profiles from copies with one end partially dimmed. A single high peak can survive this edit while the number of well-lit columns falls.

The highest score on eligible normal validation profiles sets the cutoff. The check runs only when earlier stages have made no prediction. A positive result projects the learned footprint back onto the image. This estimates the affected component and can include intact pixels within it.

| Screw bags | Structural Dice | Mean structural Dice | Structural misses | Combined Dice |
|---|---:|---:|---:|---:|
| Previous, seed 42 | 84.68% | 73.61% | 9/82 | 93.18% |
| With reflection check, seed 42 | 85.03% | 74.51% | 8/82 | 93.18% |
| Previous, seed 7 | 83.23% | 73.29% | 9/82 | 92.50% |
| With reflection check, seed 7 | 83.58% | 74.19% | 8/82 | 92.51% |

Both seeds changed only structural image 035. The prediction covered 1,205 pixels and recovered 1,016 of the 1,545 annotated pixels, giving 73.89% Dice on that image. All 340 other predictions stayed unchanged. At seed 42 the structural total reached 122,819 correct pixels, 140,793 predicted pixels and 148,078 annotated pixels. The resulting 85.0338% narrowly exceeds the target. Seed 7 remains below 85%.

The control reduced brightness by 40% across either the entire profile or its second half. At seed 42 all 112 eligible validation profiles triggered an alert after partial dimming and none did after uniform dimming. Seed 7 gave the same pattern on 108 profiles. Uniform scaling cancels in the normalization. Partial dimming resembles the synthetic training task, and the same intact profiles supplied the cutoff. This control does not measure real-world sensitivity.

The `screw_bag.paired_reflection` audit refitted the landmark, pair, length and reflection models from normal images and replayed the other `color_evidence` decisions over all 341 images. Repeating the fit at seed 42 produced identical maps and reports. The five-product audit recounted 1,568 saved maps. Benchmark inspection motivated the design, and the change rests on a single known defect. The projection, eligibility rules and synthetic edits remain manually designed.

## Learning which end carries a faint extension

A pin beside a divider could appear to point backwards. The earlier alignment chose the direction from faint pixels, which sometimes included the divider. Cropping at the zone boundary could also hide the tip. This mattered for both missed bends and oversized outlines around short tips.

The new ranker trains on normal components with a narrow, nearly continuous extension. It sees a central crop and its 180-degree rotation and learns to give the forward view a higher score. At inference it averages the ranking margin across reflected views. The extension detector then reads the selected direction in the original image, including pixels beyond the zone. A margin below log(19) makes the ranker abstain. This manually chosen margin removed a false alarm on a normal seed 7 test image during development. The margin has no calibrated probability interpretation.

A new alert requires a score above the largest normal validation score plus three standard deviations. An existing silhouette can shrink when more than half of the directed mask overlaps it. A one-pixel allowance protects the boundary. All other event types pass through unchanged.

| Seed | Structural Dice | Mean structural Dice | Structural misses | Changed maps |
|---|---:|---:|---:|---:|
| 42 | 83.71% → 84.24% | 77.72% → 79.10% | 4 → 3 | 4 |
| 7 | 80.73% → 81.10% | 70.57% → 71.56% | 12 → 11 | 1 |

The replay used the saved `color_evidence` decisions, rebuilt the extension network from normal data for each seed and trained the ranker. Repeating the ranker training at seed 42 with the same extension weights reproduced all 310 maps and the report byte for byte. All four changed masks at seed 42 improved. Both seeds recovered the same previously missed bend. No normal or logical map changed. The seed 42 structural masks covered 27,772 of 32,867 annotated pixels with 33,070 predicted pixels. The three remaining complete misses involve damage to the broad ends of components. At this stage the structural target remained open.

The archive stores these results under `zone_direction`. Add `--no-zone-direction` to the direction-stage command below to reproduce the preceding control. The experiment used benchmark feedback and a manually defined crop and selection rule. It provides evidence for learned orientation on this benchmark only.

## Learning partial damage and limiting reconstruction across dividers

The three structural images with no overlap at seed 42 contained chipped ends. The detector could recognize a long missing section while overlooking a small loss of width. Directly comparing silhouettes to their nearest normal neighbors ranked several intact components beside dividers above all three chips. A first classifier trained on severe synthetic cuts also missed two chips.

The revised classifier uses a wider range of partial cuts. It measures the width of aligned normal components, finds an end wider than the middle and narrows the end to 54–84% of its observed width before feathering the cut. A convolutional network learns to distinguish these edits from intact crops. Both directions are evaluated, with scores averaged across vertical reflections. The highest normal validation score or zero, whichever is larger, sets the alert threshold. Only images without an earlier alert qualify. The predicted region uses the average normal end shape aligned with the visible end, so it can include undamaged pixels.

A separate error arose when a reconstructed fragment extended into a neighboring compartment. The new boundary check measures bright separators in the median normal image around each learned region. It ignores incidental contact below 10% of the mask. If at least 25% of the mask crosses the separator center, it keeps the ambiguous strip and removes only pixels beyond it. Otherwise it stops at the near edge. The classifier learns from normal data. The separator calculation and the contact thresholds are hand-designed.

| Seed | Stage | Pooled structural Dice | Mean structural Dice | Zero overlap | Changed maps |
|---|---|---:|---:|---:|---:|
| 42 | Direction | 84.24% | 79.10% | 3/81 | — |
| 42 | Partial damage | 84.51% | 81.40% | 0/81 | 3 |
| 42 | Boundary | 85.15% | 82.09% | 0/81 | 5 |
| 7 | Direction | 81.10% | 71.56% | 11/81 | — |
| 7 | Partial damage | 81.40% | 73.82% | 8/81 | 3 |
| 7 | Boundary | 81.96% | 74.46% | 8/81 | 4 |

For each stage we replayed the preceding decisions on 310 images at each seed. Repeating each seed 42 stage reproduced every map and the report byte for byte. Neither stage changed normal or logical maps. All changed images improved at both seeds. At seed 42 the chip check recovered 393 of the 528 annotated pixels on the three missed images and marked 715 pixels. The boundary check removed 549 false positives and 39 true positives. The final structural masks contain 28,126 true positives, 33,197 predicted pixels and 32,867 annotated pixels. The archive records the two stages as `zone_chip` and `zone_boundary`.

The two effects are distinct. All structural images had some overlap before the boundary correction, yet pooled Dice only passed after that correction. Benchmark failures influenced the edit range and the boundary rules. Performance on a blind sample remains unknown.

## Learning damage along a connection between landmarks

At seed 42 the paired-landmark branch missed 38 of 85 structural defects. A scratched connection can still have the expected class, width and relative position. A preliminary network trained on edited color patches in unaligned images also responded to the patterned background. The more promising experiment used the connection itself as the reference frame.

The new step reuses StripNet from the earlier composition experiment. It obtains the span from the two learned landmarks and selects the dominant material from the learned color classes between them. The sample follows its estimated centerline and interpolates across small gaps. Its width scales with the observed density in normal examples. StripNet learns to outline synthetic changes to normal cross-sections. Normal training and validation scores set separate limits at different distances from the ends. The step only runs when the existing detector has no alert.

| Seed | Structural Dice | Mean structural Dice | Structural misses | Logical misses | Additional normal alerts |
|---|---:|---:|---:|---:|---:|
| 42 | 86.28% → 86.44% | 43.57% → 52.31% | 38 → 26 | 4 → 3 | 0/119 |
| 7 | 86.33% → 86.52% | 43.63% → 53.36% | 39 → 25 | 5 → 4 | 1/119 |

The comparison replayed all 312 decisions from `endpoint_refinement` at each seed, fitting the landmarks and strip model again from normal images. A second seed 42 fit reproduced the maps and report byte for byte. A fresh end-to-end seed 42 fit also matched all 312 maps, the region overview and every per-image metric and event. Of 15 changed maps at seed 42, 13 gained overlap. A logical alert and a structural alert missed their annotated pixels. At seed 7 the model gained overlap on 15 of 17 changed maps, missed one structural defect despite raising an alert and flagged 79 pixels in one clean image. The archive stores these results under `link_surface`.

The learned detector still depends on a manually chosen centerline procedure and on the presence of two landmarks with consistent connecting material. Both the choice of experiment and the analysis of residual misses used benchmark feedback.

## Checking apparent losses against visible material

At seed 7 five clean pushpin images triggered the same template alarm. The predicted masks traced thin outlines of intact parts next to dividers. A sixth outline in a damaged image prevented the surface detector from reporting damage elsewhere. All six images retained a normal amount of strongly colored material.

The final check uses the smallest amount of strong material observed across the normal validation regions and the median radius of that material. It questions an unresolved template prediction when the predicted region has less than half the normal radius and every region still contains at least the validation minimum. In those cases the existing neural surface detector searches the whole image. The half-radius rule is a manual choice. An earlier confirmed fragment or silhouette bypasses this check.

Two seed 7 replays refitted the surface and color networks and reproduced all 310 maps and the report byte for byte. The check removed 1,113 false positive pixels on five normal images. It also replaced a misplaced mask with a 273-pixel prediction covering 261 of 270 annotated pixels. Structural Dice rose from 81.96% to 84.15%, mean structural Dice from 74.46% to 75.65%, and complete structural misses fell from eight to seven. No seed 42 image reached this fallback. All seed 42 maps and the report stayed identical. A fresh seed 42 run through the boundary stage reproduced all 310 maps, the region overview and the report byte for byte. The archived comparison is `completion_check` against `zone_boundary`.

### Can two seeds compensate for one another?

Before the mobile material check, a diagnostic combined the two saved masks per image using the same operation across all five products. Union raised pooled pushpin structural Dice to 85.59% but dropped screw bags to 83.63%. Intersection reached 85.01% for screw bags and 83.64% for pushpins. Union reduced complete structural misses on breakfast boxes to 24 and on connectors to 25. Neither operation met all 15 pooled goals. These diagnostic combinations are excluded from the detector and headline tables.

## Checking whether a suspected object has the expected material

Two clean screw bags contributed 5,149 false positive pixels at seed 7. The detector mistook packaging edges and folds for damage or unexplained objects. The new check only applies to those two broad alert types. Other checks, including explicit enclosure damage and local component faults, remain separate.

A small convolutional classifier learns from 40 random 16 × 16 grayscale patches per normal training image. The brightest tenth by peak intensity supplies provisional examples of reflective material. The remaining patches supply negatives. At inference it scores neighborhoods around the proposed pixels. The mean logit of the strongest 5% must reach log(9) to keep the proposal. This manually chosen margin is uncalibrated. The design assumes that plausible contents have distinctive reflections. A nonreflective foreign object could be missed.

| Seed | Structural Dice | Logical Dice | Combined Dice | Clean alarms removed |
|---|---:|---:|---:|---:|
| 42 | 85.03% → 85.03% | 93.34% → 93.36% | 93.18% → 93.20% | 0 |
| 7 | 83.58% → 85.06% | 92.66% → 92.76% | 92.51% → 92.60% | 2 |

The experiment replayed 341 saved decisions per seed. The seed 7 repeat reproduced the report and every map byte for byte. Every removed mask had zero overlap with the annotation. One seed 42 and two seed 7 logical masks disappeared, so these images still count as misses. No defective image gained overlap and mean per-image Dice stayed unchanged. The gain came entirely from fewer false positive pixels.

For comparison, thresholding only the brightest pixel inside each mask would have rejected a seed 42 structural mask with 666 true positives. Requiring at least 5% of the same 16 × 16 neighborhoods to reach the training brightness cutoff would have dropped a seed 7 logical mask with 100 true positives. Both were retained by the learned check. These retrospective comparisons informed our interpretation. The archive stores `mobile_material` against `paired_reflection`.

## Checking the reach of a faint extension

At seed 7 every remaining structural miss involved a thin extension. The original detector asked whether a segmentation score exceeded the strongest responses on clean images. A nearby divider could produce a larger score than a real break. The new fallback uses a separate observation to decide whether to trust the segmentation.

The learned direction selects the forward view of each component. The check measures the strongest material contrast across the extension at each position, then finds the weakest ten-column average along it. A sustained loss of material produces a low value even when the network assigns a modest score to the damaged pixels. The alert cutoff is half the smallest value on normal validation images. In the two runs it was 9.95 and 9.60. The lowest values on normal test images were 15.6 and 16.0. All seven missed tips at seed 7 were below 3.2.

The existing extension network predicts the mask in the aligned frame, averaging logits over two reflected views. A bend can involve both the observed and the expected paths. Wider responses therefore receive a more inclusive outline. The initial prototype measured the full vertical span of the positive pixels. A stray response widened one straight break to 194 pixels. Measuring the span between the 10th and 90th percentiles reduced that prediction to 118 pixels. Structural Dice rose from 84.94% to 85.02%. The benchmark informed this change, and the margin above 85% is small.

| Seed | Structural Dice | Mean structural Dice | Structural misses | New normal alerts |
|---|---:|---:|---:|---:|
| 42 | 85.15% → 85.15% | 82.09% → 82.09% | 0 → 0 | 0 |
| 7 | 84.15% → 85.02% | 75.65% → 82.56% | 7 → 0 | 0 |

The replay used the saved `completion_check` decisions. The new check only considered images without an earlier alarm. At seed 42 those were all normal images, and none reached the outline step. At seed 7 two fits of the direction and extension networks produced byte-identical maps and reports. All seven changed masks improved and covered 629 of 796 annotated pixels with 829 predicted pixels. The complete seed 7 structural count is 27,329 hits among 31,420 predicted and 32,867 annotated pixels. The archive stores this stage under `zone_reach`.

Both seed audits use the same test images. The results show sensitivity to initialization and repeatability on the development benchmark. Generalization to unseen products and automatic discovery of the reasoning procedure remain open.

## Can the same network learn matching and complementary parts?

Cluster numbers are arbitrary. If two views of a normal object independently assign a type the numbers 1 and 2, comparing those numbers directly flags a nonexistent defect. The earlier connector detector avoided this problem by assigning the middle region the global image labels. The screw-bag detector explicitly required two different profile types. These assumptions made the relationship depend on how each detector encoded its parts.

The connector detector now clusters the color histograms of the region between the landmarks independently. It uses the same silhouette procedure as the whole-image model. At seed 7 the 360 normal training examples yielded three equally frequent triples of left, right and middle codes. They were (0, 0, 0), (1, 1, 2) and (2, 2, 1). The last two combinations show why a numeric equality test fails.

`Compatibility.learn` trains the same small neural predictor separately on each set of normal observations. Given one part's code, its embedding and a linear decoder predict another part's code. A fifth of the training images is reserved for checking predictions before adding reversed copies of exchangeable pairs. This split checks the relationship predictor only. The visual encoders have already seen the normal training images. The method retains a relationship when both directions achieve at least 90% accuracy and beat the most frequent answer by at least 15 percentage points. At inference it looks up the network's predictions for each code. Each endpoint can use the other views' predictions to select candidate heights for a repair.

For screw bags the same procedure sees both orders of each pair. The initial profiles differed in 356 of 360 training bags at seed 42 and 358 at seed 7. The network learned to predict the opposite type. We also apply the predictor to the aligned training profiles and the measured lengths before accepting a pair as normal.

### Control with independent local codes

For each of 60 normal validation connectors, keep the endpoint codes fixed and replace the middle code with each of the two alternatives. This creates 120 code substitutions per seed. The control compares numeric equality and learned predictions on exactly the same observations.

| Seed | Decision | Normal accepted | Substitutions rejected |
|---|---|---:|---:|
| 42 | Numeric equality | 60/60 | 120/120 |
| 42 | Learned | 60/60 | 120/120 |
| 7 | Numeric equality | 20/60 | 80/120 |
| 7 | Learned | 60/60 | 120/120 |

At seed 7 the learned mapping avoided 40 false alarms and caught 40 additional substitutions. At seed 42 both methods agreed. These are code substitutions, with no pixels changed. The validation images also participate in model selection. This experiment measures sensitivity to cluster numbering and does not establish an increase in benchmark Dice.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.compatibility_check "$WORK/splicing_connectors" --seed "$seed"
done
"$PY" -m unittest tests.test_compatibility
```

The full detector reproduced all 312 connector maps and 341 screw-bag maps at each seed. The 1,306 encoded PNG comparisons were byte identical to the archived `link_surface` and `mobile_material` runs. Every per-image event and metric also matched. Recounting the original masks across all five products confirmed the 15 pooled thresholds at both seeds. The gain here is robustness to independent code numbering. Per-image localization remains unchanged.

The predictor still assumes a reliable one-to-one relationship between codes. The connector detector still expects two endpoints, a middle region and the same number of local and global modes. The screw-bag detector retains a preference for stable counts, two length ranges and explicit repair geometry. A model that discovers these roles and handles several valid alternatives for the same context remains an open problem.

## Finding a thin crack on a normally smooth surface

The seed 42 detector completely missed 25 of 90 structural breakfast-box defects. An initial experiment trained on simulated cuts with shadows in the discovered fruit crops. It recovered none of the missed defects and introduced clean alarms. Looking for unusually smooth texture also failed. The tray divider provided a different clue. Its narrow crack created an abrupt local change in slope where ordinary images had a smooth transition. A single global threshold would also highlight the surrounding cereal.

`EdgeRepair` estimates the mean and variation of local edge strength at each position from every fifth normal training image. It measures the absolute Laplacian after smoothing and discounts strong background gradients. Only peaks stronger than the largest normal validation peak can trigger a repair. A small convolutional network learns to trace marks around these peaks using bright and dark bent lines added to normal crops. The network receives signed and absolute curvature and deviation from the local reference. No product coordinates enter this check.

The shared detector invokes it only when the earlier stages produced no events and no pixels above the operational threshold. A detector can return positive pixels with an empty event list. Checking both conditions preserved a correctly localized bottle defect.

| Breakfast-box structural image 003 | Predicted pixels | Overlap with 363 annotated pixels | Dice |
|---|---:|---:|---:|
| Previous result | 0 | 0 | 0% |
| Edge peaks alone | 52 | 46 | 22.17% |
| Connected expansion at half the cutoff | 136 | 122 | 48.90% |
| Learned mask, seed 42 | 376 | 245 | 66.31% |
| Learned mask, seed 7 | 520 | 315 | 71.35% |

Fresh end-to-end runs on all 275 breakfast-box images per seed changed only that map. The other 274 PNGs per seed were byte identical. The new stage was also fitted separately on every category and applied to the archived primary predictions and event lists for 1,568 images per seed. This produced identical new crack maps and no changes elsewhere. The pixel recount used the original annotations. The archive entry is `breakfast_box.edge_repair`.

| Seed | Structural pooled Dice | Mean structural Dice per image | Structural misses |
|---|---:|---:|---:|
| 42, previous | 87.5205% | 49.65% | 25/90 |
| 42, updated | 87.5260% | 50.39% | 24/90 |
| 7, previous | 87.2929% | 47.48% | 30/90 |
| 7, updated | 87.2988% | 48.27% | 29/90 |

**The evidence is limited to one real defect.** Test failures informed the choice of features and the extent of mask expansion. To check sensitivity, `edge_check` calibrates on alternating normal validation images and adds eight new arcs to each of the other 31 images. These are 248 edits of 31 backgrounds. The check evaluates the edge module in isolation.

| Method | Overlapping masks, seed 42 / seed 7 | Mean Dice, seed 42 / seed 7 | Clean alarms per seed |
|---|---:|---:|---:|
| Edge peaks | 2 / 2 | 0.06% / 0.06% | 1/31 |
| Connected expansion | 2 / 2 | 0.29% / 0.29% | 1/31 |
| Learned mask | 2 / 2 | 0.23% / 0.24% | 1/31 |
| Experimental pooled evidence | 7 / 21 | 0.78% / 2.62% | 0/31 |

The peak requirement misses most curves. The experimental alternative averages positive network scores weighted by edge strength over a nine-pixel window at half resolution. It uses 1.5 times the maximum over additional normal training views and the calibration subset. This helped on the synthetic arcs, but a normal connector at seed 7 exceeded that threshold under full calibration. The alternative stays in the diagnostic. Both controls were explored during development. The synthetic scores cannot establish generalization.

Run the following with a separate output directory for each configuration. Use `--no-edge-repair` to reproduce the previous decision.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.edge_check "$WORK/breakfast_box" --seed "$seed"
    "$PY" -m normal_parts "$WORK/breakfast_box" "$WORK/edge-$seed" --shared-components --seed "$seed"
    "$PY" -m normal_parts.report --run "$WORK/breakfast_box" "$WORK/edge-$seed"
done
```

## Which parts account for an extra item?

At seed 42, five of eight completely missed logical screw-bag defects contained a surplus elongated part. The detector often found three plausible landmarks. It tested the relationship between only the two highest-ranked views. A correct pair could hide a third object. Local surface alarms sometimes highlighted a small reflection on the wrong component.

A simple count was unreliable. Counting every landmark above the existing cutoff gave surplus alarms on two good bags and nine structurally damaged bags at seed 42. The corresponding counts were four and ten at seed 7. A broken or unusually shaped part can produce more than one strong response.

### Learning from normal inventories

1. Align each candidate in its own coordinate frame at the learned landmark scale. CountNet groups normal profiles using the stability of their counts. It found two types with one of each in the usual inventory.
2. Train a convolutional classifier on the confident type assignments and a distractor class from the spare proposal in each normal image. The network sees one image crop at a time. It does not receive rank, location, a product name or a length label.
3. Learn each type's outline by separating the dominant connected foreground in its median aligned image. The shared interior gives a check for continuous visible material. Normal validation images set the response floor and the minimum classification margin. Predicted type counts agreed with the usual inventory in 60/60 and 58/60 validation bags.
4. When a single strong proposal has an unreliable axis, compare 120 directions using the trained classifier. Realign to the observed centerline and classify again. Reject overlapping supports. If removing any one of several equivalent instances restores the normal inventory, highlight all such instances. The mask includes a one-cell margin for landmark localization error.

The normal position distribution helps distinguish a weak part from printed markings. When the expected number of confident parts has the wrong type counts, inspect lower-ranked peaks up to twice the normal count. A weak candidate needs two nearby normal training observations within one landmark radius. The missing type must survive classification and realignment at two or more nearby placements. Keep the intersection of their predicted repairs. This search is available for the landmark network that provides additional ranked peaks.

### Results on 341 screw-bag test images per seed

| Seed and stage | Pooled logical Dice | Mean logical Dice | Logical misses | Combined Dice | Structural Dice |
|---|---:|---:|---:|---:|---:|
| 42, previous | 93.36% | 81.37% | 8/137 | 93.20% | 85.03% |
| 42, strong proposals | 93.92% | 87.62% | 4/137 | 93.75% | 85.03% |
| 42, with recovery | 93.98% | 88.28% | 3/137 | 93.81% | 85.03% |
| 7, previous | 92.76% | 77.35% | 13/137 | 92.60% | 85.06% |
| 7, strong proposals | 93.32% | 83.41% | 9/137 | 93.15% | 85.06% |
| 7, with recovery | 93.40% | 84.07% | 8/137 | 93.23% | 85.06% |

At both seeds the same 12 logical masks improved. No other predictions changed. Across those 12 images, seed 42 recovered 94,959 of 101,990 annotated pixels, up from 7,190. Mean Dice on the changed images rose from 11.36% to 90.19%. At seed 7 the corresponding count rose from 8,407 to 94,425 and mean Dice from 13.33% to 89.99%. These subset means describe cases selected by a change in prediction. The table above includes all 137 logical defects and pools normal predictions into the pooled metrics.

The `screw_bag.surplus_views` entry in `normal_parts_composition_results.json` records the results. Four full runs covered all 341 bags with and without lower-ranked recovery at both seeds. An independent replay refitted the landmarks and classifier, applied the surplus decision to the archived primary maps, encoded and reloaded the changed PNGs in memory, and counted predicted, annotated and overlapping pixels. The changed mask hashes and aggregate metrics matched the corresponding full runs. Repeating the final replay reproduced the same hashes and counts. All 329 other maps at each seed matched the previous PNGs byte for byte. The other four products retained their archived evaluations. The check is limited to the benchmark used during development.

On logical image 052 an axis initially ran across adjacent parts. Searching alternative directions recovered the object. On 058 the missing type appeared at the fourth peak at both seeds. The location check also rejected a candidate in the printed region of image 002 at seed 7. These examples informed development. The margin, search range, overlap veto and continuity check are engineered choices. Evidence is limited to one surplus at a time in this freely moving layout. The experiment does not establish transfer to an unseen product.

To compare the updated model with the previous one, use the same normal data and seed for each pair of runs. Use `--no-surplus-recovery` in place of `--no-surplus-views` for the intermediate strong-proposal control.

```bash
for seed in 42 7; do
    root="$WORK/screw_bag"
    "$PY" -m normal_parts "$root" "$WORK/before-$seed" --shared-components --seed "$seed" --no-surplus-views
    "$PY" -m normal_parts "$root" "$WORK/after-$seed" --shared-components --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$WORK/before-$seed"
    "$PY" -m normal_parts.report --run "$root" "$WORK/after-$seed"
done
```

## Repeats and ablations

The original five-category run reproduced the three earlier categories’ maps. The material and inventory models were subsequently extended. Before adding BoundaryNet and SurfaceNet, repeating the breakfast-box, pushpin, screw-bag and connector fits with seed 42 yielded identical maps and reports. The audit independently recounted all five categories. For example, the pushpin structural result used 28,587 true positive pixels, 34,304 predicted pixels and 32,867 annotated pixels. The resulting Dice was 2 × 28,587 / (34,304 + 32,867) = 85.12%.

| Product and run | Logical | Combined | Structural |
|---|---:|---:|---:|
| Juice bottle, seed 7 | 86.44% | 86.28% | 85.23% |
| Breakfast box, seed 7 | 87.68% | 87.78% | 87.27% |
| Screw bag, seed 7 | 94.79% | 94.60% | 85.34% |
| Pushpins, seed 7 | 92.85% | 92.73% | 85.19% |
| Earlier pushpins, seed 42 without relationship alarms | 1.35% | 3.69% | 78.44% |
| Connectors, seed 7 | 95.84% | 95.47% | 88.65% |
| Earlier connectors, seed 42 without relationship alarms | 85.07% | 85.16% | 86.58% |

The earlier single direction regressor gave 85.14% structural Dice on pushpins at seed 42 and 84.90% at seed 7. The later model averages five estimates and uses a cross-shaped dilation for surplus objects. Both tested seeds passed, with little margin. The ablations predate BoundaryNet and SurfaceNet. They disable occupancy alarms for pushpins and both context and offset alarms for connectors. They measure the combined contribution of those decisions. Geometric checks remain active.

## Does the camera orientation matter?

I rotated all normal training, calibration and test images 90 degrees clockwise, refit from scratch at seed 42, then rotated the predictions back. With the original cell ordering, only 211 of 310 pushpin maps matched the originals. A quarter turn changed the sequence of cells and the frame used for local comparisons. Choosing the axis with more compartments as the horizontal axis restored all 310 maps exactly. The connector model uses the direction separating its two learned supports. All 312 connector maps matched as well.

This tests a single clockwise quarter turn on two layouts. It does not establish robustness to arbitrary angles, square grids or different cameras.

## Reproduction

Use the [normal parts environment](NORMAL_PARTS.md). Keep the source archives outside the workspace. The preparation command streams photographs and masks at a 640-pixel long side. Reuse prepared data if already available. Use a fresh output directory for each run.

```bash
export OPENBLAS_NUM_THREADS=1
PY=.artifacts/vision/bin/python
WORK=.artifacts/five
for name in breakfast_box screw_bag pushpins splicing_connectors; do
    "$PY" -m normal_parts.prepare "../$name.tar.xz" "$WORK"
done
runs=()
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}; do
    out="$WORK/run_$(basename "$root")"
    "$PY" -m normal_parts "$root" "$out" --composition --seed 42
    runs+=(--run "$root" "$out")
done
"$PY" -m normal_parts.report "${runs[@]}" > "$WORK/summary.json"
for name in pushpins splicing_connectors; do
    "$PY" -m normal_parts.reorientation "$WORK/$name" "$WORK/run_$name/report.json" --composition
done
```

To check whether the tip estimates remain stable when the initial proposals shift, run the following command on the normal training and validation sets.

```bash
"$PY" -m normal_parts.pose_check "$WORK/screw_bag" --seed 42
```

To replay the learned patch range check with raw features, use the matching report from the same seed.

```bash
"$PY" -m normal_parts.range_check "$WORK/breakfast_box" "$WORK/run_breakfast_box/report.json"
```

To repeat the straight-line control, run the following command and repeat with a separate output directory for seed 7.

```bash
"$PY" -m normal_parts "$WORK/splicing_connectors" "$WORK/straight42" --composition --straight-strip --seed 42
```

To compare learned and axis-aligned material boundaries, run the rotation check on normal images at both seeds.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.region_check "$WORK/breakfast_box" --angle 45 --seed "$seed"
done
```

To compare the original count rule with the learned score, run the proposal and occlusion checks at both seeds. Each command prints a JSON report.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.recurrence_check "$WORK"/{pushpins,splicing_connectors} \
        "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag} --seed "$seed"
done
```

To reproduce the shared-size checks and the matched synthetic comparison, run

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.size_check "$WORK"/{splicing_connectors,pushpins,breakfast_box,screw_bag} "$HOME/Downloads/juice_bottle" --seed "$seed"
done
"$PY" -m unittest tests.test_normal_composition.CompositionTests.test_shared_size_recovers_close_variants_from_same_measurements
```

To compare the texture check with a position-only estimate, replay the last step on each breakfast-box report. The synthetic check trains both seeds and uses matching scratch locations.

```bash
"$PY" -m normal_parts.range_check "$WORK/breakfast_box" "$WORK/run_breakfast_box/report.json" --texture
"$PY" -m normal_parts.texture_check "$WORK/breakfast_box"
```

To repeat the component exchange and unrelated-feature checks from normal images, run

```bash
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{screw_bag,splicing_connectors}; do
    "$PY" -m normal_parts.context_check "$root"
done
```

To compare internal and whole-component motion with the same appearance predictor, run both fits at each seed.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts "$HOME/Downloads/juice_bottle" "$WORK/whole_$seed" --composition --no-relative --seed "$seed"
    "$PY" -m normal_parts "$HOME/Downloads/juice_bottle" "$WORK/relative_$seed" --composition --seed "$seed"
    "$PY" -m normal_parts.report --run "$HOME/Downloads/juice_bottle" "$WORK/relative_$seed"
done
```

To compare the original gaps, bounded inputs, neural counts, shuffled controls and transfer between the three measurement sources, run

```bash
"$PY" -m normal_parts.multiplicity_check "$WORK"/{screw_bag,breakfast_box}
```

This refits the two proposal pipelines at seed 42. Each count experiment uses both seeds on the same extracted measurements.

To compare the color prediction with and without component context, use the full report for each seed. The control retains the original distance mask. Both commands replay only images that reached the gap check.

```bash
"$PY" -m normal_parts.gap_check "$WORK/breakfast_box" "$WORK/run_breakfast_box/report.json"
"$PY" -m normal_parts.gap_check "$WORK/breakfast_box" "$WORK/run_breakfast_box/report.json" --relative
```

To compare landmark discovery across products and measure recovery from artificial endpoint reversals, run the following commands. Each command evaluates both seeds.

```bash
"$PY" -m normal_parts.landmark_check "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}
"$PY" -m normal_parts.landmark_pose_check "$WORK/screw_bag"
```

To repeat the broad-region experiment, select the reference measurement for each audit. The training routine receives only normal images and a seed.

```bash
"$PY" -m normal_parts.area_check --reference motion "$HOME/Downloads/juice_bottle"
"$PY" -m normal_parts.area_check --reference interior "$WORK/breakfast_box"
"$PY" -m normal_parts.area_check "$WORK"/{screw_bag,pushpins,splicing_connectors}
```

For the revised landmark targets, repeat the three `area_check` commands with `--refine`. To score the standalone landmark inventory and the earlier bottle targets, run these commands.

```bash
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}; do
    "$PY" -m normal_parts.landmark_inventory_check "$root"
done
"$PY" -m normal_parts.landmark_inventory_check "$HOME/Downloads/juice_bottle" --original --circular
"$PY" -m normal_parts.landmark_inventory_check "$WORK/pushpins" --circular
```

To test learned region support independently and then repeat both full pushpin variants, run the following commands. The standalone check includes both seeds.

```bash
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}; do
    "$PY" -m normal_parts.landmark_inventory_check "$root" --support
done
for seed in 42 7; do
    for option in learned-absence landmark-support; do
        out="$WORK/pushpins-${option}-${seed}"
        "$PY" -m normal_parts "$WORK/pushpins" "$out" --composition --seed "$seed" "--$option"
        "$PY" -m normal_parts.report --run "$WORK/pushpins" "$out"
    done
done
```

To reproduce the shared inventory maps, run the following commands. Repeat with a separate output directory and seed 7 to check the second screw-bag fit.

```bash
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}; do
    out="$WORK/inventory-$(basename "$root")"
    "$PY" -m normal_parts "$root" "$out" --shared-inventory --seed 42
    "$PY" -m normal_parts.report --run "$root" "$out"
done
for seed in 42 7; do
    for flag in on off; do
        out="$WORK/pairs-$seed-$flag"
        args=()
        if [[ "$flag" == off ]]; then args+=(--no-paired-profiles); fi
        "$PY" -m normal_parts "$WORK/screw_bag" "$out" --shared-inventory --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$WORK/screw_bag" "$out"
    done
    "$PY" -m normal_parts.mobile_check "$WORK/screw_bag" --seed "$seed"
    "$PY" -m normal_parts.mobile_check "$WORK/screw_bag" --seed "$seed" --no-occlusion
done
```

To fit the same landmark and component procedure on each product and check the bottle controls, run the following commands.

```bash
for root in "$HOME/Downloads/juice_bottle" "$WORK"/{breakfast_box,screw_bag,pushpins,splicing_connectors}; do
    out="$WORK/components-$(basename "$root")"
    "$PY" -m normal_parts "$root" "$out" --shared-components --seed 42
    "$PY" -m normal_parts.report --run "$root" "$out"
done
root="$HOME/Downloads/juice_bottle"
"$PY" -m normal_parts "$root" "$WORK/components-7" --shared-components --seed 7
"$PY" -m normal_parts "$root" "$WORK/components-off" --shared-components --seed 42 --no-relations
for run in components-7 components-off; do
    "$PY" -m normal_parts.report --run "$root" "$WORK/$run"
done
for seed in 42 7; do
    "$PY" -m normal_parts.landmark_motion_check "$root" --seed "$seed"
done
```

To reproduce the connector comparison, use fresh output directories for each configuration.

```bash
root="$WORK/splicing_connectors"
for seed in 42 7; do
    for option in inventory joint continuity; do
        case "$option" in
            inventory) args=(--shared-inventory) ;;
            joint) args=(--shared-components --no-continuity --no-shape-support --no-endpoint-surface --no-link-surface) ;;
            continuity) args=(--shared-components --no-shape-support --no-endpoint-surface --no-link-surface) ;;
        esac
        out="$WORK/connector-$option-$seed"
        "$PY" -m normal_parts "$root" "$out" --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$root" "$out"
    done
done
```

For the breakfast-box stability comparison and the grayscale support control, run the following commands. The first command in the loop uses only normal images.

```bash
for seed in 42 7; do
    "$PY" -m normal_parts.variable_regions_check "$WORK/breakfast_box" --seed "$seed"
    for category in breakfast_box splicing_connectors; do
        root="$WORK/$category"
        out="$WORK/variable-$category-$seed"
        args=()
        if [[ "$category" == splicing_connectors ]]; then args+=(--no-endpoint-surface --no-link-surface); fi
        "$PY" -m normal_parts "$root" "$out" --shared-components --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$root" "$out"
    done
    root="$WORK/splicing_connectors"
    out="$WORK/color-only-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-shape-support --no-endpoint-surface --no-link-surface --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
done
```

To compare mobile surface learning with the inventory baseline and the statistical control, use the same prepared screw-bag split for each run.

```bash
root="$WORK/screw_bag"
for seed in 42 7; do
    out="$WORK/mobile-material-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/paired-reflection-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.reflection_check "$root" --seed "$seed"
    out="$WORK/mobile-color-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-boundary-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-excess-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --no-mobile-boundary --seed "$seed"
    "$PY" -m normal_parts.boundary_check "$root" "$out" "$WORK/mobile-boundary-$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-wave-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --no-mobile-boundary --no-mobile-excess --seed "$seed"
    "$PY" -m normal_parts.excess_check "$root" "$out/report.json"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.wave_check "$root" "$out/report.json"
    "$PY" -m normal_parts.wave_check "$root" "$out/report.json" --shuffled-negatives
    out="$WORK/mobile-transplant-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --no-mobile-boundary --no-mobile-excess --no-mobile-wave --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-sector-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --no-mobile-boundary --no-mobile-excess --no-mobile-wave --no-mobile-transplant --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.transplant_check "$root" "$out/report.json"
    prior=(--shared-components --no-mobile-material --no-paired-reflection --no-color-evidence --no-mobile-boundary --no-mobile-excess --no-mobile-wave --no-mobile-transplant --no-mobile-sector --unconditional-profile-fallback)
    out="$WORK/periodic-attachment-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.sector_check "$root" "$out"
    out="$WORK/attachment-end-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-periodic-attachment --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.periodic_direction_check "$root" "$out"
    out="$WORK/paired-extent-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-attachment-end --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.attachment_check "$root" "$out"
    "$PY" -m normal_parts.periodic_probe "$root" "$out" --verify-texture
    out="$WORK/initial-axis-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-attachment-end --no-extent-axis --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/shortage-consensus-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-profile-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.profile_check "$root" "$out"
    out="$WORK/mobile-finish-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --no-mobile-profile --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    if [ "$seed" = 42 ]; then "$PY" -m normal_parts.periodic_probe "$root" "$out"; fi
    out="$WORK/mobile-scale-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --no-mobile-profile --no-mobile-finish --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-texture-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --no-mobile-profile --no-mobile-finish --no-mobile-scale --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-surface-$seed"
    "$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --no-mobile-profile --no-mobile-finish --no-mobile-texture --no-mobile-scale --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/mobile-inventory-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-inventory --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
done
out="$WORK/mobile-statistics-42"
"$PY" -m normal_parts "$root" "$out" "${prior[@]}" --no-paired-extent --strict-mobile-labels --no-mobile-networks --seed 42
"$PY" -m normal_parts.report --run "$root" "$out"
```

For the repeated-zone comparison, run the fourteen configurations on the same prepared pushpin split.

```bash
root="$WORK/pushpins"
for seed in 42 7; do
    for option in inventory surface completion context silhouette contrast extension fragment refinement mark stationary identity extent break; do
        case "$option" in
            inventory) args=(--shared-inventory) ;;
            surface) args=(--shared-components --no-zone-completion --no-zone-context --no-zone-silhouette) ;;
            completion) args=(--shared-components --no-zone-context --no-zone-silhouette --no-zone-contrast) ;;
            context) args=(--shared-components --no-zone-silhouette --no-zone-contrast) ;;
            silhouette) args=(--shared-components --no-zone-contrast) ;;
            contrast) args=(--shared-components --no-zone-extension --no-zone-fragment) ;;
            extension) args=(--shared-components --no-zone-fragment) ;;
            fragment|mark|stationary|identity|extent|break) args=(--shared-components) ;;
            refinement) args=(--shared-components --no-zone-mark) ;;
        esac
        if [[ "$option" != inventory && "$option" != stationary && "$option" != identity && "$option" != extent && "$option" != break ]]; then
            args+=(--no-stationary)
        fi
        if [[ "$option" != inventory && "$option" != refinement && "$option" != mark && "$option" != stationary && "$option" != identity && "$option" != extent && "$option" != break ]]; then
            args+=(--no-zone-refinement)
        fi
        if [[ "$option" != inventory && "$option" != identity && "$option" != extent && "$option" != break ]]; then
            args+=(--no-zone-identity)
        fi
        if [[ "$option" != inventory && "$option" != extent && "$option" != break ]]; then
            args+=(--no-zone-extent)
        fi
        if [[ "$option" != inventory && "$option" != break ]]; then
            args+=(--no-zone-break)
        fi
        if [[ "$option" != inventory ]]; then
            args+=(--no-zone-attachment --no-color-evidence --no-zone-direction --no-zone-chip --no-zone-boundary --no-completion-check --no-zone-reach)
        fi
        out="$WORK/zones-$option-$seed"
        "$PY" -m normal_parts "$root" "$out" --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$root" "$out"
    done
    out="$WORK/zones-reach-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-completion-check-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-zone-reach --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-boundary-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-completion-check --no-zone-reach --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-chip-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-zone-boundary --no-completion-check --no-zone-reach --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-direction-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-zone-chip --no-zone-boundary --no-completion-check --no-zone-reach --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-color-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-zone-direction --no-zone-chip --no-zone-boundary --no-completion-check --no-zone-reach --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    out="$WORK/zones-attachment-$seed"
    "$PY" -m normal_parts "$root" "$out" --shared-components --no-zone-direction --no-zone-chip --no-zone-boundary --no-completion-check --no-zone-reach --no-color-evidence --seed "$seed"
    "$PY" -m normal_parts.report --run "$root" "$out"
    "$PY" -m normal_parts.zone_attachment_check "$root" "$out/report.json"
    "$PY" -m normal_parts.break_check "$root" "$WORK/zones-break-$seed/report.json"
    "$PY" -m normal_parts.silhouette_check "$root" "$WORK/zones-contrast-$seed/report.json"
    "$PY" -m normal_parts.stationary_check "$root" "$WORK/zones-mark-$seed"
    "$PY" -m normal_parts.refinement_check "$root" "$WORK/zones-fragment-$seed"
    "$PY" -m normal_parts.fragment_check "$root" "$WORK/zones-fragment-$seed/report.json"
    "$PY" -m normal_parts.fragment_control "$root" "$WORK/zones-extension-$seed"
done
```

To reproduce the separate curved-shape test, run `"$PY" -m normal_parts.stationary_shapes`.

For the endpoint experiment, fit each model on the prepared connector split. The controls disable the indicated outputs after calibration.

```bash
root="$WORK/splicing_connectors"
for seed in 42 7; do
    for option in previous appearance pose refinement link; do
        case "$option" in
            previous) args=(--no-endpoint-surface) ;;
            appearance) args=(--no-endpoint-pose) ;;
            pose) args=(--no-endpoint-refinement) ;;
            refinement) args=() ;;
            link) args=() ;;
        esac
        if [[ "$option" != link ]]; then args+=(--no-link-surface); fi
        out="$WORK/endpoint-$option-$seed"
        "$PY" -m normal_parts "$root" "$out" --shared-components --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$root" "$out"
    done
done
```

For the moving-label controls, keep the same normal fitting procedure and select which evidence is available at inference.

```bash
root="$HOME/Downloads/juice_bottle"
for seed in 42 7; do
    for stage in baseline interior context full; do
        args=()
        if [[ "$stage" != full ]]; then
            args=(--motion-stage "$stage")
        fi
        out="$WORK/motion-$stage-$seed"
        "$PY" -m normal_parts "$root" "$out" --shared-components --seed "$seed" "${args[@]}"
        "$PY" -m normal_parts.report --run "$root" "$out"
    done
done
```

For a repeat, change the output directory and compare with `diff -qr`. Use `--seed 7` for a seed check or `--no-relations` to disable the applicable relationship alarms. Use `--portion development` or `--portion reserved` to reproduce a subset assignment. Reproducing the first-run model would require the earlier experimental code. The current implementation produces the later results.

The report command reloads the PNG maps, unions the ground-truth masks and checks per-image counts, mean per-image Dice and pooled Dice. The summary describes the current run. The repository results also include earlier runs and ablations for comparison. Individual all-positive masks have no background for measuring a false-positive rate. Their pixel AUROC and AUPRO are recorded as null.

## Predicting a missing part without assigning every visible part first

The previous masked landmark check excluded a whole photograph if two peaks chose the same slot. This caused the check to abstain on pushpins even though most of the fifteen peaks had clear positions. A set of visible peaks still carries evidence about empty space when individual assignments are uncertain.

`SetCompletion` learns reference positions from normal photographs. During training it removes each landmark in turn. The network sees only the remaining coordinates, with no index indicating which landmark disappeared. Each visible point can contribute to several reference positions. The network sums these contributions and their offsets, predicts which position is empty, and uses the offsets across the whole set to adjust its predicted center. Reordering the visible points leaves these sums unchanged. Training still uses one-to-one spatial matching to generate provisional labels.

Run `python -m normal_parts.set_check "$root" --seed 42` and repeat with seed 7. The [results archive](normal_parts_set_results.json) uses the previously extracted landmark coordinates for all five products. A separate seed 7 pushpin run repeated extraction from images. Each number below is root mean squared distance in pixels on normal test photos, including ambiguous detections. The matching control assigns only the visible points to training centers and returns the unused center. Shuffling breaks the pairing of predictions and targets.

| Product | Deletions per seed | Matching 42 / 7 | Network 42 / 7 | Shuffled 42 / 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 188 | 14.71 / 15.04 | 9.53 / 10.21 | 128.23 / 127.82 |
| Breakfast box | 306 | 33.17 / 35.65 | 23.36 / 25.08 | 163.22 / 158.12 |
| Screw bag | 244 | 79.75 / 77.96 | 82.18 / 79.58 | 96.28 / 92.21 |
| Pushpins | 2,070 | 46.64 / 58.41 | 42.49 / 49.64 | 271.85 / 269.29 |
| Splicing connectors | 238 | 26.80 / 26.55 | 23.17 / 23.14 | 254.83 / 269.61 |

The validation gate requires a gap between normal peak and distractor scores and lower error than predicting the overall training mean. Screw bags failed the second condition at both seeds. Freely moving components require additional evidence about identity and count. The gate does not require beating the stronger matching control. On pushpin validation images at seed 42, matching was slightly better (35.14 versus 36.68 pixels).

### Checking actual missing-part alarms

The experiment considers only images with exactly one fewer confident peak than expected. Some normal photographs also lost a peak. A second network learns to distinguish the colors around training peaks from patches sampled more than 25 pixels from every peak. It checks for a normal appearance closer to the predicted center than to any visible peak. Calibration hides the weakest expected peak in each normal validation photograph. A candidate survives only if its best appearance score falls below the minimum validation score.

| Product | Normal alarms before → after, seed 42 | Seed 7 | Point hits / logical candidates, seed 42 | Seed 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 0 → 0 | 0 → 0 | 25/25 | 24/24 |
| Breakfast box | 1 → 0 | 1 → 0 | 4/4 | 4/4 |
| Pushpins | 1 → 1 | 8 → 4 | 16/16 | 17/18 |
| Splicing connectors | 0 → 0 | 0 → 0 | 9/12 | 11/12 |

All 57 and 58 logical candidates survived at seeds 42 and 7 respectively. A point hit means the predicted center fell inside an annotated defect. These denominators exclude all other logical defects. Matching alone hit 55/57 and 56/58, compared with 54/57 and 56/58 for the network. Thus the lower normal deletion error did not yield more real point hits. The appearance check reduced false alarms, but the experiment does not establish improved pixel Dice. The shared detector's masks are unchanged.

## Learning the missing type in a freely moving inventory

A screw bag can have the correct total count and the wrong combination of parts. Learning a fixed location for each part failed the normal validation test. Instead, the model can hide one part and ask what type belongs with the rest, wherever they happen to lie.

The earlier detector completely missed logical image 117 at seed 7. Its four main centers were strong. A fifth peak scored −0.333, slightly above the largest validation distractor (−0.360) and far below the weakest accepted center (3.284). That single weak response prevented the detector from checking the combination. The revised gate uses the midpoint of these normal reference scores for the spare peak and still requires all expected centers to reach the original acceptance level.

### Learning from normal patches

The center detector and CountNet generate provisional type labels from 360 normal bags. A shared convolutional network reads a 32 × 32 grayscale crop per center. For each target it excludes that crop's prediction and sums the other type probabilities. A second network predicts the hidden type from this sum. Training optimizes both direct classification and hidden prediction. The sum makes context independent of the order of the remaining components. No absolute positions, type names or expected count vector enter the decoder.

| Seed | Direct classification | Hidden prediction | Shuffled contexts | Majority type |
|---|---:|---:|---:|---:|
| 42 | 100.00% | 98.75% | 71.48% | 50.42% |
| 7 | 99.58% | 99.17% | 55.67% | 50.00% |

These accuracies measure agreement with provisional labels on 240 patches from 60 normal validation images. The shuffled control reassigns predictions across photographs 100 times while preserving peak rank. This preserves rank preferences, which can carry type information even across unrelated bags. These are not human-verified type labels.

The alarm scores how often the direct and contextual type distributions disagree, averaged across parts. The largest normal validation score sets the threshold. Damaged parts can also confuse the classifier. Requiring a high neural score under every small shift lost genuine conflicts, including image 117. The retained system scores the original crops and uses the existing shifted radial measurements to check whether the deficit is stable. This step still uses learned counts and a manually designed agreement rule. The alarm still marks the unoccupied movement area because a missing freely moving part has no uniquely identifiable center.

### Separating the gate change from the network

Run `python -m normal_parts "$root" "$out" --shared-components --seed 7` with a separate output directory per control. Repeat with seed 42. Add `--no-type-completion` for the previous count decision and spare threshold. Add both `--no-type-completion --count-midpoint` to change only the spare threshold.

| Seed | Prior logical Dice | Counts with midpoint | Neural prediction with midpoint | Mean logical Dice before → after |
|---|---:|---:|---:|---:|
| 42 | 93.98% | 93.98% | 93.98% | 88.28% → 88.28% |
| 7 | 93.40% | 94.34% | 94.34% | 84.07% → 84.75% |

Two fresh neural runs evaluated all 341 images per seed. The comparison used archived baseline maps and hashes for the earlier surplus corrections. All 341 maps matched at seed 42. Only logical image 117 changed at seed 7. Of 142,749 predicted pixels, 133,151 overlapped the 139,887 annotated pixels, giving 94.22% Dice. The count-only replay inspected every newly eligible candidate at both seeds. It recovered the same image and pixel totals. **The gate change explains the gain.** Neural prediction matched the count decision here. There is no evidence of an additional Dice gain from the network.

The results archive records `screw_bag.type_completion`. The other four products retain their previous audited results. Development used benchmark feedback. Blind transfer and fully learned component discovery remain open.

## Discovering compact parts from image patches

The mobile inventory detector previously initialized its center network by comparing contrast on hand-designed concentric circles. The experimental `--shared-components --patch-search` option replaces that initialization. The normal-image branch selection is unchanged. This option applies only when the initial landmarks move freely. A failed patch search abstains without invoking the circular search.

The search samples 24 normal training views. It considers five square window sizes on grayscale thumbnails. For each window it averages reflections and quarter turns, then prioritizes strong patterns that survive this averaging. Candidate patches act as filters. A useful filter produces a repeatable gap between its last recurring peak and its strongest spare peak while its detections change position across photographs. The remaining training views must also show a gap. The median of the aligned detections refines the filter. Its energy distribution estimates the scale for the existing neural center detector.

In a standalone check on all five training sets, this search accepted screw bags alone. It selected a 13 × 13 filter, four peaks and a scale of five grid cells. A one-to-one comparison with the previous circular initializer found 1,439 of 1,440 training peaks within seven pixels at the 640-pixel image scale. All 240 validation peaks and all 488 normal test peaks were within five pixels. These figures measure agreement with the previous method. Neither detector provides ground-truth center labels.

### Distinguishing repeated tips from whole objects

An initial experiment counted four detections per cross. The tips of the same cross move together, so their nearest-neighbor spacing stays almost constant across images. The updated search groups peaks at this spacing when at least 90% of the refinement images yield equally sized groups with a consistent count. It learns a fresh filter centered on each group and checks its count separation on the initial views. The implementation uses only the accepted images to form the new template.

The synthetic check in `tests/test_patch_search.py` generates 40 normal training images and 12 new images per shape with seed 13. Each test image uses the same shape family as its training split. A hit requires a unique match within two pixels.

| Shape | True count | Initial peak count | Grouped count | Held-out center hits |
|---|---:|---:|---:|---:|
| Upright cross | 3 | 12 | 3 | 36/36 |
| Diagonal cross | 5 | 20 | 5 | 60/60 |
| Square outline | 6 | 6 | 6 | 72/72 |

The assumptions of reflection symmetry, stable counts, repeated spacing and an upper bound of 20 peaks remain hand-designed. The subsequent type model still uses radial measurements for provisional labels. The synthetic result only addresses overcounting in these controlled examples.

### Screw-bag localization with the patch initializer

The two complete fits replaced the circular initializer with the patch initializer in memory before the CLI option was added. Both used all 360 normal training images, 60 normal validation images and 341 test images. The later grouping step left the four bag peaks separate. The independent recount combined overlap counts from changed maps with verified unchanged maps. See `screw_bag.patch_search` in the results archive. To repeat, use `python -m normal_parts "$root" "$out" --shared-components --patch-search --seed 42` and repeat in another output directory with seed 7.

| Seed | Initializer | Logical Dice | Combined Dice | Structural Dice | Structural misses |
|---|---|---:|---:|---:|---:|
| 42 | Circular | 93.98% | 93.81% | 85.03% | 8/82 |
| 42 | Learned patch | 93.49% | 93.28% | 82.05% | 13/82 |
| 7 | Circular | 94.34% | 94.16% | 85.06% | 8/82 |
| 7 | Learned patch | 94.19% | 93.06% | 54.73% | 12/82 |

The patch initializer passed the logical and combined targets and failed the structural target at both seeds. On structural image 075 at seed 7 the model covered 145,363 pixels, including 9,422 of 9,439 annotated pixels. Substituting the earlier mask on this image alone would bring structural Dice to 80.64%, still below target. On image 078 the new prediction missed all 7,656 defective pixels. Both images previously triggered the enlarged-component check. The next investigation should trace how changed center estimates affect the choice between a local damage mask and a broad shortage mask. The circular initializer remains the default.

### Resolving conflicts between a shortage and local damage

Two failures accounted for most of the seed 7 regression. On structural image 075 the type classifier reported an incompatible inventory and the system marked 145,363 pixels. The center network missed the oversized object at its original orientation. On image 078 the network found an enlarged object, but a bright spare center took priority and the predicted 441 pixels missed the entire defect.

The patch experiment now tests whether the weakest spare center could plausibly be a real part. If every expected center reaches the minimum normal validation response and the spare stays at or below the maximum validation distractor response, it excludes the spare from the filled-center check. This leaves the other damage checks available. A weak expected center still allows the spare to explain a partially obscured component.

For a remaining filled-center alert or a type shortage without a color alarm, the model reuses its neural center detector at several scales in four rotations and their reflections. It reverses each transform and requires at least five views to agree on each pixel. This check can replace an existing alert. It cannot raise an alarm on an otherwise silent photograph. The detector still uses hand-designed boundary fitting and voting.

| Seed | Original patch structural Dice | Spare check alone | View voting alone | Both checks |
|---|---:|---:|---:|---:|
| 42 | 82.05% | 83.84% | 82.05% | 83.84% |
| 7 | 54.73% | 57.17% | 83.54% | 83.53% |

The controls replayed the baseline decisions. For each filled-center alert we evaluated the alternative downstream prediction with that alert suppressed. For each eligible alert we independently refitted the center detector and evaluated the eight views. The spare check runs first, so image 078 uses the original single-view scale prediction when both checks are enabled. That ordering explains the small difference between the last two columns at seed 7.

| Seed | Structural image | Correct pixels before → after | Predicted pixels before → after | Annotated pixels |
|---|---|---:|---:|---:|
| 42 | 031 | 0 → 458 | 441 → 496 | 929 |
| 42 | 062 | 431 → 4,406 | 441 → 4,971 | 5,876 |
| 7 | 075 | 9,422 → 8,571 | 145,363 → 9,563 | 9,439 |
| 7 | 078 | 0 → 6,990 | 441 → 7,025 | 7,656 |

Run the patch experiment with `--no-scale-views --no-patch-break` to restore the earlier decisions. The default circular initializer is unaffected. The development benchmark informed the choice of checks. Both seeds remain below the 85% structural target with the patch initializer.

Two fresh fits with the spare and view checks reproduced the replay on all 341 bags per seed. The audit encoded and decoded each map, independently counted its overlapping pixels and checked the unchanged maps against stored PNGs or hashes. These results are under `screw_bag.patch_scale_views` in the archive.

### Recovering small breaks in otherwise silent images

Large components dominate pooled Dice. The patch detector still missed 12 and 11 of the 82 damaged bags after the scale correction. Several missed defects were small gaps in an otherwise recognizable part. The previous network often detected an intact center even when part of its surrounding material was absent.

The additional `PatchBreak` network learns from the normal patches at detected centers. It excludes the spare peak, aligns each crop by translation to the median normal template, then learns from simulated cuts of variable angle and width. Its inputs are brightness, expected material, local brightness differences and texture. The training mask covers the intersection of the artificial cut and the learned bright support. One third of each training batch stays clean, rounded up to whole examples.

A single-view trial changed some correct predictions and raised one new normal alarm per seed. The retained version only processes images with no prior alert. It averages aligned probabilities over the eight reflection and rotation views. The strongest 11 × 11 average must exceed the maximum observed on the aligned normal training and validation patches. The network predicts the mask in the aligned frame and then maps it back to the image. Fixed crop sizes, the synthetic cut distribution and the assumption of bright foreground remain limitations.

| Seed | Structural Dice | Mean structural Dice per image | Structural misses | Logical Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| 42 | 83.96% | 72.36% | 10/82 | 93.49% | 93.31% |
| 7 | 83.65% | 72.39% | 9/82 | 94.19% | 93.98% |

The final stage was replayed on all 133 and 135 silent images respectively, using saved centers from fresh patch detector fits. Two training runs per seed agreed on changed images and pixel counts. At seed 42 the new masks overlapped 164 of 220 annotated pixels on image 023 and 153 of 216 on image 029. At seed 7 they overlapped 159 and 147 pixels respectively. No normal or logical map changed. The results archive records this replay under `screw_bag.patch_break`. Fresh end-to-end fits at both seeds reproduced the per-image overlap counts on all 341 bags each. The check encoded and decoded each prediction in memory, compared unchanged PNGs with earlier files or hashes, and independently confirmed pooled and mean per-image Dice against the report.

To isolate this stage use `--shared-components --patch-search --no-patch-break` for the preceding detector, then omit `--no-patch-break` for the new model. The reported gains remain retrospective. Neither patch run reached the 85% structural Dice target.

### When the spare landmark completes a normal pair

The patch detector highlighted 1,572 pixels on normal screw bag 081 at seed 42. A close look at the mask showed a real screw head. The landmark detector had ranked a background point just above the head. The texture model treated the head as unexplained because it only accounted for the first two landmarks.

The optional `--recover-pair` check reuses the neural length predictor and the learned relationship between lengths. It applies only to an unexplained-detail alarm with one confident landmark out of two expected. The spare must lie inside the prediction, and more than half of the predicted pixels must lie within one learned landmark radius of it. The detector withdraws the alarm only if the original pair fails the compatibility check and replacing its second member with the spare restores compatibility. The spatial and confidence gates are engineered choices.

On 081 the estimated lengths of the three proposals were 55, 1 and 82 in aligned image columns. The normal modes were 54 and 81. The third proposal completed the pair. Structural image 026 also admitted a compatible alternative at seed 42. Both original landmarks were confident there, so the detector retained the defect. This illustrates the risk of accepting any pair that fits.

A separate control tests how often a spare can substitute for either member of a compatible pair. It uses only normal images. The two substitutions share an image and are correlated. The control bypasses the alarm and spatial gates.

| Seed | Normal validation pairs accepted | Substitutions rejected | Normal test pairs accepted | Substitutions rejected |
|---|---:|---:|---:|---:|
| 42 | 58/60 | 100/116 | 118/122 | 193/236 |
| 7 | 59/60 | 92/118 | 122/122 | 197/244 |

The network sometimes accepts a distractor. Neither validation set contained an initially rejected pair that the spare restored. The normal test set contained one such example at seed 42 and none at seed 7. The evidence for a benefit on actual alarms therefore rests on one photograph.

| Seed | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice per defective image | Structural misses |
|---|---:|---:|---:|---:|---:|
| 42 | 93.50% | 93.32% | 84.43% | 72.36% | 10/82 |
| 7 | 94.19% | 93.98% | 83.65% | 72.39% | 9/82 |

The replay considered eight unexplained-detail alarms per seed. It used saved landmark candidates and refitted the length and compatibility models. For the one possible reversal it refitted the texture network and reproduced the original PNG hash. The false alarm disappeared, reducing predicted structural pixels from 137,305 to 135,733 with 119,810 true positives. Good images enter the pooled logical, structural and combined evaluations. No defective prediction changed. A second replay reproduced the decisions and pixel counts at both seeds. The archive entry is `screw_bag.patch_pair_recovery`. This experiment used benchmark feedback and remains optional.

To reproduce the comparison, run the patch detector with and without `--recover-pair` in separate output directories at each seed. The validation control appears in `patch_search.validation_pairs` when recovery is enabled.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search --recover-pair --seed 42
python -m normal_parts.audit "$root" "$out"
```

A separate trial normalized each elongated part using the length predicted from its partner. A network trained on synthetic changes in those views sometimes selected the wrong part when the paired landmark itself was unreliable. On damaged bag 030 the highest scoring prediction overlapped zero annotated pixels at both seeds. The trial was excluded from the detector.

On structural image 067 the two fits placed the endpoints of a faint repeating pattern within about one pixel of each other. They chose opposite ends for the wider extension. At seed 42, all 25 translations over a two-cell range favored the same end. At seed 7, 15 of 25 favored the other end. Expanding the range to three cells reversed the seed 7 majority. Only 21 of 49 translations still favored that end. Reversing the chosen end at seed 7 would raise overlap from 2,640 to 3,832 of 4,957 pixels. That comparison uses the annotation and is diagnostic only. The reported detector keeps its original prediction.

## Learning type shortages and surplus masks from registered patches

The largest remaining logical error in the patch experiment at seed 42 was screw bag 121. The direct and masked type predictions disagreed strongly, with a conflict score of 0.998 against a normal validation maximum of 0.740. The old check discarded the alert because the type estimates based on concentric circles were unstable under small shifts. The bag had the usual total number of compact parts. The wrong mix of types accounted for 140,996 annotated pixels because the benchmark marks possible locations of the missing type.

### Align first, then predict the missing type

The experimental `--aligned-types` option registers each of the strongest compact patches to a common template estimated from normal training images. The fit removes the spare candidate before taking the median. It averages 4 × 4 pixel cells of the registered 48 × 48 crop and pools the resulting grid over eight rotations and reflections. CountNet searches for a grouping with consistent counts across normal sets. It found two groups with two members each in all 360 normal training bags at each seed.

A convolutional network sees the registered crops at 32 × 32 resolution. It learns both the visible type and a prediction of each hidden type from the other members of the set. The context predictor cannot see the target patch. The training targets come from the normal-image grouping. No fruit names, hardware names, annotations or test images enter this training procedure.

| Seed | Visible type accuracy | Hidden type accuracy | Majority control | Shuffled contexts |
|---|---:|---:|---:|---:|
| 42 | 100.00% | 98.75% | 50.42% | 51.90% |
| 7 | 99.58% | 99.58% | 50.42% | 54.07% |

The accuracies measure agreement with provisional labels on 240 patches from 60 normal validation images. Shuffling reassigns entire contexts between photographs 100 times. A high score shows that the predictor uses information shared within a photograph. It cannot establish that the grouping matches every human category.

The first version treated a change in confidence as a possible conflict. On damaged bag 038 at seed 7 both predictors assigned the same four labels. Their probability distributions still differed enough to exceed the validation cutoff. The revised detector requires at least one actual label disagreement, a conflict above the validation maximum and confident agreement of the visible labels with CountNet. The last check uses half of the training tenth percentile of the minimum classification margin. The event still uses the learned unoccupied region as its mask, so a shortage can affect a large area.

### Testing equal-count exchanges

The exchange check replaces one registered patch with a patch from the next normal photograph, cycling back at the end. Each slot gets both a same-type replacement and a different-type replacement. The earlier radial classifier supplies the donor labels only for this diagnostic. This removes the need to use the evaluated model to define its own correct answer, although the two classifiers can still share errors.

| Seed | Normal source | Original alerts | Same-type alerts | Different-type alerts |
|---|---|---:|---:|---:|
| 42 | Validation | 0/60 | 1/240 | 235/240 |
| 7 | Validation | 0/60 | 0/240 | 236/240 |
| 42 | Test | 0/122 | 1/488 | 480/488 |
| 7 | Test | 0/122 | 1/488 | 483/488 |

An explicit counter using the same registered features, visible-label agreement and margin check made exactly the same decisions as masked prediction at both seeds. Each selected 24 of 113 eligible logical examples. Neither selected any eligible normal or structural test example. These are isolated type decisions before the full detector applies other checks. Alignment and reliable type recognition explain the measurable improvement here. This comparison found no extra gain from masked reasoning over counting.

Two checks agreed, one from saved landmarks and another from fresh image fits. Exchanges share images. They measure decisions on already located parts. They do not measure localization on real defects.

A second control uses a synthetic product consisting of square markers with either an upright or a diagonal cross inside. The generator draws four or five markers with random positions, noise and brightness. It supplies no coordinates to the detector. Training uses 100 normal scenes and calibration uses 32. For four markers the normal mix is 2 + 2. For five it is 2 + 3. Altered scenes change one marker while keeping the total fixed. The 40 held-out normal scenes and 40 altered scenes use matched positions and backgrounds. At both seeds PatchSearch located all 160 or 200 centers in each condition within five pixels using one-to-one matching. For each inventory the network raised 0/40 normal alerts and 40/40 altered-set alerts. The two fits assigned opposite numeric identifiers to the types in the five-marker task and learned the same mix. See `tests/test_aligned_types.py`. This is a controlled test of discovery and type inference on noncircular parts, with no claim about industrial transfer or pixel masks.

### Learning the outline of an extra object

With `--aligned-surplus`, the mobile type and surplus path skips fitting the radial classifier entirely. It estimates a median registered appearance for each discovered type. The classifier's penultimate layer provides a feature vector for comparing each candidate with normal observations. The third-neighbor distance must exceed all normal validation distances to flag an unfamiliar part. The detector singles it out only when removing that one part restores the complete inventory. Otherwise it highlights all interchangeable members of the surplus type.

For familiar objects the detector aligns each type template to the photograph over translations and 36 rotations. Otsu thresholding separates the visible support, with a one-pixel margin for registration error. For an unfamiliar object it thresholds the observed patch. The approach still assumes bright parts and uses fixed patch sizes. Other damage checks, including the scale and sector models, still use circular measurements.

| Seed | Earlier radial surplus masks | Registered masks | Earlier mean per image | Registered mean per image |
|---|---:|---:|---:|---:|
| 42 | 92.404% | 92.363% | 92.103% | 92.035% |
| 7 | 92.633% | 92.506% | 92.161% | 92.181% |

These scores pool just the 12 logical surplus cases and one structural unfamiliar part. Initial unrotated templates without the registration margin gave 89.16% and 88.94%. The registered version has slightly lower pooled overlap than the radial model. Its benefit is removing a specific geometric assumption from type learning and surplus localization.

### Training orientation on both contrast signs

A bright normal object can have the same structure as a dark foreign object. On bag 067 the two fits found almost identical endpoints but assigned the enlarged end to opposite sides. Training on fainter views and averaging before downsampling did not resolve the disagreement. The updated patch model randomly reverses the contrast of both ends together before blending them with independently sampled smooth backgrounds. The background weights stay positive and the true endpoint label stays fixed.

| Seed | Correct on normal pairs before → after | Correct on inverted pairs before → after | Overlap on 067 before → after |
|---|---:|---:|---:|
| 42 | 118/118 → 118/118 | 111/118 → 118/118 | 3,863 → 3,863 |
| 7 | 119/119 → 119/119 | 70/119 → 119/119 | 2,640 → 3,832 |

The inverted control transforms the entire validation pair. At 10% opacity on the original contrast, results changed from 105 to 102 correct at seed 42 and from 104 to 110 at seed 7. The improvement depends on contrast and initialization. At seed 7 the new mask contained 4,282 pixels, up from 4,281, against 4,957 annotated pixels. At seed 42 both prediction files had identical hashes. The earlier patch experiments above used only positive contrast during orientation training. Use `--positive-pairs-only --no-surface-recheck` to reproduce the earlier patch settings.

### Keeping physical defects separate from part counts

A change in component recognition can redirect a later structural check. On seed 7 bag 075 the earlier type model raised a shortage. The scale check that followed the shortage alert located the oversized part. After registration the inventory was correctly recognized as complete. The model then marked a boundary with zero overlap instead. The single-view scale check on that boundary also failed. The revised detector checks scale across eight views when a boundary alert survives single-view refinement. More than four views must support the same pixels. The secondary scale check restored 8,571 true pixels among 9,563 predictions on 075. No earlier boundary alert passed the new check at either seed.

On seed 42 bag 045 the local model marked 450 pixels with no overlap. The surface network had a better answer, but it previously acted only on unexplained detail and scene damage. Allowing it to replace all local alerts above the usual validation maximum would misplace three correct predictions on images 018, 025 and 027. The correction requires the surface score to exceed both the training and validation maxima when replacing a local damage alert. The training maximum was 3.073 at seed 42 and 3.960 at seed 7. The validation maxima were 2.412 and 3.194. The score for 045 at seed 42 was 5.13. The replacement recovered 1,427 of 1,673 annotated pixels with 1,468 predicted. Seed 7 already had a surface alert on this example. Two separate surface fits agreed on the candidate masks and scores.

The case of bag 038 illustrates why one needs both pixel and image-level checks. With only a probability cutoff the first registered model at seed 7 marked 143,497 pixels for a 102-pixel defect. Only 69 pixels overlapped. Requiring a label disagreement removed this broad mask. The model still missed the defect. Pooled structural Dice rose from 52.97% to 80.08% before the later corrections, while the mean per defective image barely changed.

### Repeating the registered-patch experiment

For each category, use its prepared root, an empty output directory and the same options. The normal-image routing selects which models apply. Repeat with seed 7 and another empty output directory.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search \
    --recover-pair --aligned-types --aligned-surplus --seed 42
python -m normal_parts.audit "$root" "$out"
```

On a mobile layout with the required models, run the exchange and orientation diagnostics separately.

```bash
python -m normal_parts.type_exchange "$root" --seed 42 --compare-counts
python -m normal_parts.periodic_direction_check "$root" "$out"
```

Omit `--aligned-surplus` to retain the radial surplus branch. Omit both `--aligned-types` and `--aligned-surplus` to restore the earlier type model. Use `--positive-pairs-only` for the contrast ablation and `--no-surface-recheck` to disable both second assessments of local and boundary alerts.

### Registered-patch results on screw bags

| Stage | Seed | Logical Dice | Combined Dice | Structural Dice | Mean logical | Mean combined | Mean structural |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair recovery | 42 | 93.50% | 93.32% | 84.43% | 87.76% | 81.99% | 72.36% |
| Registered types | 42 | 94.46% | 94.27% | 84.43% | 88.45% | 82.43% | 72.36% |
| Registered surplus and contrast reversal | 42 | 94.46% | 94.27% | 84.42% | 88.46% | 82.42% | 72.34% |
| Surface and boundary rechecks | 42 | 94.46% | 94.28% | 85.12% | 88.46% | 82.84% | 73.45% |
| Pair recovery | 7 | 94.19% | 93.98% | 83.65% | 84.69% | 80.09% | 72.39% |
| Registered types | 7 | 94.19% | 93.92% | 80.08% | 84.69% | 79.67% | 71.29% |
| Registered surplus and contrast reversal | 7 | 94.19% | 93.93% | 80.94% | 84.68% | 79.79% | 71.62% |
| Surface and boundary rechecks | 7 | 94.19% | 93.99% | 84.49% | 84.68% | 80.20% | 72.72% |

The registered model recovered 134,650 of 140,996 annotated pixels with 142,636 predicted on logical image 121 at seed 42. A separate normal-only fit of the material and enclosure models reproduced that mask's PNG hash. The other seed already detected it. The final replay had three and seven logical misses out of 137, respectively, and nine structural misses out of 82 at both seeds. The other four products retain the earlier audits. This comparison uses the same development benchmark and no blind test.

The [results archive](normal_parts_composition_results.json) stores `patch_aligned_types`, `patch_registered_surplus`, `patch_boundary_views` and `patch_finish_recheck` under `screw_bag`. Fresh full runs of the registered surplus and contrast model covered 341 test images per seed. The audit encoded and decoded each mask in memory, recounted pixel overlaps, and checked 13 surplus PNG hashes per seed against an independent replay. Two further end-to-end fits with surface and boundary rechecks reproduced the replayed overlap counts on all 341 images per seed. The new local damage mask on 045 also matched its replayed PNG hash.

### Calibrating isolated texture

Add `--isolated-texture` to the registered-patch command to run this experiment. The ordinary texture cutoff uses the largest response on a normal validation image. At seed 7 a dim foreign object on image 077 scored 3.082, below the 3.625 cutoff. Strong normal responses near recognized parts made the detector insensitive to weaker patterns in the open space between them.

The extra check considers dim segments whose pixels all lie more than one learned compact-part radius from every expected center in both landmark sets. It uses the highest score among such segments on 360 training and 60 validation images. With no positive qualifying score it keeps the original cutoff. Strong detections still use the original brightness check. The distance rule is hand-designed.

Two fits per seed reproduced the cutoffs and predicted PNG hashes in a replay using cached landmark coordinates. The second replay also checked images with later reflection alerts. At seed 42 the isolated cutoff was 1.408 and no mask changed. At seed 7 the cutoff was 2.506. Only 077 changed, recovering 1,126 of 1,197 defective pixels with 1,254 predicted. No new normal-image alerts appeared in the replay.

| Seed | Pooled logical | Pooled combined | Pooled structural | Mean structural | Structural misses |
|---|---:|---:|---:|---:|---:|
| 42 | 94.46% | 94.28% | 85.12% | 73.45% | 9/82 |
| 7 | 94.19% | 94.00% | 84.90% | 73.84% | 8/82 |

The archive entry `patch_isolated_texture` applies the changed masks to `patch_finish_recheck`. The gain comes from one example at one seed. Seed 7 remains below the strict structural target. This finding needs independent evaluation.

### Comparing local damage with the expected component type

A normal split in a washer can resemble a fracture. On good screw bags 025 and 056 at seed 7 the local network marked 222 and 214 pixels. On damaged bag 016 it marked 226 pixels on an intact part. All eight rotated or reflected views supported both good-image alerts. Seven supported the wrong location on 016.

The new check uses the masked type predictor. Given the other patches, it predicts the type at the suspect location. For each normal training image the detector keeps the strongest local candidate that cleared the existing validation cutoff and center confidence check. It records the predicted type, the sum of positive logits and the area of the positive mask. A single normal example of the expected type must equal or exceed **both** measurements to dismiss an alert. The detector checks this only for final local damage alerts. Other damage evidence retains priority.

Two training candidates cleared the validation cutoff at seed 42 and four at seed 7. At seed 7 the type-aware comparison removed 662 false pixels without removing any true positives. Pooling all types would also have removed the correct detections on 019, 025 and 071, costing 640 true pixels. No decision changed at seed 42. The evidence supports distinguishing component types here. It does not establish that the masked predictor outperforms a direct type classifier.

| Seed 7 comparison | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|
| Isolated texture | 84.90% | 73.84% | 8/82 |
| Ignore type in the normal comparison | 84.89% | 71.30% | 11/82 |
| Compare within the expected type | 85.10% | 73.84% | 8/82 |

### Learning to locate deformed patches

Dismissing the wrong alert on 016 still left the bent part undetected. The earlier segmentation network learned from artificial cuts. A second network now learns from smoothly displaced normal patches. It chooses a location on the learned median template, a direction and a displacement that decays with distance. One third of training patches stay intact. The targets cover displaced material, including where a part has moved into an empty area. The network receives the observed patch, template and local brightness differences. Its cutoff is the highest response on normal training and validation patches after averaging eight views. It runs only if no earlier mask remains, including after the normal comparison dismisses a local alert.

| Seed | Image | Correct pixels | Predicted pixels | Annotated pixels |
|---|---|---:|---:|---:|
| 42 | 033 | 194 | 314 | 204 |
| 7 | 016 | 283 | 296 | 531 |
| 7 | 033 | 184 | 288 | 204 |

The independent replay checked 131 empty predictions at seed 42 and 135 at seed 7. The table lists every new mask. At seed 42 the peak on 016 was 0.967, below the 0.972 cutoff. All images and thresholds come from the same development benchmark.

The following controls apply edits **after** alignment to each of 488 patches from 122 good test bags. The shear shifts pixels horizontally by 0.4 times their vertical offset from center. The bend shifts them by a cosine with amplitude six pixels. Neither edit was used for training.

| Post-registration edit | Alerts at seed 42 | Alerts at seed 7 |
|---|---:|---:|
| None | 0 | 0 |
| Translate three pixels | 31 | 34 |
| Shear | 109 | 27 |
| Bend | 311 | 332 |

Sensitivity to rigid shifts means that poor registration could still cause false alerts. The shear result also varied substantially by seed. The edit generator, decision ordering and thresholds remain designed by hand.

Run the following command on each prepared root with an empty output directory. Repeat with seed 7 and another empty directory. Omit `--patch-deformation` for the type-aware comparison alone. Omit `--local-evidence` as well for the isolated-texture baseline.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search \
    --recover-pair --aligned-types --aligned-surplus --isolated-texture \
    --local-evidence --patch-deformation --seed 42
python -m normal_parts.audit "$root" "$out"
```

For the separate control on mobile components run `python -m normal_parts.deformation_check "$root" --seed 42` and repeat with seed 7.

### A foreign object among loose materials

Breakfast-box structural image 004 was the largest completely missed defect in both earlier runs. A patterned brown object covered 13,863 annotated pixels. Clusters of ordinary almonds could look comparably dark. At the same time the edges of the tray generated strong changes in texture. For a 68-pixel window with local smoothing, the highest joint deviation on 004 was only 0.78 times the global validation cutoff. Within the learned region of mixed material the ratio was 1.76.

The optional `--material-field` check uses regions learned from normal variation and occupancy. It selects those containing no stable primary landmarks. It measures color and texture at three scales and estimates which measurements vary together at each position. The response is a regularized Mahalanobis distance, smoothed on the sampling grid. Only windows centered well inside the region contribute to the maximum. A score above the normal validation maximum supplies a foreground seed. One GrabCut iteration can expand the seed by up to one window width. There are no fruit, food or tray coordinates in this check. The statistical features, regularization and expansion method remain manually designed.

| Check on 004 | Correct pixels | Predicted pixels | Dice |
|---|---:|---:|---:|
| Original | 0 | 0 | 0% |
| Independent feature deviations | 5,565 | 5,612 | 57.15% |
| Joint deviations | 4,681 | 4,718 | 50.38% |
| Joint deviations and region expansion | 12,344 | 12,902 | 92.24% |

Both seeds produced the same expanded mask. Independent feature deviations recovered more of the object before expansion, but at seed 42 they also marked 48 unrelated pixels on 065. The result supports restricting calibration to the relevant material and growing the high-confidence mask. It supplies little evidence that full covariance is necessary. Development included trying several window sizes and growth methods on this example. The chosen version starts from only the pixels above the validation cutoff.

To evaluate the combined configuration, add `--material-field` to the registered-patch command with `--isolated-texture --local-evidence --patch-deformation`. This check runs after the earlier gap and edge checks on images with no active event or positive mask.

### Testing a material exchange

Run `python -m normal_parts.material_field_check "$root" --seed 42` and repeat with seed 7. The control fits the regions from scratch, then uses all 102 good test images as recipients. It copies a disk with radius 34 pixels from the next image into the region without stable landmarks. One donor comes from the same location and the other from the region with stable landmarks. The recipient location and disk are identical within each pair. The check measures the material field in isolation.

| Seed | Original alerts | Same-location alerts | Other-region alerts overlapping the insert | Mean Dice on other-region inserts |
|---|---:|---:|---:|---:|
| 42 | 0/102 | 0/102 | 102/102 | 37.39% |
| 7 | 0/102 | 0/102 | 101/102 | 41.00% |

The detector distinguished the two insert conditions, but the predicted outlines often differed from the inserted disks. The high Dice on 004 does not carry over to typical inserted regions. This control uses synthetic changes in one direction, with a fixed size.

### Registered components and material fields across five products

| Product | Seed | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 88.81% | 88.53% | 86.63% | 73.30% | 0/94 |
| Juice bottle | 7 | 88.01% | 87.84% | 86.55% | 73.21% | 1/94 |
| Breakfast box | 42 | 87.22% | 87.61% | 88.55% | 54.70% | 19/90 |
| Breakfast box | 7 | 86.82% | 87.32% | 88.32% | 52.58% | 24/90 |
| Screw bag | 42 | 94.46% | 94.28% | 85.16% | 74.36% | 8/82 |
| Screw bag | 7 | 94.19% | 94.01% | 85.25% | 75.59% | 6/82 |
| Pushpins | 42 | 93.26% | 93.13% | 85.15% | 82.09% | 0/81 |
| Pushpins | 7 | 92.34% | 92.23% | 85.02% | 82.56% | 0/81 |
| Splicing connectors | 42 | 95.95% | 95.48% | 87.20% | 58.50% | 18/85 |
| Splicing connectors | 7 | 95.89% | 95.43% | 87.22% | 59.56% | 15/85 |

Each seed cleared all 15 pooled thresholds across 1,568 images. These are development results. They combine evidence from different runs. The archive stores full screw-bag fits under `patch_local_evidence` and `patch_deformation`. Each fit matched the independently replayed pixel counts on 341 images per seed after PNG encoding and decoding in memory. The deformation control was also refitted from scratch. For breakfast boxes, `material_field` reuses `gap_surface` and replays eligible images. Independent landmark and region fits recovered the same expanded PNG hash on 004, checking 116 eligible images at seed 42 and 108 at seed 7. The other three rows per seed use the earlier `moving_frame`, `zone_reach` and `partner_completion` audits.

The pooled scores leave important weaknesses. Breakfast boxes and connectors still account for 37 of 45 structural misses at seed 42 and 39 of 46 at seed 7. The pipeline still uses hand-designed routing, synthetic edits and spatial checks. Training used normal images, while test failures guided development. Generalization to unseen products and a fully learned common reasoning mechanism remain open.

### Learning material coverage from normal interiors

The prior material check detected an inserted patch in 102 of 102 good boxes at seed 42. Its mean Dice was just 37.39%. Before GrabCut the predicted area averaged 1.84 times the true area and Dice was 61.39%. After GrabCut the area averaged 6.24 times the truth. At seed 7 the corresponding ratios were 1.75 and 6.01, with Dice falling from 60.33% to 41.00%. Expansion helped the large foreign object on 004 but often included ordinary food around a transplanted patch.

I first trained a convolutional network on synthetic polygon transfers, using a second normal image for context. It reached 85.58% and 74.60% mean Dice for material inserted into the loose mixture. Without the second image it reached 37.61% and 43.59%. Reversing the direction of exchange exposed three false alarms on intact boxes at each seed. An alternative using region masks still raised eight false alarms at seed 42 in that direction. These preliminary trials motivated a different training objective.

The retained classifier learns from intact patches. On every fifth training image it samples pixels more than 16 pixels inside the learned material region and pixels more than eight pixels outside it. This leaves an uncertain band around the edge. For each sample it measures color, fine detail and their variation over three neighborhood sizes. A small neural network predicts whether each location contains this material. Its inputs contain no coordinates. Averaging the predictions across normal images estimates the area the material usually covers.

The detector compares the observation with this expected area in several ways.

- A connected patch in another compartment must exceed the largest normal spill. A finer check can accept a smaller spill if its high-confidence interior exceeds the corresponding normal maximum.
- A broad gap around the outside indicates contraction. The lower quartile of distances from the expected edge to visible material must exceed the highest median distance on normal examples. This avoids treating one displaced corner as a uniformly underfilled compartment.
- A gap within the expected interior must exceed the largest normal interior gap. The fine checks run only after earlier detectors have found no anomaly.
- If at most half the expected area remains, the detector leaves the decision to the existing inventory and material checks. This protects full compartment replacements.

The percentage thresholds, window sizes and order of checks still reflect design decisions. All fitted weights and cutoff observations use normal images. The standard transfer examples and real test failures informed development.

| Breakfast-box evaluation | Logical Dice | Mean logical | Combined Dice | Structural Dice | Mean structural |
|---|---:|---:|---:|---:|---:|
| Earlier field, seed 42 | 87.22% | 81.71% | 87.61% | 88.55% | 54.70% |
| Spill changes only, seed 42 | 87.32% | 82.15% | 87.71% | 88.63% | 54.88% |
| Spill and contraction, seed 42 | 87.71% | 83.05% | 88.00% | 88.63% | 54.88% |
| Earlier field, seed 7 | 86.82% | 82.34% | 87.32% | 88.32% | 52.58% |
| Spill changes only, seed 7 | 86.93% | 82.81% | 87.43% | 88.42% | 52.78% |
| Spill and contraction, seed 7 | 88.70% | 84.96% | 88.77% | 88.42% | 52.78% |

All nine changed masks improved in Dice at both seeds. Three logical spills and two structural alerts received tighter boundaries. Four logical underfills received masks of the receded material. On 049 at seed 7 the original mask covered 115,721 pixels. The replacement covered 22,123 pixels and matched 20,327 of 27,410 annotated pixels. The total number of complete misses stayed the same. In particular, logical image 006 at seed 42 remains undetected.

To repeat the experiment, run the following command using a prepared category and an empty output directory. Repeat with seed 7. Omit `--material-extent` to obtain the previous result.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search \
    --recover-pair --aligned-types --aligned-surplus --isolated-texture \
    --local-evidence --patch-deformation --material-field --material-extent --seed 42
python -m normal_parts.audit "$root" "$out"
```

### Matched exchange and size controls

Apply `python -m normal_parts.material_extent_check "$root" --seed 42` on a prepared breakfast-box root and repeat with seed 7. The check independently discovers the regions, trains the extent classifier and evaluates it in isolation. It moves the same shape between two normal images. A same-location copy controls for the artificial seam. A cross-region copy creates either a spill into the fruit compartment or a gap in the mixture. Each direction has 102 recipients per seed. The disk of radius 34 repeats the earlier control. The smaller disk and inscribed square check sensitivity to size and shape.

| Seed | Insert | Spills overlapping | Mean spill Dice | Gaps overlapping | Mean gap Dice |
|---|---|---:|---:|---:|---:|
| 42 | Disk, radius 34 | 102/102 | 86.08% | 102/102 | 87.57% |
| 7 | Disk, radius 34 | 102/102 | 87.94% | 101/102 | 84.77% |
| 42 | Square, side 49 | 100/102 | 78.83% | 101/102 | 82.68% |
| 7 | Square, side 49 | 101/102 | 82.21% | 100/102 | 79.17% |
| 42 | Disk, radius 17 | 4/102 | 2.59% | 70/102 | 54.78% |
| 7 | Disk, radius 17 | 14/102 | 10.17% | 52/102 | 41.27% |

There were no alerts on the original good images. The square gap control produced two same-location alerts at seed 42. Every other same-location control had zero alerts. With the fine check disabled, only 54 and 5 of the large spills were detected. With it enabled, all 102 were detected at each seed. The comparison uses the same recipients as the earlier field trial. In the gap direction, mean Dice rose from 37.39% to 87.57% and from 41.00% to 84.77%.

The high-confidence core must exceed the largest connected normal response at a predicted probability above 0.99. Those reference areas were 576 and 590 pixels. The small test disk has 901 pixels in total. A moderate loss of confidence around its edge can leave too few pixels to pass the check. The smaller disk results limit claims about general-purpose localization.

### Which region should supply the coverage model?

The current branch learns a material footprint for each variable region without stable primary landmarks. As a diagnostic I trained a predictor for each of the two regions. The lowest fraction of its own typical area retained on any normal validation image was 94.02% for the fruit region and 95.19% for the loose material at seed 42. At seed 7 the figures were 93.28% and 95.22%. Picking the highest minimum recovered the current assignment in both original fits. In 1,000 resamples of the 62 validation images with replacement, the fraction picking loose material was 73.6% and 100% respectively. The assignment is sensitive to which examples are available. This selection experiment remains separate from the detector.

### Verification and a finer-scale trial

I refit the complete breakfast-box pipeline at each seed. I encoded and decoded all 275 predicted maps in memory per run, counted pixel overlap independently and checked pooled and per-image mean Dice against the report. At each seed, 260 PNGs matched the archived variable-region run byte for byte. The other 15 matched the hashes predicted by the successive gap, field and extent experiments. Nine of those changes came from the extent model. The results are in `normal_parts_composition_results.json` under `breakfast_box.material_extent`. Recomputing pooled Dice from archived counts for the other four products and the new breakfast-box counts confirmed all 15 targets at each seed across 1,568 images. Only breakfast boxes were retrained in this comparison.

I also tried smaller windows (3, 7 and 13 pixels), a two-pixel stride, 1,024 samples per class per training image and 1,000 optimization steps. In isolation, the high-confidence spill check overlapped 57 of 102 small disks at seed 42 and 54 at seed 7. Mean Dice reached 47.34% and 44.83% respectively. Each fit also flagged two of 102 untouched boxes. I kept this trial out of the pipeline. Several settings changed together, so the trial cannot establish how much each contributed.

## Learning texture from raw region patches

A small spill can lose much of its high-confidence interior when the feature window includes adjacent material. I tested whether a convolutional network could learn local texture directly from normal images. The two classes come from the interiors of the discovered regions. Neither image coordinates nor defect labels enter the classifier.

A 25-pixel network trained to distinguish the two regions detected 0 and 3 of 102 small transfers at seeds 42 and 7. Scoring only the interior raised this to 3 and 7. Expanding the negative training class to the entire exterior gave zero at both seeds. The largest confident response on normal examples was often larger than the entire inserted disk.

The next network learned two layers of local filters and averaged the responses across each 17-pixel patch before classifying it. It sampled 64 patches per class at each of 1,200 steps. The largest connected response above a logit of 4.6 in normal training and validation interiors set the cutoff at 168 pixels for seed 42 and 187 for seed 7. At inference each larger core expands to include connected pixels with a positive logit. Both the architecture and patch size changed, so the individual contributions are uncertain.

### Isolated network controls

Each column counts images out of 102. The last two columns report alerts with no material exchange. A same-region copy retains the artificial seam.

| Seed | Disk radius | Overlapping spills | Mean Dice | Untouched alerts | Same-region alerts |
|---|---:|---:|---:|---:|---:|
| 42 | 17 | 87 | 67.61% | 2 | 2 |
| 7 | 17 | 85 | 59.35% | 0 | 0 |
| 42 | 34 | 102 | 88.82% | 2 | 2 |
| 7 | 34 | 98 | 80.13% | 0 | 0 |

Repeat with `python -m normal_parts.material_extent_check "$root" --texture --seed 42` and seed 7. The earlier coverage check overlapped only 4 and 14 small spills. Requiring simultaneous high confidence from the coverage and texture classifiers still produced one alert on an untouched box at seed 42 after recalibration. The raw network also mislocalized complete compartment exchanges.

### Refining existing alerts

Add `--region-texture` to the material extent command to enable this experiment. Earlier coverage decisions retain priority. When the primary detector reports only misplaced material, the texture prediction can replace its mask if the two overlap. This rule cannot introduce an alert on a previously silent image. It also cannot recover a missed image.

I refit the network at both seeds and replayed the eligible primary decisions with their archived score maps. Three remained eligible per seed after earlier coverage decisions. Only logical image 044 changed. At seed 42 the predicted area fell from 6,166 to 2,533 pixels, with true positives falling from 2,531 to 2,511. At seed 7 true positives increased from 2,497 to 2,755 while the predicted area fell from 6,043 to 2,826 pixels.

| Seed | Image 044 Dice before → after | Pooled logical Dice | Mean logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| 42 | 51.77% → 81.72% | 87.74% | 83.41% | 88.03% |
| 7 | 51.72% → 85.59% | 88.73% | 85.36% | 88.80% |

The replay uses archived counts for unchanged predictions. Structural metrics and complete misses stayed unchanged. See `breakfast_box.region_texture_replay` in the results file. The isolated controls reproduced the initial texture trials. Two fresh end-to-end fits then reproduced the replay. I encoded and decoded all 275 maps per seed in memory. All 274 unaffected PNGs per seed matched the previous run by direct comparison to archived bytes or verified hashes. Image 044 matched the replay pixel counts. Independent pixel counts reproduced pooled and mean Dice. See `breakfast_box.region_texture` for the full metrics. Recomputing Dice using these runs and the archived counts for the other four products confirmed all 15 pooled thresholds at both seeds.

The narrower mask improved Dice at the evaluation cutoff. Logical AUPRO up to 30% false-positive rate fell from 82.86% to 81.71% at seed 42 and from 84.19% to 83.10% at seed 7. The replacement assigns one score to every selected pixel and discards the original ranking. The refinement remains optional. The improvement on a single development case gives little evidence about transfer to other products.

## Keeping pixel rankings after material refinement

The texture refinement recovered the main spill on breakfast-box image 044. A second annotated region had just 12 pixels. The original prediction assigned weak scores to those pixels and the new binary map erased them. AUPRO weights each region equally, so this affected the score even though the region contributed little to pooled Dice.

The optional `--rank-material` control keeps the selected mask. Inside it, the score spans bins 160 to 255. Outside it, the score spans bins 0 to 159. The extent model ranks spills by how much the material looks like the displaced class in the other compartment. For contraction and internal gaps it ranks the absence of that material inside its normal footprint. The texture refinement uses the earlier spatial classifier's scores to order each side of its boundary. These are ranks, not calibrated probabilities.

| Ranked predictions | Logical AUPRO 42 | Logical AUPRO 7 | Combined AUPRO 42 | Combined AUPRO 7 |
|---|---:|---:|---:|---:|
| Neither | 81.71% | 83.10% | 70.87% | 70.92% |
| Texture only | 82.86% | 84.19% | 71.40% | 71.42% |
| Extent only | 86.16% | 87.43% | 73.13% | 73.08% |
| Both | 87.29% | 88.51% | 73.65% | 73.58% |

Two full refits exited before producing reports. The archived `breakfast_box.rank_material` comparison is a replay. I refit the material, gap and texture models, used the archived region boxes to identify the corresponding rediscovered regions, and replayed changed decisions against the stored maps. The binary control reproduced the previous metrics across all 275 maps per seed. The extent masks matched the archived binary PNG hashes. Independent counts matched every Dice result. All 12 pixels of the small region now received nonzero scores but remained below the cutoff. Structural pixel average precision fell from 79.72% to 79.68% and from 78.87% to 78.78%. This experiment improved ranking without recovering any thresholded misses.

## Checking whether an apparent attachment reaches its socket

Of 85 structural connector defects the previous detector missed 18 at seed 42 and 15 at seed 7. A recurring failure was a wire that ended close to its expected socket or crossed it without making contact. The two sides could agree on the row even though the socket was empty. Increasing the sensitivity of the row comparison would leave that agreement intact.

### Learning from two independent views

The earlier attachment model discovers a local window where normal appearances differ depending on which row the external material reaches. The new classifier receives only pixels inside that window. The estimated external connection supplies the provisional occupied label. The remaining rows supply empty labels. The network gets neither the row index nor the external wire as an input. Two convolutional layers and a linear readout learn the distinction over 400 updates. The detector requires at least 90% accuracy on each provisional class in normal validation examples. It flags a contradiction only if the expected row scores below −log(9) and the existing checks are silent. This margin is a design choice.

| Seed | Training patches | Validation patches | Occupied accuracy | Empty accuracy |
|---|---:|---:|---:|---:|
| 42 | 2,348 | 390 | 99.15% | 99.26% |
| 7 | 2,360 | 400 | 97.50% | 98.57% |

An independent fit at each seed reproduced the validation statistics. In each of 119 normal test images I edited one endpoint at a time, keeping the visible external connection. The control copied the occupied patch from the other end. The conflicting edit copied the nearest empty patch. The isolated socket model produced zero alerts on the originals, zero on 238 occupied copies and overlap on 238 of 238 empty copies at each seed. The edit boundary follows the discovered window, so this checks sensitivity to occupancy and provides little evidence about real defect boundaries.

### Learning the nearby path

The first version marked the window alone. It recovered defects but slightly reduced pooled structural Dice because it missed much of the displaced material. The next version projects normal material masks into a coordinate system centered on the inferred attachment. The normal footprint contains positions occupied in more than 35% of those views. Its median thickness near the opening was 11 normalized pixels at both seeds. The detector follows the dominant connected material in the adjacent span. It bridges a gap to a separated tip or marks the displaced and missing portions up to their first overlap. It abstains from tracing a merged silhouette when its width exceeds twice the learned thickness.

| Seed | Stage | Structural Dice | Mean structural Dice | Structural AUPRO | Zero overlap |
|---|---|---:|---:|---:|---:|
| 42 | Earlier paired detector | 87.20% | 58.50% | 55.95% | 18/85 |
| 42 | Occupancy | 87.18% | 60.62% | 58.82% | 12/85 |
| 42 | Occupancy and path | 87.74% | 62.61% | 61.64% | 12/85 |
| 7 | Earlier paired detector | 87.22% | 59.56% | 57.21% | 15/85 |
| 7 | Occupancy | 87.20% | 61.49% | 59.56% | 10/85 |
| 7 | Occupancy and path | 87.30% | 62.63% | 61.94% | 10/85 |

Each new stage ran end to end on all 312 connector images at both seeds. I checked PNG round trips and counted pixel overlap separately. All previous positive decisions were preserved. All six changes at seed 42 and five at seed 7 overlapped previously missed structural defects. No normal or logical image changed. On structural image 025 at seed 42, true positives rose from 152 with the window alone to 1,342 of 2,249 pixels with the path. On 032 the merged material remained ambiguous. The window alone covered 187 of 603 pixels.

### Reproduction and scope

Run on a prepared category with a fresh output directory and repeat with seed 7. Remove `--contact-track` to isolate the occupancy classifier. Remove both contact options for the earlier paired detector. The separate exchange check expects a paired layout.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search \
    --recover-pair --aligned-types --aligned-surplus --isolated-texture \
    --local-evidence --patch-deformation --material-field --material-extent \
    --region-texture --rank-material --contact-occupancy --contact-track --seed 42
python -m normal_parts.audit "$root" "$out"
python -m normal_parts.contact_check "$root" --seed 42
```

The archive contains `splicing_connectors.contact_occupancy` and `splicing_connectors.contact_track`. Recomputing pooled Dice from those final connector counts, the breakfast-box ranking replay and the earlier bottle, screw-bag and pushpin counts gives 15 passing thresholds over 1,568 images per seed. This combines runs. The socket model depends on the existing paired layout, and tracing still uses manually designed geometry and thresholds. The experiment is retrospective. It does not establish transfer to an unseen product.

## From a missing center to a missing region

The earlier set-completion experiment predicted a point. The point alone says little about the region a missing part could occupy. On a tray of pushpins the detector's radius describes the small visible head. The annotation for a missing pin covers the compartment.

I tested an appearance model shared across all five products. A small network learns to distinguish features sampled near detected landmarks from features at random locations in normal photographs. For each training image I hide one center at a time and ask SetCompletion to predict it from the visible set. I average the appearance maps around those predictions. Aligning by the prediction incorporates the usual position error into the footprint. In an early trial, aligning directly by the observed peak produced tiny pin footprints, with 24.2% and 22.5% mean Dice at the 0.5 cutoff. Simply changing alignment while keeping that cutoff produced empty masks. I therefore estimate a level per role from the lower tail of the response at its observed centers. The selected connected region lies closest to the predicted center. The sampling scale, smoothing from the low-resolution features and cutoff formula remain design choices.

At inference, exactly one expected landmark must be missing. I check the 95th percentile of the learned appearance response inside the predicted footprint. It must fall below the lowest corresponding value when hiding the weakest expected peak in each good validation image. The position model abstains if it cannot beat the training mean position on validation deletions.

### Independent checks across products

Run `python -m normal_parts.vacancy_check "$root" --seed 42` and repeat with seed 7. The [vacancy results](normal_parts_vacancy_results.json) use fresh landmark fits. Each row gives the two seeds in that order. Mean Dice includes every logical candidate before the appearance check. This keeps the denominator fixed when comparing a disk at the predicted center with the learned footprint. These numbers measure one stage on a subset of images.

| Product | Logical candidates | Disk mean Dice | Footprint mean Dice | Accepted logical | Accepted normal |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 25 / 24 | 80.68% / 82.31% | 86.85% / 77.18% | 25 / 24 | 0 / 0 |
| Breakfast box | 4 / 4 | 69.57% / 69.42% | 70.85% / 72.06% | 4 / 4 | 0 / 0 |
| Screw bag | Abstained | — | — | — | — |
| Pushpins | 16 / 18 | 18.52% / 17.38% | 73.63% / 71.03% | 16 / 17 | 0 / 0 |
| Splicing connectors | 12 / 12 | 65.09% / 65.61% | 66.63% / 66.92% | 12 / 12 | 0 / 0 |

All 11 normal candidates across the two seeds were rejected, including four pin images that survived the earlier appearance check at seed 7. The new check also rejected one logical pin candidate. At seed 7 it accepted two structural pin defects and eight structural connector defects. A damaged component can resemble an absent one. A simple spatial assignment followed by a nearest-center partition reached 74.81% and 72.46% on pin candidates, exceeding the learned footprint at both seeds. No single method won on every product.

### Refining a broad underfill mask

The earlier breakfast-box detector marked the empty space around all the remaining fruit. A predicted vacancy identifies which portion of that space to keep. When the primary detector reports only underfill, the optional refinement requires one missing peak, weak appearance evidence and overlap with the expected footprint. Only pixels closer to the predicted center than to any visible center can stay above the cutoff. The footprint verifies the location, while the original empty-space observation supplies the boundaries. The rule cannot create a new alarm.

Add `--vacancy` to the preceding full detector command and repeat with seeds 42 and 7. The results are archived under `breakfast_box.vacancy` in [the composition report](normal_parts_composition_results.json).

| Seed | Method | Mean Dice on four changed images | Pooled logical Dice | Mean logical Dice | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Before | 66.05% | 87.74% | 83.41% | 88.03% |
| 42 | Predicted vacancy | 87.48% | 88.33% | 84.44% | 88.48% |
| 7 | Before | 67.02% | 88.73% | 85.36% | 88.80% |
| 7 | Predicted vacancy | 87.08% | 89.28% | 86.33% | 89.22% |

Both full runs improved all four changed masks (059, 060, 062 and 069). Logical recall fell by about 0.07 percentage points at each seed. The other 271 decisions per run retained their scores. Complete misses and structural Dice stayed unchanged. Replacing the neural center with the unused center after ordinary spatial matching on those four cases gave 87.56% and 87.36%. The comparison supports assigning empty pixels to the missing component. It does not show a gain from neural position prediction over matching.

I checked the quantized maps against the annotations and reconstructed the earlier metrics by restoring the four original masks. The earlier ranking replay had used an 8-bit primary map on image 044. Ranking its original floating-point scores before quantization changed logical pixel AUROC by about 0.0000002. Repeating the 8-bit conversion reproduced the archived ranking metrics at both seeds. All cutoff counts agreed. The archive includes the full-precision baseline ranking for this comparison.

Recounting all five categories using the new breakfast-box runs and the four earlier category audits confirmed all 15 pooled thresholds at both seeds. The standalone vacancy check ran on all five categories. Integration remains limited to the variable-region detector's underfill decisions. The comparisons use development data and leave the transfer question open.

## Learning which pixels belong to a missing part

The previous refinement cut the empty space halfway between neighboring centers. A small shift in one visible part could move this boundary even if the missing part usually stays in place. I tested whether a network could learn how much weight to give the current positions and the usual layout.

On normal training images, match recurring landmarks across examples. Pick a landmark, sample a nearby pixel and use the landmark as its provisional label. Hide one landmark and replace its location with the prediction from the remaining set. Half the time the hidden landmark is deliberately the one that generated the pixel. A shared network scores each candidate using the pixel's horizontal and vertical offsets from both its current and usual positions. The same weights apply to every landmark. Training uses 300 batches of 128 samples with Gaussian spread equal to 19% of typical nearest-neighbor spacing. These labels teach proximity and position consistency. They provide no actual object outlines.

Add `--pixel-owner` alongside `--vacancy` in the preceding full run. The network competes for pixels inside an existing underfill alert. The earlier vacancy checks still decide when it runs. [The composition report](normal_parts_composition_results.json) stores the two runs under `breakfast_box.pixel_owner`, including counts for each changed mask.

| Seed | Boundary | Mean on four affected images | Pooled logical Dice | Mean logical Dice | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Nearest center | 87.48% | 88.33% | 84.44% | 88.48% |
| 42 | Learned | 88.47% | 88.35% | 84.49% | 88.49% |
| 7 | Nearest center | 87.08% | 89.28% | 86.33% | 89.22% |
| 7 | Learned | 88.52% | 89.31% | 86.40% | 89.24% |

Each run checked all 275 quantized prediction maps after a PNG round trip. Replaying the nearest-center rule reproduced the prior metrics. The four changed masks account for the entire change in pixel counts. Three improved at both seeds. Image 069 fell from 88.51% to 88.16% at seed 42 and rose from 87.25% to 87.33% at seed 7. A matching-only control averaged 87.56% and 87.36% on the same four images. Logical precision and recall rose slightly at both seeds. No complete misses were recovered. Structural Dice stayed at 88.63% and 88.42%, with 19 and 24 structural misses respectively.

Recounting these results alongside the four previously audited products gives 15 of 15 pooled thresholds at each seed across 1,568 test images. Only the breakfast-box detector was rerun end to end here. Development used benchmark feedback. The small gain on four cases needs independent validation.

### Can the learned boundary work on its own?

Run `python -m normal_parts.vacancy_check "$root" --pixel-owner --seed 42` for each product and repeat with seed 7. [The vacancy report](normal_parts_vacancy_results.json) summarizes every logical test image with one fewer peak, before the appearance check. Each cell gives seed 42 followed by seed 7. These are mean Dice scores on candidates, so they cannot be compared directly with full-category scores.

| Product | Candidates | Learned alone | Learned with footprint | Nearest with footprint | Fixed positions with footprint | Learned with background |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 25 / 24 | 26.96 / 27.41 | 86.85 / 84.59 | 86.85 / 84.91 | 86.85 / 84.53 | 85.24 / 85.66 |
| Breakfast box | 4 / 4 | 48.89 / 35.42 | 76.49 / 78.38 | 76.97 / 77.99 | 74.68 / 75.91 | 80.20 / 77.47 |
| Pushpins | 16 / 18 | 76.73 / 72.73 | 78.51 / 76.24 | 76.33 / 72.22 | 81.11 / 78.38 | 67.01 / 61.00 |
| Splicing connectors | 12 / 12 | 20.72 / 20.67 | 66.63 / 66.92 | 66.63 / 66.92 | 66.63 / 66.92 | 63.08 / 63.84 |

The screw-bag position predictor failed the normal-data check at both seeds, so it made no proposals. For the other products, the footprint restricts predictions to the projected region learned from normal appearances. Without it, even distant background pixels can win a role. The last column lets a background class compete by labeling half the training queries, drawn uniformly across the image, as background. This variant also sets the sampling spread from landmark radius and position variability, so the comparison cannot isolate either change.

The background experiment improved standalone masks on bottles, boxes and connectors but hurt pushpins. Fixed positions with a footprint led on pushpins at both seeds. For connectors all three footprint methods tied, and the appearance check accepted eight structural cases at seed 7. These results leave two problems open. The system needs to learn the extent of each component from visual evidence, and it needs to distinguish damaged parts from missing ones before selecting a correction.

## When a damaged part stops looking like a complete part

A connector can lose its orange levers while the clear housing remains visible. This can reduce the landmark count by one, just as removing a whole connector would. The earlier vacancy check examined the 95th percentile of the neural appearance scores inside the predicted part. At seed 7 all eight damaged connector candidates fell below the weakest normal validation score. Their scores ranged from 0.874 to 0.914. The twelve logical candidates ranged from 0.007 to 0.132. A single cutoff treated both groups as missing.

### Learning how much evidence disappeared

[Absence](normal_parts/absence.py) trains on the appearance scores of normal parts. It approximates each distribution with 101 values interpolated from nine percentiles in log odds. Each normal example generates a pair. One loses evidence at a random fraction of locations, the other loses the same amount everywhere. A small network learns which loss was widespread. Its inputs describe the 25th, 50th, 75th, 90th and 95th percentiles relative to typical normal scores. Extreme values can come from an adjacent part. Early experiments using the maximum rejected five useful pushpin masks across the two seeds.

For each seed, a shared classifier trained on normal profiles from four products. A second experiment withheld each target product from classifier training in turn. The target's own normal images still trained the landmark and appearance models and calibrated the reference distribution. Screw bags failed the normal position check at both seeds. The test therefore covers transfer of one decision across four products with predictable positions. It leaves freely moving inventories unresolved.

Run with the five prepared image roots in this order and repeat with seed 7.

```bash
python -m normal_parts.absence_localization \
  "$juice_bottle" "$breakfast_box" "$screw_bag" "$pushpins" "$splicing_connectors" \
  --seed 42
```

The [candidate report](normal_parts_absence_results.json) records decisions by image and both sets of pixel counts in the order overlap, prediction, annotation. The comparison includes every image with one fewer peak. There were 57 logical, 6 structural and 2 good candidates at seed 42, then 58 logical, 20 structural and 9 good at seed 7. These groups describe the dataset labels. An image labeled logical need not contain a missing part.

The shared and withheld classifiers both marked the same 57 logical candidates as the old rule at each seed, with no good images classified as missing. At seed 7 the withheld model reduced structural images called missing from ten to four. It resolved all eight connector errors and added two pushpin errors. A simple control calling a part missing below half the typical normal odds at the 95th percentile made three such errors. At seed 42 none of these methods called a structural candidate missing.

### Testing the pixel consequences

Vetoing the eight connector predictions reduced pooled Dice on the seed-7 candidates from 71.22% to 69.63%. The annotations cover the damaged housings, so discarding those masks also discarded 55,647 correctly localized pixels. Instead, the model can choose between the expected footprint when a part is absent and the visible portion when a part remains. The latter uses the connected region above 0.5 in the neural appearance field with the most overlap with the footprint. If no region overlaps, it falls back to the footprint.

| Decision on single-peak candidates | Pooled Dice 42 / 7 | Mean defective-image Dice 42 / 7 | Good images flagged 42 / 7 |
|---|---:|---:|---:|
| Always use the predicted footprint | 74.38 / 61.41 | 75.28 / 60.38 | 2 / 9 |
| Always use the visible region | 45.77 / 33.47 | 47.15 / 33.45 | 2 / 9 |
| Choose with the previous cutoff | 76.09 / 66.38 | 77.54 / 60.62 | 2 / 9 |
| Choose with shared or withheld network | 76.09 / 68.18 | 77.54 / 63.81 | 2 / 9 |
| Choose with half the typical odds | 76.09 / 68.39 | 77.54 / 63.81 | 2 / 9 |
| Previous cutoff, discard rejected candidates | 75.37 / 71.22 | 70.35 / 60.26 | 0 / 0 |
| Keep that cutoff and refine accepted candidates with the withheld network | 75.37 / 73.90 | 70.35 / 63.63 | 0 / 0 |

All values in the Dice columns are percentages. The last row also matched the simpler half-odds refinement. That row left six defective candidates at zero overlap at seed 42 and eleven at seed 7. A network that chooses between two masks still needs a way to decide when neither mask is warranted.

On the five and eight structural connector candidates, mean Dice rose from 62.09% and 58.81% with projected masks to 90.54% and 91.67% with the withheld network. The existing specialized endpoint detector averaged 94.38% and 94.14% on those same images. Its predictions remain in the full detector. These are development results on candidate subsets, and they provide no new full-category Dice scores.

The two fresh runs per seed agreed on every decision. The projected pixel counts matched the earlier vacancy experiment for each image. The report retains the visible and projected counts so each comparison can be recomputed without retraining. The evidence supports distinguishing partial damage from complete absence before choosing a mask. It does not establish an advantage for the learned decision over the simpler odds control.

## When a missing peak comes from two nearby parts

An apparent count deficit can occur in an intact product. The landmark detector keeps the strongest response in a neighborhood to avoid counting the same component twice. It can also suppress the response of a nearby component. Every flagged good breakfast box and pushpin image had at least the expected number of strong local peaks when the neighborhood shrank to three by three on the network output. This second count can include duplicates.

I compared two ways to decide whether to mark a visible component. Both keep the projected footprint when the absence network predicts a missing part.

1. **Color evidence.** Sample 1,024 pixels from each of the expected and visible regions. Train a separate network for each region on normal images. A shared pixel encoder and a mean over pixels let it recognize a set of colors independent of their order. Each training batch pairs normal colors with copies where some pixels are desaturated or replaced by a random color. The largest score on normal validation images sets the cutoff. The joint check requires unusual colors in both views before marking a visible part.
2. **Nearby peaks.** Repeat the peak count with a radius of one output pixel and keep the original score threshold. Leave the image unmarked if the response count reaches or exceeds the normal count and the absence network predicts that the component is still present. Pass the landmark detector as `detector` to `Absence.propose` to use this check. This branch needs no second color model.

To reproduce the peak comparison, run the preceding `normal_parts.absence_localization` command at each seed. To audit color using the corresponding [saved mask counts](normal_parts_absence_results.json), run the following command and repeat at seed 7.

```bash
python -m normal_parts.part_color_check \
  "$juice_bottle" "$breakfast_box" "$screw_bag" "$pushpins" "$splicing_connectors" \
  --archive normal_parts_absence_results.json --seed 42
```

[Color results](normal_parts_part_color_results.json) list the classifier decision, nearest learned embedding, nearest randomly initialized embedding and nearest color means and standard deviations for each view, in that order. Each comparison uses its own maximum normal validation score. The audit checks the original decisions before reusing mask counts. The visible-region classifier and learned-distance decisions also agreed with an independent run that used saved landmark positions.

| Candidate decision | Pooled Dice 42 / 7 | Mean defective-image Dice 42 / 7 | Good images flagged 42 / 7 | Complete misses 42 / 7 |
|---|---:|---:|---:|---:|
| Previous withheld network | 76.09 / 68.18 | 77.54 / 63.81 | 2 / 9 | 1 / 9 |
| Check visible colors | 78.38 / 71.90 | 77.54 / 63.81 | 0 / 2 | 1 / 9 |
| Check expected colors | 78.38 / 72.30 | 77.54 / 63.81 | 0 / 1 | 1 / 9 |
| Require both color checks | 78.38 / 72.47 | 77.54 / 63.81 | 0 / 0 | 1 / 9 |
| Suppress every proposal when count recovers | 72.83 / 71.81 | 64.00 / 60.91 | 0 / 0 | 13 / 13 |
| Nearby peaks with withheld network | 78.38 / 72.71 | 77.54 / 63.81 | 0 / 0 | 1 / 9 |
| Nearby peaks with half-odds control | 78.38 / 72.95 | 77.54 / 63.81 | 0 / 0 | 1 / 9 |

Dice is in percent. These results cover the same 65 and 87 candidates as above. The nearby-peak check with the withheld classifier removed 55,060 and 135,937 false-positive pixels while retaining all 717,070 and 743,740 correct pixels respectively. The shared network produced identical counts. The change removed masks on good images and some masks that were entirely outside a real defect. This explains why pooled Dice rose while mean defective-image Dice stayed flat.

The count alone erased useful proposals on twelve logical pushpin cases at seed 42. A smaller neighborhood can expose several peaks on a single part. The appearance decision protects against that error. Conversely, requiring color evidence even inside predicted vacancies caused 27 and 35 complete misses. An empty location can contain background or neighboring material with familiar colors.

The image reruns reproduced all previous proposal counts and appearance decisions. A separate sweep over suppression radii reproduced every image identifier in the new `recovered` lists. The simple half-odds control still has a slight pooled advantage at seed 7. These development tests leave the specialized full detector unchanged. They do not address the missing location model for screw bags or establish performance on independent products.

## Localizing a shortage when the missing part could move freely

A screw bag illustrates why a single predicted center can be misleading. On normal validation images at seed 42, predicting the mean position gave 78.55 pixels of root mean squared error. The set network gave 89.69 pixels. Other parts tell us little about where a removed part used to lie. The annotations for a shortage cover possible locations in the bag, excluding occupied material.

The earlier detector already recognized count and type violations. It estimated a movement area from the normal backgrounds and compact-part centers. To find occupied material it classified individual colors, closed small gaps and filled enclosed holes. This could leave much of a reflective screw inside a shortage mask. Of the incorrect pixels in 48 broad masks, 434,053 of 701,841 at seed 42 and 461,293 of 726,361 at seed 7 lay more than about 20 pixels inside the movement area. I used a 41 by 41 erosion to separate the interior from the edge. That measurement motivated testing the occupied-pixel representation first.

### Two predictions from one photograph

[FreeSpace](normal_parts/free_space.py) learns from 360 intact bags. Its two training targets are approximate.

- The earlier movement area supplies the same coarse outline in every training image.
- Strong image gradients supply evidence of material. Otsu's method estimates a threshold within the movement area from every fifth normal image. Closing gaps and filling contours gives provisional occupied regions. The closing width comes from the estimated part radius.

A convolutional network sees randomly positioned crops of color and gradient magnitude at quarter resolution. It receives no absolute coordinates. Horizontal and vertical reflections vary the orientation during 400 training updates. One output estimates the movement area and the other estimates occupied material. At inference, retain pixels with positive movement logits and occupied logits at most log(2). This cutoff and the choice of training signals reflect development experiments.

The direct mode predicts both masks from the current image. The bounded mode allows the learned outline to move within a band of about 30% of the estimated component radius on either side of the earlier boundary. In both modes the earlier detector must first confirm a shortage. Any structural correction that changes the event takes priority. The free-space network cannot create new alarms.

### Reproducing the comparison

Run the following on the prepared screw-bag directory and repeat with seed 7 in a fresh output directory. Replace `--direct-free-space` with `--free-space` for the bounded comparison. Omit both options to recover the earlier detector.

```bash
python -m normal_parts "$root" "$out" --shared-components --patch-search \
    --recover-pair --aligned-types --aligned-surplus --isolated-texture \
    --local-evidence --patch-deformation --direct-free-space --seed 42
python -m normal_parts.audit "$root" "$out"
python -m normal_parts.free_space_check "$root" "$out/report.json"
```

The final command refits the mask model and verifies unshifted counts against the report. It also checks the alternative boundary treatments. Use `--init 11`, `--init 123` or `--init 2026` on that command to change only the mask network initialization and training draws. These are conditional checks with the original shortage decisions held fixed.

I found that repeated OpenCV gradient magnitude calls could differ by about 0.000015 on identical inputs. The network could amplify this difference during training. The revised implementation squares the integer-valued Sobel responses, sums them and takes the square root explicitly. The squared sums fit exactly in a 32-bit float. The tests compare the result against an integer reference across input buffer offsets.

### What changed on screw bags

For a missing object, the mask marks the empty places where it could have been. The previous detector used the same outline for every bag. The direct network can follow the visible outline in each photograph. A comparison on the same alarms separates the contribution of the training labels, the occupancy prediction and the outline.

| Mask used after a shortage alarm | Logical Dice, seed 42 | Logical Dice, seed 7 |
|---|---:|---:|
| Previous detector | 94.464% | 94.189% |
| Edge-based training labels alone | 95.658% | 95.563% |
| Learned occupancy within the old outline | 96.005% | 95.963% |
| Learned occupancy and bounded outline | 96.792% | 96.684% |
| Both network outputs used directly | 96.868% | 96.675% |

The bounded and direct methods were close on the original images. To test how much they depended on a fixed position, I shifted the image and its annotation together. The direction cycles through right, down, left and up in sorted image order. No shift clipped the annotated pixels. The following scores pool only the 48 affected cases per seed. The original shortage decisions stay fixed throughout these tests.

| Seed | Method | Original | Shifted 24 pixels |
|---|---|---:|---:|
| 42 | Previous | 94.78% | 89.24% |
| 42 | Bounded | 97.22% | 92.81% |
| 42 | Direct | 97.30% | 97.30% |
| 7 | Previous | 94.63% | 89.04% |
| 7 | Bounded | 97.24% | 92.83% |
| 7 | Direct | 97.23% | 97.24% |

The direct model followed the translated scene at both seeds. It was less reliable under rotation. Add `--pose` to the check command to rotate the input counterclockwise and undo the rotation on the output. The same command also tests two brightness multipliers, clipping channel values to the range 0–255.

| Seed | 90° | 180° | 270° | Brightness ×0.8 | Brightness ×1.2 |
|---|---:|---:|---:|---:|---:|
| 42 | 93.99% | 97.26% | 94.98% | 96.76% | 97.02% |
| 7 | 94.70% | 97.47% | 94.98% | 96.22% | 97.07% |

Across both upstream seeds and three additional mask training seeds per upstream fit, direct Dice on these 48 cases ranged from 97.15% to 97.30%. These checks cannot establish whether the detector would find a shortage after a camera change. The upstream decisions still depend on the inventory model, and the training labels still depend on the original movement estimate.

### Full evaluation and limitations

Both full screw-bag runs covered 122 normal, 137 logical and 82 structural test images. I encoded and decoded each predicted PNG in memory and recounted overlap against the annotations. Independent refits reproduced the PNG hashes and counts of all 48 changed cases at each seed. The other 293 images retained their previous counts.

| Metric | Seed 42, previous → direct | Seed 7, previous → direct |
|---|---:|---:|
| Pooled logical Dice | 94.46% → 96.87% | 94.19% → 96.67% |
| Mean logical Dice per defective image | 88.46% → 89.34% | 84.68% → 85.60% |
| Pooled structural Dice | 85.16% → 85.16% | 85.25% → 85.25% |
| Pooled combined Dice | 94.28% → 96.64% | 94.01% → 96.44% |
| Mean combined Dice per defective image | 83.18% → 83.73% | 81.28% → 81.85% |
| Logical pixel AUROC | 97.37% → 98.39% | 97.35% → 98.13% |
| Logical AUPRO up to 30% false positives | 87.05% → 86.89% | 84.07% → 83.09% |

Every affected image improved by 1.12–5.11 percentage points at seed 42 and 1.23–4.90 points at seed 7. The change improved the boundaries of large masks. It recovered no missed cases. Logical misses remained at 3 and 7 respectively, and structural misses remained at 8 and 6. The decrease in AUPRO shows that better overlap at the selected threshold did not translate into better region coverage across thresholds.

The `screw_bag.free_space` records in [the results archive](normal_parts_composition_results.json) include the control scores, translations, rotations, brightness tests, training seeds and changed counts. The key `unbounded` means direct prediction. Recalculating pooled Dice from the recorded pixel counts for this run and the existing juice-bottle, breakfast-box, pushpin and connector runs gives 15 of 15 targets at each seed across 1,568 images. These are retrospective results with different options per product. A single unchanged configuration across products still needs testing. Breakfast boxes had the most structural misses, 19 and 24 out of 90, making small individual defects a priority.

## One fixed configuration across products

The earlier comparison combined the last successful experiment for each product. That left a practical question open. Could we give the detector an anonymous directory of normal images and use the same options every time?

[The unified evaluator](normal_parts/unified.py) passes the same options to the shared detector for every directory. It only supplies the image arrays and the seed to model fitting. The directory name identifies files for loading and scoring. No model sees it. The detector first learns landmarks from normal training images, checks their stability on normal validation images, then uses its existing decision rules to choose which models to fit. The full list of enabled options is recorded with each run.

To repeat, use a separate result filename for each product and seed.

```bash
python -m normal_parts.unified "$root" result-42.json --seed 42
python -m normal_parts.unified "$root" result-7.json --seed 7
```

The evaluator fits from scratch and scores every image. It encodes each score map as a PNG in memory, decodes it and checks equality before recounting mask overlap at bin 160. It checks every image identifier and count against the detector report. It also recomputes pooled Dice and the mean of individual defective-image Dice. Normal images contribute false positives to each pooled score, appearing once in the combined calculation. Each result includes a SHA-256 digest of the sequence of image identifiers, null separators and encoded PNGs in evaluation order. It retains the counts and digest to limit disk use. Reproducing the digest also requires a compatible PNG encoder.

### Diagnostic on small surface defects

The earlier breakfast-box failures included shallow cuts and dents near ordinary dimples, along with foreign objects and damaged packaging. I tried adding the difference between each color channel and its local 5 × 5 mean to the input of the surface network. Both the color-only control and the expanded network learned from normal crops with simulated creases. I set the alarm cutoff at the highest unsmoothed response on normal validation images.

The color-only control produced no alerts at either seed. The extra channels yielded overlap on 10 and 7 of the 90 structural images, with 0 and 2 false alarms on the 102 clean images. These are isolated network results. Many of the detections were already covered by other parts of the pipeline. A second diagnostic used crops of discovered components with their inferred identities and simulated changes relative to local brightness. On a subset of previously silent cases it found a different defect at each seed, alongside one and two false positives. Neither diagnostic entered the fixed configuration. This leaves an open question about learning which marks are expected on a normal component.

### Results with identical settings

I refit the detector ten times, once for each combination of five products and two random seeds. Every run started with normal images. Each seed covered 1,778 training images, 305 normal validation images and 1,568 test images. The [unified results archive](normal_parts_unified_results.json) contains the settings, route, per-image pixel counts, PNG digest and metrics for each run. Each pair below gives seed 42 followed by seed 7. Scores are percentages.

| Product | Selected method | Logical Dice | Structural Dice | Combined Dice |
|---|---|---:|---:|---:|
| Juice bottle | Moving landmarks | 88.811 / 88.013 | 86.629 / 86.549 | 88.530 / 87.838 |
| Breakfast box | Variable regions | 88.350 / 89.308 | 88.633 / 88.418 | 88.490 / 89.237 |
| Screw bag | Mobile inventory | 96.868 / 96.675 | 85.162 / 85.247 | 96.636 / 96.442 |
| Pushpins | Fixed supports | 93.255 / 92.345 | 85.148 / 85.022 | 93.128 / 92.227 |
| Splicing connectors | Paired landmarks | 95.946 / 95.894 | 87.739 / 87.297 | 95.503 / 95.428 |

Both seeds passed all 15 pooled thresholds. The narrowest margin was 0.022 percentage points for pushpin structural localization at seed 7. The metrics and pixel totals reproduced the previously separate experiments for all five products. This establishes that those results can be obtained with the same settings. It adds no performance gain over the separate runs.

### How often did both fits fail on the same image?

Of 993 defective images, 40 had zero overlap at both seeds. Another 22 had zero overlap at just one seed. The two fits raised alarms on 13 and 21 of the 575 clean images. The following table compares individual defective images. The last column uses 50% Dice as a diagnostic to include partial failures.

| Product | Mean logical Dice 42 / 7 | Mean structural Dice 42 / 7 | Logical misses at both seeds | Structural misses at both seeds | Structural Dice below 50% at both seeds |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 87.71 / 86.84 | 73.30 / 73.21 | 1/142 | 0/94 | 13/94 |
| Breakfast box | 84.49 / 86.40 | 54.88 / 52.78 | 0/83 | 18/90 | 28/90 |
| Screw bag | 89.34 / 85.60 | 74.36 / 75.59 | 3/137 | 5/82 | 6/82 |
| Pushpins | 90.91 / 88.31 | 82.09 / 82.56 | 0/91 | 0/81 | 1/81 |
| Splicing connectors | 85.11 / 83.23 | 62.61 / 62.63 | 3/108 | 10/85 | 23/85 |

Breakfast boxes and connectors accounted for 28 of 33 persistent structural misses. The 28 poorly localized breakfast-box cases contained 38,906 of 1,447,627 annotated structural pixels. Their median defect area was 782.5 pixels, compared with 4,106 for the other 62 cases. This explains how the pooled result could exceed 88% while many images remained difficult.

A further diagnostic compared texture patches within each discovered component type to patches from normal examples. Both runs flagged structural image 054. Both masks missed the annotated dent entirely. Adjusting the scores for distance from the component center recovered some damage but introduced additional alarms on clean images. I kept the original model for the evaluation above.

To recount the archive without fitting, run `python -m unittest discover -s tests -p test_unified.py`. The archive test checks each image's counts, totals, pooled and mean Dice, complete misses and strict thresholds. Regenerate the predictions with the evaluator to check the model itself.

The five product categories all influenced development. The pipeline uses learned component models alongside manually chosen criteria for deciding when to use them. Independent evaluation on a new category and a learned alternative to those routing decisions remain open.

## Choosing a spatial model by hiding one part

The first routing decision affects every image of a product. Should a missing part have a predictable position, or could it be anywhere in the enclosure? The previous detector compared the closest center to a one-to-one assignment and required 95% agreement. That can fail when several parts shift together.

The new option `--predict-layout` asks the model to predict missing landmarks on normal photographs. Each photograph with *k* detected points gives *k* training examples. Each example hides one point. Neither predictor receives its index. The inputs consist of the remaining coordinates.

- [SetCompletion](normal_parts/set_completion.py) matches normal detections to recurring spatial roles. It predicts which role is absent and how far the missing point should be from its usual location.
- [PooledCompletion](normal_parts/layout_prediction.py) encodes each visible point with the same network, sums the resulting vectors and predicts a location. This allows relationships between mobile parts without assigning each part a permanent place.
- The training mean gives a reference prediction that ignores all visible parts.

The detector chooses recurring slots only when the slot model has lower root mean squared distance on normal validation images than both alternatives. Ties use the mobile path. The earlier agreement statistic remains available for comparison. The new decision uses no product name, supplied role count or threshold on agreement. Landmark discovery still uses its existing checks. The alternatives, training objectives and comparison rule are human choices.

### Normal-image deletion test

Each entry gives seed 42 followed by seed 7. Distances are in pixels at the detector's working resolution, with the longer edge resized to 640 pixels. Each seed used 1,569 validation deletions to choose the spatial model. The last two columns evaluate on a separate set of 3,046 deletions from clean test images. The matching control assigns visible points to training centers and predicts the unassigned center.

| Product | Validation, slots | Validation, pooled | Validation, mean | Clean test, selected network | Clean test, matching |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 8.92 / 9.46 | 11.65 / 15.12 | 87.63 / 86.42 | 9.53 / 10.21 | 14.71 / 15.04 |
| Breakfast box | 14.13 / 14.44 | 24.18 / 23.18 | 112.47 / 112.91 | 23.36 / 25.08 | 33.17 / 35.65 |
| Screw bag | 89.69 / 93.69 | 74.10 / 72.83 | 78.55 / 78.62 | 78.39 / 76.37 | 79.75 / 77.96 |
| Pushpins | 36.68 / 51.65 | 129.60 / 134.83 | 192.44 / 193.20 | 42.49 / 49.64 | 46.64 / 58.41 |
| Splicing connectors | 21.53 / 21.54 | 23.99 / 25.55 | 189.96 / 189.51 | 23.17 / 23.14 | 26.80 / 26.55 |

The pooled network beat the mean on screw bags at both seeds. Some location information was present even when a fixed assignment was unhelpful. This is why the mean alone is an inadequate control for the pooled network. The full detector uses the comparison to choose a downstream method. It does not mark a single predicted point as the location of a missing mobile part.

### Controls on the point sets

The selector reproduced all ten original choices when refitting just the predictors with seeds 11, 123 and 2026. A quarter turn of the coordinates and a random reordering of the points within each photograph also preserved all ten choices. Randomly regrouping the same points across photographs destroyed co-occurrence while preserving marginal positions. All ten fits then chose mobile parts.

I also shifted all points in each photograph together, preserving their relative positions and detection scores. Each axis received an independent zero-mean Gaussian translation. The standard deviation below is a fraction of the median minimum separation between detected points in a training image. The predictors were trained on the original positions. Validation and clean test sets received independent shifts.

| Shift | Old decisions retained out of 10 | Learned decisions retained out of 10 | Old selection, test error | Learned selection, test error |
|---|---:|---:|---:|---:|
| 0% | 10 | 10 | 36.14 | 36.14 |
| 10% | 10 | 10 | 47.94 | 47.94 |
| 20% | 10 | 10 | 80.23 | 80.23 |
| 30% | 7 | 10 | 134.12 | 118.43 |
| 40% | 2 | 8 | 165.70 | 149.28 |

Retention measures consistency with the original decisions. It does not prove which assignment is correct. To compare prediction errors fairly, both selectors use the same fitted predictors. A fixed decision uses the slot model. A mobile decision takes whichever of the pooled model and the training mean had lower validation error. The table averages the ten test errors equally. At 30% shift, the learned choice reduced test error for pushpins at both seeds but increased it for breakfast boxes at seed 7 from 125.64 to 135.67 pixels. These are exploratory coordinate tests. They allow points outside the frame and do not test landmark discovery under a real camera shift.

### Repeating the layout experiment

Use the same commands and a new output file for each product and seed. The diagnostic command refits the predictors and reports the transformations and held-out comparisons.

```bash
python -m normal_parts.unified "$root" layout-42.json --predict-layout --seed 42
python -m normal_parts.layout_prediction_check "$root" --seed 42
```

### End-to-end verification

The ten fresh fits with `--predict-layout` reproduced every earlier image count, metric and PNG sequence digest. All 15 thresholds still passed at each seed. The [layout report](normal_parts_layout_results.json) records the validation errors from each full run alongside the independently refitted prediction controls. The control fits used one CPU thread and the detector used two. The errors agreed within 0.001 pixels. The new selector replaces one manually chosen threshold. The later choices among support, motion, material and pair models still depend on engineered tests.

## When a surface alarm hides an extra part

At seed 7 two pushpin images had no overlap with the actual logical defect. Both contained an extra part. The inventory prediction covered 1,232 and 1,475 correct pixels respectively. A surface network then reported possible damage in a different location. The detector discarded the entire inventory prediction.

I changed how the detector resolves these competing predictions. When the inventory finds a single surplus and the final damage mask misses the surplus entirely, the original surplus goes to the existing neural identity check. That check can still identify foreign material. If the two masks touch, the damage prediction stands. This is a manually designed arbitration rule. It assumes that a spatially unrelated mark cannot explain the extra part. When two genuine defects coexist, prioritizing the surplus could hide the second defect.

### Pushpin comparison

| Seed 7 metric | Earlier | With overlap check |
|---|---:|---:|
| Logical Dice | 92.345% | 92.442% |
| Mean logical Dice per defective image | 88.312% | 90.179% |
| Logical AUPRO up to 30% false positives | 81.585% | 82.269% |
| Logical images with zero overlap | 2/91 | 0/91 |
| Structural Dice | 85.022% | 85.022% |
| Combined Dice | 92.227% | 92.323% |

The two repaired masks reached 80.02% Dice on image 009 and 89.89% on image 011. All 308 other maps at seed 7 and all 310 at seed 42 were unchanged. The full refits matched an independent replay that refit the identity model where needed and recounted every image. The combined PNG digests matched at both seeds. The correction applies only on the support path. Only pushpins took that path in the ten layout runs. The other four products were evaluated with the new layout selector alone.

### Why the overlap matters

There were six competing damage and surplus masks at seed 42, all overlapping. At seed 7 three overlapped and two were disjoint. Always substituting the raw surplus mask for damage would reduce structural Dice to 77.47% and 82.38% respectively. Keeping both masks on disjoint cases gave 90.04% mean logical Dice at seed 7. Restoring the raw surplus alone gave 90.01%. The identity refinement brought it to 90.18%. These comparisons use the same development cases that revealed the problem. The effect on an independent collection remains unknown.

Repeat with a prepared pushpin directory at each seed.

```bash
python -m normal_parts.unified "$root" surplus-7.json --predict-layout --respect-surplus --seed 7
```

The `surplus` section of the [layout report](normal_parts_layout_results.json) stores the two changed count triples, competing mask overlaps and control results. Counts for unchanged images come from the [fixed-configuration archive](normal_parts_unified_results.json). The improvement recovered two seed-specific misses. The 40 images missed by both seeds remain unresolved.

## Learning to localize overlapping ends

Three of the seven logical defects missed at both seeds involved a connection whose ends touched or overlapped. A break detector can see a gap when material disappears. Here the material stayed visible and sometimes looked thicker. A loose fragment also increased the thickness, even though the original connection remained intact. The difference matters because only the fragment should be marked in that case.

The [join detector](normal_parts/join.py) learns from the occupied pixels between two discovered landmarks. The first network sees thickness and changes in the center line. The second sees the full outline. It learns where the ends overlap and which pixels belong to a detached piece. Training examples come from shifting and combining pieces of intact spans. Attenuated strips provide negative examples. Each network must exceed its own strongest response on normal training and validation images, with a floor of zero. The first checks the interior and the second checks a local five-by-five average. The final mask uses the positive logits of the second network. Agreement is at the image level, so the two peaks can occur in different places.

The earlier endpoint, compatibility and interruption checks retain priority. The new check runs before relative position and surface fallback. It requires the existing paired-landmark representation. The detector still relies on hand-designed synthetic edits, crop dimensions, decision order and a two-endpoint geometry. It learns no new product selector.

### Splicing connector results

Each run used 360 normal training images, 60 normal validation images and all 312 test images. Pooled scores include normal false positives. Mean scores average Dice over defective images in the named group.

| Metric | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Pooled logical Dice | 95.946% | 95.963% | 95.894% | 95.912% |
| Pooled structural Dice | 87.739% | 87.886% | 87.297% | 87.513% |
| Pooled combined Dice | 95.503% | 95.527% | 95.428% | 95.457% |
| Mean logical Dice | 85.11% | 87.92% | 83.23% | 86.13% |
| Mean structural Dice | 62.61% | 63.26% | 62.63% | 63.58% |
| Mean combined Dice | 75.20% | 77.06% | 74.16% | 76.20% |
| Logical misses | 3 | 0 | 4 | 1 |
| Structural misses | 12 | 11 | 10 | 9 |

Logical images 000, 001 and 007 went from zero overlap to positive overlap. Image 010 improved from 128 to 770 correct pixels at seed 42 and from 143 to 771 at seed 7, out of 781. On structural image 045 the old surface mask missed the entire fragment. The learned mask recovered 405 and 621 of its 764 pixels. All five changed masks improved at both seeds.

The [audit](normal_parts_join_results.json) stores the five changes per seed and the aggregate PNG digests. Replaying the previous decision on those five cases and retaining the other 307 maps reproduced the [baseline](normal_parts_unified_results.json) PNG digest and every count triple at each seed. The evaluator also encoded and decoded each new map in memory and checked the metrics against an independent pixel recount. Applying the five changes to the earlier five-product archive reduces persistent misses from 40 to 36 of 993 defective images. Only connectors were refit for this comparison. The other four products had no paired-landmark detector in the previous runs.

### What the controls show

Before competing checks, 248 and 245 images respectively had two sufficiently separated landmarks and plausible material density. The profile network flagged eight at each seed. The outline network flagged 21 and 12. Both agreed on the same six, including structural image 046 where an earlier endpoint decision took priority. None of the 119 eligible normal test images triggered either network at the two main seeds.

The [probe](normal_parts/join_check.py) moves material by integer row shifts on the 60 validation masks. These masks already contributed to calibration. The edits are new. Both fits detected 60 of 60 overlaps and 60 of 60 detached fragments with no alarms on intact or translated masks. Mean synthetic overlap Dice was 80.61% and 85.18%. Fragment Dice was 82.90% and 90.66%. The detector missed all five-pixel steps without overlap and detected only 20 and 5 of the 60 ten-pixel steps. Replacing half of the narrow profile edits with pure steps raised those last counts to 30 each but lost logical image 007 at both seeds. That control remains outside the main configuration.

Changing only the join training seed to 11 on the seed-42 masks and 123 on the seed-7 masks produced nine and five joint alarms respectively. Seed 123 missed image 007. At seed 11 the separate networks flagged two and one normal images respectively, with no simultaneous normal alarm. These were isolated checks of the new detector. The small shift remains unreliable. All real examples informed retrospective development, so an independent evaluation is still needed.

Repeat each command with seed 42 and seed 7 on the prepared connector directory. Choose unused result paths. The controls accept an optional alternate initialization or the pure-step experiment.

```bash
python -m normal_parts.unified "$root" before-42.json --predict-layout --respect-surplus --seed 42
python -m normal_parts.unified "$root" after-42.json --predict-layout --respect-surplus --learn-joins --seed 42
python -m normal_parts.join_check "$root" --seed 42
python -m normal_parts.join_check "$root" --seed 42 --initialization 11
python -m normal_parts.join_check "$root" --seed 42 --pure-steps
```

## Learning when to keep a whole color change

Logical bottle image 098 shows dark liquid reaching the mouth of the bottle. The annotation covers 10,263 pixels in the neck. At seeds 42 and 7 PixelNet already scored 9,273 and 9,110 of those pixels above 0.625. Only 22 passed the additional test for a strong standardized residual at either seed. The old rule required more than 40 such pixels and more than 3% of the connected region. The final masks were empty.

The [region classifier](normal_parts/region_evidence.py) measures whether the color change points in a consistent direction across a connected region. If many pixels become slightly redder together, their average color shift can be informative even when the brightness of each pixel looks ordinary. The classifier also sees the shape, size, normal variation and distribution of PixelNet scores. It excludes independently moving patches, which have their own appearance model.

The training procedure makes three local edits per normal training view with varying strength. It uses the proposed regions that lie predominantly inside or outside each edit, ignores ambiguous overlaps and includes the unmodified training images as negatives. The network must exceed the strongest negative and normal validation response and the median response to synthetic positives. A validation-only cutoff admitted an extra clean bottle at seed 7. Adding regions to existing masks also included unrelated pixels. The final experiment uses the learned decision only after earlier checks return no event and no positive pixels.

### Color change controls

The [control experiment](normal_parts/region_evidence_check.py) adds a constant color shift to a disk at a random eligible location in each normal validation image. The three channel changes sum to zero before clipping. It also checks all 94 unmodified normal test images. The table compares isolated selection rules on identical candidate regions. These are separate from the complete detector, where the region classifier has lower priority than existing decisions.

| Selection rule | Edited images hit, 42 / 7 | Mean edited Dice, 42 / 7 | Clean alarms, 42 / 7 |
|---|---:|---:|---:|
| Strong residual count | 0 / 0 | 0% / 0% | 1 / 3 |
| Larger than every validation region | 1 / 54 | 1.53% / 95.96% | 2 / 4 |
| Every proposal | 54 / 54 | 86.34% / 90.87% | 63 / 55 |
| Learned region classifier | 47 / 52 | 82.82% / 92.43% | 0 / 0 |

The area rule was sensitive to the largest normal proposal, which changed from 1,309 pixels to 842 with the seed. The classifier missed some synthetic edits at both seeds. The clean validation views were used for calibration before these edits. Benchmark feedback informed the design, including the decision to restrict this check to empty predictions.

### Complete bottle refits

| Measure | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Pooled logical Dice | 88.81% | 88.97% | 88.01% | 88.18% |
| Mean logical Dice | 87.71% | 88.37% | 86.84% | 87.50% |
| Pooled structural Dice | 86.63% | 86.63% | 86.55% | 86.55% |
| Pooled combined Dice | 88.53% | 88.67% | 87.84% | 87.98% |
| Mean combined Dice | 81.97% | 82.36% | 81.41% | 81.81% |
| Logical misses | 1 | 0 | 1 | 0 |

Only image 098 changed. Its Dice reached 94.14% and 93.59%. All 142 logical bottle images had some overlap with their annotation at both seeds. Seed 7 still missed one structural defect. The [region audit](normal_parts_region_results.json) records the new counts and digests. Replaying the previous decision on the changed image with the other 329 predictions intact reproduced the [original](normal_parts_unified_results.json) PNG digest and every overlap triple. Both complete runs also passed the in-memory PNG recount.

Applying these counts and the [join changes](normal_parts_join_results.json) to the previous five-product comparison leaves 35 of 993 defective images missed at both seeds, including three logical screw-bag defects. This is a replay across archived runs. The new region classifier runs only when the motion model is selected. Only the bottle experiments were refit here.

Run the following on the prepared bottle directory with each seed, using a fresh output path. Omit `--region-evidence` to reproduce the previous decision.

```bash
python -m normal_parts.unified "$root" region-42.json --predict-layout --respect-surplus --learn-joins --region-evidence --seed 42
python -m normal_parts.region_evidence_check "$root" --seed 42
```

### Remaining errors in incompatible combinations

The 22 logical images with a component conflict contain 1,050,306 annotated pixels. At seed 42 the detector missed 217,865. Of those, 38,816 were in the moving patches. Outside those patches, 175,276 were beyond the convex hull of the pixels that varied most between normal product variants and 3,773 were inside it. The corresponding counts at seed 7 were 34,832, 175,302 and 3,773. Color variation alone gives an incomplete outline of the object.

A diagnostic expanded the context into nearby pixels outside the hull. It used the median shorter half-width of the tracked regions as a distance limit, 41.5 pixels, and tried twice that distance as well. With normal silhouette support above 0.1 and the shorter limit it added 272,602 pixels at each seed, of which 156,177 were correct. Doubling the distance added another 126,500 pixels for only 3,061 more hits. These expansions remain diagnostic. A useful next test would ask whether normal views can teach a model to distinguish an object's outer boundary from the internal boundary where its material changes.

## Learning which direction a part extends

Three screw bags had a logical defect with no overlap at either seed. In each, a short screw ended too early. The detector looked for sustained bright texture along a line from each head. In images 094 and 110 the two heads nearly touched. The strongest texture from the first head ran along the **other** screw. In image 092 a packaging edge alarm took precedence over the length comparison.

The [direction network](normal_parts/paired_direction.py) ranks nearby image strips at 120 rotations around a learned landmark. It sees the attachment and the beginning of the part. Moving the view along the full part would give a long neighboring object more influence. The earlier alignment method provides initial directions for 345 of 360 training bags at each seed, using only confident landmarks whose measured lengths fit the two normal ranges. Each batch contains nearby directions, the opposite direction and random alternatives. The target gives partial credit to angles close to the initial estimate. The network interpolates scores near its best direction, including across zero degrees.

The fit uses the weakest best-direction score from 60 intact validation pairs as its confidence floor. The earlier length network measures both parts along the new axes. The learned length relationship proposes a repair when those measurements violate the expected combination. This can recover a pair when the original detector was uncertain about its second landmark. It can supersede an edge alarm. If the earlier pair model already proposed the same parts and target endpoints, its original mask stays in place. Other alarm types retain priority.

### Direction controls

The [controlled experiment](normal_parts/paired_direction_check.py) takes the compatible pairs in the validation set, orients their crops back to back and rotates the scene. The attachment centers and true directions are known from construction. The experiment then shortens the smaller part by 60% of the difference between normal lengths. It evaluates orientation and repair proposals with the centers supplied. It does not evaluate landmark discovery. The table counts proposed repairs to the correct part and endpoint before applying the confidence floor.

| Seed | Eligible pairs | Original rule | Learned directions | Learned directions with synthetic training |
|---|---:|---:|---:|---:|
| 42 | 58 | 15 | 50 | 58 |
| 7 | 59 | 13 | 48 | 59 |

On intact recombinations the original method proposed zero repairs at both seeds. Learned directions proposed zero and one respectively. On the original 60 unmodified validation bags, the learned views proposed zero repairs at both seeds. Abstaining on an uncertain measurement can also produce no repair.

The additional synthetic training control created back-to-back pairs with random truncations from normal training crops. The evaluation uses the same rendering procedure with different images. Although this eliminated reversals on the synthetic pairs, at seed 42 it would replace an accurate packaging tear mask on structural image 011 with a length proposal that misses the tear. The main model uses only intact training photographs for direction learning.

An exploratory replay that substituted the new measurements even when both estimators agreed on the repair target reduced Dice on 27 of 54 changed images at seed 42 and 24 of 51 at seed 7. These comparisons motivated retaining the original mask on agreement. Changing only the direction training seed to 11 and 123, with the respective upstream fits held fixed, recovered the same previously missed logical images in the isolated replay. The full pipeline was developed with feedback from these test cases. The controls measure behavior on this development benchmark.

Run the diagnostic on the prepared screw-bag directory. Repeat at seed 7 with alternate initialization 123.

```bash
python -m normal_parts.paired_direction_check "$root" --seed 42
python -m normal_parts.paired_direction_check "$root" --seed 42 --initialization 11
python -m normal_parts.paired_direction_check "$root" --seed 42 --augment
```

### Screw-bag results with learned direction

The full refits used 360 training, 60 validation and 341 test images per seed. The new decisions changed three maps at seed 42 and seven at seed 7. All changes recovered previously missed logical anomalies. Replaying the previous decision on those images reproduced every [baseline count and PNG digest](normal_parts_unified_results.json). The [direction audit](normal_parts_direction_results.json) contains the changed counts, previous events, inferred lengths and controls.

| Metric | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Pooled logical Dice | 96.868% | 96.901% | 96.675% | 96.780% |
| Mean logical Dice | 89.34% | 91.19% | 85.60% | 89.90% |
| Pooled structural Dice | 85.162% | 85.162% | 85.247% | 85.247% |
| Pooled combined Dice | 96.636% | 96.668% | 96.442% | 96.545% |
| Mean combined Dice | 83.73% | 84.89% | 81.85% | 84.54% |
| Logical misses | 3 | 0 | 7 | 0 |
| Structural misses | 8 | 8 | 6 | 6 |

The repaired masks for 092, 094 and 110 reached 82.69%, 84.00% and 85.88% Dice at seed 42. The corresponding seed-7 scores were 82.99%, 77.20% and 81.60%. In image 094 at seed 42, the first direction changed by about 167 degrees. The estimated lengths changed from 78 and 83 columns to 36 and 81. The typical lengths were 54 and 81. The short part could now be extended to its expected endpoint without changing the intact partner.

The network still depends on a hand-designed family of candidate views and pseudo-labels from the earlier texture search. Its confidence gate and the order of competing alarms are engineered. It requires two recurrent landmarks and a learned length relationship. No single learned model yet discovers all of those assumptions from raw pixels.

## Five-product refits with learned directions

The [benchmark command](normal_parts/benchmark.py) uses the same switches for all directories. Each fit starts from the normal photographs of one product. The directory name labels the report. The fitting code receives image arrays and the seed. The pipeline selects different models from those images and still uses manually designed routing, candidate generation, geometry and alarm priorities.

Each seed covered 1,778 training images, 305 normal calibration images and 1,568 test images. All ten fits ran with the learned spatial selector, surplus handling, join detector, region classifier and direction scorer enabled. The [results archive](normal_parts_benchmark_results.json) records settings, per-image counts, PNG digests and metrics. The evaluator checked encoded and decoded predictions against ground truth in memory. All eight runs outside screw bags reproduced the earlier complete map digests and counts for their respective latest configurations.

### Pooled pixel Dice

Each entry gives seed 42 followed by seed 7. Logical and structural scores include the normal images. Combined Dice pools all images once.

| Product | Logical | Structural | Combined |
|---|---:|---:|---:|
| Juice bottle | 88.974% / 88.177% | 86.629% / 86.549% | 88.672% / 87.980% |
| Breakfast box | 88.350% / 89.308% | 88.633% / 88.418% | 88.490% / 89.237% |
| Screw bag | 96.901% / 96.780% | 85.162% / 85.247% | 96.668% / 96.545% |
| Pushpins | 93.255% / 92.442% | 85.148% / 85.022% | 93.128% / 92.323% |
| Splicing connectors | 95.963% / 95.912% | 87.886% / 87.513% | 95.527% / 95.457% |

Both seeds exceeded the 80% logical, 85% structural and 80% combined targets on all five products. The smallest margin was 0.022 percentage points on pushpin structural Dice at seed 7.

### Individual defects

The first two columns give average Dice over defective images in that group. The last two columns count images across both groups where the indicated failure occurred at **both** seeds.

| Product | Mean logical | Mean structural | Zero overlap | Dice below 50% |
|---|---:|---:|---:|---:|
| Juice bottle | 88.37% / 87.50% | 73.30% / 73.21% | 0 | 14 |
| Breakfast box | 84.49% / 86.40% | 54.88% / 52.78% | 18 | 28 |
| Screw bag | 91.19% / 89.90% | 74.36% / 75.59% | 5 | 7 |
| Pushpins | 90.91% / 90.18% | 82.09% / 82.56% | 0 | 1 |
| Splicing connectors | 87.92% / 86.13% | 63.26% / 63.58% | 9 | 22 |

Of 993 defective images, 32 had zero overlap at both seeds, down from 40 in the earlier fixed configuration. All 32 were structural. Seed 42 missed logical breakfast-box image 006 and seed 7 missed logical connector image 093. Of 72 images below 50% Dice at both seeds, two were logical, bottle 053 and screw bag 091. The 50% cutoff is a diagnostic. Zero overlap alone misses these partial failures.

To refit and verify all products, supply prepared directories with distinct names and a new path for the report. The evaluator writes a single JSON file.

```bash
python -m normal_parts.benchmark comparison.json \
  "$HOME/Downloads/juice_bottle" "$WORK/breakfast_box" "$WORK/screw_bag" \
  "$WORK/pushpins" "$WORK/splicing_connectors" --seeds 42 7
```

The design used retrospective feedback from benchmark failures. Pooled scores establish performance on these images. A blind test on unseen products and automatic discovery of the remaining geometric assumptions are still open research questions.

### What remains difficult on breakfast boxes

Visual inspection placed 15 of the 18 repeated structural misses on fruit surfaces. Some small cuts and punctures resemble ordinary dimples. A pilot tried matching local keypoints inside each detected component to an earlier normal crop. It matched 149 out of 150 training crops rotated by 30 degrees, but found no geometrically consistent match for any of the 186 validation crops. Reusing an exact reference is unlikely to cover these cases.

A second pilot trained on simulated shading changes. It recovered none of the missed defects in the diagnostic subset and raised clean alarms. A resolution check used the original 1,600-pixel photographs from the archive and matched crops downsampled to the equivalent of 640 pixels. A neural predictor estimated the expected strength and variation of texture at five scales from local color, component identity and radial position. In the seed-42 subset of 96 clean, 23 structural and one logical image, excess texture highlighted image 052 at both resolutions, with false alarms on clean images. The pilot offers little evidence that increasing resolution alone will recover the missing defects. These exploratory checks did not change benchmark predictions.

## Predicting a missing landmark when the whole layout moves

On normal images, hiding one detected landmark tests whether the network
can predict its location from the others. The original slot predictor
measures offsets from centers learned in the training camera frame. Moving
the entire point set together preserves all the relationships between
parts, yet raised its validation-selected baseline's mean test error from
36.14 to 118.43 pixels at 30% displacement. This made common motion a
useful failure to isolate before changing the visual encoder.

Randomly translating training sets gave inconsistent gains. Centering
visible points alone also lost information. For example, with only two
parts the sole visible point always lands at the origin after centering.

The new experiment keeps the trained slot network and considers each
possible missing part in turn. It estimates the expected center of the
remaining points, then attributes part of the observed offset to common
motion. The fraction grows with the excess variance of complete normal
validation centroids over training centroids. The network scores each
realigned set. The final estimate averages the candidate locations in
image coordinates using the neural scores and a penalty for unlikely
offsets. This correction still uses an engineered model of translation.

Selecting by validation error alone increased unshifted error to 36.63
pixels. After inspecting this result I added a guard. It requires evidence
of increased centroid variance on either axis using a one-sided F test
at 0.025 per axis. This is a heuristic given possible non-Gaussian
landmark errors. The previous predictor remains available in all cases.

### Normal-image displacement control

I reused the saved normal landmark coordinates from both seeds and all
five products. For each image, one Gaussian shift applies to every point.
Its per-axis standard deviation is the stated fraction of the median
minimum training spacing. Validation and test draws are independent.
Each seed has 3,046 held-out deletions. The table averages Euclidean RMSE
in pixels equally across product and training seed. Lower is better.

| Shift | Original draws, baseline | Guarded | Fresh draws, baseline | Guarded |
|---|---:|---:|---:|---:|
| 0% | 36.14 | 36.13 | 36.14 | 36.13 |
| 10% | 47.94 | 41.87 | 47.55 | 42.82 |
| 20% | 80.23 | 63.15 | 77.42 | 58.91 |
| 30% | 118.43 | 95.17 | 114.49 | 90.97 |
| 40% | 149.28 | 122.91 | 145.50 | 116.15 |

Fresh draws use seeds 501, 502 and 503 on the same images. At 30%,
24 of 30 comparisons improved and six tied. At 10%, 16 improved,
11 tied and three worsened. Zero displacement repeats identical inputs.
This assumes validation captures the extra movement. It does not test
unexpected test-only movement, image cropping or landmark extraction
after a camera shift. The experiment leaves the benchmark detector
unchanged and establishes no improvement in anomaly-mask Dice.

[Per-run results](normal_parts_relative_results.json) include the
unguarded choice. To regenerate from the five extracted dataset roots,
run the following with the repository environment active.

```bash
python -m normal_parts.relative_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```

## Which parts predict the rest of the product?

The fixed-layout detector previously tried motion, then a linked pair,
then variable regions. Whether one of those implementations could be fit
determined the choice. This experiment asks a direct question first.
Can any single component identify the type of product after we hide all
components from the surrounding view?

The procedure uses landmarks learned from normal photographs. It matches
them to recurring positions, takes a square around each at the learned
radius and removes the union of those squares from a color histogram.
Clustering the remaining pixels supplies a training target. A small neural
classifier for each position sees a grayscale patch with its average
brightness removed. A link requires at least two context classes, all
classes represented in normal validation and correct predictions on
every validation image. These strict criteria may discard real but noisy
relationships.

The optional `--predict-views` selector runs after the existing mobile and
separated-support checks. No reliable links selects variable regions.
Partial coverage selects the motion detector. Complete coverage tries the
paired detector. These mappings and the specialist models still involve
engineering. The learned quantity is the set of informative roles.

| Normal-image probe | Context classes | Linked roles at both seeds |
|---|---:|---|
| Juice bottle | 3 | Upper fruit label only |
| Breakfast box | 1 | None |
| Screw bag | 2 | None |
| Pushpins | 1 | None |
| Splicing connectors | 3 | Both ends |

In the standalone probe, shuffling training contexts removed every link.
Retraining after rotating the extracted patches by a quarter turn kept
the same links. The rotated bottle classifier made two errors in 94
held-out normal images at seed 42. Rotation here changes the extracted
patches only. It does not test the entire camera pipeline.

For the original orientation, at each seed the fruit patch disagreed with
0 of 2,860 same-class and 5,882 of 5,882 different-class contexts. Each
connector end disagreed with 0 of 4,602 same-class and 9,440 of 9,440
different-class contexts. These are all ordered pairings of the held-out
observations. They reuse photographs and the context classes themselves
are learned. Real mismatches provide a stronger check.

### A shortcut exposed by real incompatible combinations

The surrounding pixels of an otherwise correct component can reveal the
answer. A wide crop of the text label includes colored liquid. At both
seeds a color classifier predicted every validation class from this crop,
even though the printed text is shared across variants. Removing color
and average brightness eliminated this link. The upper patch still
predicted all 94 clean examples but missed ten of 22 incompatible
fruit–liquid combinations at each seed.

For each validated link I trained classifiers on centered windows of
6, 8, 10, 12, 16, 20 and 24 cells inside the 24 by 24 patch. The smallest
perfect window by itself led to false alarms on clean connectors. The
revised selection requires perfect unshifted validation predictions and
minimizes the total errors when shifting the validation window one cell
in each cardinal direction. Ties favor the smaller window. Only normal
images contribute to parameter fitting and this selection.

| Standalone classifier | Real bottle mismatches detected, seeds 42 / 7 | Clean bottle alarms, seeds 42 / 7 |
|---|---:|---:|
| Full color crops | 9 / 7 of 22 | 1 / 1 of 94 |
| Full centered grayscale crops | 12 / 12 of 22 | 0 / 0 of 94 |
| Validation-selected window | 22 / 22 of 22 | 0 / 0 of 94 |

The selected widths were 16 and 8 cells for the fruit label and 24 for
both connector ends at both seeds. The latter classifiers flagged 31 of
108 logical connector images at each seed and none of 119 clean images.
The test includes other kinds of violations, such as relative displacement.
Conflicts alone cannot detect all of them. The 22 bottle cases are the
visually reviewed logical images 120–141. The training algorithm does
not receive these indices. The development process used these failures
to choose experiments, so this is a retrospective subgroup analysis.

[Normal controls and actual conflict indices](normal_parts_context_views_results.json)
use saved landmark detections. Refit from extracted image roots with
`python -m normal_parts.context_views_check "$root"` and
`python -m normal_parts.context_conflicts "$root"`. The first reports
ordered pair counts as [disagreements, total]. The second reports
zero-based indices in sorted file order. Products with a single context
class have no conflict classifier.

## Localizing a confirmed disagreement in two coordinate systems

The original relationship alarm detected all 22 incompatible bottle
combinations. Its masks still missed much of the context, particularly
near the lower label. The new refinement runs only on existing conflict
events in the motion model. It also requires a disagreement between the
independently trained patch classifier and the surrounding view. The
window experiment improves that second check. It does not represent
22 newly detected bottles in the full detector.

A small neural network predicts the context class from a pixel's color
and normalized image position. It sees 1,536 randomly sampled pixels per
normal training image. The only target is the class discovered from the
masked context. At inference, pixels supporting the observed context
provide a proposed extension. A separate local comparison aligns normal
crops on each landmark, computes their average appearance per class and
measures how much those averages differ. Otsu thresholds on the mean
brightness and between-class variation identify common material to
exclude. A patch whose identity conflicts with the context retains its
original registered map.

Three errors guided the design. First, replacing the whole heat map with
the new binary prediction erased confidence rankings. Second, extending
every indicated region added isolated responses near the cap. Third,
the classifier for surrounding material was less precise than the
registered detector inside the fruit patch. The final method keeps only
connected extensions overlapping the original decision and places added
pixels at the decision threshold. Stronger original scores keep their
rank. The 0.6 posterior cutoff, smoothing, expansion, silhouette and
connection rules are still engineered.

| Logical bottle evaluation | Dice 42 | Dice 7 | AUPRO 42 | AUPRO 7 |
|---|---:|---:|---:|---:|
| Previous detector | 88.97% | 88.18% | 91.73% | 90.69% |
| Replace with binary region | 90.07% | 88.95% | 87.91% | 86.94% |
| Add region at the decision threshold | 90.08% | 88.99% | 92.38% | 91.39% |
| Preserve the linked patch and require overlap | 90.32% | 89.36% | 92.24% | 91.27% |

The final step improves Dice and precision over the unrestricted
extension. Its AUPRO is slightly lower than the unrestricted extension
at both seeds. Compared with the previous detector, precision fell from
94.74% to 94.10% and from 94.39% to 93.55%. Recall rose from 83.87% to
86.83% and from 82.73% to 85.52%.

| Bottle metric | Before 42 | After 42 | Before 7 | After 7 |
|---|---:|---:|---:|---:|
| Pooled Dice on the 22 mismatches | 86.37% | 90.67% | 86.23% | 89.94% |
| Mean logical Dice per defective image | 88.37% | 89.03% | 87.50% | 88.07% |
| Structural Dice | 86.63% | 86.63% | 86.55% | 86.55% |
| Combined Dice | 88.67% | 89.84% | 87.98% | 89.00% |

Every affected image improved at both seeds. The other 308 bottle images
had identical pixel counts. The new decisions recovered 97,494 and
91,867 true pixels while adding 26,065 and 32,304 false positives.
Unrestricted expansion had added 55,576 and 72,128 false positives.
The [control archive](normal_parts_conflict_results.json) records the
replacement, unrestricted and final runs under `pixel`, `merge` and
`linked`, respectively. Each change contains the previous and current
[overlap, predicted, annotated] counts.

## Five-product refits with masked context

Each cell gives pooled Dice at seeds 42 and 7, in that order. All ten
fits used the same options. The detector learned separate parameters
from each product's normal training and validation images.

| Product | Logical | Structural | Combined |
|---|---:|---:|---:|
| Juice bottle | 90.32% / 89.36% | 86.63% / 86.55% | 89.84% / 89.00% |
| Breakfast box | 88.35% / 89.31% | 88.63% / 88.42% | 88.49% / 89.24% |
| Screw bag | 96.90% / 96.78% | 85.16% / 85.25% | 96.67% / 96.55% |
| Pushpins | 93.26% / 92.44% | 85.15% / 85.02% | 93.13% / 92.32% |
| Splicing connectors | 95.96% / 95.91% | 87.89% / 87.51% | 95.53% / 95.46% |

The [full archive](normal_parts_view_benchmark_results.json) covers
1,568 test images per seed. Each evaluation encoded the heat maps as
PNGs in memory, decoded them, checked all overlap counts and hashed the
ordered outputs. The four products outside the motion branch matched
the previous benchmark's map hashes, individual counts and metrics at
both seeds. An independent replay of the bottle extension on saved
baseline maps reproduced all 44 changed count triples.

The strict pooled targets passed at both seeds. The narrowest margin
was pushpin structural Dice at seed 7, just 0.022 percentage points
above 85%. One logical case had no overlap at each seed, a different
case each time. The 32 structural defects missed at both seeds remain
18 breakfast boxes, nine connectors and five screw bags. Per-image
structural Dice on breakfast boxes averaged only 54.88% and 52.78%
respectively. The aggregate scores conceal substantial remaining errors.

The new links reduce the dependence on trial fitting for fixed layouts.
The available strategies, mapping from links to strategies, requirement
for a prior alarm and several pixel rules remain hand-designed. All
five products informed development. Performance on a new product and
fully learned selection of reasoning strategies remain open questions.

Use a new output file for the refit. Omitting `--context-views` runs the
previous benchmark. The unit test below recounts the saved results
without retraining.

```bash
python -m normal_parts.benchmark views.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" --context-views --seeds 42 7
python -m unittest tests.test_context_views tests.test_conflict_pixels
```

## Predicting hidden pixels along a connection

The masked-context benchmark missed nine structural connector defects at
both seeds. Two cuts occupied just 45 and 53 pixels. A third defect
extended into a support. The central strip covered only 14 of its 292
marked pixels. Even perfect predictions inside that crop would have missed
most of the damage. These cases motivated two different questions.

* **Does a pixel look right next to its neighbors?** Hide its three color
  channels and predict them from the other pixels across the connection.
  Ignore the two outermost positions during calibration and detection
  because each has neighbors on only one side.
* **Does the whole cross-section look right?** Follow the dominant
  material between the inner edges of two detected supports. Hide the
  entire cross-section so that a change spanning its width cannot supply
  its own explanation.

Both networks see the query position, distance to the closer end and
a typical cross-section from elsewhere in the same image. The median
excludes the current row. The networks learn a color and an uncertainty
for each channel from 360 normal images. A pixel with an unpredictable
normal color needs a larger error to trigger an alarm. The largest
smoothed peak across training and 60 normal validation images sets the
alarm threshold. Connected pixels above the median normal peak form the
mask around an alarm.

In an exploratory control, replacing the local network with the absolute
difference from the mean of the two neighboring pixels found neither cut
at either seed. The control used the same five-position smoothing and
normal peak calibration. The whole-section predictor alone found the
third defect but missed both cuts. The local predictor alone found both
cuts and missed the third. The control covered previously silent structural
and normal images with usable samples. Test failures informed the design.

The optional check runs only when a pair of connected landmarks was
learned and the previous detector returned no event or positive pixel.
The full-width check runs first. The sampling procedure, choice of masks,
order of checks and fallback rule are hand-designed. The detector never
reads the product name to choose this check.

### Connector refits

Both full refits evaluated all 312 connector images. Compared with the
[masked-context baseline](normal_parts_view_benchmark_results.json),
only structural cases 001, 004 and 010 changed pixel counts at either
seed. No normal or logical image gained a positive pixel.

| Seed | Structural misses out of 85 | Mean structural Dice per defect | Pooled structural Dice | Structural AUPRO at 30% |
|---|---:|---:|---:|---:|
| 42 | 11 → 8 | 63.26% → 65.96% | 87.89% → 87.93% | 62.03% → 63.83% |
| 7 | 9 → 6 | 63.58% → 66.27% | 87.51% → 87.56% | 62.54% → 64.32% |

Each run recovered 181 of 292 marked pixels on case 010 with 234
predicted pixels. The three defects together cover only 390 of 259,765
structural foreground pixels. This explains why the gain is clearer
when each defect has equal weight. Six structural cases still have no
overlap at either seed. Logical Dice remained 95.96% and 95.91%.
Combined Dice reached 95.53% and 95.46%.

The [connector results](normal_parts_section_results.json) include
per-image counts, calibration values and PNG digests. Only connectors
were refitted for this comparison. Generalization remains untested.

```bash
python -m normal_parts.benchmark sections.json "$CONNECTORS" \
  --context-views --learn-sections --seeds 42 7
python -m unittest tests.test_cross_section
```

## Choosing relationships from held-out predictions

The original selector required every normal validation image to give
the correct context class from a landmark patch. The lower bottle label
came close, with only three errors at seed 42 and two at seed 7. Missing
those examples made the system treat both labels as reliable and select
the model for a connected pair of parts. That decision affects the
entire detector.

With `--cross-fit-links`, each patch classifier trains on four fifths of
the normal training images and predicts the context class on the remaining
fifth. Five fits give one prediction per training image. The context
classes and landmark detector are shared across folds. Only the patch
classifier excludes the query image from its fit.

We compare two explanations for those predictions. The first uses the
network's class probabilities directly. The second allows a fraction of
observations to have an unrelated, uniformly random class. We integrate
over all replacement rates from zero to one with equal prior density.
A positive log likelihood ratio favors the direct relationship.
This accounts for confidence, so a single uncertain error need not
discard an otherwise useful predictor. The scores depend on the
network's calibration. Overlapping training folds make them unsuitable
as independent statistical evidence.

### How sensitive was selection to the validation sample?

The [normal-image audit](normal_parts_link_evidence_results.json) uses
every circular window of 8, 16 and 32 consecutive validation images, plus
the full set. The windows overlap. They measure sensitivity to sample
choice and do not constitute independent trials. Landmark locations
and training data stayed fixed.

| Bottle label | Seed | Original accepts out of 54 windows of 16 | Cross-fitted log ratio | New decision | Errors on 94 normal test images |
|---|---:|---:|---:|---|---:|
| Fruit | 42 | 54 | 5.41 | Keep | 0 |
| Lower text | 42 | 19 | −56.94 | Drop | 3 |
| Fruit | 7 | 54 | 5.41 | Keep | 0 |
| Lower text | 7 | 22 | −19.00 | Drop | 3 |

The cross-fitted decision uses no validation labels. Both connector
ends survived at both seeds with zero errors on 119 normal test images
per seed. Breakfast boxes had one context class and supplied no links.
Shuffling the training contexts removed every link. Rotating all patches
by 90 degrees preserved which links survived, although the rotated fruit
predictor made two errors at seed 42. The rotation control acts on
patches after landmark detection.

Fresh landmark fits reproduced the archived centers, selected links and
log ratios for all three products and both seeds using two PyTorch CPU
threads and one OpenCV thread. A one-thread PyTorch run shifted some
connector and breakfast-box centers slightly at seed 42. The connector
decision survived but its first log ratio moved from 1.86 to 3.09.
The audit command fixes the thread counts to match the benchmark.

These are results for choosing relationships. The full validation set
already selected the same links. No gain in anomaly Dice is inferred.
The assignment from links to detector types remains manual. The mobile
and support branches bypass this step. Normal validation data are still
needed elsewhere in the pipeline.

```bash
python -m normal_parts.link_evidence_check "$JUICE" "$BOX" "$CONNECTORS" > links.json
python -m unittest tests.test_link_evidence
python -m normal_parts.benchmark crossfit.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --seeds 42 7
```

## Detecting substitutions inside a learned material region

Logical breakfast-box image 006 had banana slices without the usual
nuts. It was the only logical image with no overlap at seed 42 across
the five-product masked-context benchmark. The earlier detector checked
brightness percentiles in the region. Dark areas remain on the slices
and between pieces, so a region can pass that check while one ingredient
is absent. The region boundary also shifts slightly between seeds.

The optional `--learn-mixtures` check examines each subdivision of a
region that the spatial network split by appearance. It gets neither
ingredient names nor product coordinates. It groups normal patches
using color and each channel's share of total brightness. A small
network learns soft membership from the provisional cluster labels.
Four classes are a design choice. One ingredient can occupy several
classes, and a class need not represent a distinct ingredient.

For each class, average the membership probabilities in neighboring
windows, square those averages and pool them over the region. This
gives more weight to groups of similar pixels than to scattered specks.
The windows span 5, 9 and 13 cells on the quarter-resolution grid.
Each class has a typical value from the normal images. The lowest
fraction of typical coverage anywhere in that region sets the shared
relative lower bound. Each class keeps its own maximum as an upper
bound. Calibration uses 351 normal training images and 62 normal
validation images.

The detector requires both a shortage and an excess in the same
region. It marks that region only when earlier checks returned no
event or positive pixel. The mask identifies where the mixture is
wrong. There is no unique position for an absent nut.

### What the controls establish

The isolated check flagged 46 logical images at seed 42 and 45 at
seed 7, including 006 at both seeds. It flagged no normal or structural
images. These are counts of alarms, not a measure of localization.
Many images already had predictions from other checks.

* Checking the shortage alone also flagged normal image 024 at seed
  42 and a region unrelated to the damage on structural image 063
  at both seeds.
* Replacing spatial pooling with mean coverage still found 006 but
  also flagged two structural images at seed 42 and one at seed 7.
* Hard nearest-centroid classification also found 006 without any
  normal or structural alarms. The experiment supports the paired
  check. It does not show a benefit from the neural classifier over
  that simpler alternative.

The windows, class count, fallback order and joint decision remain
hand-designed. Development used benchmark failures, including visual
inspection of 006 and 063.

### Breakfast-box refits

The [full comparison and controls](normal_parts_mixture_results.json)
cover 275 test images at each seed. At seed 42 only logical 006 changed.
The new mask hit 38,345 of 40,299 marked pixels with 42,014 predicted,
giving 93.17% Dice on the previously missed image. Pooled logical Dice
rose from 88.35% to 88.78% and mean logical Dice per defective image
from 84.49% to 85.61%. Seed 7 already detected this case, and retained
all pixel counts. Structural Dice was unchanged.

```bash
python -m normal_parts.benchmark mixtures.json "$BOX" --context-views \
  --cross-fit-links --learn-sections --learn-mixtures --seeds 42 7
python -m normal_parts.mixture_check "$BOX" normal_parts_view_benchmark_results.json > controls.json
```

## Checking attachment compatibility independently of distance

The earlier detector used a continuous distance test to decide whether
to check the learned relationship between attachment rows. On logical
connector 093 the image at seed 7 produced local offsets of +10.69 and
−7.46 pixels. The difference of 18.15 fell below the calibrated threshold
of 18.29. The two endpoints nevertheless placed the wire in incompatible
rows. At seed 42 the difference was 21.93 and the threshold 17.78, so
the detector already found the conflict.

With `--check-attachments`, when previous checks are silent, the
detector asks the existing neural model whether each attachment predicts
its partner. The model learned these predictions in both directions
from normal pairings. A repair must have a supported alternative
for each end. The predicted mask covers both possible corrected paths
and the learned areas where attachment is visible. This requires a
learned attachment layout in the original horizontal frame. The
current implementation abstains on rotated layouts.

A separate check on all 360 normal training and 60 validation images
found zero attachment conflicts at either seed. In the seed-7 pilot the
learned relationship recovered 17,052 of 18,116 annotated pixels with
20,789 predicted. The ground truth was used to evaluate that mask,
and this known failure motivated the new check.

The full refit confirmed 87.66% Dice on connector 093 at seed 7.
Pooled logical Dice increased from 95.91% to 96.07% and mean logical
Dice per defective image from 86.13% to 86.94%. The attachment check
changed no other pixel counts relative to the cross-section refit. At
seed 42 the earlier detector had already caught this conflict.

The check directly reuses the learned compatibility tables. The
subdivision into possible rows, the mapping from offsets to row
indices and the repair geometry still limit it. A small localization
error near a boundary can change the inferred assignment.

## Five-product refits with independent relationship checks

The [results and per-image counts](normal_parts_relationship_benchmark_results.json)
cover 1,568 test images per seed. The same options ran on each directory,
with separate fits from its normal examples. Components and their
relationships differ across products. No product name selects a check.

Each entry below is a percentage at seed 42 followed by seed 7.
Pooled Dice counts all positive predictions on normal images as false
positives. Per-defect Dice averages over defective images with equal weight.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean logical per defect | Mean structural per defect | Mean combined per defect |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 90.32 / 89.36 | 86.63 / 86.55 | 89.84 / 89.00 | 89.03 / 88.07 | 73.30 / 73.21 | 82.76 / 82.15 |
| Breakfast box | 88.78 / 89.31 | 88.63 / 88.42 | 88.81 / 89.24 | 85.61 / 86.40 | 54.88 / 52.78 | 69.62 / 68.91 |
| Screw bag | 96.90 / 96.78 | 85.16 / 85.25 | 96.67 / 96.55 | 91.19 / 89.90 | 74.36 / 75.59 | 84.89 / 84.54 |
| Pushpins | 93.26 / 92.44 | 85.15 / 85.02 | 93.13 / 92.32 | 90.91 / 90.18 | 82.09 / 82.56 | 86.76 / 86.59 |
| Splicing connectors | 95.96 / 96.07 | 87.93 / 87.56 | 95.53 / 95.61 | 87.92 / 86.94 | 65.95 / 66.27 | 78.25 / 77.84 |

All 15 pooled targets passed at both seeds. The smallest margin was
0.022 percentage points on pushpin structural Dice at seed 7. The
positive pixels overlapped the annotation on all 561 logical cases at
both seeds. Bottle 053 and screw bag 091 still had less than 50% Dice
at both seeds. Any overlap is a low bar for accurate localization.

Relative to the [masked-context benchmark](normal_parts_view_benchmark_results.json),
only eight image and seed combinations changed pixel counts. The two
previously missed logical cases were recovered at their failing seed.
Three structural connector cases were recovered at both seeds. The
remaining seven product and seed runs retained byte-identical map
digests. A separate pair of breakfast-box fits without the attachment
check reproduced both sets of counts, scores and map digests.

Of 432 structural defects, 35 were missed at seed 42 and 37 at seed 7.
The 29 shared misses comprised 18 breakfast boxes, six connectors and
five screw bags. The detector marked some pixels in 13 and 21 of 575
normal images respectively. Breakfast-box surface defects remain the
largest group of repeated misses. The high pooled score conceals low
mean structural Dice for individual boxes.

The benchmark informed the design. These runs show reproducibility
on the development data. They do not establish blind generalization.
The pipeline still relies on hand-designed routing, features, candidate
repairs and decision rules around the neural models.

```bash
python -m normal_parts.benchmark relationships.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections \
  --learn-mixtures --check-attachments --seeds 42 7
python -m unittest tests.test_mixture tests.test_attachment_conflict \
  tests.test_relationship_benchmark
```

## Predicting hidden color on a component surface

The previous benchmark had 18 breakfast-box structural misses at
both seeds. Fifteen involved fruit surfaces. Normal dimples and stems
can be as dark as cuts, and the same piece of fruit rarely appears
in the same pose. A test of spot darkness and counts showed extensive
overlap with normal values. Earlier simulations of creases and a
higher-resolution texture model also struggled on these examples.

The optional `--learn-rings` model uses the existing discovered components
and their learned appearance classes. Within each normalized component,
it hides a small square and uses the mean colors of two surrounding
square rings to predict what belongs in the center. The input excludes
the center even at the crop boundary. A triangular transformation
keeps the target channels out of the input while accounting for the
correlation between color channels. A neural network estimates the
expected change in color, how variable that change is, and how the
channel errors move together. Training uses only normal images.

The network fits separately for each component class at patch widths
of three and five pixels in a 128-pixel crop. Both must give unusual
scores at the same location. Calibration uses normal training and
validation components. It accounts for distance from the component
center because the edge can include the surrounding tray. A high
score triggers a check of the whole component for other damaged
areas. Pixels above the local 99.5th percentile form candidate regions.
The detector drops small isolated responses and compares each remaining
region with its immediate surroundings to refine the outline.

The new check runs only on images where earlier decisions produced
no event or positive pixel. It cannot repair an existing prediction
in the wrong place. For example, breakfast-box case 047 already had a
mask with no overlap at both seeds.

### Independent component refits

The [control procedure](normal_parts/ring_color_check.py) rediscovers
components from normal images and examines test cases with no previous
positive pixels. The table gives correctly localized pixels divided by
predicted pixels on structural 052. Its annotation covers 1,169 pixels.

| Control | Seed 42 | Seed 7 |
|---|---:|---:|
| Small patch peak | 20 / 20 | 22 / 24 |
| Large patch peak | 43 / 50 | 44 / 56 |
| Both peaks at the same position | 10 / 10 | 12 / 14 |
| Regions calibrated by radius | 551 / 1,045 | 588 / 1,087 |
| Refined regions | 667 / 1,182 | 646 / 1,153 |

The large patch alone also raised one clean alarm at each seed and
a misplaced alarm on structural 069 at seed 7. The small patch alone
and the coincident peaks triggered only on 052. The latter is a
conservative choice. This comparison does not show that both sizes
are necessary to detect the cut.

The pilot used the annotation on 052 to compare region growth and
boundary refinement. This is a retrospective result on a single case.
The two patch sizes, radial bands, percentile and growth rule are
design choices. The training objective learns normal colors without
a model of cuts or a fixed location in the original image.

### Breakfast-box results with hidden color prediction

The [recount and controls](normal_parts_ring_results.json) cover all
275 breakfast-box test images per seed. The independent fits reproduced
the full detector's calibration values and the new overlap counts.
Only structural image 052 changed pixel counts. Its Dice rose from
zero to 56.74% at seed 42 and 55.64% at seed 7. Logical results and
normal-image positive pixel counts stayed unchanged.

| Seed | Structural misses out of 90 | Mean Dice per structural defect | Pooled structural Dice | Structural AUPRO at 30% |
|---|---:|---:|---:|---:|
| 42 | 19 → 18 | 54.88% → 55.51% | 88.63% → 88.64% | 60.84% → 62.07% |
| 7 | 24 → 23 | 52.78% → 53.40% | 88.42% → 88.43% | 59.80% → 60.99% |

Seventeen structural defects still had no overlap at either seed.
Only breakfast boxes were refitted for this optional check. The
five-product benchmark above remains the reference for the other
categories.

```bash
python -m normal_parts.benchmark rings.json "$BOX" --context-views \
  --cross-fit-links --learn-sections --learn-mixtures --check-attachments \
  --learn-rings --seeds 42 7
python -m normal_parts.ring_color_check "$BOX" \
  normal_parts_relationship_benchmark_results.json > ring-controls.json
python -m unittest tests.test_ring_color
```

## Distinguishing a shifted detail from a shifted frame

The five-product relationship benchmark had two logical defects below
50% Dice at both seeds. On juice bottle 053 the fruit and the surrounding
label had moved together. The detector marked just the fruit. It found the
fruit 42 pixels below the usual center at seed 42 and 41 pixels below at
seed 7. The search for the surrounding frame extended only 37 pixels from
the anchor. A match near the usual position triggered an early return
before the whole-label hypothesis could be evaluated.

With `--rank-frames`, a small neural network learns to score alignment
from 335 normal images. It sees the surrounding frame with the learned
interior hidden. For each image it learns to prefer the registered crop
over 12 randomly offset crops of that same image. When both movement
alarms compete, it compares the frame at the detected detail and at the
proposed frame center. If the frame follows the detail, the existing
whole-component check can run. Otherwise the detector retains its
internal movement prediction.

### Controlled comparisons

On 54 normal validation images we moved either the detail alone or the
entire registered view. We tested eight directions at nominal distances
of 9, 18, 28 and 37 pixels where the crops fit. The scorer chose the
correct center in 3,284 of 3,284 comparisons at each seed. Normalized
template correlation got 3,280 at seed 42 and 3,284 at seed 7. Both
methods were perfect for positions outside the learned normal range
(1,658 and 1,662 comparisons respectively). Both also favored the
whole label on 053. These controls supply the two candidate centers.
They test a choice between known positions and provide no evidence
that the neural scorer beats correlation on large displacements.

### Full bottle refits

The [archived counts and controls](normal_parts_frame_rank_results.json)
cover 330 bottle test images per seed. Only logical image 053 changed
overlap counts relative to the relationship benchmark. Its annotation
covers 18,346 pixels. At seed 42 the detector recovered 17,545 of them,
up from 1,761, while adding 1,601 false-positive pixels.

| Dice (%) | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Image 053 | 17.52 → 93.59 | 17.53 → 94.01 |
| Logical, pooled | 90.32 → 90.57 | 89.36 → 89.61 |
| Logical, mean per defect image | 89.03 → 89.57 | 88.07 → 88.61 |
| Structural, pooled | 86.63 → 86.63 | 86.55 → 86.55 |
| Combined, pooled | 89.84 → 90.06 | 89.00 → 89.23 |

We selected this failure after reviewing the test masks. Both fits
reproduced the correction on the same case. Independent examples are
needed to estimate how often it helps. The competing alarms still use
hand-designed criteria. The other four products were not refitted for
this experiment. The ring option found no eligible bottle regions.

```bash
python -m normal_parts.benchmark frames.json "$JUICE" --context-views \
  --cross-fit-links --learn-sections --learn-mixtures --check-attachments \
  --learn-rings --rank-frames --seeds 42 7
python -m normal_parts.frame_rank_check "$JUICE" > frame-controls.json
python -m unittest tests.test_frame_rank
```

## Predicting the missing end of a component

Screw bag 091 was the other logical example below 50% Dice at both
seeds in the relationship benchmark. Its short and long parts were in
the wrong combination. The detector identified the correct part to
extend, but its final alignment moved the mask away from the missing
section. With the original directions and length estimates held fixed,
the unadjusted grid covered 1,754 of 2,192 annotated pixels at seed 42.
The line fitted to the visible section covered only 992. At seed 7 the
same comparison gave 1,771 and 866 pixels. A small slope error near the
attachment becomes a large displacement at the far end.

### Learning from hidden ends

The [continuation network](normal_parts/continuation.py) uses intact
pairs whose landmarks are confident and lengths agree with the two
normal ranges. The earlier alignment procedure estimates a centerline
using the full visible part. That estimate supplies two training targets,
the lateral offsets at the anchor and at the longer expected endpoint.
We hide everything from three columns before a randomly chosen cutoff
onwards. A convolutional network predicts the two offsets from the
remaining strip. Training also reflects and shears the strips, moving
the targets with them. A pilot without shear improved image 091 but
struggled on strongly tilted examples such as 108.

At inference, the existing relationship model still chooses which part
needs a repair and how far it should extend. The network supplies the
line only for a part shorter than both normal ranges. An intact part
retains its previous alignment, including when both parts have the same
normal length and either might need replacement.

### What the validation check measures

We hide the ends of intact validation strips at seven different cutoffs.
Each method sees the same prefix after initial alignment. We measure the
mean absolute lateral distance to the full fit over the hidden span in
strip pixels, averaging the seven cutoffs equally. The new method is
enabled only when it beats both the original direction and the line
refitted on the prefix. This measures agreement with an estimated line.
The complete image supplied the initial orientation, and the same
validation images determined whether to enable the method. These are
controls for extrapolation within an aligned view.

| Seed | Training parts | Validation parts | Initial direction | Refit prefix | Learned continuation |
|---|---:|---:|---:|---:|---:|
| 42 | 690 | 112 | 3.47 | 3.12 | 1.28 |
| 7 | 690 | 108 | 3.37 | 3.14 | 1.35 |

### Full screw-bag refits

The [recount and validation errors](normal_parts_continuation_results.json)
cover 341 test images per seed. The comparison uses the relationship
benchmark as its baseline. The additional ring and frame options had
no eligible regions on these bags.

| Dice (%) | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Image 091 | 43.81 → 92.20 | 37.88 → 91.67 |
| Logical, mean over 137 defective images | 91.19 → 91.95 | 89.90 → 90.63 |
| Logical, pooled | 96.90 → 96.95 | 96.78 → 96.82 |
| Combined, pooled | 96.67 → 96.71 | 96.55 → 96.59 |
| Structural, pooled | 85.16 → 85.16 | 85.25 → 85.25 |

At seed 42, Dice improved on 14 images and fell on eight. At seed 7,
13 improved and ten declined. Images 097 and 102 gained over 20
percentage points at both seeds. Image 100 lost 10.57 points at seed
42 and image 090 lost 9.64 points at seed 7. Normal and structural
pixel counts did not change. Both runs still missed the same five
structural examples, plus three others at seed 42 and one at seed 7.

This is a retrospective experiment. Test failures influenced the choice
of method and augmentation. The learner relies on existing landmark,
alignment and length models. Only screw bags were refitted for this
option. Transfer to other products remains unverified.

```bash
python -m normal_parts.benchmark continuation.json "$BAG" --context-views \
  --cross-fit-links --learn-sections --learn-mixtures --check-attachments \
  --learn-rings --rank-frames --learn-continuation --seeds 42 7
python -m unittest tests.test_continuation
```

## Predicting a hidden strip from its two sides

After the ring experiment, 17 breakfast-box structural defects had zero
overlap at both seeds. Several were narrow cuts. A square ring around a
point on a cut can contain more of the same cut. A narrower comparison
can exclude the whole line from its context. Measuring line contrast
alone proved unreliable in a pilot. Stems and creases on normal fruit
produced stronger responses than many cuts.

The optional [strip predictor](normal_parts/stripe_color.py) compares
parallel strips in eight directions in each normalized component crop.
It predicts the color of the middle strip from the two flanking colors,
using the same neural conditional distribution as the ring experiment.
Each training component supplies 384 random samples. The predictor
shares weights across the discovered classes. Each class has its own
calibration, based on the normal training and validation crops.

The largest prediction error across directions supplies one score.
Its average over a 3 × 3 neighborhood supplies another. Both must exceed
their respective normal maxima at the same location. Calibration uses
six distance bands because the center and outer surface have different
normal markings. Only the interior is eligible. The margins exclude
wrapped pixels from the shifted strips.

Once a component triggers, candidate regions include locations exceeding
the 99.9th percentile of the normal neighborhood score in their band.
The existing local color comparison separates each region from its
surroundings. We omit the final expansion used for square patches because
it can widen a thin cut. This check runs after the ring predictor on
images with no preceding alarm. It cannot correct an earlier mask that
landed in the wrong place.

### Independent strip comparisons

The [control](normal_parts/stripe_color_check.py) rediscovers the
components and refits the neural predictor. It evaluates images with
no predicted pixels in the preceding ring benchmark. The table shows
correctly localized pixels divided by all predicted pixels for image
034, whose annotation covers 195 pixels.

| Method | Seed 42 | Seed 7 |
|---|---:|---:|
| Peak alone | 20 / 21 | 17 / 17 |
| Neighborhood average alone | 38 / 41 | 8 / 8 |
| Both at the same point | 17 / 17 | 8 / 8 |
| Local refinement with expansion | 189 / 519 | 189 / 520 |
| Local refinement without expansion | 171 / 246 | 171 / 247 |

At seed 42 the peak alone marked nine pixels on clean image 080.
The average alone marked six pixels on clean image 060. Requiring
agreement removed both false alarms. At seed 7 it also rejected ten
correct pixels on structural 068, which has 1,461 annotated pixels.
On 034, expansion recovered 18 additional correct pixels but added
255 incorrect pixels at each seed.

### Full breakfast-box refits

The [archived results and controls](normal_parts_stripe_results.json)
include 275 images per seed. Relative to the ring benchmark, only the
pixel counts for structural 034 changed. The frame and continuation
options had no eligible models on these boxes.

| Metric (%) | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Dice on image 034 | 0 → 77.55 | 0 → 77.38 |
| Structural Dice, mean across 90 defect images | 55.51 → 56.37 | 53.40 → 54.26 |
| Structural Dice, pooled | 88.642 → 88.646 | 88.427 → 88.431 |
| Structural AUPRO | 62.07 → 63.63 | 60.99 → 62.52 |
| Logical Dice, pooled | 88.78 → 88.78 | 89.31 → 89.31 |

The recovered cut is small, so the improvement is more visible in mean
Dice per defective image than in pooled Dice. The model still missed
17 structural defects at seed 42 and 22 at seed 7, with 16 shared
misses. The settings reflect feedback from test images. Only breakfast
boxes were refitted for this experiment. Reproducing the same cut at
two seeds provides limited evidence about unseen cuts or other products.

```bash
python -m normal_parts.benchmark stripes.json "$BOX" --context-views \
  --cross-fit-links --learn-sections --learn-mixtures --check-attachments \
  --learn-rings --rank-frames --learn-continuation --learn-stripes --seeds 42 7
python -m normal_parts.stripe_color_check "$BOX" normal_parts_ring_results.json \
  > stripe-controls.json
python -m unittest tests.test_stripe_color tests.test_ring_color
```

## Five-product refits with component surface and alignment checks

We ran the same configuration for each product and each seed. The four
additional options enable ring and strip prediction, frame ranking and
component continuation. The model learns from the normal images of each
product separately. The input directory name labels the results. The
training procedure uses images and a seed to choose its components and
models. This tests a shared fitting procedure across familiar products.
It does not test a single set of weights on a new product.

The [complete recount](normal_parts_surface_benchmark_results.json)
covers 1,568 images per seed. The benchmark encodes each grayscale map
as a PNG, decodes it, checks every pixel and recounts the overlap against
the test annotation. The [regression test](tests/test_surface_benchmark.py)
also compares map digests, counts and metrics with the isolated refits
for bottles, boxes and bags and the prior runs for pins and connectors.

Each cell below gives percentages at **seed 42 / seed 7**. Pooled Dice
sums pixel counts before division and includes clean false positives.
The final two columns average individual defective images equally.
The separate connector experiment in the next section is excluded.

| Product | Logical pooled | Structural pooled | Combined pooled | Logical mean | Structural mean |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 90.57 / 89.61 | 86.63 / 86.55 | 90.06 / 89.23 | 89.57 / 88.61 | 73.30 / 73.21 |
| Breakfast box | 88.78 / 89.31 | 88.65 / 88.43 | 88.81 / 89.24 | 85.61 / 86.40 | 56.37 / 54.26 |
| Screw bag | 96.95 / 96.82 | 85.16 / 85.25 | 96.71 / 96.59 | 91.95 / 90.63 | 74.36 / 75.59 |
| Pushpins | 93.26 / 92.44 | 85.15 / 85.02 | 93.13 / 92.32 | 90.91 / 90.18 | 82.09 / 82.56 |
| Splicing connectors | 95.96 / 96.07 | 87.93 / 87.56 | 95.53 / 95.61 | 87.92 / 86.94 | 65.95 / 66.27 |

All 15 pooled targets passed at both seeds. All 561 logical defect images
had some overlap. Three scored below 50% Dice at seed 42 and five at seed
7, with none below 50% at both. Of 432 structural images, 33 and 35 had
zero overlap. The 27 shared misses comprised 16 breakfast boxes, six
connectors and five bags. At each seed 74 structural images scored below
50% Dice. Clean alarm counts remained 13 and 21 out of 575.

The change in mean structural Dice for breakfast boxes comes from two
images. The bottle gain comes from just one logical image. Test failures
guided the choice of these experiments. The benchmark establishes
reproducibility on this data, and the per-image results show why pooled
success alone is insufficient. Model selection, alarm order, registration
and region construction still contain hand-designed decisions.

```bash
python -m normal_parts.benchmark surfaces.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --seeds 42 7
python -m unittest tests.test_surface_benchmark
```

## Learning how much color can vary on a moving component

The shared benchmark missed six structural defects on splicing connectors
at both seeds. The cases included a chipped lever corner (021), a broad
color change (033) and a small red fragment on a housing (044).
The detector already located the endpoints. Small pose errors at their
edges and highly variable reflections on the clear plastic made a single
error threshold unreliable.

### How it learns

The optional [registered color model](normal_parts/registered_color.py)
uses the two endpoint detections and recurring sizes learned from normal
images. It mirrors the second view and uses normal dimensions for the
crop, so damage cannot stretch a reference to fit the defect. Two passes
of rigid registration align each view with a median image of its size
class. The model learns the mean and covariance of the three color
channels at each position. This lets it distinguish a familiar change
in brightness from an unusual change in the balance of colors.

A shared neural network sees the normal color and variation at a point
and in its neighborhood. It predicts the 99.9th percentile of the local
error using quantile loss. The error is a regularized Mahalanobis
distance averaged over a 5 × 5 neighborhood. Connected pixels above
the predicted level contribute their squared relative excess to a region
score. The model projects selected regions back into the original image.

Fitting the color statistics to the same images used for calibration
can hide rare normal reflections. We therefore also fit color statistics
on alternating training images and score the other half, then swap
halves. Both endpoints from one photograph stay together. This split
applies only to the color statistics. Registration and the neural scale
predictor still use all normal training images. The final threshold is
the largest region score across sizes, training views, held-out halves
and normal validation views. The check runs only when previous stages
returned no alarm or positive pixel.

### Controls and tradeoffs

The [independent control](normal_parts/registered_color_check.py) refits
the endpoint network from normal data and inspects previously silent
images. Each entry counts newly overlapping structural images and newly
flagged clean images, in that order. Even one overlapping pixel counts
here. The full-image Dice scores below measure localization quality.

| Configuration | Seed 42 hits / false alarms | Seed 7 hits / false alarms |
|---|---:|---:|
| Initial pose without rigid refinement | 3 / 0 | 0 / 0 |
| Shared constant scale at the same training quantile | 2 / 0 | 3 / 0 |
| No alternating-image calibration | 5 / 2 | 4 / 2 |
| Separate threshold per size | 4 / 0 | 3 / 1 |
| Learned scale and pooled calibration | 4 / 0 | 3 / 0 |

Without the alternating-image check, both seeds recovered image 012
at about 60% Dice and flagged clean images 032 and 063. Separate
thresholds still flagged 032 at seed 7. Pooling removed this alarm.
The learned scale recovered two additional cases over the constant
scale at seed 42. The two methods found the same cases at seed 7.
The method without rigid refinement had just 5.21% Dice on one of
its three recoveries, image 051.

### Full connector results

The [archive of refits and controls](normal_parts_registered_color_results.json)
includes 312 images per seed. The new pixel counts matched the independent
check on every changed image. All logical and clean counts stayed the same.

| Metric | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural Dice, pooled | 87.93% → 88.24% | 87.56% → 87.82% |
| Structural Dice, mean across 85 defect images | 65.95% → 69.72% | 66.27% → 69.23% |
| Structural AUPRO | 63.83% → 65.96% | 64.33% → 66.07% |
| Structural images with zero overlap | 8 → 4 | 6 → 3 |
| Combined Dice, pooled | 95.53% → 95.54% | 95.61% → 95.62% |

| Recovered structural image | Seed 42 Dice | Seed 7 Dice |
|---|---:|---:|
| 014 | 66.76% | Already detected, unchanged |
| 021 | 74.82% | 74.02% |
| 033 | 97.10% | 97.35% |
| 044 | 81.06% | 80.18% |

Both fits still missed 012, 019 and 054. The score for 021 at seed 42
was only about 5% above the threshold. Only the connector category was
refitted with this additional option. The development process used
test feedback, including the clean-image errors that motivated pooling.
These controls cannot establish a blind false-alarm rate. The network
learns a scale within an engineered alignment and decision procedure.

```bash
python -m normal_parts.benchmark registered.json "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --seeds 42 7
python -m normal_parts.registered_color_check "$CONNECTORS" \
  normal_parts_surface_benchmark_results.json > registered-controls.json
python -m unittest tests.test_registered_color
```

## Sensitivity to the test image mix

[Image resampling](normal_parts/image_bootstrap.py) asks how much the
reported scores change when some photographs occur more often than
others. We sampled whole images with replacement 5,000 times, preserving
the counts of clean, logical and structural images within each product.
The same draws apply to both seeds and to both models in each comparison.
Clean false positives contribute to pooled Dice. The mean per defective
image excludes clean images.

The table reports the middle 95% of the resampled pooled structural
Dice values and the number of draws strictly above 85%. The first five
rows use the shared surface benchmark. The last row uses the separate
connector refit.

| Product | Seed 42 range | Above 85% | Seed 7 range | Above 85% |
|---|---:|---:|---:|---:|
| Juice bottle | 83.30–88.95% | 4,284 | 83.32–88.83% | 4,240 |
| Breakfast box | 84.35–90.93% | 4,779 | 83.86–90.96% | 4,668 |
| Screw bag | 81.67–87.85% | 2,632 | 82.07–87.85% | 2,753 |
| Pushpins | 82.73–87.24% | 2,784 | 82.93–86.87% | 2,557 |
| Splicing connectors | 83.45–90.75% | 4,538 | 82.70–90.61% | 4,342 |
| Connectors with registered color | 83.97–90.99% | 4,670 | 83.08–90.82% | 4,480 |

Every resampled logical and combined pooled score exceeded 80%. All
structural ranges crossed 85%. Pushpins and screw bags were particularly
sensitive to the images included. The paired change in mean structural
Dice for the registered connector model ranged from +0.79 to +7.71
percentage points at seed 42 and from 0 to +6.66 at seed 7.

These ranges describe variation in the existing test cases with fixed
predictions. They omit uncertainty from retraining, correlated photos,
changes in production conditions and the use of test feedback during
development. Counts above target are descriptive frequencies, not
probabilities of success on future products.

```bash
python -m normal_parts.image_bootstrap normal_parts_surface_benchmark_results.json \
  normal_parts_relationship_benchmark_results.json > surface-sensitivity.json
python -m normal_parts.image_bootstrap normal_parts_registered_color_results.json \
  normal_parts_surface_benchmark_results.json > connector-sensitivity.json
python -m unittest tests.test_image_bootstrap
```

## Trimming background from mobile component outlines

The screw-bag structural score exceeded 85% by less than a quarter of
a percentage point at either seed in the five-product surface benchmark.
On image 068 the detector found 4,927 of 4,985 defect pixels, yet it
also marked 1,573 background pixels. Filling a convex outline bridged
the gap between two touching parts. Image 066 had complete overlap
with the actual defect and 726 extra pixels. Both seeds repeated these
errors. This made the outline a useful place to investigate before
changing the component detector.

The optional `--learn-outline` check reuses the neural network trained
to predict the movement area and occupied material from normal images.
It applies to unexplained detail and enlarged components. It estimates
the 90th percentile of gradient magnitude in predicted empty space
on normal validation images, sampling every 32nd eligible pixel per
image. Starting outside a proposed mask, empty space can spread inward
through neighboring pixels with low contrast that the network also
considers empty and inside the movement area. It stops after the width
used to close gaps in the normal training masks. If trimming would
erase the whole proposal, the original mask stays in place.

This design keeps interior pixels behind strong edges even when the
network mistakes dark metal for background. It cannot remove a fully
enclosed hole. The event selection, percentile and propagation rule are
engineering choices. The model learns the two fields and the normal
images determine the contrast limit.

Both baseline refits reproduced the archived PNG digests and pixel
counts. Each new refit covered all 341 screw-bag test images. Replaying
the refinement on the saved baseline proposals reproduced every
changed count. The [archive](normal_parts_outline_results.json) includes
the per-image counts and the control results. For the occupancy-only
control, remove every predicted empty pixel inside the movement area
from the same proposals, with no connectivity or contrast check. All
other images retain their baseline counts.

| Structural evaluation | Seed 42 | Seed 7 |
|---|---:|---:|
| Baseline pooled Dice | 85.16% | 85.25% |
| Occupancy-only pooled Dice | 74.86% | 75.94% |
| Refined pooled Dice | 85.50% | 85.48% |
| Mean Dice per defect, before → after | 74.36 → 74.57% | 75.59 → 75.80% |
| False positive pixels removed | 2,322 | 2,197 |
| True positive pixels lost | 888 | 1,045 |
| Images improved / worsened | 9 / 1 | 11 / 2 |
| Pixel AUROC, before → after | 90.99 → 90.69% | 91.67 → 91.32% |
| AUPRO at 30%, before → after | 75.96 → 75.75% | 76.30 → 76.07% |

The largest regression was image 040 at both seeds (−2.34 and −1.98
Dice points). Image 078 also lost 1.27 points at seed 7. The check
left all clean and logical counts unchanged and recovered no missed
defects. Five structural misses persisted across both seeds. Combined
Dice rose from 96.715% to 96.724% and from 96.588% to 96.595%.

In 5,000 paired whole-image resamples, the middle 95% of pooled
structural Dice changes spanned +0.09 to +0.64 points at seed 42 and
−0.03 to +0.52 at seed 7. The latter includes a small loss. Test
failures informed this experiment, and only screw bags were refitted
with the option. Its benefit on unseen products remains untested.

```bash
python -m normal_parts.benchmark outline.json "$SCREW_BAG" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-outline --seeds 42 7
python -m normal_parts.image_bootstrap outline.json normal_parts_surface_benchmark_results.json
python -m unittest tests.test_free_space
```

## Locating unusual material inside a learned subdivision

The five-product surface benchmark missed breakfast-box structural
image 028 at both seeds. The annotation covers four dark pieces among
the other ingredients. Individual dark pixels are common in normal
boxes, including the gaps between pieces. A model that checks an entire
compartment can also overlook changes confined to a few small patches.

The optional `--learn-tails` experiment uses the existing spatial
network's normal appearance embeddings to separate variable regions
into subdivisions. For each subdivision it learns the direction of
greatest variation in normal patch color using principal component
analysis. It checks both ends of this direction, so the sign of the
axis has no effect on the decision.

Each patch is 21 pixels wide at a 640-pixel long edge. Its center lies
inside the subdivision on a four-pixel grid. The detector measures how
far patch values extend below the training 0.1st percentile or above
the 99.9th. For each side, the sum must exceed every normal training
and validation sum. Once triggered, the detector looks for matching
pixels throughout the subdivision, including pieces smaller than the
detection window. It smooths the projected colors, keeps the corresponding
outer 7.5% of the normal pixel distribution and applies a morphological
opening half a patch wide. This check can add a mask only when the
previous checks produced no event and no positive pixels.

The spatial network learns the subdivisions. The statistical projection,
tail probabilities, scale and cleanup rule are design choices. No
ingredient names, defect annotations or manually specified compartment
coordinates enter fitting. Inspection of benchmark failures and trials
of several scales and segmentation thresholds informed development.

Two complete refits and an independent check of the new detector
agreed on all changed pixel counts. Only structural image 028 changed
among the 275 test images per seed. The new mask covered 1,871 of 2,078
annotated pixels and included 373 extra pixels at seed 42 and 372 at
seed 7. The [archive](normal_parts_material_tail_results.json) contains
both refits and the controls.

| Breakfast-box result | Seed 42 | Seed 7 |
|---|---:|---:|
| Image 028 Dice without subdivisions | 77.96% | 78.13% |
| Image 028 Dice with subdivisions | 86.58% | 86.60% |
| Pooled structural Dice, before → after | 88.65 → 88.70% | 88.43 → 88.49% |
| Mean structural Dice per defect | 56.37 → 57.33% | 54.26 → 55.22% |
| Structural AUPRO at 30% | 63.63 → 66.74% | 62.52 → 65.60% |
| Structural zero-overlap images | 17 → 16 | 22 → 21 |

Combining the subdivisions into one region still detected 028, but
included more background. Using only the largest individual patch
excess also raised an alarm on 028. The controls support a benefit
from the learned subdivision for delineating this defect. They do
not establish a detection advantage for summing the excess. None of
the isolated controls raised an alarm on the 102 clean images at
either seed. The full pipeline left logical predictions unchanged.
Fifteen structural misses persisted across both seeds. The improvement
rests on a single image and needs independent evaluation.

```bash
python -m normal_parts.benchmark tails.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-tails --seeds 42 7
python -m normal_parts.material_tail_check "$BOX" \
  normal_parts_surface_benchmark_results.json > tail-controls.json
python -m unittest tests.test_material_tail
```

## Five-product refits with all three localization changes

The [integrated benchmark](normal_parts_integrated_benchmark_results.json)
uses one configuration for all five categories. Each product and seed
received a fresh fit using its own normal images. The command enables
registered component color, mobile outline trimming and subdivision
tail checks together. The same learned layout and relationship choices
determine which operations are available on each product. The training
procedure still has manually designed branches.

The evaluator encoded and decoded each predicted PNG and independently
recounted the pixels against the annotations. Across all ten fits the
map digests, counts and metrics matched the corresponding separate
experiments exactly. Bottles and pushpins matched the previous surface
benchmark. None of the logical or clean image counts changed.

Each cell gives seed 42 followed by seed 7, in percent. The first
three columns pool pixels across the relevant images, including clean
false positives. The last column gives each structural defect equal
weight.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per defect |
|---|---:|---:|---:|---:|
| Juice bottle | 90.57 / 89.61 | 86.63 / 86.55 | 90.06 / 89.23 | 73.30 / 73.21 |
| Breakfast box | 88.78 / 89.31 | 88.70 / 88.49 | 88.83 / 89.25 | 57.33 / 55.22 |
| Screw bag | 96.95 / 96.82 | 85.50 / 85.48 | 96.72 / 96.60 | 74.57 / 75.80 |
| Pushpins | 93.26 / 92.44 | 85.15 / 85.02 | 93.13 / 92.32 | 82.09 / 82.56 |
| Splicing connectors | 95.96 / 96.07 | 88.24 / 87.82 | 95.54 / 95.62 | 69.72 / 69.23 |

All 15 pooled thresholds passed at each seed, with a smallest margin
of 0.022 percentage points on pushpin structural Dice. Every one of
the 561 logical cases had some overlap at both seeds. Of 432 structural
cases, 28 had zero overlap at seed 42 and 31 at seed 7. The intersection
fell from 27 to 23 cases, with 15 breakfast boxes, five screw bags and
three connectors. Of the 575 clean images, 13 and 21 respectively
had positive pixels. This is a retrospective benchmark of 1,568
images per seed. The test failures informed development. Performance
on previously unseen categories and new production conditions remains
unproven.

```bash
python -m normal_parts.benchmark integrated.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --seeds 42 7
python -m normal_parts.image_bootstrap integrated.json normal_parts_surface_benchmark_results.json
```

## Learning counts in repeated compartments

The earlier support detector used a fixed rule. Less than half the
usual foreground area meant an empty compartment, and more than one
and a half times the usual area meant an extra object. Changing the
image brightness can move pixels across the foreground cutoff even
when every part is present. A second issue appeared when training
a classifier to use its neighbors. An entire tray of doubled compartments
may look consistent with itself. Training only on isolated changes
encouraged the network to trust this misleading agreement.

The optional [count classifier](normal_parts/zone_count.py) receives
16 bins of foreground probability in each automatically discovered
compartment. It sees the square root of the pixel counts and their
difference from the median across compartments. The same weights
apply at every position. Reordering the compartments reorders the
outputs in exactly the same way.

Each normal training view supplies two examples, the original and a
version with a randomly scaled intensity. The original foreground
mask identifies the same pixels in both. Removing those pixels and
redistributing the remaining background counts simulates an empty
compartment. Adding a foreground histogram from another position
in the same view and reducing the background simulates an extra part.
These are changes to counts, not rendered images. Training includes
uniform changes to all compartments, sparse changes and mixed changes.
Three networks trained with successive seeds vote by averaging their
logits. No real anomaly labels enter training.

The model chooses empty, usual or extra. It does not estimate how
many extra pieces are present. The foreground model, compartment
discovery, assumption of one usual unit per compartment and the
rules drawing whole empty compartments or visible surplus pixels
remain in place.

### Standalone count check

The [control](normal_parts/zone_count_check.py) rescales each pixel
and clips it to the 8-bit range. It measures the initial count mask
against the original annotation for 91 logical images and includes
all 138 clean images in pooled Dice. Later refinements and surface
checks are disabled in this comparison. The table shows the original
area rule followed by the learned count classifier.

| Intensity multiplier | Seed 42 pooled logical Dice | Seed 7 pooled logical Dice |
|---|---:|---:|
| 0.70 | 92.03 → 92.09% | 90.03 → 90.61% |
| 0.85 | 92.72 → 92.72% | 91.40 → 91.34% |
| 1.00 | 92.62 → 92.62% | 91.28 → 91.28% |
| 1.15 | 92.55 → 92.55% | 91.12 → 91.12% |
| 1.30 | 92.37 → 92.37% | 90.75 → 90.75% |

All 229 original images had the same hit and prediction counts.
Both methods missed 13 logical images in isolation at every exposure.
At 70% brightness and seed 7 both produced two clean alarms. All
other conditions produced none. The darker exposures show mixed
changes. These synthetic tests cannot establish robustness under a
real camera or lighting change.

### Full pushpin evaluation

With the rest of the detector enabled, the [two full refits](normal_parts_zone_count_results.json)
reproduced the exact PNG digests, counts and metrics of all 310
pushpin images per seed. The new decision mechanism preserved the
results, including existing errors. It did not improve unmodified
benchmark Dice. Only the support branch uses the new classifier.
The five-product run above used the original area decisions.
The exposure experiments informed development, so the control is
retrospective.

```bash
python -m normal_parts.benchmark zone-count.json "$PINS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-zone-counts --seeds 42 7
python -m normal_parts.zone_count_check "$PINS" --seed 42 > counts42.json
python -m normal_parts.zone_count_check "$PINS" --seed 7 > counts7.json
python -m unittest tests.test_zone_count tests.test_integrated_benchmark
```

## Predicting a missing location from visible component appearance

When only two landmarks are present, hiding one leaves a single
coordinate. After subtracting the visible centroid that coordinate
is always zero. An upper label and a lower label can then give the
same input even though the missing component lies in opposite
directions. The earlier coordinate predictor relies on a camera
reference to resolve this ambiguity.

The new [role predictor](normal_parts/role_completion.py) learns from
defect-free images. Training matches complete sets to recurring spatial
positions to generate provisional labels. Each landmark supplies an
8 × 8 color patch. The network repeatedly hides one point and its
patch. It sees neither the missing point's coordinates nor its identity
as input. For every possible missing role, it centers the visible set
and matches it to the remaining template by minimum total squared
distance. A network learns to combine two signals for each match.

- How well the visible patch predicts its assigned role.
- How far the observed position is from the expected one, relative to
  ordinary variation at that position.

Training rewards correct predictions of the hidden role and the
visible roles. The output averages the possible offsets from the
visible centroid, weighted by predicted role probabilities. A common
translation moves the prediction by the same amount if the patches
and point identities stay fixed. The matching algorithm, offset
formula and choice of patch size remain engineered.

`RolePolicy.fit` compares the predictor with the previous coordinate
method on normal validation images. It switches only when the earlier
centroid variance test indicates motion and the new validation error
is lower. A geometry control trains the same architecture with all
patch inputs set to zero. Each method uses the same normal calibration
rule. No product names or manual component coordinates enter the model.

### Coordinate translation experiment

I refitted the landmark detector at seeds 42 and 7 on each of the
five products and repeated the [earlier translation experiment](#predicting-a-missing-landmark-when-the-whole-layout-moves).
The [new archive](normal_parts_role_completion_results.json) includes
a contemporaneous baseline. Four of the ten coordinate refits differed
from the older archive, on breakfast boxes and connectors. Comparisons
below use identical detections within each run. Both fitting and
evaluation use one CPU thread in these scripts.

There are 3,046 held-out deletions per seed. The table gives mean
Euclidean RMSE in pixels with equal weight per product and seed.
The displacement is the per-axis standard deviation relative to
median minimum landmark spacing. Each image gets one shared shift.
Fresh draws use 501, 502 and 503 on the same images. Training and
calibration images are separate from the scored normal images.

| Displacement | Original draws, previous → visual | Fresh previous | Fresh geometry | Fresh visual |
|---|---:|---:|---:|---:|
| 0% | 36.02 → 36.02 | 36.02 | 36.02 | 36.02 |
| 10% | 41.85 → 41.85 | 42.67 | 42.75 | 42.99 |
| 20% | 62.74 → 50.48 | 58.54 | 57.36 | 50.79 |
| 30% | 94.82 → 55.01 | 90.66 | 87.73 | 52.73 |
| 40% | 122.64 → 53.63 | 115.90 | 109.97 | 56.08 |

At 30% on fresh draws, 24 comparisons improved and six tied.
At 10%, one improved, 22 tied and seven worsened. At 40% three
worsened. The validation choice can fail. The visual predictor alone
also struggled on freely moving screw-bag parts. It was never selected
on the original screw-bag draws.

### Whole photograph shifts

In the [image-level control](normal_parts_role_camera_results.json)
I shifted the normal validation and test images by 10% of image width
and height, independently choosing a sign for each axis on each photo.
The image dimensions stayed fixed and exposed borders repeated edge
pixels. I ran landmark discovery's fitted detector again and sampled
new patches. The calibration step used positions detected in the
shifted validation images. As before, one landmark and its local view
were then withheld from the predictor.

For scoring, the original detected points were translated by the known
image shift and matched to the new detections by minimum total distance.
These are references derived from the detector, not manually annotated
positions. The matching step had no role in the prediction. Each entry
shows previous → selected position error in pixels.

| Product | Seed 42 | Seed 7 |
|---|---:|---:|
| Juice bottle | 51.63 → 11.07 | 51.38 → 11.59 |
| Breakfast box | 105.75 → 78.64 | 109.23 → 71.02 |
| Screw bag | 101.07 → 101.07 | 99.78 → 104.27 |
| Pushpins | 159.29 → 159.29 | 163.62 → 163.62 |
| Splicing connectors | 39.01 → 39.01 | 38.46 → 38.46 |
| Mean across both seeds and all products | 91.92 → 77.80 | |

Four cases improved, five stayed unchanged and one worsened. Using
the shifted detections themselves as targets gave a similar average
change, from 91.60 to 77.70 pixels. The two references disagree most
on pushpins. At seeds 42 and 7 respectively, 180 and 203 of the 2,070
translated pushpin landmarks fell outside the frame. All remained in
the score. The detector still returns a fixed number of peaks and can
substitute other points for cropped objects.

This is a normal-image prediction experiment. The part is withheld
after detection and may still affect neighboring pixels. A real missing
part could change both the appearance and the remaining detections.
The results do not establish an improvement in anomaly-mask Dice or
generalization to new products. The five-product segmentation pipeline
is unchanged.

```bash
python -m normal_parts.role_completion_check \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > roles.json
python -m normal_parts.role_camera_check \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > camera.json
python -m unittest tests.test_role_completion tests.test_relative_completion tests.test_role_results
```

## Missing-component masks after camera shifts

Can the position predictor improve a real anomaly mask when the camera moves?
We fitted the same landmark detector on normal training images for each product.
The footprint model abstained on screw bags in both runs. For the other four
products we evaluated every test image with exactly one fewer confident
landmark than expected. This can happen for several reasons, including
cropping. The subset does not identify a specific defect type.

The shifted condition moves validation and test images by 10% of each
dimension with independently sampled signs. Image edges are replicated.
Masks move by the same amount with zero outside the original image.
We detect landmarks again, so the two conditions can include different images.
Training images stay fixed.

Normal validation images determine whether visible patches improve hidden
point prediction over coordinates alone. Each method also learns its own
appearance threshold by hiding the weakest normal detection. A proposed
footprint must have a lower 95th percentile appearance score than every
validation example. Rejections count as empty predictions.

| Condition | Seed | Logical candidates | Coordinate pooled Dice | Selected pooled Dice | Coordinate mean Dice | Selected mean Dice |
|---|---:|---:|---:|---:|---:|---:|
| Original | 42 | 57 | 77.70% | 77.70% | 77.83% | 77.83% |
| Original | 7 | 58 | 73.85% | 73.85% | 72.79% | 72.79% |
| Shifted | 42 | 63 | 46.90% | 68.07% | 34.16% | 51.01% |
| Shifted | 7 | 59 | 47.05% | 64.28% | 31.41% | 47.30% |

The selected method issued 42 and 39 nonempty logical masks after shifting.
Neither method raised a shifted clean or structural alarm. On original images
both issued alarms on 1 and 10 structural cases respectively and no clean
images. The selected method rejected every shifted pushpin proposal.

A separate control fitted a correlation filter to normal frames to estimate
camera translation. Registration alone still rejected every shifted pushpin
proposal. Cropping can lower the minimum validation score because the
projected part lies outside the image. Requiring 90% footprint visibility
during calibration and prediction recovered 8 of 21 and 8 of 19 shifted
pushpin proposals (57.69% and 64.47% pooled Dice). This also raised 2 and 1
clean alarms and 0 and 1 structural alarms. We explored the visibility cutoff
on this benchmark and kept it as a diagnostic only.

These scores describe a subset of a retrospective stress test. The complete
five-product detector is unchanged. The [saved counts](normal_parts_role_vacancy_results.json)
include each candidate's true foreground and each method's overlap, predicted
area and appearance score before rejection. Refit and check the archive with

```bash
python -m normal_parts.role_vacancy_check \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > vacancy.json
python -m unittest tests.test_role_vacancy
```

## Checking the color around a surface mark

Thirteen of the 15 persistent breakfast-box structural misses in the
[integrated benchmark](normal_parts_integrated_benchmark_results.json)
involved fruit. Ordinary dimples and stems can look like damage. An
early pilot learned the covariance of concentric color profiles. On
image 054 its highest score landed on a normal stem on a different
fruit from the puncture. Checking the pixels exposed the error.

The optional [rim check](normal_parts/rim.py) uses the positions and
appearance classes from the learned inventory. It samples 32 angles
at radii from zero to 22 pixels around candidate points on each
component. At each of six scales, it compares two inner circles with
two outer circles. The standard deviation of the three channel
differences measures change in color while ignoring equal changes in
all channels. A second score divides this contrast by local variation
plus a constant. This reduces responses on textured surfaces.

For each learned class and scale, both scores must exceed their
respective maxima across all normal training and validation examples
at the same point. The strongest joint response supplies a disk.
Projecting pixel colors along the difference between the center and
the surrounding band gives a grayscale image. Otsu thresholding
separates the two groups. We keep regions touching the central third
of the disk radius.

The [isolated check](normal_parts/rim_check.py) evaluates every
previously empty prediction. Raw contrast alone flagged clean image
064 at both seeds. Adjusted contrast alone flagged clean image 079
at seed 7. Requiring agreement removed those extra alarms. Only
structural image 061 triggered at both seeds.

| Seed | Whole disk Dice | Refined Dice | Correct pixels | Predicted pixels | Annotated pixels |
|---|---:|---:|---:|---:|---:|
| 42 | 41.46% | 70.04% | 180 | 298 | 216 |
| 7 | 38.70% | 58.52% | 182 | 406 | 216 |

The [two complete breakfast-box refits](normal_parts_rim_results.json)
matched the isolated limits and pixel counts exactly. Among 275 images
at each seed, only 061 changed its counts. All clean and logical counts
were preserved. Across the 90 structural defects, mean Dice rose from
57.33% to 58.11% at seed 42 and from 55.22% to 55.87% at seed 7.
Pooled structural Dice barely moved, reaching 88.7078% and 88.4891%.
The number of defects missed at both seeds fell from 15 to 14.
These refits covered breakfast boxes only.

This is a retrospective experiment. We examined failures, tried
several contrast definitions and selected the joint rule after
observing false alarms. The inventory and normal limits are learned.
The sampling geometry, contrast definitions, agreement test and
segmentation rule are hand-designed. The fixed pixel scale may be
sensitive to changes in camera resolution.

```bash
python -m normal_parts.rim_check "$BOX" normal_parts_integrated_benchmark_results.json > controls.json
python -m normal_parts.benchmark rims.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --seeds 42 7
python -m unittest tests.test_rim
```

## Learning which surface changes are unusual

A mark can be normal on a mottled surface and unusual on a smooth one.
The previous rim check recovered one breakfast-box defect. It still
missed several small punctures. In a pilot, predicting the color of
a hidden patch directly raised a clean alarm and missed the punctures.
We therefore tried a different learning task. Given the surrounding
surface, can a classifier tell whether someone changed the contrast
of the inner patch?

### Training from normal component crops

The optional [contrast model](normal_parts/contrast_surface.py) reuses the
discovered component centers and the circular samples from the rim check.
Each candidate supplies nine measurements at each of six sizes. Three
describe the surrounding color, three measure its variation, and three
give the difference between the inside and outside colors. The networks
share training samples across component classes and sizes.

We train two small classifiers. Both see ordinary measurements paired
with deliberately altered copies. One learns to recognize an exaggerated
color difference, scaled by a random factor between one and five.
The other learns to recognize random shifts in the color difference.
In each case the surrounding measurements stay the same. Neither
network sees a real defect or annotation during fitting.

For each learned class and size, each score must exceed its maximum on
normal training and validation examples. We require both networks to
agree at one location and size. We keep candidates whose full sampling
radius fits inside the estimated component. The smaller of the two
score margins ranks the candidates. The winning size gives a disk
midway between the inner and outer samples. This optional step runs
only when preceding checks have produced no event or positive pixel.

### What the controls showed

The [isolated experiment](normal_parts/contrast_surface_check.py) starts
from empty predictions in the previous rim benchmark. Two fits per seed
gave identical calibration limits and pixel counts. At seeds 42 and 7,
the scaling network alone flagged one and two additional clean images.
The color-shift network alone flagged one and three. Requiring agreement
at the same location and scale removed those extra alarms. Restricting
the samples to the component interior made no further difference.
Agreement also discarded a correct proposal on 063 at seed 42.

| Structural image | Selected disk Dice, seeds 42 / 7 | After color segmentation, seeds 42 / 7 |
|---|---:|---:|
| 054 | 81.32% / 65.62% | 43.57% / 35.57% |
| 055 | 70.71% / 70.71% | 49.83% / 49.83% |
| 060 | 79.73% / 79.73% | 27.01% / 27.01% |

Color segmentation kept the most distinct part of each defect and
discarded much of its annotated extent. We retained the disk. Its
shape, the sampling grid, synthetic perturbations and agreement rule
are design choices. We inspected benchmark failures and compared
alternatives on these test images. These are retrospective results.

### How much did the networks learn?

We [repeated the comparison](normal_parts/contrast_controls.py) on
previously empty predictions with the same component discovery and
calibration procedure. Neither untrained networks nor networks trained
on the three color differences alone found 054, 055 or 060 at either
seed. The untrained control fired on clean image 094 and overlapped
073 at seed 7. The difference-only control never fired. This supports
a contribution from learning how contrast depends on the surrounding
color and texture. The comparison does not separate those two cues.

A [sensitivity check](normal_parts/contrast_repeat.py) fixed component
discovery at seed 42 and varied network initialization and training
randomness. We evaluated the surface model alone on all 275 images,
including those with existing predictions. The middle column counts
proposals on the three previously missed defects. The last column
counts false alarms across all 102 clean images.

| Network seed | Recovered among 054, 055 and 060 | Clean alarms |
|---|---|---:|
| 42 | All three | 0 |
| 7 | All three | 0 |
| 19 | 055 and 060 | 0 |
| 123 | All three | 0 |
| 2026 | 055 and 060 | 1 |

On image 047 the earlier pipeline produced a mask in the wrong place.
Four of five network seeds proposed a region overlapping the damage,
covering 128 to 334 of its 2,391 annotated pixels. The current rule
preserves the earlier mask whenever it is nonempty. This limits what
a later detector can repair. The extra seed runs assess variability on
the same images and cannot establish generalization.

### Complete breakfast-box refits

The [archived results](normal_parts_contrast_surface_results.json)
contain two full refits, isolated comparisons, controls and five runs
with component discovery fixed. The PNG recount matched the isolated
predictions on all three changed images. Counts on the other 272
images were unchanged at each seed, including all clean and logical
images. The intersection of the structural misses fell from 14 to 11.

| Metric | Seed 42, previous → new | Seed 7, previous → new |
|---|---:|---:|
| Mean structural Dice per defect | 58.11% → 60.69% | 55.87% → 58.27% |
| Pooled structural Dice | 88.71% → 88.75% | 88.49% → 88.53% |
| Structural images with zero overlap | 15 → 12 | 20 → 17 |
| Pooled logical Dice | 88.78% → 88.78% | 89.31% → 89.31% |
| Pooled combined Dice | 88.83% → 88.84% | 89.25% → 89.26% |

This experiment changes only the optional surface check for discovered
nested components. We have evaluated this configuration on breakfast
boxes. The earlier five-product benchmark remains a separate result.

```bash
python -m normal_parts.benchmark contrast.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --seeds 42 7
python -m normal_parts.contrast_surface_check "$BOX" normal_parts_rim_results.json > controls.json
python -m normal_parts.contrast_controls "$BOX" normal_parts_rim_results.json > ablations.json
python -m normal_parts.contrast_repeat "$BOX" normal_parts_rim_results.json > repeat.json
python -m unittest tests.test_contrast_surface
```

The archive combines the benchmark with the three diagnostic outputs
under `controls`, `ablations` and `repeat`, respectively.

## How sensitive are the targets to one image?

The [margin check](normal_parts/dice_margin.py) uses the integer pixel
counts for each test image. For a strict target of 85%, a pass requires
40 times the overlap to exceed 17 times the sum of predicted and
annotated areas. Adding one false pixel reduces this difference by 17.
We count the smallest number of extra false pixels that would erase
the pass, holding all other counts fixed. We also remove each photograph
in turn and recount how often the remaining images would fail. Clean
false positives enter the pooled denominator.

The earlier pushpin detector could tolerate only 114 additional false
pixels at seed 42 and 16 at seed 7. Removing a single photograph would
erase the structural pass for 10 possible omissions at seed 42 and 22
at seed 7. The corresponding counts were two and one for screw bags.
No single omission erased the structural pass for the other products.
This measures dependence on the benchmark mix. It cannot predict future
production performance.

## Predicting the shape of a chipped end

Three pushpin images exposed a limitation in the earlier detector. The
chip classifier correctly recognized which end was damaged. The mask
then covered almost the same area regardless of the component's
orientation. The end next to the thin extension and the opposite end
have different shapes. Averaging the two also blurs their boundaries.

The optional [end predictor](normal_parts/end_completion.py) uses the
existing component alignment and chip decision. It registers each crop
at the last column with sufficient material in the central strip. From
normal crops in both orientations it derives training masks for the
wider part of the end. Each mask contains high-contrast material in
columns wider than 1.25 times the median central width. A neural network
sees the first 40 columns and predicts the final 21 columns. The
training loss is binary cross-entropy over pixels.

The predictor uses the chip classifier's selected side and the
surviving center strip to place the mask. Only the outline prediction
is new. The alignment procedure can observe the end before masking.
This experiment tests prediction of shape given registration. It
does not demonstrate recovery of a completely missing component.
Crop size, material extraction and the 0.16 mask threshold remain
hand-designed.

### Comparing the same registered crops

The [independent check](normal_parts/end_completion_check.py) fitted
component discovery from scratch and used 3,720 normal end views per
seed for training. It scored each held-out normal end with a nonempty
training-style mask. The two orientations of a crop share an image.
These are related views, not independent samples.

| Normal validation | Seed 42 | Seed 7 |
|---|---:|---:|
| Eligible end views | 2,066 | 2,067 |
| One aligned mean shape | 84.78% | 84.68% |
| Separate means by side | 88.64% | 88.58% |
| Network given the preceding crop in cyclic order | 88.03% | 87.37% |
| Network given the matching crop | 93.00% | 92.80% |

The cyclic control shifts the inputs by one position, largely preserving
orientation. It weakens the association between each component and its
own predicted outline. On these normal masks the network benefits
from the individual crop.

The standalone chip classifier also proposed masks on images already
handled by earlier checks. For example, on structural 012 at seed 7
the learned proposal covered only four of 205 annotated pixels.
The complete detector gives earlier decisions priority. These raw
proposals are archived separately so that the comparison remains
auditable.

### Real chip masks in the complete detector

Both [complete pushpin refits](normal_parts_end_completion_results.json)
changed the pixel counts on structural images 005, 011 and 024 only.
The old and new counts matched the independent check on those images.
All three improved at both seeds. The clean and logical counts stayed
the same.

| Pushpins | Seed 42 | Seed 7 |
|---|---:|---:|
| Structural Dice, previous → learned | 85.148% → 85.469% | 85.022% → 85.342% |
| Mean structural Dice per defect | 82.09% → 82.68% | 82.56% → 83.11% |
| Structural AUPRO at 30% | 86.22% → 86.50% | 84.75% → 84.97% |
| Additional false pixels needed to lose the pass | 115 → 364 | 17 → 259 |
| Single-image omissions that lose the pass | 10 → 0 | 22 → 0 |

We also compared the three affected images with the same registration
and different outline estimates. The controls below pool only those
three images. The two middle rows use standalone proposals.

| Predicted outline | Seed 42 | Seed 7 |
|---|---:|---:|
| Original footprint | 63.23% | 62.34% |
| Aligned mean | 76.13% | 75.61% |
| Separate aligned means by side | 79.65% | 79.68% |
| Learned from visible crop | 79.63% | 78.09% |

Registration explains much of the gain. Distinguishing the two sides
helps further. The learned predictor did best on held-out normal masks,
but the side-specific averages matched or exceeded it on these three
real defects. We have no evidence here of a neural advantage on real
damage over that simpler alternative.

Across 5,000 whole-image resamples, structural Dice exceeded 85% in
3,321 draws at seed 42 and 3,207 at seed 7. The middle 95% of the
paired pooled improvement ranged from 0 to 0.77 percentage points
and 0 to 0.76 points respectively. These improvements depend on three
images inspected during development. The optional switch stays off
by default.

```bash
python -m normal_parts.benchmark ends.json "$PINS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --complete-ends --seeds 42 7
for seed in 42 7
do
  python -m normal_parts.end_completion_check "$PINS" --seed "$seed" > "ends-$seed.json"
done
python -m normal_parts.dice_margin ends.json
python -m normal_parts.image_bootstrap ends.json normal_parts_contrast_benchmark_results.json
python -m unittest tests.test_end_completion tests.test_contrast_benchmark
```

The archive includes the two independent checks under `controls`.

## Five products with learned surface contrast

The [common configuration](normal_parts_contrast_benchmark_results.json)
includes the rim and contrast checks. We combined the two complete
breakfast-box fits above with eight new fits on the other four products
using exactly the same switches. Each fit used its product's normal
training and validation images. Each seed evaluated 1,568 test images.
Each cell gives pooled Dice in percent at seed 42 followed by seed 7.

| Product | Logical | Structural | Combined |
|---|---:|---:|---:|
| Juice bottle | 90.57 / 89.61 | 86.63 / 86.55 | 90.06 / 89.23 |
| Breakfast box | 88.78 / 89.31 | 88.75 / 88.53 | 88.84 / 89.26 |
| Screw bag | 96.95 / 96.82 | 85.50 / 85.48 | 96.72 / 96.60 |
| Pushpins | 93.26 / 92.44 | 85.15 / 85.02 | 93.13 / 92.32 |
| Splicing connectors | 95.96 / 96.07 | 88.24 / 87.82 | 95.54 / 95.62 |

All 15 pooled targets passed at each seed, including clean false
positives. Every one of 561 logical cases had some overlap. Of 432
structural cases, 24 and 27 respectively had no overlap. The number
missed at both seeds fell from 23 to 19. Eleven were breakfast boxes,
five were screw bags and three were connectors.

Only breakfast boxes activated the two new checks. For the other
four products the PNG digests, counts and reported metrics matched
the previous integrated benchmark exactly. This establishes that the
new configuration preserved those predictions. It leaves transfer
of the learned contrast model to other products untested. The separate
pushpin end experiment is excluded from this table. The shared pipeline
still uses engineered decisions and all five categories informed
development. Evaluation on an independent product remains open.

```bash
python -m normal_parts.benchmark all-contrast.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --seeds 42 7
python -m normal_parts.dice_margin all-contrast.json
python -m unittest tests.test_contrast_benchmark
```

## Finding a small extra part

Five screw-bag structural defects had zero overlap at both seeds in the
[five-product benchmark](normal_parts_contrast_benchmark_results.json).
The two largest involved screw threads. In exploratory checks, normal
reflections and packaging also triggered measures of thread irregularity.
A network trained on synthetic changes to normal threads failed to
separate both examples from the strongest normal responses. We left
those checks out.

Image 070 exposed a different problem. The network found the center of
a small extra part at both seeds. The detector required that part to
look at least as convincing as the weakest expected part in normal
validation images. A smaller part can fall well below that cutoff even
when it stands out from background clutter.

The optional `--check-spare` check runs only when earlier checks return
no event and no positive pixels. It requires a complete, confident
inventory. The next peak must exceed every spare peak seen in normal
training and validation while remaining below the existing cutoff.
The two normal splits must also agree on whether parts tend to be
brighter or darker than their surroundings. Within the learned radius,
Otsu thresholding separates the part from its background. The network
supplies the peaks. The decision rule and segmentation method are
hand-designed.

### Why use both normal splits?

A cutoff based only on the 60 validation images admitted candidates
in five clean images at seed 42 and one at seed 7. Adding the 360
training images excluded all of them. The independent locator check
still proposed masks on eight and seven structural cases respectively.
Only 070 had an empty baseline prediction in each run. Some of the
other proposals covered tiny fragments or missed the annotated defect,
which is why the check preserves existing decisions.

### Controlled size and contrast changes

For each of 122 clean test images, we copied one automatically
segmented part from a normal validation image. We chose the least
variable of 32 randomly sampled patches inside the area spanned by
normal part centers. Each part and position stayed fixed across four
edits. The edited images and paste masks had identical hashes across
seeds. These are isolated locator tests on relatively clear backgrounds.
The pasted masks come from the same kind of thresholding used for
prediction, which can favor this method.

Each cell shows seed 42 / seed 7. A strong proposal requires five
confident peaks and a center within the scaled radius of the paste.
An additional hit requires overlap with the paste under the weaker
rule. Mean Dice covers only the additional masks returned. It excludes
misses and strong proposals.

| Size | Opacity | Strong proposals | Additional hits | Mean Dice on additional masks |
|---|---:|---:|---:|---:|
| Original | 100% | 119 / 122 | 3 / 0 | 30.65% / — |
| Original | 50% | 78 / 99 | 34 / 16 | 45.75% / 47.41% |
| 75% | 100% | 0 / 3 | 119 / 117 | 90.38% / 88.92% |
| 75% | 50% | 0 / 1 | 95 / 96 | 93.39% / 92.06% |

Smaller copies benefited most. Full-size copies show the limitation
of the local mask. Even when it finds the part, it can cover less than
half of it. The four edits of each image are related observations.
They cannot establish performance on independent real defects.

### Real screw-bag results

The [results and controls](normal_parts_spare_component_results.json)
include two complete refits with independent recounts of saved maps.
At each seed, 070 was the only image whose overlap or pixel totals
changed among 341 test images. Its mask covered 596 of 685 annotated
pixels with two false positives at seed 42, and 555 with 29 false
positives at seed 7. These match the independent locator check.

| Metric (%) | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Structural pooled Dice | 85.50 → 85.74 | 85.48 → 85.69 |
| Mean Dice over 82 structural defects | 74.57 → 75.70 | 75.80 → 76.87 |
| Structural AUPRO up to 30% false positive rate | 75.75 → 76.58 | 76.07 → 76.83 |
| Logical pooled Dice | 96.95 → 96.95 | 96.82 → 96.82 |
| Combined pooled Dice | 96.72 → 96.73 | 96.60 → 96.60 |

Four structural defects still had no overlap at either seed (021, 034,
036 and 038). The improvement comes from **one real example** identified
during development. In 5,000 paired, stratified image resamples, the
95% intervals for the change in pooled structural Dice were 0 to 0.87
and 0 to 0.77 percentage points. Both include zero. This optional
experiment covers screw bags only and leaves the five-product table
above unchanged.

To reproduce, set `BAG` to the screw-bag dataset root. The controls
use the previous benchmark for the image list and prior pixel counts.
The synthetic rows record the strong cutoff decision, center proximity,
overlap pixels, weak mask size and paste size, in that order.

```bash
base=normal_parts_contrast_benchmark_results.json
python -m normal_parts.spare_component_check "$BAG" "$base" > candidates.json
python -m normal_parts.spare_transplant "$BAG" "$base" > copies.json
python -m normal_parts.benchmark spare.json "$BAG" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --check-spare --seeds 42 7
python -m normal_parts.image_bootstrap spare.json "$base"
python -m unittest tests.test_spare_component
```

## Learning when a part is cropped

A normal pushpin can disappear from view when the camera moves. In
the [earlier camera experiment](#missing-component-masks-after-camera-shifts)
even one cropped validation example could drive the minimum appearance
score so low that the model never reported a missing pushpin. Registration
helped predict where to look. It could not tell us how much of the
expected part was still in view.

The [new network](normal_parts/crop_evidence.py) trains on normal
images. It hides each landmark in turn and uses the others to predict
its position. Around that prediction it samples a 16 × 16 grid of
appearance scores and a second grid indicating which samples fall
inside the image. A common footprint comes from the majority of the
learned role masks. The classifier receives 17 values from the sorted
appearance scores within this footprint and the visible fraction.

During training we crop normal observations at random. To simulate a
missing part, we weaken the appearance scores by a random factor while
keeping the view intact. This is a simplified training task. It does
not simulate a missing part that is also cropped. Normal validation
images set the minimum accepted score. Calibration and inference both
score one window at a time because batching changed some scores by
about a millionth at the strict decision boundary.

The classifier checks the registered position only when the earlier
role predictor rejects a candidate. It preserves any earlier mask.
The comparison uses identical proposals, so changes measure the decision
to accept a mask. They do not measure boundary refinement. We also
trained the same network with the visible fraction replaced by a
constant. Cropped grid values remain zero in this control.

### Pushpins under two camera shifts

Each cell gives seed 42 / seed 7. We moved each photograph by a fraction
of its width and height and detected its landmarks again. We retained
every image with one fewer confident detection than expected. Dice
below includes the pixels flagged in clean candidates. The 10% shift
reuses the earlier detections. For the 8% shift we refitted the landmark
detector and drew fresh directions using random seed 501. Both
experiments use the same underlying photographs.

| Shift | Fallback | Logical Dice (%) | Clean alarms | Structural alarms |
|---|---|---:|---:|---:|
| 10% | None | 0 / 0 | 0 / 0 | 0 / 0 |
| 10% | Network without visible fraction | 0 / 0 | 1 / 0 | 0 / 0 |
| 10% | Network with visible fraction | 40.97 / 41.70 | 0 / 0 | 0 / 0 |
| 10% | Fixed 90% visibility cutoff | 52.43 / 60.90 | 2 / 1 | 0 / 1 |
| 8% | None | 17.09 / 18.93 | 0 / 0 | 0 / 0 |
| 8% | Network without visible fraction | 17.09 / 18.93 | 0 / 0 | 0 / 1 |
| 8% | Network with visible fraction | 45.39 / 47.29 | 2 / 0 | 0 / 1 |
| 8% | Fixed 90% visibility cutoff | 52.48 / 49.95 | 0 / 0 | 0 / 0 |

At 10% the network returned four additional logical masks per seed
among 21 and 19 candidates. At 8% it raised the number of logical
masks from two to eight and seven among 21 candidates per seed.
The fixed cutoff produced higher Dice in all four comparisons.
Visibility helped the network, but the simpler rule remains competitive
and the clean alarms at 8% warrant further investigation.

### Effect on the original camera experiment

The [archived candidates](normal_parts_crop_evidence_results.json)
include both seeds on all five products. The footprint model again
abstained on screw bags. The comparison below pools the candidates
from the other four products under the 10% shift. Each column gives
the earlier role predictor followed by the same predictor with the
learned fallback. Neither raised a clean or structural alarm in this
condition.

| Seed | Logical candidates | Pooled logical Dice | Mean logical Dice |
|---|---:|---:|---:|
| 42 | 63 | 68.07% → 71.14% | 51.01% → 56.03% |
| 7 | 59 | 64.28% → 67.05% | 47.30% → 52.17% |

All additional detections were pushpins. The fallback left unshifted
decisions unchanged. We verified the earlier proposals against the
previous archive, replayed calibration one image at a time and repeated
the 8% fits. No candidate decisions changed with the calibration fix.
The network remains separate from the main five-product detector.
These results measure a selected subset under artificial camera motion.
They do not establish a gain on an unseen category or on the complete
benchmark.

```bash
python -m normal_parts.crop_evidence_check \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > cropped.json
python -m normal_parts.crop_evidence_check "$PINS" \
  --fraction 0.08 --draw 501 > shifted-pins.json
python -m unittest tests.test_crop_evidence tests.test_role_vacancy
```

## Where should the center of a visible part be?

In shifted pushpin photographs, a neighboring pin sometimes extended
into the edge of a predicted empty region. The previous network sorted
appearance scores, so it could not distinguish a strong response at
the center from the same response near an edge. A single visible
fraction also ignored *which* part of the window was outside the frame.

The [spatial predictor](normal_parts/center_evidence.py) learns from
defect-free photographs. We hide one detected landmark at a time and
predict its position from the others. The difference between the
prediction and the actual center gives a training target on a 16 × 16
grid. For each recurring position, averaging those targets shows where
its center usually falls relative to the prediction.

A small convolutional network learns to distinguish the center seen
in this image from centers sampled independently from the same role
across normal photographs. It sees a local neighborhood of appearance
scores. Its output estimates how much the local appearance supports
a center at that location. We weight this evidence by the distribution
of center positions learned for the role. Pixels outside the frame
contribute an average value estimated from normal training windows.
Normal validation images set the lowest accepted score.

The network checks only candidates rejected by the original role
predictor. It uses the same registered masks as the previous crop
experiment. The center targets, spatial weights and appearance
evidence come from normal images. The one-missing-landmark condition,
registration method, network design and order of checks still reflect
human choices.

### Pushpin results

Each pair gives seed 42 / seed 7. Pooled logical Dice includes false
positive pixels in clean candidates. The mean is over logical
candidates with foreground still visible after shifting. A structural
alarm means the missing-part detector fired on a structurally defective
image. These alarms are reported separately from logical Dice.

| Camera shift | Logical candidates | Sorted scores | Fixed cutoff | Spatial network | Spatial mean Dice | Clean alarms, spatial | Structural alarms, spatial |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8% | 21 / 21 | 45.39 / 47.29 | 52.48 / 49.95 | 61.28 / 56.18 | 42.09 / 36.14 | 0 / 1 | 0 / 2 |
| 10% | 21 / 19 | 40.97 / 41.70 | 52.43 / 60.90 | 54.89 / 65.51 | 27.26 / 35.34 | 1 / 1 | 1 / 0 |
| 12% | 15 / 17 | 35.54 / 14.94 | 0 / 0 | 44.18 / 36.14 | 14.68 / 12.56 | 0 / 3 | 0 / 0 |

The 8% and 10% conditions reuse earlier photographs and directions.
We chose the 12% condition and fresh directions before scoring this
model. At 12%, the spatial network returned three logical masks per
seed. All three clean alarms at seed 7 already came from the earlier
role predictor. Cropping changes which photos qualify for this test,
so comparisons between methods within a row are more informative
than comparisons between rows.

At 10%, replacing the unseen part of the window with zeros produced
zero pushpin Dice at both seeds. Using a constant reference value of
one instead of the training average gave 54.89% and 62.38%. Sharing a
single spatial distribution across roles gave 51.31% and 65.51%.
Accounting for the unseen area mattered more consistently than the
choice of spatial distribution.

Across all eligible products at 10%, the spatial method raised pooled
logical Dice from 71.14% / 67.05% for the previous network to
71.25% / 69.99%. The fixed cutoff gave 71.68% / 69.19%. On unshifted
images the spatial fallback added a clean alarm at seed 7, reducing
pooled Dice from 73.85% to 73.24%. These comparisons use the same
[earlier candidates](normal_parts_crop_evidence_results.json).
The [new archive](normal_parts_center_evidence_results.json) stores
the 10% run under `runs` and the 8% and 12% pushpin runs under their
direction seeds `501` and `502`. The command below can also summarize
each standalone run.

```bash
python -m normal_parts.crop_evidence_check --centers \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > spatial.json
python -m normal_parts.crop_evidence_check --centers "$PINS" \
  --fraction 0.08 --draw 501 > pins-08.json
python -m normal_parts.crop_evidence_check --centers "$PINS" \
  --fraction 0.12 --draw 502 > pins-12.json
python -m normal_parts.center_results spatial.json
python -m normal_parts.center_results pins-12.json
```

## Checking several missing components in one photograph

The single-vacancy predictor assumes that exactly one confident
landmark is missing. In the first unshifted pushpin run, 16 of 91
logical images met that condition. Another 21 had a shortage of at
least two detections. No change to a threshold inside the earlier
predictor could recover those cases.

The [role scan](normal_parts/role_scan.py) checks every learned location.
It aligns the frame to normal training images, then uses a recurring
center for each role. Training learns the distribution of offsets
from these registered centers. A shared network evaluates all the
roles, even if the detector originally found a complete inventory.
Normal validation images supply the lowest accepted score across
all roles. The output is the union of the masks for positions with
insufficient evidence. Overlapping pixels count once.

This comparison evaluates **only the missing-part detector**. We score
all logical and clean test images, including an empty prediction when
the single-vacancy method abstains. This changes the denominator from
the candidate-only experiment above. Other logical violations, such
as an extra part, still count against both methods. Neither method
uses the full detector's additional checks for those violations.

Each cell gives pooled logical Dice in percent at seed 42 / seed 7.
The shifted condition moves the frame by 10% along each axis.

| Product | Original, single | Original, scan | Shifted, single | Shifted, scan |
|---|---:|---:|---:|---:|
| Juice bottle | 18.17 / 17.24 | 38.49 / 38.65 | 18.58 / 18.56 | 39.02 / 39.47 |
| Breakfast box | 2.68 / 2.71 | 15.07 / 15.45 | 2.57 / 0.79 | 15.17 / 15.75 |
| Pushpins | 14.03 / 15.42 | 79.77 / 81.23 | 8.14 / 9.71 | 67.53 / 70.07 |
| Splicing connectors | 4.67 / 4.37 | 6.14 / 6.03 | 4.70 / 4.64 | 8.28 / 6.99 |
| Screw bag | Abstained | Abstained | Abstained | Abstained |

The footprint model could not establish stable positions on screw
bags. The other four products contributed 1,227 test images per seed
and condition. We checked their original foreground totals against
the full benchmark. The [archive](normal_parts_role_scan_results.json)
includes every image in those categories. An absent method key means
it returned no roles.

On the original pushpins, the scan overlapped 48 / 47 of 91 logical
defects, up from 16 / 17. At each seed, 21 images had multiple predicted
vacancies and at least some overlap. This does not establish that every
predicted vacancy was correct. Mean Dice rose from 12.95% / 14.05%
to 41.50% / 41.83%. There were no clean alarms and 1 / 7 structural
alarms. Shifting the camera reduced mean Dice to 31.72% / 33.09%
and raised clean alarms to 6 / 2. A separate pushpin pilot reproduced
the scan's pixel counts and number of predicted vacancies per image.

The higher pooled scores conceal several drawbacks. The scan raised
5 / 1 clean alarms on original juice bottles and 2 / 1 on breakfast
boxes. Mean Dice on original connectors fell from 7.44% / 7.44% to
7.24% / 7.27%. Position alone offers little help when a part is
present but incompatible. The same images informed development,
and the complete five-product detector remains unchanged.

```bash
python -m normal_parts.role_scan_check \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > scans.json
python -m normal_parts.scan_results scans.json spatial.json
python -m unittest tests.test_center_evidence tests.test_role_scan
```

## Learning compartment boundaries from normal counts

The vacancy scan could find empty compartments but overlooked the
extra pins in images 000–024 and 070–075. A pin near a divider can
be closer to the average position of a neighboring pin than to the
average position of its own group. Assigning pixels to the nearest
center sometimes split a normal pin between two groups.

The [new model](normal_parts/role_mass.py) starts with these approximate
centers and learns where each group ends. It receives no tray dimensions,
divider coordinates, row count or column count.

1. The existing color network learns to distinguish pixels sampled near
   detected landmarks from random pixels. A score above one half favors
   the landmark class. We sum the amount by which it exceeds one half
   to measure how much foreground is present.
2. A linear layer assigns each pixel a score for every role. Initially
   the nearest center wins. During fitting the scores give soft weights,
   so even ambiguous pixels contribute to learning.
3. Normal objects move from photo to photo. A boundary cutting across
   a moving object tends to make the amount of foreground on either
   side fluctuate. Training adjusts the layer to reduce relative
   variation within each role. A penalty discourages moving far from
   the initial layout. The assignments sharpen during training.
4. Each role's median training amount defines one normal unit. We
   compare the largest normal ratio across training and validation
   with twice the smallest training ratio. If the ranges overlap, the
   surplus check abstains. Otherwise their midpoint sets the alarm
   threshold. Doubling a measurement is a simple simulation. Overlap
   between real objects can hide material.
5. The surplus mask includes visible foreground assigned to each
   overfilled role. We take its union with the vacancy mask, counting
   each pixel once.

The model assumes that roles normally contain a consistent amount of
material and can be separated by straight boundaries. The training
objective and the doubling rule are engineered. A control keeps the
initial nearest-center partition and uses the same calibration rule.

### Does the learned boundary follow the data?

The [synthetic test](tests/test_role_mass.py) places one point on each
side of a diagonal boundary in a 24 × 36 grid. Training receives
500 unordered occupancy maps and initial mean positions. With seeds
42 and 7, nearest centers assigned one point to each side on 84.33%
and 84.00% of 300 fresh maps. The fitted partition did so on all 300
and matched every grid location in both fits. This tests the partition
given initial centers, independently of image landmark discovery.

On original pushpins at seed 42, normal training ratios ranged from
0.365 to 1.558 with nearest centers. The learned assignment narrowed
that range to 0.739–1.337. At seed 7 the range narrowed from
0.297–1.609 to 0.738–1.383. Both nearest-center models abstained.
The learned models accepted surplus thresholds of 1.407 and 1.429.

### Pushpin counts and localization

Each entry gives seed 42 / seed 7 on the same 91 logical images.
Pooled Dice also includes predicted pixels in 138 clean images. The
10% shift uses the earlier camera test. Structural alarms count
nonempty predictions on 81 structural cases. They are outside the
logical Dice calculation.

| Condition | Pooled logical Dice (%) | Mean logical Dice (%) | Logical images with overlap | Clean alarms | Structural alarms |
|---|---:|---:|---:|---:|---:|
| Original, vacancy only | 79.77 / 81.23 | 41.50 / 41.83 | 48 / 47 | 0 / 0 | 1 / 7 |
| Original, vacancy and surplus | 84.31 / 85.06 | 68.06 / 67.23 | 79 / 78 | 0 / 0 | 15 / 21 |
| Shifted, vacancy only | 67.53 / 70.07 | 31.72 / 33.09 | 37 / 38 | 6 / 2 | 7 / 5 |
| Shifted, vacancy and surplus | 73.84 / 75.41 | 56.10 / 56.33 | 67 / 68 | 6 / 2 | 17 / 15 |

The new check recovered the same 31 original logical images at each
seed. It also interpreted some damaged parts as excess material.
An alarm on a structural image can overlap real damage while giving
the wrong explanation. These are isolated component experiments.
The [full detector](#five-products-with-learned-surface-contrast)
still scores higher on original pushpins.

Only pushpins passed the surplus calibration test at both seeds.
For juice bottles, breakfast boxes and connectors, normal variation
overlapped the hypothetical doubled amounts. The vacancy model
abstained on screw bags. We verified that the underlying vacancy
predictions matched the previous archive for every evaluated image.
The additional checks below apply only where the new surplus test
was enabled. This leaves transfer of the boundary learning method
to other real products unproven.

### Recovering missing dividers and tightening empty regions

When the vacancy and surplus checks returned an empty mask, we tried
the existing [stationary structure network](normal_parts/stationary.py)
trained on simulated erasures in normal images. It recovered the
remaining 12 / 13 logical pushpin cases on the original photos.
With a 10% camera shift, running it directly caused all 138 clean
images to have positive predictions at each seed. The new
[registration step](normal_parts/registered_structure.py) estimates
the camera shift from each image, maps the image back to the training
frame and fills unseen areas with the normal reference. It then
projects the prediction back into the observed frame. This preserved
the original 6 / 2 clean alarms under the shift without adding any.

A missing object can move around its compartment. The entire learned
region includes edges and background where the part may never appear.
We split the normal training sequence into alternating images, mapped
them into the same frame and recorded where foreground had appeared
in each half. The final mask keeps pixels observed in **both halves**
inside the learned region. We explored different minimum observation
counts on this benchmark before choosing the split check. It changes
only the footprint of an already detected vacancy. Surplus and
stationary masks stay fixed.

All rows include the aligned stationary check. Values are percentages
at seeds 42 / 7, with clean false positives included in pooled Dice.

| Vacancy footprint | Original pooled | Original mean | Shifted pooled | Shifted mean |
|---|---:|---:|---:|---:|
| Previous footprint | 84.57 / 85.35 | 79.29 / 79.43 | 74.23 / 75.79 | 68.10 / 68.52 |
| Whole learned region | 84.52 / 84.40 | 81.60 / 81.45 | 75.62 / 76.92 | 70.79 / 70.82 |
| Foreground observed at least once | 86.72 / 86.59 | 82.83 / 82.69 | 76.39 / 77.85 | 71.16 / 71.42 |
| Foreground observed in both halves | 87.91 / 87.80 | 83.50 / 83.41 | 76.74 / 78.26 | 71.36 / 71.70 |

All 91 original logical images had some overlap at both seeds, with
zero clean alarms. The shifted runs overlapped 80 / 81 logical cases
and fell below the 80% pooled target. The original structural alarm
counts remained 15 / 21. This experiment evaluates logical masks and
does not establish structural performance. The five-product benchmark
is unchanged.

The [mass archive](normal_parts_role_mass_results.json) stores model
limits, overlapping pixels, mask sizes and role indices. The
[structure archive](normal_parts_structure_scan_results.json) stores
only additional masks on previously empty images. The comparison
command replays each combination. The final row is `repeat_aligned`.

```bash
python -m normal_parts.role_scan_check --mass \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > mass.json
python -m normal_parts.structure_scan_check mass.json \
  "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > structure.json
python -m normal_parts.mass_results mass.json --structure structure.json
python -m unittest tests.test_role_mass tests.test_role_scan
```

## When the whole inventory looks empty

The five largest shifted pushpin errors came from empty trays. For
example, after a 10% shift at seed 42, image 058 had 166,886 annotated
pixels. The previous scan covered 93,949 of them. Several compartments
at the edge were hard to judge in isolation. A normal pin might have
moved outside the frame. The scan had no way to use the observation
that all the other compartments were also empty.

The [joint vacancy predictor](normal_parts/inventory_context.py)
receives two measurements for each learned position.

- The amount of visible foreground divided by the normal median for
  that position.
- The fraction of the learned movement area still inside the photo.

A shared network encodes each pair of measurements. We average these
representations across the tray and pass that average back to each
position alongside its own representation. This lets a compartment
use evidence from the others. Reordering the inputs reorders the
outputs in the same way. The model receives no row numbers, column
numbers, part names or manually supplied compartment boundaries.

Each normal training view contributes its original measurements and
three simulated crops. We translate the foreground measurements by
up to 20% of image width and height in either direction. Training
randomly selects complete, sparse and mixed removals, leaving up to
10% of the original foreground signal in a removed position. These
are simulations of measurements. They cannot capture every way a
real part might disappear from a photo.

To add a vacancy the network must favor removal and exceed its
strongest response on intact training views, simulated crops and
normal validation views. The control called **local** receives zeros
in place of the shared average. A second control sets the threshold
using only validation views and the classifier decision boundary.
The earlier vacancy and surplus predictions remain available.
An additional vacancy takes precedence over the stationary structure
check. We calibrate on normal validation images with the same camera
shift magnitude as each evaluation. The shift direction varies
independently by image. This assumes representative calibration views
are available after a camera change.

### Pushpin camera test

We refitted the landmark, appearance, spatial and stationary models
from images at seeds 42 and 7. The previous detector reproduced its
earlier overlap counts, mask sizes and foreground totals on all 310
images at both the original and 10% settings. Only pushpins had
previously passed the repeated-inventory check, so the new refits
cover this product alone. Each shifted condition transforms the same
test photos. These are related stress tests, not independent samples.

Each pair gives seed 42 / seed 7. Pooled Dice includes clean false
positives. Mean Dice gives equal weight to all 91 logical images.

| Shift | Previous pooled (%) | Local pooled (%) | Joint pooled (%) | Previous mean (%) | Joint mean (%) |
|---|---:|---:|---:|---:|---:|
| Original | 87.91 / 87.80 | 87.91 / 87.80 | 87.91 / 87.80 | 83.50 / 83.41 | 83.50 / 83.41 |
| 8% | 80.49 / 80.42 | 86.69 / 87.96 | 88.08 / 88.64 | 72.84 / 71.32 | 80.59 / 79.88 |
| 10% | 76.74 / 78.26 | 81.26 / 82.20 | 85.45 / 85.92 | 71.36 / 71.70 | 73.17 / 74.90 |
| 12% | 70.61 / 70.08 | 82.27 / 81.78 | 85.87 / 85.64 | 61.64 / 60.87 | 68.64 / 68.74 |

The joint model changed only logical predictions. At 10% it changed
eight and nine images, respectively. The number of cases with overlap
rose from 80 / 81 to 81 / 83. The six and two clean alarms from the
previous model remained. Using validation views alone to set the
threshold raised clean alarms to 12 / 10. Simulated crops helped
control this error. No original-image prediction changed.

### How much did empty trays matter?

We ranked logical images by their remaining annotated area after
translation and excluded the five largest from every comparison.
These were images 057–061 in all conditions. The 138 clean images
remained in the denominator.

| Shift | Previous pooled Dice without five largest (%) | Joint pooled Dice without five largest (%) |
|---|---:|---:|
| Original | 85.15 / 84.99 | 85.15 / 84.99 |
| 8% | 76.25 / 76.10 | 83.31 / 84.41 |
| 10% | 77.10 / 77.11 | 78.37 / 79.23 |
| 12% | 70.66 / 69.78 | 79.08 / 78.76 |

At 10% the large cases account for most of the gain. At 12% and
seed 42, the local control even scored slightly higher than the
joint model on the reduced set (79.60% versus 79.08%). The
improvement supports using context when many parts disappear
together. Isolated losses near the edge remain difficult. This
retrospective experiment leaves the main five-product detector
unchanged.

The [archive](normal_parts_inventory_context_results.json) stores
per-image intersections, predicted areas and absent role indices,
along with thresholds and shift draws. To reproduce the comparison
and its sensitivity check, run

```bash
python -m normal_parts.inventory_context_check "$PINS" > inventory-context.json
python -m normal_parts.inventory_context_results inventory-context.json
python -m unittest tests.test_inventory_context tests.test_role_mass tests.test_role_scan
```

## Learning how far a material boundary moved

The breakfast-box detector sometimes found the correct compartment
and marked most of a material as defective. For example, at seed 42
the prediction on logical image 076 covered 47,932 pixels. It included
all 11,632 annotated pixels, so better recall could not help this
example. The excess area reduced Dice to 39.06%.

The existing classifier already estimates which material is present
at each patch. Its displacement decision sometimes replaced that
information with a whole-region mask. The optional `--learn-interface`
step uses the classifier a second time to estimate the extent of the
change. It needs no product name, supplied orientation or landmark
coordinates.

1. For a region with two discovered materials, assign each patch a
   signed distance from the learned boundary. Patches on opposite
   sides have opposite signs.
2. On each normal validation image, find the cut along this distance
   scale that puts the least predicted material probability on the
   wrong side. Record the full range of cuts and the largest fraction
   of misplaced probability. Skip regions where a normal image is
   best explained by a single material.
3. When the original detector reports displacement, fit the same cut
   to the new image. If the cut is outside the normal range and the
   fit is at least as good as the worst normal fit, highlight the band
   between that cut and the nearest normal limit. Otherwise keep the
   original prediction.

A single offset can follow a curved normal boundary. It cannot describe
several unrelated local shifts along that boundary. The neural network
learns the material probabilities. The choice of a distance field, the
cut criterion and the initial alarm rules remain hand-designed.

To reproduce the two refits on the prepared breakfast-box directory, run

```bash
python -m normal_parts.benchmark interface.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --learn-interface --seeds 42 7
python -m normal_parts.image_bootstrap interface.json normal_parts_contrast_benchmark_results.json
python -m unittest tests.test_material_interface
```

### When the boundary is hard to identify

The first version applied the new mask even when the fitted cut left
almost no visible material on one side. This improved logical Dice to
90.49% and 90.60% at seeds 42 and 7. However, it also narrowed the
predictions on structural images 083, 085, 087 and 089 at seed 42.
The affected material looked similar to its neighbor. A mask that
stopped at the fitted cut missed part of the damage. Structural Dice
fell from 88.75% to 87.05% at that seed.

The revised rule requires the remaining depth on **both** sides of the
cut to exceed the span of boundary motion seen in normal validation
images. When little of one material remains, the original detector
keeps responsibility for the whole region. This also gives up some
gains on logical defects where one material completely replaces another.
The rule was introduced after inspecting test errors. All comparisons
here are retrospective.

### Results with both materials still visible

The [two refits](normal_parts_material_interface_results.json) used
351 clean training images, 62 clean validation images and all 275 test
images per seed. The [baseline](normal_parts_contrast_benchmark_results.json)
used the same configuration with the refinement disabled.

| Seed | Pooled logical Dice | Mean logical Dice per defect | Combined Dice | Structural Dice |
|---|---:|---:|---:|---:|
| 42 | 88.78 → 89.90% | 85.61 → 87.66% | 88.84 → 89.69% | 88.75% unchanged |
| 7 | 89.31 → 90.05% | 86.40 → 87.90% | 89.26 → 89.82% | 88.53% unchanged |

Only logical images 071, 073, 074, 076, 077 and 080 changed their
pixel counts. Dice increased on all six at both seeds. On image 076
at seed 42, the prediction shrank to 14,396 pixels with 10,650 hits,
raising Dice to 81.83%. Logical precision rose by 2.26 and 1.50
percentage points. Logical recall fell by 0.06 and 0.03 points.
Logical AUPRO at 30% false positive rate fell by 0.16 and 0.46 points.
The refinement improves the selected mask threshold while giving up
some quality across thresholds.

In 5,000 paired resamples of complete images stratified by test group,
the central 95% ranges of change in pooled logical Dice were +0.29 to
+2.25 and +0.15 to +1.54 percentage points. These intervals describe
sensitivity to this benchmark's image mix. The two seeds share the
same images. Testing on unseen products remains necessary. The
refinement did not address the 12 and 17 structural misses.

## Learning when a material boundary is visible

The earlier [boundary experiment](#learning-how-far-a-material-boundary-moved)
required both materials to be wider than the full range of normal
boundary motion. A thin strip could be real, or it could be the patch
classifier mistaking the tray wall for another material. The width
test had no way to distinguish those explanations.

The optional `--profile-interface` model learns that decision. It
averages the two material probabilities at each signed distance from
the discovered boundary. The resulting two sequences describe what
the classifier sees from one side of the compartment to the other.
A small neural network looks at both sequences together.

Training uses a sample of normal training images. We stretch the two
sides of a profile to simulate different amounts of the two materials.
To simulate a compartment with a single material, we mirror one side
so edge effects remain on both ends. In a preliminary experiment we
allowed the mirror join only in the middle half of the profile.
The classifier then accepted some single-material examples joined
near the edges. Training now samples the join across the full width
for both classes.

The acceptance threshold is halfway from zero to the weakest
positive margin across clean validation images, floored at zero.
After a displacement alarm, the network replaces the previous
minimum-width and maximum-error checks. The cut and normal range
still come from the distance-based model. Within and outside the
selected band, patches rank higher when the growing material is
confidently recognized where its neighbor normally occurs. The
first implementation ranked patches before resizing. Interpolation
then moved some pixels across the decision threshold, lowering
pooled logical Dice by 0.012 and 0.006 percentage points relative
to the width rule. The revised implementation resizes the band
and the evidence separately. It ranks pixels on each side of the
resized mask without changing the decision at the benchmark threshold.

### Reproduction

Run these commands on a prepared breakfast-box directory. Use
`--learn-interface` in place of `--profile-interface` for the
width-based comparison, or omit both for the original detector.

```bash
python -m normal_parts.benchmark profile.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --profile-interface --seeds 42 7
for seed in 42 7; do
  python -m normal_parts.interface_profile_check "$BOX" --seed "$seed"
done
python -m normal_parts.image_bootstrap profile.json normal_parts_material_interface_results.json
python -m unittest tests.test_interface_profile tests.test_material_interface
```

### Controls on thin strips

For this check, 31 alternating validation images calibrated the
boundary model. The other 31 supplied profiles for testing. We
joined profiles from two different images using linear interpolation.
The training generator uses nearest samples from a single image.
Each thinner side was placed at both ends, giving 62 composites per
width. Single-material controls used both material types separately.

| Smaller share of profile | Width rule, seed 42 | Neural, seed 42 | Width rule, seed 7 | Neural, seed 7 |
|---|---:|---:|---:|---:|
| 5% | 0 | 56 | 0 | 31 |
| 10% | 7 | 62 | 0 | 50 |
| 20% | 52 | 62 | 45 | 61 |
| 30% | 60 | 61 | 57 | 61 |
| Total out of 248 | 119 | 241 | 102 | 203 |

Both methods returned no band on all 31 unchanged examples and all
496 single-material composites per seed. The numbers count returned
bands, without measuring band accuracy. These are tests of the
refinement given a candidate alarm. They reuse source photographs
and operate on network outputs. They do not measure how often the
full detector would find thin strips in new photographs. The
controls informed the design of the training generator.

### Real breakfast-box images

The [profile results and controls](normal_parts_interface_profile_results.json)
include both full refits with all 62 clean validation images used for
calibration. The [width rule](normal_parts_material_interface_results.json)
and neural model gave identical intersection, predicted area and
ground-truth area on every one of the 275 test images per seed.
Pooled logical Dice stayed at 89.90% and 90.05%, structural Dice
at 88.75% and 88.53%, and combined Dice at 89.69% and 89.82%.

| Logical metric | Seed 42, width → neural | Seed 7, width → neural |
|---|---:|---:|
| Image AUROC | 95.30 → 95.48% | 86.85 → 87.35% |
| Pixel AUROC | 96.42 → 96.48% | 96.23 → 96.30% |
| AUPRO at 30% false positive rate | 88.28 → 88.59% | 88.27 → 88.70% |

The improved ranking comes from the material evidence used to score
pixels. The neural decision itself showed an advantage on synthetic
thin strips. It produced no measurable Dice gain over the width rule
on real images. The 12 and 17 structural misses remain. This is a
retrospective single-category experiment. It still relies on an
upstream displacement alarm, a two-material partition and a
hand-designed family of synthetic examples.

## Learning which material expanded

The [profile model](#learning-when-a-material-boundary-is-visible)
could refine an alarm only after the amount of a material in its
usual region fell 0.18 below its validation mean. Both materials
could cross that cutoff at once. The two alarms gave conflicting
answers about which material had expanded.

The optional `--learn-displacement` model replaces that cutoff in
compartments with a fitted two-material model. It trains a classifier
with three possible answers. The composition can be normal, the
first material can expand, or the second can expand. Clean training
profiles supply the normal examples. Stretching a profile or mirroring
one side produces altered examples. Whichever material gains more
average probability relative to normal supplies the training label.
These are provisional labels and can be noisy near the normal split.

A direction must beat both other answers. We calibrate its winning
margin separately from the other direction. The threshold lies
halfway between the strongest nonnegative clean margin and the median
positive margin on a new set of simulated profiles. It cannot fall
below the clean margin. A model without positive examples in each
direction leaves the previous detector in place.

### Where to draw the mask

For a visible boundary moving in the predicted direction we use
the earlier profile model to identify the displaced band. If there
is no interior cut, the model can instead mark the region normally
occupied by the lost material, excluding the range of normal boundary
movement. We also use this mask when the expanding material is more
confidently recognized across the entire compartment than it was
even in its own region on any clean validation image. This helps
when the tray rim looks like a small remaining strip of material.

An ambiguous change retains the broad, dilated mask. Checks for
missing, foreign and mixed material still take priority. This
experiment replaces the initial displacement decision. Other alarm
rules, synthetic training examples, calibration and the choice among
mask shapes still involve manual design.

### Checking the decision separately

We compared the old coverage cutoff with the new directional
classifier before localization. Each used the same discovered
regions and material probabilities. We calibrated on 31 alternating
normal validation images, then combined pairs from the remaining
31 to simulate changes. Each two-material example moves the split
toward one end. Each single-material example uses two views of the
same material joined at different positions. We counted a direction
as correct only if the model selected it alone.

| Control | Examples per seed | Coverage correct, 42 / 7 | Neural correct, 42 / 7 |
|---|---:|---:|---:|
| Unchanged, no alarm expected | 31 | 31 / 31 | 31 / 31 |
| Smaller side 5% | 62 | 58 / 58 | 62 / 62 |
| Smaller side 10% | 62 | 58 / 58 | 62 / 62 |
| Smaller side 20% | 62 | 61 / 61 | 62 / 62 |
| Smaller side 30% | 62 | 34 / 34 | 31 / 34 |
| Single material | 496 | 487 / 487 | 496 / 496 |

The smaller side at 30% can be close to the usual composition.
The new model abstained more often at seed 42 in that condition.
For the thinner strips and single-material examples, the gain came
from resolving double alarms. These are repeated transformations
of network outputs from the same photographs. They measure decisions
in isolation and do not establish end-to-end sensitivity on new images.

### Reproducing the displacement experiment

```bash
python -m normal_parts.benchmark displacement.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --learn-displacement --seeds 42 7
for seed in 42 7; do
  python -m normal_parts.displacement_check "$BOX" --seed "$seed"
done
python -m normal_parts.image_bootstrap displacement.json normal_parts_interface_profile_results.json
python -m unittest tests.test_displacement tests.test_interface_profile
```

### Measured effect on breakfast boxes

The [archived refits and controls](normal_parts_displacement_results.json)
use the same 351 clean training images, 62 clean validation images
and 275 test images per seed as the [profile baseline](normal_parts_interface_profile_results.json).

| Metric | Seed 42, previous → new | Seed 7, previous → new |
|---|---:|---:|
| Logical Dice | 89.90 → 90.52% | 90.05 → 90.77% |
| Mean logical Dice per defective image | 87.66 → 88.27% | 87.90 → 88.62% |
| Logical precision | 89.50 → 90.73% | 90.00 → 91.47% |
| Logical recall | 90.30 → 90.30% | 90.10 → 90.08% |
| Logical AUPRO at 30% false positive rate | 88.59 → 88.67% | 88.70 → 88.77% |
| Structural Dice | 88.75% unchanged | 88.53% unchanged |
| Combined Dice | 89.69 → 90.15% | 89.82 → 90.36% |

Every change in thresholded pixel counts was on an existing logical
detection. At both seeds images 072, 075, 078, 079 and 082 improved.
Image 081 also improved at seed 7. These were complete replacements.
The narrower masks removed 62,235 and 73,524 false-positive pixels,
respectively. They lost zero and 750 correct pixels. At seed 7
logical pixel AUROC fell slightly, from 96.300% to 96.292%.

The paired 95% ranges of change in logical Dice were +0.14 to +1.21
and +0.17 to +1.39 percentage points over 5,000 stratified image
resamples. The results demonstrate a gain from the revised masks.
The new classifier replaced the old alarm while retaining the
existing detections. No additional real defects were found.
The replacement policy was developed after inspecting benchmark
errors, so this is a retrospective result. All 12 and 17 structural
misses remained. Transfer of the decision to other products is untested.

## Detecting a narrow mark in a textured material

Breakfast-box structural image 005 contains a thin dark object
among many small food pieces. At both seeds the previous detector
returned no mask. The annotated area occupies 283 of 327,680 pixels.
A pilot that measured how often each color occurred in the material
reacted to ordinary variation near the tray edge. Individual dark
pixels also occurred in normal photographs. The unusual feature was
how little the brightness varied along a long narrow strip while it
changed sharply on both sides.

The optional `--learn-traces` check fits a separate model inside
each discovered material of a subdivided compartment. The side
length of an equal-area square determines the scan length. The
detector rotates the image in five-degree steps and considers
horizontal segments inside the material. For each orientation it
keeps one segment. The selection favors a dark center with brighter
parallel neighbors and low variation along the center.

The network takes the log of five measurements. They describe the
contrast with the dimmer neighbor, the variation and mean along
the center, and the variation along each neighbor. During training,
synthetic changes increase contrast and reduce center variation
in standardized feature space. The network learns to distinguish
these changes from real candidates on clean training images.
A proposal must exceed the highest network score on all training
and validation candidates in that material. The mask width comes
from the average brightness profile across the strip. Following
the darker pixels along the strip estimates its ends.

The model gets a chance only when prior checks are silent. Its
feature choices, orientations, candidate selection and mask
construction are hand-designed. The object in image 005 motivated
the experiment. The results are retrospective.

### Reproducing the trace experiment

```bash
python -m normal_parts.benchmark traces.json "$BOX" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --learn-displacement --learn-traces --seeds 42 7
for seed in 42 7; do
  python -m normal_parts.material_trace_check "$BOX" --seed "$seed"
done
python -m normal_parts.image_bootstrap traces.json normal_parts_displacement_results.json
python -m unittest tests.test_material_trace
```

### Real and simulated marks

The [archive](normal_parts_material_trace_results.json) contains the
full refits and isolated checks for both seeds. Relative to the
[displacement model](normal_parts_displacement_results.json), only
structural image 005 changed its pixel counts among the 275 test
images at each seed. The new mask covered 259 of 283 annotated pixels
at seed 42 and 274 at seed 7. It also covered 143 and 129 pixels
outside the annotation. Image 009 remained undetected.

| Breakfast-box metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Dice on structural 005 | 0 → 75.62% | 0 → 79.88% |
| Mean structural Dice per defect | 60.69 → 61.53% | 58.27 → 59.16% |
| Pooled structural Dice | 88.753 → 88.759% | 88.529 → 88.535% |
| Structural AUPRO at 30% | 69.25 → 70.09% | 67.90 → 68.79% |
| Structural misses | 12 → 11 | 17 → 16 |

The two runs still share ten structural misses. Because one image
accounts for the entire improvement, the 95% paired bootstrap range
for the pooled Dice change includes zero at both seeds. No evidence
here establishes a gain on a new product or a blind benchmark.

We compared three ways to rank the same proposed segments, each
with its own maximum normal threshold. Contrast alone missed image
005. Dividing contrast by one plus the standard deviation of brightness
along the segment produced the same mask as the neural network.
Neither the ratio nor the neural check fired on any of 102 clean
images. The real case supports the value of measuring continuity.
It does not establish an advantage for the neural classifier.

We also inserted a dark strip at a random angle in each clean test
image, once in each material. The strip takes its brightness from
the fifth percentile of the original pixels under it. A 75% blend
leaves a quarter of the original texture visible. Each table entry
counts masks with any overlap out of 102 per seed, in seed order
42 / 7. The materials are identified by their learned scan lengths.

| Material and blend | Contrast | Ratio | Neural |
|---|---:|---:|---:|
| 51 pixels, 75% | 1 / 1 | 19 / 18 | 19 / 34 |
| 51 pixels, 100% | 13 / 15 | 102 / 102 | 102 / 102 |
| 39 pixels, 75% | 0 / 0 | 0 / 0 | 0 / 0 |
| 39 pixels, 100% | 5 / 3 | 87 / 87 | 69 / 57 |

The neural model missed more opaque marks than the ratio in the
second material. Both methods struggled with partially transparent
marks there. This check is optional and these simulations share
images and geometry with the detector development process.

## Combining predictions of a missing part

The earlier predictor chose one method for every photograph of a product. A camera
shift can make the absolute location misleading while leaving the relative positions
and local appearance useful. Can disagreements between predictions tell us how
much to trust each one?

For each normal photograph we hid one landmark and its patch at a time. Five
estimates came from the slot model, pooled model, mean position, relative layout
and visible patches. A small network used the ten distances between estimates to
weight the five positions. It learned from normal validation photographs by
minimizing squared position error. A fixed blend learned weights without seeing
the distances. A separate five-fold check chose between the earlier policy and
the network, keeping all deletions of one photograph in the same fold and
recalibrating the relative model inside each fold.

We repeated calibration and evaluation after shifting whole photographs by 10%
of each axis in random directions and finding the landmarks again. We kept the
training photographs unchanged. The translated reference used the original
detections moved by the known shift and matched only for scoring. These
references measure consistency with a detector, not human annotations.

| Mean position RMSE in pixels, lower is better | Earlier policy | Best single on validation | Fixed blend | Adaptive blend | Fold selection |
|---|---:|---:|---:|---:|---:|
| Original photographs | 36.02 | 36.86 | 37.08 | 37.49 | 37.57 |
| Shifted, scored against new detections | 77.70 | 77.70 | 73.93 | 71.95 | 71.95 |
| Shifted, scored against translated reference | 77.80 | 77.80 | 74.16 | 72.19 | 72.19 |

The table averages RMSE equally over five products and two seeds. Against the
translated reference, breakfast boxes improved from 74.83 to 63.69 pixels and
screw bags from 102.67 to 91.01. On original screw bags error rose from 77.38
to 82.84. Validation folds favored the blend on those bags for both seeds.
This makes the blend unsuitable as a general replacement. The experiment
measures hidden positions on normal images only. It does not change benchmark
masks or establish a Dice gain.

Reproduce the [per-seed results](normal_parts_completion_gate_results.json)
with the five product directories in place of the variables below.

```bash
python -m normal_parts.completion_gate_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```

## Five products with all four updates

We enabled displacement prediction, material traces, end completion and spare
component checks together. Each product was fitted separately from normal
images with the same options. The [archive](normal_parts_composition_benchmark_results.json)
includes 1,568 test images per seed. All ten fresh fits reproduced the saved
mask digests, individual pixel counts and scores from the corresponding
[earlier benchmark](normal_parts_contrast_benchmark_results.json) or separate
[box](normal_parts_material_trace_results.json), [pin](normal_parts_end_completion_results.json)
and [bag](normal_parts_spare_component_results.json) trials.

Each pair gives percentages for seeds 42 and 7, in that order. Pooled scores
include false positives on normal images. The final column weights each
structurally defective image equally.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per image |
|---|---:|---:|---:|---:|
| Juice bottle | 90.57 / 89.61 | 86.63 / 86.55 | 90.06 / 89.23 | 73.30 / 73.21 |
| Breakfast box | 90.52 / 90.77 | 88.76 / 88.54 | 90.15 / 90.36 | 61.53 / 59.16 |
| Screw bag | 96.95 / 96.82 | 85.74 / 85.69 | 96.73 / 96.60 | 75.70 / 76.87 |
| Pushpins | 93.26 / 92.44 | 85.47 / 85.34 | 93.13 / 92.33 | 82.68 / 83.11 |
| Splicing connectors | 95.96 / 96.07 | 88.24 / 87.82 | 95.54 / 95.62 | 69.72 / 69.23 |

All 15 pooled targets passed at both seeds. Every logical defect had some
overlap. Both seeds missed the same 17 structural defects altogether, down
from 19 previously. Ten were breakfast boxes, four screw bags and three
connectors. Including misses unique to one seed, 22 structural images had
zero overlap at seed 42 and 25 at seed 7. Breakfast boxes had the lowest
mean structural Dice and the most repeated misses.

Only one single-image omission changed a target decision. Omitting screw
bag structural image 061 reduced structural Dice to 84.77% and 84.60%.
All pushpin scores survived every single omission. These checks measure
sensitivity on the development benchmark. Test feedback informed development,
and the shared pipeline still includes engineered rules. Neither blind
generalization nor fully learned reasoning has been established.

To reproduce, use a new output path and the five extracted dataset roots.

```bash
python -m normal_parts.benchmark refit.json "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" \
  --context-views --cross-fit-links --learn-sections --learn-mixtures \
  --check-attachments --learn-rings --rank-frames --learn-continuation \
  --learn-stripes --learn-registered-color --learn-outline --learn-tails \
  --learn-rims --learn-contrast-surface --learn-displacement --learn-traces \
  --complete-ends --check-spare --seeds 42 7
python -m normal_parts.dice_margin refit.json
```

## Finding a translucent strip across a component

Some breakfast-box masks captured a small patch of glare on a long strip of
transparent tape. A patch alone cannot tell us how far the strip extends.
The optional [film detector](normal_parts/film.py) looks for two opposed
changes in blue minus red across each discovered component. It tests lines
53 pixels long in two-degree increments, with 20 to 57 pixels between
edges. These choices, the channel difference and the circular extent of
the final mask are manual assumptions at the current image scale.

The classifier sees the two edges from outside to inside. Its training
examples pair measured normal edges with copies covered by a neutral
layer of random opacity, softness and tilt. It learns to distinguish the
two using color changes and their variation along each edge. We require
the same pair to exceed both the strongest edge response and the strongest
classifier score on normal training and validation images.

### When a defect changes the component detector

We added a blurred neutral strip to one randomly selected component on
each of 102 clean test images. The strip changes the apparent saturation.
We compared finding the components again against retaining their positions
from the clean photograph. The latter is a diagnostic that needs a clean
reference and is unavailable for real defects.

The [foreground network](normal_parts/film_recovery.py) learns to predict
the original foreground membership of a pixel after its color has been
blended with a random neutral shade. Targets come from the normal
saturation masks. The network receives just the three altered color values.
At inference we use its mask to find the centers and radii on the observed
photograph. We freeze the edge classifier and its original normal limits
to isolate the effect of replacing component positions. A simpler control
uses 70% of the original saturation cutoff.

The table counts strips with any predicted overlap at seeds 42 / 7.
All four columns use the same paired decision and the same simulated
test images within each seed.

| Opacity | Original detector | Clean positions | Lower cutoff | Learned foreground |
|---|---:|---:|---:|---:|
| 10% | 4 / 5 | 4 / 5 | 3 / 3 | 3 / 5 |
| 20% | 68 / 71 | 74 / 77 | 74 / 74 | 76 / 77 |
| 30% | 51 / 52 | 90 / 91 | 84 / 83 | 86 / 90 |

At 30% opacity the original detector returned a complete set of components
on 85 / 84 images. The learned model found a set on all 102 at both seeds.
Mean Dice over the 102 strips rose from 47.44% / 48.39% to 77.86% / 82.33%,
compared with 75.11% / 74.23% for the lower cutoff.

Faint strips remain a problem. At 10% opacity the classifier alone found
93 / 90 strips with the learned foreground, but also fired on 6 / 2 of
the 102 unaltered test photographs. The paired decision removed these
clean alarms. It also rejected the classifier's proposal for real
structural image 013, where that proposal covered 5,599 of 6,417
annotated pixels. The two test seeds reuse photographs and the synthetic
task resembles training. These numbers do not estimate performance on
independent products.

### Full breakfast-box refits

We ran the preceding five-product configuration on the breakfast-box
directory with two additional options. The first experiment enabled
`--learn-film` alone. At seed 42 it replaced a nearly complete mask for
logical image 002 with a small strip. Logical Dice fell from 90.52% to
88.46%. We kept that run in the [archive](normal_parts_film_results.json)
under `uncorrected` as a control.

With both `--learn-film --recover-film`, every test image except structural
036 retained the previous counts of hits, predicted pixels and annotated
pixels. The isolated neural foreground experiment reproduced the new
counts on 036 exactly. No clean or logical image changed its counts.

| Metric | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Dice on structural 036 | 19.27% | 84.80% | 0.00% | 86.69% |
| Pooled structural Dice | 88.76% | 88.91% | 88.54% | 88.77% |
| Mean structural Dice per defective image | 61.53% | 62.25% | 59.16% | 60.12% |
| Pooled combined Dice | 90.15% | 90.19% | 90.36% | 90.42% |
| Pooled logical Dice | 90.52% | 90.52% | 90.77% | 90.77% |
| Structural images with no overlap | 11 | 11 | 16 | 15 |

Both seeds still miss the same ten structural defects. The improvement
comes from one photograph, and the foreground correction was developed
after examining failures. It remains optional. This experiment supplies
no new measurements on the other four products.

To reproduce the two full fits, use the preceding benchmark command with
only the breakfast-box root, the extra options above, and a fresh output
path for each configuration. The following commands run the isolated
comparisons using the same baseline counts. Annotation masks enter only
when scoring the proposals.

```bash
baseline=normal_parts_composition_benchmark_results.json
python -m normal_parts.film_check "$BOX" "$baseline"
python -m normal_parts.film_control "$BOX" "$baseline"
python -m normal_parts.film_recovery_check "$BOX" "$baseline"
python -m unittest tests.test_film tests.test_film_results
```

## Learning to recognize faint surface bands

Image 013 exposed a failure of the previous detector. Its classifier
found most of the tape, but one weak edge prevented the mask from
reaching the output. Lowering the edge threshold would also admit
normal marks. We instead trained classifiers to judge whether a pair
of edges describes a band across the component.

The [new experiment](normal_parts/film_context.py) retains the learned
foreground and the same parallel-edge proposals. It replaces the final
edge cutoff and the previous classifier. For each normal training
photograph we simulated a translucent strip across a randomly selected
component. We kept proposals with Dice above 75% against the known
synthetic mask as positive examples. There were 2,097 such proposals
at seed 42 and 2,112 at seed 7. These are candidate counts, not counts
of independent photographs.

Negative examples came from clean photographs and from overlays shaped
like ellipses. These distractors teach the model that a bright patch
alone does not establish a band. The three models use the same training
examples and see different measurements.

- The short view sees the original edge score and local color statistics.
- The wider view sees normalized changes in color along each edge over
  both the local window and three quarters of the component diameter.
- The combined view sees both sets of measurements.

Each classifier must exceed its own maximum score on original normal
training and validation images. Each selects one mask. We keep pixels
supported by at least two masks only if more than half of those pixels
are shared by all three. This agreement rule, the proposal geometry
and synthetic shapes remain hand-designed.

### What the controls show

We evaluated the classifiers separately on all 275 real breakfast-box
test images. The wider classifier trained without elliptical distractors
flagged nine images at seed 42 and six at seed 7. Adding distractors
reduced the first count to three and left the second at six. The errors
differed across views. For example, the short view alone flagged four
clean photographs at seed 7. Requiring agreement kept only structural
images 013 and 036 at both seeds. The choice of agreement was informed
by these development failures.

The controlled comparison repeats the earlier 102 normal test photographs
with identical strip masks and opacity. Each cell gives results for
seeds 42 / 7. Mean Dice includes zeroes for misses.

| Opacity | Earlier hits | Agreement hits | Earlier mean Dice | Agreement mean Dice |
|---|---:|---:|---:|---:|
| 10% | 3 / 5 | 79 / 89 | 2.74% / 4.68% | 71.95% / 81.55% |
| 20% | 76 / 77 | 93 / 97 | 69.51% / 70.94% | 84.31% / 88.94% |
| 30% | 86 / 90 | 82 / 93 | 77.86% / 82.33% | 74.05% / 85.19% |

The strongest gain was at low opacity. At 30% opacity the first seed
regressed. These simulations use the same strip generator as training.
A [separate check](normal_parts/film_stress.py) used a fresh random draw,
15% opacity and three variations. The paired straight control had
95 / 101 hits, the curved strip 95 / 100 and the tinted strip 82 / 93.
The model also called 19 / 30 compact patches bands out of 102 per seed.
These patches are intentionally abnormal, but the strip geometry is
inappropriate for them. The system can still misidentify the defect shape.

### Full detector results with learned bands

The [archived runs](normal_parts_band_results.json) replace the preceding
film options with `--learn-bands`. We refitted the breakfast-box detector
twice per seed. The two fits at each seed produced identical model limits,
per-image pixel counts and PNG digests. Only the counts on 013 and 036
changed from the earlier recovered-foreground detector. Both matched
the isolated agreement proposals exactly.

| Metric | Seed 42 before | Seed 42 after | Seed 7 before | Seed 7 after |
|---|---:|---:|---:|---:|
| Dice on structural 013 | 15.10% | 87.96% | 0.00% | 90.91% |
| Dice on structural 036 | 84.80% | 86.87% | 86.69% | 86.76% |
| Logical Dice | 90.52% | 90.52% | 90.77% | 90.77% |
| Structural Dice | 88.91% | 89.10% | 88.77% | 88.97% |
| Mean structural Dice per defective image | 62.25% | 63.09% | 60.12% | 61.13% |
| Combined Dice | 90.19% | 90.24% | 90.42% | 90.47% |
| Structural images with zero overlap | 11 | 11 | 15 | 14 |

Ten structural defects still had no overlap at either seed. The two real
improvements are confined to one kind of defect on one product. This
retrospective result does not establish generalization to unseen products.

Use the five-product benchmark command above with just the breakfast-box
root, a new result path and `--learn-bands` in addition to the original
four updates. Leave `--learn-film` and `--recover-film` off. For the
independent controls and the archive check, run the following.

```bash
python -m normal_parts.film_context_check "$BOX" normal_parts_film_results.json
python -m normal_parts.film_stress "$BOX" normal_parts_film_results.json
python -m unittest tests.test_film_context tests.test_band_results
```

## Learning where the camera frame belongs

The earlier missing-part scan uses a global correlation filter to move
all expected component positions together. On some connector images
its strongest match moved by more than 280 pixels even though no shift
had been added. Repeated background patterns and similar parts create
competing matches. Simply constraining the search already removed much
of the error, so the comparison below includes that control.

The [position model](normal_parts/position_frame.py) trains on normal
photographs only. A network encodes local color, contrast and horizontal
and vertical gradients into 12 numbers. Each location on a quarter-size
grid has its own learned vector. The network scores each patch at its
actual training location and at a randomly drawn location. Training
rewards the actual pairing. At inference, correlation sums the patch
scores for each possible common shift. No component positions or product
names are supplied to this model.

We compared the original filter and the learned model both with and
without restricting displacement to one sixth of the frame per axis.
A separate selection step compares the original filter, its bounded
version and the bounded neural model. It uses normal validation images
and copies translated uniformly within 13% of each dimension. The
lowest displacement RMSE wins, with ties favoring the original filter.
Both seeds selected neural alignment for bottles, screw bags and
connectors, and the original filter for boxes and pushpins.

### Controlled frame shifts

Each seed covered 1,568 photographs across five products. We tested the
original images and copies moved 10% of each dimension, drawing each
axis sign independently. Exposed image borders replicate edge pixels.
The injected shift is known. Natural product movement in an original
photograph can still look like camera movement. The last column therefore
compares the change in estimated position between paired photographs
with the actual injected shift. Each cell averages ten product and seed
RMSE values in pixels. Lower is better.

| Alignment | Original | Shifted | Change between paired images |
|---|---:|---:|---:|
| Original filter | 16.41 | 18.28 | 19.89 |
| Bounded filter | 8.98 | 11.78 | 10.08 |
| Unrestricted neural | 9.13 | 13.94 | 12.77 |
| Bounded neural | 7.87 | 9.93 | 7.33 |
| Normal validation selection | 7.45 | 9.72 | 7.28 |

The largest gains came from connectors. On shifted connectors the original
filter had 70.25 / 67.94 pixels of error, the bounded filter 36.55 / 36.78
and the selected neural method 28.62 / 29.21. For breakfast boxes
the original filter had lower error than the learned alternative.
The bound assumes small camera translations. Rotation, perspective
and large shifts remain untested.

### Does better alignment improve missing-part masks?

We held the trained vacancy scan fixed, changed the offset at inference
and calibrated each version on normal images in each condition. All
methods used the same role centers, footprints and appearance model.
Screw bags had no reliable fixed footprint and abstained from this
mask test. The four remaining categories contained 1,227 test images
per seed. The table averages pooled logical Dice equally across the
four categories and two seeds. Clean false positives enter pooled Dice.
Alarm counts sum over seeds and can count the same image twice.

| Condition | Original filter | Bounded filter | Bounded neural | Selected | Clean alarms, original → selected |
|---|---:|---:|---:|---:|---:|
| Original | 35.10% | 36.50% | 36.74% | 36.71% | 9 → 9 |
| Shifted | 32.78% | 33.55% | 33.96% | 33.90% | 22 → 22 |

The selected scan overlapped 284 rather than 257 logical defects across
the two original runs and 264 rather than 246 after translation. It
also raised more vacancy alarms on structural images, from 20 to 23
on originals and from 33 to 34 after translation. On shifted connectors,
pooled logical Dice rose from 8.28% / 6.99% to 12.54% / 11.47%.
Even accurate alignment cannot by itself identify an incompatible
component that is present in the expected position.

We resampled whole images 5,000 times within product and defect group.
The same image weights were used for both seeds, conditions and methods.
The middle 95% of shifted Dice changes against the bounded filter ranged
from +0.09 to +0.60 percentage points. For originals the range was
−0.27 to +0.60 points. This measures sensitivity to the existing test
mix. It does not account for development on these images.

Mean Dice per logical image increased from 21.54% to 22.06% on originals
and from 19.32% to 19.60% after translation, averaging each product and
seed equally. A second run rebuilt the landmarks from the source photographs
and exactly matched all ten cached-landmark evaluations, including the
selected method, calibration limits, offsets and pixel counts. The original
filter reproduced the earlier role-scan counts on every scored image.

These are isolated vacancy results. The full five-product detector
still uses additional evidence for other anomaly types. Its benchmark
scores have not been replaced by this experiment.

### Reproducing the alignment experiment

The [frame archive](normal_parts_position_frame_results.json) stores
the applied shift and both conditions for each image. Each method
records horizontal and vertical offsets in pixels, followed by hit
and predicted pixel counts when a nonempty mask exists. The archive
uses `prior` for the original filter, `bounded` for its restricted
version, `neural` for the bounded neural model and `free` for the
unrestricted neural control.

```bash
python -m normal_parts.position_frame_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > frames.json
python -m normal_parts.position_frame_results frames.json
python -m normal_parts.position_frame_results frames.json --resample
python -m unittest tests.test_position_frame tests.test_role_scan
```

## Learning which parts match their surroundings

A missing-part check can see a part in the right place and still miss
a logical defect. Think of a banana label on a bottle of orange juice.
We tested how much a second question helps. Does this part go with
the rest of this photograph?

We kept the preceding camera and vacancy models fixed for the comparison.
For each recurring position, one small network sees a grayscale patch
with its mean brightness removed. Another sees a color histogram from
outside **all** the patches. Each network outputs a direction in two
dimensions. Training rewards the networks for matching each patch to
its own photograph among other normal photographs, and vice versa.
There are no product names, variant counts or assigned fruit classes.

We compare directions using cosine similarity. On normal validation
images we keep a link if the median similarity between different photos
is negative and even the weakest true pair exceeds its absolute value.
At inference, a negative similarity marks a conflict. We place the
learned footprint at the observed landmark and take its pixel union
with the vacancy prediction. The choices of input features, two dimensions,
link criterion, cutoff and union rule are engineering decisions.

### Does the pairing matter?

Both seeds kept the upper bottle label and both connector ends. The
lower bottle label, box, bag and pushpin landmarks supplied no links.
After randomly reassigning the training histograms to other examples,
no links survived on any product at either seed. The test shows that
the model uses within-photo information. Lighting and other shared
visual cues can also supply that information.

### Logical localization on the original photographs

Each cell shows vacancy alone followed by vacancy with compatibility.
Pooled Dice includes false positives on normal images. Mean Dice gives
each logical defect image equal weight. Overlap counts images where
at least one predicted pixel hit the defect.

| Product | Seed | Pooled Dice | Mean Dice | Overlap | Normal alarms | Alarms on structural defects |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 38.85% → 42.97% | 30.06% → 33.52% | 57 → 79 | 4 → 4 | 5 → 8 |
| Juice bottle | 7 | 38.81% → 46.33% | 27.67% → 33.59% | 54 → 77 | 1 → 1 | 3 → 7 |
| Splicing connectors | 42 | 12.73% → 17.22% | 9.43% → 13.16% | 29 → 44 | 1 → 1 | 3 → 4 |
| Splicing connectors | 7 | 11.75% → 15.73% | 9.00% → 12.68% | 27 → 44 | 0 → 0 | 1 → 6 |

Breakfast box and pushpin predictions were unchanged. Screw bags had
no stable vacancy model, so we evaluated link selection only. This
isolated experiment does not replace the full five-product benchmark.
We examined development test results while choosing the representation.
A blind evaluation remains necessary.

The conflict check itself stayed silent on all normal test images.
Some damaged products also broke the learned relationship. Moreover,
on logical connector images only 35.01% and 31.21% of the **added**
pixels were correct at seeds 42 and 7. We calculated this by dividing
new hits by new predicted pixels after union. A useful next test would
compare the entire footprint with a mask learned from the pixels that
actually predict compatibility.

### Reproducing the compatibility experiment

The [archive](normal_parts_paired_code_results.json) uses the same
cached landmark detections as the alignment study. The commands below
rebuild them from images. Each image record contains ground-truth area,
vacancy hits and area, union hits and area, then conflicting role indices.
Role indices are local to a fit. The archive test checks every vacancy
count against the selected frame from the previous study.
A second fit from the cached detections reproduced all four bottle and
connector records exactly, including validation scores and pixel counts.

```bash
python -m normal_parts.paired_code_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > pairs.json
python -m normal_parts.paired_code_results pairs.json
python -m unittest tests.test_paired_code tests.test_position_frame tests.test_role_scan
```

## Learning which surrounding pixels explain a conflict

On some bottle photographs the annotation covers the liquid as well
as the mismatched fruit. A connector conflict can involve the wire
and the parts on its ends. The preceding experiment could find a
conflict while highlighting only a small portion of the annotation.
At seed 42 the connector images with a detected conflict accounted
for just 18.15% of logical ground-truth pixels. Better masks alone
cannot recover missed conflicts.

We kept the conflict decisions and original masks. From each normal
training photo we took the direction predicted by the component network.
We then hid **all** landmark squares and asked how well a single
remaining pixel could predict that direction from its color. Repeated
background colors tend to occur with several different directions,
so their predictions tend to cancel. A distinctive material can give
a strong prediction. We tested two ways to learn this mapping.

- A neural network trained on random outside pixels predicts the two
  coordinates of the direction using squared error. It sees no locations.
- A table groups colors into 32 bins per channel. Each entry averages
  the directions of the photos containing the color, weighted by pixel
  count. One zero vector per training photo reduces the influence of
  rarely observed colors.

At test time we compare every pixel prediction with the direction
from the surrounding histogram. We add pixels whose dot product
exceeds 0.5. This cutoff is a design choice.

### When is a larger mask justified?

If the fruit label is missing, the patch may contain exposed liquid.
Highlighting all liquid in that case can turn a local error into a
large false positive. We therefore check the two views separately.
For each we measure distance to its nearest normal training example.
We only extend the mask when both distances are within their respective
worst normal validation distances. This check uses grayscale patch
features and the external color histogram, independently of the
ground-truth masks.

| Product | Seed | Prior pooled Dice | Neural pooled Dice | Table pooled Dice | Mean per logical image, prior → neural → table |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 42.97% | 48.81% | 49.95% | 33.52% → 36.02% → 36.39% |
| Juice bottle | 7 | 46.33% | 51.02% | 52.19% | 33.59% → 35.62% → 36.02% |
| Splicing connectors | 42 | 17.22% | 18.21% | 18.19% | 13.16% → 14.25% → 14.21% |
| Splicing connectors | 7 | 15.73% | 16.63% | 16.64% | 12.68% → 13.73% → 13.73% |

Both guarded versions improved eight logical bottle images at each
seed and eight and seven connector images respectively. Neither reduced
Dice on any logical image. Neither reached a previously missed image.
Normal alarm counts stayed fixed. The same conflict branch can still
activate on physical damage. These results concern an isolated logical
localizer on a development benchmark. The full detector scores remain
unchanged.

Without the two checks the table reduced Dice on 25 logical bottle
photos at each seed and seven and eight connector photos. It also
improved more connector photos and achieved higher pooled connector
Dice at both seeds. The guarded version favors avoiding regressions
on individual images. The table outperformed the neural model on
bottles. There is no consistent winner on connectors.

The same procedure looked for links across all five products.
Breakfast boxes and pushpins had no links and kept the earlier
predictions. Screw bags still lacked a stable vacancy model.

Shuffling the component directions before training the pixel predictor
removed every additional pixel from both guarded versions. A second
run rebuilt landmarks directly from source photos for both linked
products and seeds. Every conflict image and every recorded overlap
and area from the cached runs matched exactly.

The [pixel archive](normal_parts_code_pixels_results.json) stores
only conflict images, with hit and predicted pixel counts per method.
The recount joins these to the earlier archive for truth areas and
unchanged images. The `reference` control uses the patch direction
when the surrounding histogram is outside the normal range and the
patch still passes its check.

```bash
python -m normal_parts.code_pixels_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > pixels.json
python -m normal_parts.code_pixels_results pixels.json normal_parts_paired_code_results.json
python -m unittest tests.test_code_pixels tests.test_paired_code
```

## Finding missing material between visible parts

If a wire is missing, there are no wire pixels left to explain a
conflict. A normal patch and an unfamiliar background can still produce
similar directions. We therefore ask how much informative material is
normally visible and where it appears.

We evaluate the neural pixel predictors at the centers of the same
color bins as the table. A color qualifies if the average length of
the predicted vectors across linked roles exceeds 0.5. We count how
often each location contains such a color in normal training images.
Starting with the most frequent locations, we keep enough locations
to cover 95% of these observations, including ties. Both constants
are design choices. We learn a lower bound from the smallest count
of qualifying pixels inside this region on normal validation images.
Below that bound we mark the portion of the region lacking the
material. We can do this even if the earlier compatibility model
reported no conflict.

The first version sometimes marked a large gap when the wire was
present but one end was missing. At seeds 42 and 7, eight and seven
logical connector images respectively lost Dice. We tested two changes.

1. Exclude landmark squares when estimating the normal region. The
   neural pixel training already excludes them. This change only
   affects where the detector expects material.
2. Keep the whole region but require all expected landmarks to meet
   the existing vacancy model’s detection threshold before extending
   the mask. This can suppress valid alarms if several parts are missing.

### Comparing logical masks

Each entry gives pooled Dice followed by the mean Dice per logical
defect image. The baseline uses the neural pixel method above.

| Product | Seed | Baseline | Full region | Exclude squares | Require visible parts |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 48.81 / 36.02 | 60.35 / 47.40 | 59.09 / 47.54 | 60.35 / 47.40 |
| Juice bottle | 7 | 51.02 / 35.62 | 62.66 / 48.06 | 60.53 / 47.38 | 62.66 / 48.06 |
| Splicing connectors | 42 | 18.21 / 14.25 | 28.76 / 15.92 | 22.24 / 15.09 | 28.24 / 17.66 |
| Splicing connectors | 7 | 16.63 / 13.73 | 27.81 / 15.25 | 20.72 / 14.55 | 26.83 / 16.96 |

Requiring visible parts improved 29 and 30 bottle images and nine
connector images at each seed, with no logical image losing Dice.
It reached 23 and 25 previously missed bottle images and three and
two previously missed connector images. Its mean connector Dice was
higher than that of the unrestricted version at both seeds. The
unrestricted version scored higher on pooled connector Dice because
it covered more pixels on large defects with missing parts.

The cost was one extra normal bottle alarm at seed 42. Logical alarms
on structural images rose from 8 to 12 and 7 to 13 for bottles and
from 4 to 6 and 6 to 7 for connectors. The low connector mean remains
a major limitation. This experiment targets material absence and
cannot reliably tell which attachment point a visible wire should use.

### Reproducing missing material results

The [full region archive](normal_parts_context_absence_results.json)
includes landmark scores and the threshold. The [excluded square
archive](normal_parts_context_outside_results.json) provides the spatial
control. Both reuse the preceding baseline for unchanged images.
Two fits from cached detections matched the full region counts on
both linked products and seeds. For the other three products we
carried forward the no-link records, since this step requires a link.
The observations motivated the visibility rule, so this is a
retrospective comparison.

```bash
python -m normal_parts.code_pixels_check --absence "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > absent.json
python -m normal_parts.code_pixels_check --outside "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > outside.json
python -m normal_parts.context_absence absent.json normal_parts_paired_code_results.json normal_parts_code_pixels_results.json
python -m normal_parts.context_absence absent.json normal_parts_paired_code_results.json normal_parts_code_pixels_results.json --require-parts
python -m normal_parts.context_absence outside.json normal_parts_paired_code_results.json normal_parts_code_pixels_results.json
python -m unittest tests.test_context_absence tests.test_code_pixels
```

## Learning where a connection belongs

The bottle and connector experiments learned to identify material
associated with a component. Counting it across the whole photo still
missed many connector defects. The end pieces themselves often give
strong color predictions. Their pixels can hide the loss of a thin
wire. A wire can also run between the wrong two openings without
changing the total amount of material.

### A reference frame learned from two landmarks

The new check requires two recurring landmarks with validated links
to their surroundings. Of the five products only connectors met that
condition. It uses no product names, absolute landmarks, supplied wire
colors or list of permitted attachment rows. It does assume the
relationship can be described by a narrow region between two wider ones.

1. Match the detected points to normal positions and use the segment
   between them as the first axis. Sample 161 cross sections from one
   point to the other, perpendicular to this axis. Each extends twice
   the learned patch radius in either direction.
2. Count the pixels selected by the existing neural color predictors.
   Estimate typical width at each section from normal training images.
   Find the nearest sections on both sides wider than twice the middle.
   Require the intervening interval to span at least half the grid.
3. Learn the normal range of the median width inside that interval.
   Both seeds selected sections 17 through 143 and a range of 9 to 11
   pixels. On narrow observations, retrieve normal examples with similar
   amounts of material at both ends. On wide observations, highlight
   the observed material in the interval.
4. For a normal width, measure where the material meets each side
   relative to the median position of the material on that end. Train
   a small network to predict the opposite offset using one offset
   and the local amount of material. Train in both directions. Require
   lower validation error than a constant predictor. An alarm needs a
   larger error than any normal training or validation observation.
5. For incompatible positions, retrieve normal examples separately for
   each end. The two sets represent possible repairs that preserve
   either attachment. Take the union of their expected regions.
   Retrieval uses standardized distances and the square root of the
   number of training photos, rounded to the nearest integer. The
   masks cover 95% of observed material mass in each retrieved set.

The grid, width rule, retrieval procedure and choice of how to combine
masks are still manually designed. The attachment relationship and
the reference masks come from normal images. A synthetic test rotates
the sampled region by 90 degrees and reverses detection order. It
checks the coordinate transformation only.

### What the network learned

The validation error below is the mean squared maximum absolute error
over the two directions, in squared pixels. The control breaks the
training pairs while preserving each side’s distribution.

| Seed | Paired training | Shuffled training | Constant prediction |
|---|---:|---:|---:|
| 42 | 48.73 | 879.96 | 879.44 |
| 7 | 35.12 | 780.98 | 874.19 |

The next table adds the indicated masks to the preceding visible-parts
baseline. These scores exclude the new whole-frame decision. Pooled
logical Dice includes normal false positives. Mean Dice averages over
108 logical defect images.

| Additional check | Pooled Dice 42 / 7 | Mean Dice 42 / 7 | Images with overlap 42 / 7 |
|---|---:|---:|---:|
| None | 28.24 / 26.83 | 17.66 / 16.96 | 47 / 46 |
| Width only | 35.93 / 34.32 | 33.04 / 32.17 | 68 / 67 |
| Attachment position only | 36.62 / 34.95 | 30.55 / 29.94 | 65 / 65 |
| Both | 43.39 / 41.61 | 45.94 / 45.14 | 86 / 86 |

Filling the convex hull of each expected region lowered pooled Dice
to 40.67% and 40.99%. We kept the empirical masks. Fresh fits from
photographs reproduced both connector runs from cached landmark
coordinates, including bounds, errors, changed images and pixel counts.

### Whole-frame annotations

An error audit found 14 logical images where the annotation covers
the entire frame. Two show no assembly and twelve have unusually
short spacing between the detected parts. Together they account for
2,867,200 annotated pixels. We added a separate reporting decision
for these situations after inspecting the errors.

The network learns to undo random perturbations of standardized log
spacing between normal landmarks. The score is the signed residual.
We expand the normal interval to include both the observed extremes
and the outer fences three interquartile ranges beyond each quartile.
An independent control applies the same rule to the raw spacing.
Zero confident landmarks triggers an absence alarm. For the spacing
test we require exactly two, including a check for a possible third
part that could make the pair ambiguous.

Both methods flagged the same 14 images at both seeds, with no global
alarms on normal or structural images. **The spacing network showed
no advantage over the statistical control.** Reporting the entire
frame is an engineered convention for this benchmark. The model
does not learn that convention from normal images.

### Reassembling the logical scan

We refit the entire sequence directly from original normal photos and
predicted masks before reading test annotations. The assembled scan
exactly matched the earlier vacancy, context, visible-part and span
experiments where their outputs were compared. It selected a stable
frame for four products. The screw bag model abstained because it
could not establish stable landmark roles. Only connectors qualified
for this new pair check. Predictions stayed unchanged for bottles,
boxes and pushpins.

The first union lowered per-image Dice on seven connector images
at seed 42 and five at seed 7. A broad missing-material mask could
swamp a much more specific prediction between the observed ends.
An incompatible component identity could also shift the measured
attachment. We therefore tried giving the aligned region priority
for missing material and skipping the position extension when the
compatibility check already reported a conflict. With these rules
no logical image lost Dice relative to the preceding visible-parts
baseline. These rules were chosen after reviewing development errors.

| Connector scan | Pooled logical Dice 42 / 7 | Mean logical Dice 42 / 7 | Overlap 42 / 7 |
|---|---:|---:|---:|
| Previous visible-parts baseline | 28.24 / 26.83 | 17.66 / 16.96 | 47 / 46 |
| Local predictions with priority rules | 44.19 / 42.09 | 47.16 / 45.92 | 86 / 86 |
| With whole-frame reporting | 85.26 / 85.00 | 56.19 / 55.24 | 86 / 86 |
| Excluding the 14 whole-frame cases from evaluation | 57.80 / 55.96 | 49.67 / 48.57 | 72 / 72 |

Whole-frame reporting greatly changes the pooled score without adding
a single image with overlap. Excluding those images leaves 94 logical
images plus all normal images for the pooled calculation. Logical
alarms on normal photos stayed at one and zero. On structurally
defective photos they rose from 6 to 12 and 7 to 11.

### Learning to find short breaks

A short interruption can leave the median width unchanged. To teach
the network about local discontinuities, we extracted the material
width and median transverse position along the central 80% of the
learned interval. We generated artificial gaps by setting widths to
zero for a random contiguous run. In other examples we displaced
the positions after a random cut. A one-dimensional convolutional
network predicts the affected sections from widths and consecutive
position changes. We train on these synthetic changes to normal traces
and set the decision threshold to the larger of zero and the highest
normal validation score.

For a normal overall width, the detector interpolates a centerline
between reliable sections. It marks a band of typical width at the
sections with high scores. The correction can flag physical damage
as well as logical breaks. It does not learn which benchmark class
an interruption belongs to.

| Final connector logical scan | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled Dice | 85.30% | 85.02% |
| Mean Dice per logical defect image | 62.18% | 58.73% |
| Logical images with overlap | 95/108 | 93/108 |
| Pooled Dice without whole-frame cases | 57.95% | 56.03% |
| Mean Dice without whole-frame cases | 56.55% | 52.58% |
| Normal photos with alarms | 1/119 | 0/119 |
| Structural photos with logical alarms | 27/85 | 18/85 |

The continuity check recovered nine and seven previously missed
logical images. The additional alarms on physical damage are a
substantial cost. Both runs still missed several abrupt changes of
position and incompatible parts. The pooled scores clear 80% on
this product, but individual defects remain challenging. These are
logical-only experiments. No structural or combined Dice improvement
for the full benchmark is implied.

### Reproducing the linked scan

The [relative position archive](normal_parts_material_span_results.json)
and [scale archive](normal_parts_span_scale_results.json) store only
changes or global alarms. The [assembled scan](normal_parts_linked_scan_results.json)
includes all evaluated photos, each with its area, ground-truth count
and pairs of hit and predicted counts. Empty results indicate that
no stable vacancy model was fit. For the final continuity experiment
we refit both connector seeds directly from photographs and verified
every preceding output again. We retained the identical masks from
the other runs because no other product entered the pair branch.

```bash
python -m normal_parts.material_span_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > spans.json
python -m normal_parts.material_span_results spans.json
python -m normal_parts.span_scale_check spans.json "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > scales.json
python -m normal_parts.linked_scan_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > logical.json
python -m normal_parts.linked_scan_results logical.json
python -m normal_parts.linked_scan_results logical.json --exclude-full
python -m unittest tests.test_material_span tests.test_linked_scan
```

## Distinguishing exposed background from surface damage

The continuity model learned to detect changes in width and position.
A scratch, exposed metal or foreign material can interrupt the expected
color even when the connection remains intact. Looking at the color
mask alone discards the evidence needed to distinguish these cases.

### Predicting the texture inside a gap

The new network learns from patches that the existing material detector
identifies as background in normal training images. We sample in the
local frame of the two landmarks. The field of view scales with the
typical material width. On a 21 by 21 grayscale grid, we hide the
middle seven rows and use the outer rows to predict the central
three by three pixels. The center is never part of the network input.

For calibration we sample separate normal validation patches centered
on background and on material. The threshold lies halfway between
the two median absolute prediction errors. If the background is no
more predictable than the foreground, the check leaves alarms alone.
Otherwise, a candidate gap with lower error supports a logical
interruption. Higher error sends the candidate to a separate surface
mask. Existing logical evidence takes precedence on overlapping pixels.

| Predictor | Seed | Median background error | Median material error |
|---|---:|---:|---:|
| Average of visible pixels | 42 | 0.425 | 0.452 |
| Average of visible pixels | 7 | 0.430 | 0.454 |
| Neural prediction | 42 | 0.051 | 0.565 |
| Neural prediction | 7 | 0.050 | 0.578 |

The errors use grayscale intensities scaled to the range from −1 to 1.
The average control sees the same outer rows as the neural predictor.
The background in these photographs has a highly repetitive pattern.
A less predictable surface could make this test ineffective.

### Detecting offset ends independently

Two ends can overlap or meet at different heights without revealing
the background. We trained another network on synthetic changes to
normal profiles. A displacement continues after the cut. For overlap
examples the apparent width also increases near the join. Temporary
changes in width and position and unmodified profiles supply negative
examples. We calibrate the cutoff against the maximum response on
normal validation photos, with a lower bound of zero.

A pilot also predicted offsets inside nearly empty gaps. A few isolated
pixels there could cause large changes in estimated position. We now
require the median amount of material across the predicted sections
to reach the lower end of the learned normal width range. The
`unrestricted` control omits this check.

### Connector interruption results

The table gives the seed 42 and seed 7 results in that order. The
first three rows reuse the earlier continuity candidates. The last
two add the offset network.

| Method | Mean logical Dice (%) | Logical images with overlap out of 108 | Logical alarms on 85 structural photos |
|---|---:|---:|---:|
| Original continuity model | 62.18 / 58.73 | 95 / 93 | 27 / 18 |
| Average intensity control | 59.12 / 57.57 | 90 / 91 | 21 / 14 |
| Neural background check | 62.16 / 58.73 | 94 / 93 | 17 / 14 |
| With unrestricted offsets | 63.99 / 59.34 | 97 / 95 | 20 / 14 |
| With visible material required for offsets | 64.07 / 59.34 | 97 / 95 | 18 / 14 |

Normal alarms remained at one and zero out of 119 images. Pooled
logical Dice was 85.32% and 85.02%. After excluding the 14 full-frame
annotations, pooled Dice was 58.01% and 56.03%, with mean per-image
Dice of 58.72% and 53.29%. The 11 and 13 remaining misses include
nine shared images with incompatible components or attachment positions.

The separate surface output overlapped the actual damage on 10 of 10
and 5 of 5 structural images on which it was nonempty. The corresponding
hit and predicted pixel counts were 1,168 of 1,819 and 411 of 707.
One logical image also received 26 surface pixels at seed 42.
The surface output only contains reassigned interruption pixels. These
counts give no estimate of the full system’s structural Dice. Separating
the outputs changes the interpretation of the pixels, while the
additional offset predictions can change the total mask.

### Verification and limitations

We refit both connector seeds from original images. A separate replay
using cached landmark detections encoded and decoded each mask as
a PNG in memory and reproduced every area and overlap count for all
312 images per seed. The disjoint logical and surface outputs covered
exactly the same pixels as their unsplit union. All five products were
checked for eligible links at both seeds. Only connectors qualified.
Other products kept the previous predictions, including abstention for
screw bags. The interruption examples, priority rules and treatment
of whole-frame failures were informed by development errors. The
evidence remains retrospective.

The [background archive](normal_parts_span_backdrop_results.json)
records the normal calibration medians and each candidate’s hits,
area, visible material fraction and two errors. The [scan archive](normal_parts_linked_scan_results.json)
includes the new logical output as `routed`, reassigned pixels as
`surface`, and their union as `all`. These are experimental outputs
separate from the full five-product benchmark.

```bash
python -m normal_parts.span_backdrop_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > backdrop.json
python -m normal_parts.linked_scan_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > typed.json
python -m normal_parts.span_backdrop_results typed.json backdrop.json
python -m unittest tests.test_span_backdrop tests.test_linked_scan tests.test_material_span
```

## Learning compatible attachments and component sizes

Nine logical defects escaped both earlier connector runs. In some,
a sloping wire reduced the apparent difference between attachment
positions as we measured farther from the ends. In others, the color
histogram of the whole surrounding product obscured the relationship
between the wire and the end pieces.

### Learning two relationships

We use the existing material mask in the learned coordinate frame
between two landmarks. The measurements do not use product names,
a list of colors, the number of openings or their positions.

- For each end, estimate its extent across the frame from the first
  and 99th percentiles of the material coordinates. Measure the
  attachment position relative to the midpoint of this extent.
  Compare eight nearby measurement windows. Favor positions that vary
  between photos but agree within each normal pair. Take the median
  over the chosen window and the next two to reduce contamination
  from the wider end pieces.
- Measure the median color of the selected material in the central
  two thirds of the interval. This keeps most end-piece pixels out
  of the estimate.
- Train one shared encoder to match the two end measurements and
  two separate encoders to match end size with material color.
  Each training example competes against other normal examples in
  the batch. We test compatibility against the lowest genuine
  similarity seen during training or normal validation. A check
  needs positive minimum similarity and better average similarity
  for paired validation views than for arbitrary ones.
- Require familiar sizes and color using separate nearest-neighbor
  distances calibrated on normal validation images. Skip ambiguous
  pairs with a confident spare landmark. Novel appearances may
  indicate damage, and suppressing this check can also miss real
  logical defects.

| Validation similarity advantage | Seed 42 | Seed 7 |
|---|---:|---:|
| Attachment positions | 0.949 | 0.953 |
| Shuffled attachment pairs | 0.006 | 0.046 |
| Size and color | 0.992 | 0.991 |
| Shuffled sizes and colors | −0.006 | 0.001 |

Shuffling the training pairs removed every conflict alarm from
these checks. Without the familiarity and spare checks, they flagged
17 and 18 structural images. The checks reduced those counts to
two and three. These numbers concern the new branch in isolation.
Only connectors qualified for it across the five products.

### Estimating the region that could change

For a position conflict we can preserve either end and ask where a
compatible connection might run. For each alternative we retrieve
normal examples where the opposite end matches the preserved end
in the learned representation. We align their material masks by
interpolating the measured shift between the two centers. We take
the union of regions covering 95% of the retrieved material mass
for each alternative. A control uses nearest neighbors in the two
original measurements instead.

For a size conflict, the first experiment changed the size evenly
around the center. This missed cases where one boundary stayed fixed.
We now learn the longitudinal extent from the median brightness profile
across normal landmarks and measure how far a normal attachment tends
to be from the nearest edge. If the ends differ more than any normal
pair, each provides a possible replacement for its partner. We shift
the replacement to preserve the attachment, limiting the shift so
the smaller interval fits within the larger. If the ends agree but
conflict with color, normal examples with similar colors supply the
expected size. We mark possible changes at either edge without
contracting past the attachment margin. These geometric choices
are still engineered.

### Connector mask comparisons

The [link check](normal_parts_span_links_results.json) stores
per-branch decisions and a separate fit with shuffled training pairs.
The [full logical scan](normal_parts_linked_scan_results.json) stores
the masks as hit and predicted pixel counts. Each table entry below
shows percentages at seeds 42 and 7.

| Method | Pooled logical Dice | Mean per logical image | Mean excluding whole-frame cases |
|---|---:|---:|---:|
| Previous logical scan | 85.32 / 85.02 | 64.07 / 59.34 | 58.72 / 53.29 |
| Add first masks only on silent images | 86.68 / 86.36 | 69.90 / 65.71 | 65.42 / 60.60 |
| Replace on conflict using first masks | 88.25 / 87.68 | 71.09 / 66.58 | 66.79 / 61.60 |
| Replace using learned alternatives | 91.65 / 91.02 | 79.14 / 74.61 | 76.03 / 70.83 |
| Retain earlier pixels on position conflicts | 91.37 / 91.07 | 78.85 / 74.84 | 75.70 / 71.09 |

On images flagged for a size conflict, changing the edges according
to the possible repairs increased mean Dice from 52.12% to 84.17%
at seed 42 and from 49.75% to 79.96% at seed 7. On position
conflicts, replacing nearest-neighbor retrieval with the trained
encoder increased mean Dice from 73.43% to 81.60% and from 71.19%
to 80.00%. These are comparisons on the affected subsets, which can
differ across seeds.

The replacement rule still reduced Dice on two and four images.
Most of those losses were small, but at seed 7 the model classified
image 103 as a size conflict and Dice fell from 68.1% to 19.2%.
We tested one further check. Before allowing a size conflict to
override the position decision, require the difference between
observed size and the size predicted from color to exceed the largest
difference between paired end sizes in normal training. We retain
the earlier pixels for position conflicts.

### Confirmed size changes and remaining errors

The additional check brought image 103 to 77.54% Dice at seed 7.
Both seeds recovered all nine previously shared misses.

| Logical connector metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled Dice | 91.37% | 91.23% |
| Mean per logical image | 78.85% | 75.38% |
| Images with overlap | 107/108 | 106/108 |
| Pooled Dice excluding whole-frame cases | 76.35% | 75.83% |
| Mean Dice excluding whole-frame cases | 75.70% | 71.71% |
| Images improved / worsened vs previous scan | 44 / 1 | 45 / 0 |
| Normal photos with alarms | 1/119 | 1/119 |
| Structural photos with logical alarms | 20/85 | 16/85 |

One seed-42 image fell from 81.49% to 80.60%. The remaining zero
overlaps were 007 at seed 42 and 001 and 010 at seed 7. All three
involve small interruptions or offsets. At seed 7 the previous
scan had no normal alarms. Structural photos with logical alarms
increased by two per seed. The new checks improve the isolated
logical scan but do not establish structural or combined performance.
The size confirmation rule and several other design decisions were
motivated by development test results.

For the new branch, we checked the five products at both seeds using
cached landmark detections. For connectors, full refits from source
photos reproduced the previous scan counts. A separate replay
using cached landmark detections encoded and decoded each mask as
a PNG in memory. All hit counts and areas matched across the 312
images per seed. Where the pair branch was unavailable the archive
retains the preceding results, including abstention for screw bags.

The `confirmed` column in the assembled archive gives the final
logical mask counts. The earlier `routed` and `surface` columns
still describe the preceding interruption study. The surface column
has not been recalibrated against the new predictions.

```bash
python -m normal_parts.span_links_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > links.json
python -m normal_parts.linked_scan_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > predictions.json
python -m normal_parts.span_links_results predictions.json links.json
python -m normal_parts.span_links_results predictions.json links.json --exclude-full
python -m unittest tests.test_span_links tests.test_linked_scan tests.test_material_span
```

## Finding gaps in noisy material profiles

A single stray pixel in an otherwise empty cross-section can move the measured
center far from the material. In one connector photo the center jumped 135
pixels between adjacent samples. Typical material thickness was 10 pixels.
The previous simulation removed every pixel in a gap while leaving its center
trace unchanged. A real gap with stray pixels could look like a displacement.

The new experiment interpolates the center wherever less than half the
typical thickness remains. A convolutional network predicts gaps and offsets
separately. Training adds sparse residual material to simulated gaps, shifts
or overlaps the ends of normal profiles and includes temporary excursions
as negative examples. Each output must exceed both zero and its maximum
on normal validation images. Adjacent positive scores extend a detection.
Gaps also require evidence of exposed background. The half-width rule and
the simulation choices are hand-designed. The experiment changes several
things together, so it cannot isolate the contribution of interpolation.

The table compares the previous logical mask (`confirmed`) with its union
with these predictions (`profile`). Pooled Dice includes false positives on
119 normal images. The mean gives each of the 108 logical defects equal weight.

| Seed | Mask | Pooled Dice | Mean Dice | Defects with overlap | Normal alarms | Logical alarms on 85 structural cases |
|---|---|---:|---:|---:|---:|---:|
| 42 | Previous | 91.37% | 78.85% | 107 | 1 | 20 |
| 42 | With profile | 91.37% | 79.16% | 107 | 1 | 23 |
| 7 | Previous | 91.23% | 75.38% | 106 | 1 | 16 |
| 7 | With profile | 91.26% | 78.75% | 108 | 1 | 17 |

At seed 42, eight logical masks improved and two worsened. Image 007 still
had no overlap. At seed 7, ten improved and one worsened, with both misses
recovered. Excluding 14 whole-frame annotations, pooled Dice reached only
76.35% and 75.90%. The additional logical alarms on structural images make
this an experimental option. These counts do not measure structural Dice.

Both connector runs started from the original photos. A second fit using
cached landmarks and a PNG round trip reproduced every hit and area count
on all 312 images per seed. The other categories retain their earlier
counts because none fitted the required span model. The screw-bag scan
still abstains. These are retrospective results separate from the
five-product benchmark.

To reproduce the connector fits and compare the archived counts, run

```bash
python -m normal_parts.linked_scan_check "$CONNECTORS" > connectors.json
python -m unittest tests.test_span_profile tests.test_linked_scan
```

The [per-image archive](normal_parts_linked_scan_results.json) retains both
columns. The next sizeable source of error is the estimated area of a missing
attachment. On logical images 035–046 the previous masks included 141,990
extra pixels at seed 42 and 137,801 at seed 7. A single typical footprint
cannot represent all the sizes and positions possible in these images.

## Predicting the missing attachment from the visible one

The earlier scan found all 12 missing attachments, yet its masks included
over 137,000 extra pixels at each seed. A typical footprint cannot follow
changes in the length of the connection, the size of the surviving part
or the point where the wire enters it.

For each normal pair we measured the transverse extent of each attachment
and the displacement of the connecting material from its center. A small
network sees one end and predicts those two measurements at the other
end. We train in both directions. The network must beat a constant
prediction on both measurements on normal validation images.

| Seed | Validation mean squared error in pixels squared | Size | Displacement |
|---|---|---:|---:|
| 42 | Constant | 1,406.29 | 815.34 |
| 42 | Shuffled pairs | 1,538.04 | 751.99 |
| 42 | Real pairs | 1.06 | 27.93 |
| 7 | Constant | 1,404.16 | 807.18 |
| 7 | Shuffled pairs | 1,268.89 | 831.52 |
| 7 | Real pairs | 1.15 | 26.53 |

At inference the scan follows material along the learned pair direction.
It places a rectangle at the free end, shifting it sideways by the predicted
displacement. The longitudinal extent comes from the median normal intensity
profile. The rectangle, the tip search and the assumption that the tip
marks the longitudinal center remain hand-designed.

### Missing attachment controls

These pooled logical Dice scores cover connector images 035–046. This slice
was identified during error analysis and plays no role in inference.

| Mask | Seed 42 | Seed 7 |
|---|---:|---:|
| Earlier scan (`profile`) | 54.37% | 52.08% |
| Free end with constant measurements (`tip`) | 65.13% | 67.29% |
| Free end with shuffled training pairs (`permuted`) | 65.90% | 67.51% |
| Free end with learned partner (`vacant`) | 79.81% | 79.84% |

At seed 42 the excess fell from 141,990 to 22,945 pixels and all 12
individual Dice scores improved. At seed 7 the excess fell from 137,801
to 24,205 pixels. Ten improved and two worsened. Using the same free end
and shuffling the partners removes much of the gain. This supports a
contribution from the learned relationship.

The unguarded prediction (`partner`) also replaced masks on damaged parts
that were still present. On structural image 056 at seed 42 this dropped
overlap from 10,566 pixels to 3,171. The final variant (`vacant`) requires
a preexisting alarm, one visible part and a second detection no stronger
than the strongest spare detection in normal training and validation.
It restored the earlier masks on 056 at seed 42 and 057 and 061 at seed 7.
All normal and structural image counts stayed unchanged from `profile`.
The guard was motivated by test failures.

### All connector logical defects

| Seed | Pooled Dice before → after | Mean per defect before → after | Overlap | Pooled excluding 14 whole frames | Mean excluding whole frames |
|---|---:|---:|---:|---:|---:|
| 42 | 91.37% → 92.64% | 79.16% → 81.90% | 107/108 | 79.36% | 79.20% |
| 7 | 91.26% → 92.57% | 78.75% → 81.42% | 108/108 | 79.11% | 78.65% |

Pooled scores include predictions on 119 normal images, one of which
triggered an alarm at each seed. The scan still raised logical alarms on
23 and 17 structural images respectively. This experiment does not
evaluate combined or structural Dice. Excluding whole frames leaves both
logical measures below 80%. The rows are retrospective development results.

We refit both seeds from connector photos. A second fit with cached landmarks
and an in-memory PNG round trip matched every area and intersection count
on all 312 images per seed. The [archive](normal_parts_linked_scan_results.json)
preserves prior counts for the four products without this branch. Their
models were not refit here. To reproduce the connector runs and controls
using the prepared directory named `splicing_connectors`, run

```bash
python -m normal_parts.linked_scan_check "$CONNECTORS" > connectors.json
python -m normal_parts.span_completion_results connectors.json
python -m unittest tests.test_span_completion tests.test_span_profile tests.test_linked_scan
```

## Learning where a missing connection could run

On 12 missing-wire photos the earlier scan missed 147,385 annotated
pixels at seed 42 and 144,467 at seed 7. It selected a small set of normal
examples with similar attachment sizes and kept frequently occupied
pixels. This left holes between possible paths. The position-error group
also had many missed pixels, but it comprised 25 photos and the correct
path depends on which end was misplaced. Missing connections offered a
larger error per image and a simpler test of the underlying cause.

We estimate the center and transverse size of each visible end from
the learned material mask. A network sees the two sizes and predicts
the 1st and 99th percentiles of normal centerline displacement from the
line joining those centers. We extend the interval by half the learned
material thickness on either side. The two quantiles, the use of a
continuous interval and the decision to use this estimate only when
the median interior width is zero are engineering choices.

### Controls on missing connections

Pooled logical Dice on connector images 021–032 follows. The subset is
used for reporting only. Both attachment locations are observed at inference.

| Method | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous selection of normal paths (`vacant`) | 71.36% | 70.03% |
| Straight interpolation of attachment boundaries (`straight`) | 90.46% | 90.29% |
| Network trained on shuffled size and path pairs (`unpaired`) | 78.48% | 80.50% |
| Network trained on paired observations (`range`) | 91.37% | 90.92% |

A continuous region based on the observed supports accounts for most
of the improvement. Learning the limits adds 0.91 and 0.63 percentage
points over straight interpolation. Shuffling breaks the association
between size and allowable paths. All 12 individual scores improved
relative to the previous selection at each seed. The new masks missed
48,583 and 52,489 pixels, respectively.

### Checking whether material is still visible

Three structural images (068, 070 and 072) have a visible connection
that the color model treats as absent. We train a convolutional network
on locally standardized grayscale patches from normal photos using the
color model's normal material masks as training labels. At inference
we count predicted material pixels in the central section. If the count
reaches the minimum on normal validation images, the scan withdraws the
missing-connection alarm and records the texture mask separately.

The minimum counts were 585 and 778. Across the 12 missing connections
the highest counts were 48 and 28. Across the three structural examples
the lowest counts were 867 and 1,084. The resulting `recolored` masks
scored 67.06–74.47% Dice at seed 42 and 76.31–84.21% at seed 7.
These three examples cannot establish structural performance across
the category. The texture check removed three logical alarms at each
seed and did not change logical Dice.

### Connector results including normal false positives

| Seed | Method | Pooled logical Dice | Mean per logical defect | Pooled without whole frames | Mean without whole frames |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 92.64% | 81.90% | 79.36% | 79.20% |
| 42 | With texture check (`path`) | 94.04% | 84.06% | 83.55% | 81.69% |
| 7 | Previous | 92.57% | 81.42% | 79.11% | 78.65% |
| 7 | With texture check (`path`) | 94.09% | 83.70% | 83.55% | 81.28% |

Both variants include one false alarm on 119 normal images at each seed.
The full calculation covers 108 logical defects. Removing the 14 whole-frame
annotations leaves 94. At seed 42 image 007 still had no overlap. Seed 7
had overlap on all 108. The new scan still raises logical alarms on 20
and 14 of the 85 structural images. No combined score was calculated here.

Fresh connector fits from original photos and separate fits using cached
landmarks matched after a PNG round trip for all mask intersection and
area counts on 312 images per seed. The [archive](normal_parts_linked_scan_results.json)
retains earlier counts on the four products without this branch. Those
products were not refit. The diagnoses used benchmark failures, so these
are retrospective results. To reproduce the fits and comparisons, run

```bash
python -m normal_parts.linked_scan_check "$CONNECTORS" > connectors.json
python -m normal_parts.span_range_results connectors.json
python -m unittest tests.test_span_range tests.test_span_completion tests.test_linked_scan
```

## Learning to check a shortage of moving parts

The spatial scan returned no prediction on screw bags. Its two learned
landmarks generally follow screw heads, but normal heads can move across
the bag independently. The other products in the previous scan had a
fitted spatial model. The new `fit_scan` tries mobile counting when the
spatial fit declines. This experiment refits screw bags only. It tests a
way to learn evidence for a shortage without the earlier engineered
shaft-texture operator. It does not replace the five-product benchmark.

### Why checking the number of peaks was insufficient

A damaged screw can lose its bright head while the rest remains in the bag.
When a shortage is declared, most of the empty bag is a possible location.
Mistaking damaged material for an absent object produces a very large mask.
We tested two kinds of evidence using 360 training and 60 validation photos,
all normal.

1. A convolutional network predicts peaks from grayscale neighborhoods.
   Its targets are the unordered landmarks discovered in the training photos.
   We score the weakest expected peak in each of four quarter turns and
   average those scores. A score below the lowest normal validation average
   suggests a shortage.
2. A separate network learns to distinguish small patches near a landmark
   from patches far away within the movement area. The near samples exclude
   the center itself. This lets texture associated with the rest of the
   component contribute evidence when the landmark is weak. Of six output
   thresholds, the fit chooses the one with the lowest relative variation
   in positive area across validation photos, requiring nonzero area in
   each. Both seeds selected a logit threshold of 1.5.

The final prediction requires both low peak evidence and less associated
texture than in any normal validation image. The existing FreeSpace network
estimates the movement area and removes occupied material. It cannot
recover an exact position for a part that moves freely and is absent.

### What changed on the 341 test photos

The table counts images with overlap across 137 logical defects and
unwanted shortage alarms on 122 normal and 82 structurally defective bags.
Each pair of numbers gives seed 42 followed by seed 7.

| Method | Logical overlap | Normal alarms | Structural alarms | Pooled logical Dice |
|---|---:|---:|---:|---:|
| Original landmark strength | 12 / 13 | 1 / 1 | 4 / 7 | 37.84% / 39.93% |
| Single grayscale view | 7 / 13 | 0 / 0 | 3 / 5 | 24.19% / 37.55% |
| Four rotations | 12 / 12 | 0 / 0 | 5 / 4 | 38.46% / 38.07% |
| Rotations and fifth percentile | 12 / 12 | 0 / 0 | 1 / 2 | 38.46% / 38.07% |
| Rotations and minimum (`mobile`) | 12 / 11 | 0 / 0 | 0 / 0 | 38.46% / 35.47% |

The minimum removed 687,229 and 531,998 predicted pixels on structural
images compared with rotation alone. It missed logical image 085 at seed 7.
Changing to the fifth percentile recovered it but introduced 135,268 and
264,329 predicted pixels on damaged bags. We retained the minimum to limit
large false alarms. Logical Dice excludes structural images and therefore
does not reward this improvement.

Mean Dice across all logical defects was only **8.61% and 7.86%**. The
model currently checks one family for shortages. It does not yet explain
the other compact components, substitutions, length conflicts or surpluses.
The next priority is to discover further recurring populations and learn
which combinations should appear. The fallback decision, patch sampling
distances and calibration procedure are hand-designed. The comparison
is retrospective and uses benchmark feedback.

The [per-image archive](normal_parts_mobile_scan_results.json) contains
both thresholds and all three controls. Fresh fits and a separate replay
using cached landmarks and an in-memory PNG round trip matched on every
intersection and predicted area at both seeds. To repeat from a prepared
directory named `screw_bag`, run

```bash
python -m normal_parts.mobile_scan_check "$BAG" > mobile.json
python -m normal_parts.mobile_scan_check "$BAG" --replay > replay.json
cmp mobile.json replay.json
python -m normal_parts.mobile_scan_results mobile.json
python -m unittest tests.test_mobile_scan
```

## Learning the mix of freely moving parts from image patches

Counting one family of screw-bag landmarks left at least 125 of 137
logical defects without overlap. Some bags contain the right total
number of compact parts but the wrong combination. The previous
mobile experiment could not identify that violation.

The new branch uses the existing PatchSearch procedure on normal
photographs. It searches for repeated local patterns at different
scales and checks that their multiplicity is stable on other training
images. A convolutional network learns to locate the resulting centers.
Both runs found four instances. We align their grayscale patches to
a shared median template and standardize brightness and contrast within
each patch.

The type network receives the patches without any class labels,
component coordinates, or rank information. It averages predictions
from the original patch and a randomly transformed copy during training.
The objective rewards confident assignments and a diverse set of types
whose counts are stable across bags. We try as many types as detected
instances, then reduce the number until the model uses every class
and recovers the same inventory on at least 95% of both training
and validation photographs. Neither the names of the types nor the
number of instances of each type are supplied.

### Does the grouping predict normal bags?

Both seeds found two instances of each of two types. The model
recovered that inventory on 360 of 360 training photos and 59 of
60 validation photos. We permuted the predicted types among validation
bags 100 times while preserving their overall frequency.

| Seed | Original matches | Mean shuffled matches | Best shuffled matches |
|---|---:|---:|---:|
| 42 | 59 | 22.55 | 30 |
| 7 | 59 | 22.73 | 32 |

The result supports a repeatable relationship. Validation was used
to select the grouping, so this is a diagnostic control. The model
can still misclassify an unusual normal part.

### Where the model places its mask

A missing part has no uniquely identifiable position. If the weakest
expected center scores no higher than the strongest validation spare,
we use the free space estimate from the first mobile experiment.
Responses between the spare ceiling and the weakest validation center
are ambiguous. For a type conflict the classifier must be at least as
confident as its least confident training example. Each patch must
also be within the largest validation distance to its nearest normal
training patch. These tests reduce the risk of treating a damaged
component as an inventory change.

A surplus requires an extra peak as strong as a normal center. We
rotate and translate the learned median appearance of the overrepresented
type onto each candidate of that type. All such candidates can explain
the excess. The detector marks their estimated material.

### Recount across all 137 screw-bag logical defects

Each pair of values gives seed 42 followed by seed 7. Pooled Dice
includes predictions on 122 normal images. The final column counts
unwanted logical alarms on 82 structurally defective bags.

| Method | Pooled logical Dice | Mean per defect | Overlap | Normal alarms | Structural alarms |
|---|---:|---:|---:|---:|---:|
| First population only (`mobile`) | 38.46% / 35.47% | 8.61% / 7.86% | 12 / 11 | 0 / 0 | 0 / 0 |
| Both populations, total shortages (`count`) | 63.28% / 60.99% | 17.16% / 16.39% | 24 / 23 | 0 / 0 | 0 / 0 |
| Add type conflicts without patch checks (`unverified`) | 93.99% / 92.48% | 34.05% / 33.18% | 48 / 47 | 1 / 1 | 1 / 4 |
| Check confidence and familiarity (`inventory`) | 94.95% / 93.42% | 34.05% / 33.18% | 48 / 47 | 0 / 0 | 0 / 0 |
| Include surpluses (`extended`) | 95.22% / 93.69% | 41.49% / 40.63% | 59 / 58 | 0 / 0 | 0 / 0 |

Both seeds recovered 12 compact-part shortages, 24 substitutions and
11 compact-part surpluses. The earlier missing screw on image 085 at
seed 7 remains missed. The patch checks removed a false alarm on normal
bag 036 at both seeds. They also prevented 137,166 and 535,212 pixels
of inventory predictions on structurally defective bags.

**Large regions still dominate.** Excluding the 48 logical annotations
covering at least 100,000 pixels leaves 89 logical defects and all normal
images. Only 11 of those 89 had any overlap at either seed. Pooled Dice
fell to 20.97% and 20.94%, with mean per defect of 11.45% and 11.47%.
The remaining cases include conflicting lengths and extra elongated
parts. The size cutoff is a retrospective reporting choice. The scan
does not receive ground truth or image identifiers during inference.

Fresh fits from the photographs and separate fits using cached initial
landmarks reproduced every mask area and overlap on 341 images per seed
after PNG encoding and decoding. The [archive](normal_parts_mobile_scan_results.json)
preserves every previous mobile control and adds the new predictions.
The results describe a development benchmark. The choice of patch
search, confidence checks and localization rules still requires human
design. This experiment evaluates logical alarms only.

```bash
python -m normal_parts.mobile_scan_check "$BAG" > mobile.json
python -m normal_parts.mobile_scan_check "$BAG" --replay > replay.json
cmp mobile.json replay.json
python -m normal_parts.mobile_scan_results mobile.json
python -m unittest tests.test_moving_types tests.test_mobile_scan
```

## Learning alignment and length from mobile landmarks

The preceding inventory scan overlapped only 11 of 89 logical defects
with fewer than 100,000 annotated pixels. Among the misses, two individually
plausible parts could have incompatible lengths. A count of their heads
alone cannot reveal that conflict.

### Inferring which way a part extends

The earlier paired profile experiment favored bright textured strips
with darker surroundings. Here the network starts with the same two
landmarks as the mobile count model. Around each one we sample 120
orientations at three-degree intervals. We subtract the average across
angles to remove the appearance shared by every direction.

Starting with one sampled patch, we find the best matching angle at each
training landmark, average the resulting patches and repeat ten times.
We try 16 initializations on a subset of training images. The strongest
mean pattern initializes a final fit on all training images. This step
uses template matching. It learns the reference appearance without
requiring an example of a correctly oriented part.

CountNet groups the resulting intensity profiles by stable multiplicity
in normal bags. To find the region where the two classes differ, we
compare their median images, average the absolute difference along each
axis and use Otsu thresholding to select a contiguous interval. The
existing neural extent estimator learns which samples along the part
belong to it. Its provisional endpoint labels come from the boundaries
of the difference region.

### Why the first calibration failed

Some normal samples aligned to a neighbor or to the wrong end. Using
the 95th percentile of the absolute validation residual as the tolerance
gave 21 and 17 sample positions at seeds 42 and 7. Both made the two
length ranges overlap and the detector declined to fit. The revised
tolerance uses the larger of three times the median absolute residual
and one quarter of the separation, rounded to integer samples. It was
six samples at each seed. These multipliers are engineering choices.

The compatibility model learns to predict each length class from the
other using the original pairings. For the control, all possible ordered
pairs of validation component labels are equally likely, with replacement.

| Seed | Typical endpoints in sample coordinates | Accepted training pairs | Accepted validation pairs | Random pairing agreement |
|---|---|---:|---:|---:|
| 42 | 54 and 80 | 351/360 | 57/60 | 49.99% |
| 7 | 55 and 80 | 348/360 | 58/60 | 49.94% |

These are endpoint indices in a sampled strip. The agreement figures
measure class compatibility. They do not measure error in the actual
tip location. If the inventory scan already produces a mask we preserve
it. Otherwise we estimate the extent of both parts. When both have
the same normal length either part could be incorrect, so both possible
corrections are marked. An unusually short part can instead be extended
according to its partner. These mask decisions and the sampling grid
are inherited from the earlier paired extent model.

### Recounting length and compatibility errors

Each pair of numbers gives seed 42 followed by seed 7. Pooled Dice
includes normal false positives. Mean Dice is averaged over 137 logical
defects. The smaller subset retains 89 logical defects with fewer than
100,000 annotated pixels, plus normal images for the pooled measure.

| Method | Pooled logical Dice | Mean per defect | Smaller subset pooled | Smaller defects with overlap |
|---|---:|---:|---:|---:|
| Previous inventory (`extended`) | 95.22% / 93.69% | 41.49% / 40.63% | 20.97% / 20.94% | 11 / 11 |
| Only allow repairs with an unusually short part (`individual`) | 95.42% / 93.90% | 51.64% / 51.15% | 34.89% / 35.31% | 29 / 30 |
| Also allow incompatible pairs (`supported`) | 95.96% / 94.45% | 75.35% / 73.92% | 61.63% / 60.90% | 72 / 70 |
| Initial axis without correction (`raw_axis`) | 95.81% / 94.30% | 72.70% / 71.18% | 57.70% / 56.91% | 73 / 71 |
| Corrected axis (`length`) | 95.98% / 94.48% | 75.95% / 74.53% | 62.54% / 61.84% | 73 / 71 |

The first two repair controls require both orientation scores to reach
the minimum on validation images. Their difference measures the effect
of allowing repairs when neither part is unusually short. Both controls
use the partner to decide the extent of an accepted repair. The final
two rows omit that confidence condition. They isolate the effect of
fitting the centerline to the visible material before extrapolating it.

The final scan overlapped 121 and 119 logical defects. It also raised
logical alarms on 0 and 2 of 122 normal images, and 6 and 7 of 82
structural images. The preceding inventory scan had no such alarms.
Only 14 of 24 surplus cases had any overlap at either seed. A detector
that always examines the strongest two candidates can miss an extra
part, or highlight the wrong part of it.

The [updated archive](normal_parts_mobile_scan_results.json) retains
all prior counts. We compared fresh fits with separate fits using cached
initial landmarks. The latter encoded and decoded every mask as a PNG
in memory. All hit counts and areas matched across 341 test images per
seed. This was a retrospective screw-bag experiment. We have not
evaluated structural or combined Dice for this branch.

```bash
python -m normal_parts.mobile_scan_check "$BAG" > lengths.json
python -m normal_parts.mobile_scan_results lengths.json
python -m unittest tests.test_moving_length tests.test_moving_types tests.test_mobile_scan
```

## Checking for a third moving part

The length scan explained many incompatible pairs. It still examined only
two landmarks, even when both were valid and the bag held an extra part.
Among 24 surplus bags it overlapped only 14 annotations at either seed.
Several overlaps were tiny. In the first pilot, a classifier applied to
the local appearance of three heads detected ten of twelve extra screws
per seed but also accepted damaged parts. In a second pilot, orienting
each part using the area near the head sometimes followed a neighboring
shaft.

The updated scan averages the four center maps in the original frame
before taking peaks. It keeps a third peak only when its score exceeds
the highest spare score on normal validation images. Earlier successful
inventory masks retain priority. The score alone cannot trigger a new
mask.

1. For each learned length, the fit stores the median aligned grayscale
   view and an estimated silhouette. It also records typical counts from
   the length assignments on normal training photos.
2. Each of the three candidate positions gets 120 views at three-degree
   intervals. The scan retains the twelve strongest whole-part matches
   and the best local direction from the earlier model.
3. The neural extent estimator measures each retained view. The scan
   rejects implausible lengths, then ranks the remaining directions by
   similarity to the template for the measured length. Every proposed
   part must have a plausible view.
4. The predicted inventory must contain one surplus instance and no
   shortage. After adjusting each axis to the observed centerline, the
   scan checks that all three projected silhouettes occupy distinct
   pixels. If they do, it marks all instances of the overrepresented
   class, allowing one cell of localization uncertainty at the edge.
   If a check fails, the earlier length mask remains in effect.

The method assumes two length classes and at most one extra part.
The angular grid, shortlist size, overlap rule and boundary allowance
are design choices. The training algorithm does not receive screw names,
length labels or defect annotations. The pilots used test failures to
choose which limitations to investigate.

Each pair gives seed 42 followed by seed 7. Pooled logical Dice includes
false positives on 122 normal bags. Mean Dice gives each of the 137
logical defects equal weight. The last column counts logical alarms on
82 structurally defective bags, which are scored separately.

| Method | Pooled Dice (%) | Mean Dice (%) | Logical images with overlap | Normal alarms | Alarms on structural images |
|---|---:|---:|---:|---:|---:|
| Earlier length scan | 95.98 / 94.48 | 75.95 / 74.53 | 121 / 119 | 0 / 2 | 6 / 7 |
| Single direction | 96.47 / 94.98 | 81.58 / 80.13 | 128 / 125 | 0 / 2 | 6 / 7 |
| Ranked directions, overlap allowed | 96.60 / 95.12 | 83.48 / 82.09 | 130 / 128 | 0 / 2 | 6 / 9 |
| Ranked directions, distinct silhouettes | 96.60 / 95.12 | 83.48 / 82.09 | 130 / 128 | 0 / 2 | 6 / 8 |

At both seeds the final scan improved all twelve extra-screw masks,
recovered nine previously missed logical defects and reduced no
individual logical Dice scores. Across the 24 surplus bags, overlap
rose from 14 to 23, with image 048 still missed. Mean Dice on those
bags rose from 44.19 / 44.16% to 87.15 / 87.35%.

Excluding the 48 logical masks of at least 100,000 pixels for reporting
only, pooled Dice rose from 62.54 / 61.84% to 82.69 / 81.98%.
Mean Dice on the remaining 89 defects reached 76.08 / 75.26%.
Requiring distinct silhouettes reduced predicted pixels on structural
images from 9,559 / 26,600 to 8,019 / 20,202. At seed 7 a new false
alarm on structural image 003 covered 8,699 pixels and missed the
entire damaged area. This experiment evaluates logical localization
only. Structural and combined Dice for this change remain unknown.

A fresh fit and a separate run using cached starting landmarks with
a PNG round trip agreed on the pixel counts for all 341 images per
seed. The [archive](normal_parts_mobile_scan_results.json) retains
the individual counts. To compare direct and PNG counts from fresh
fits, set `BAG` to the screw_bag dataset directory and run the following.

```bash
python -m normal_parts.mobile_scan_check "$BAG" > mobile.json
python -m normal_parts.mobile_scan_check "$BAG" --replay > replay.json
cmp mobile.json replay.json
python -m normal_parts.mobile_scan_results mobile.json
python -m unittest tests.test_moving_surplus tests.test_moving_length tests.test_moving_types tests.test_mobile_scan
```

## Learning where patches belong

The landmark scan found three pieces of fruit in a breakfast box. It
overlapped only 11 of 83 logical defects at either seed. The cereal and
nut mixture can disappear while all three pieces of fruit remain in
place. A second problem occurs when only one ingredient of a mixture
disappears. The remaining patches may still look right for that region.

### Training from normal photographs

[PatchOrigin](normal_parts/patch_origin.py) trains a small neural network
to guess which cell of an eight-by-eight grid supplied a patch. Its
inputs are color and local contrast at several scales. The coordinates
provide training labels and are absent from the network inputs. We use
every fourth training photograph for this step. At each position we
average the predicted distributions over a subset of those photographs.
Clustering their square roots gives four regions of similar appearance.
Four is a design choice. On breakfast boxes these regions corresponded
to fruit, cereal, the nut and banana mixture, and the surrounding tray.

We assign each patch to the region whose normalized cluster center has
the greatest dot product with its square-root probability vector.
For each normal validation image we measure the fraction of correct
assignments in the least predictable region. The mean must exceed 90%
to activate the new checks. Across the five products only breakfast
boxes passed at both seeds. The other products keep their earlier
predictions. The program skips their test images in this comparison.

* **Location.** If the fraction of matching patches in a region falls
  below its validation minimum minus three standard deviations, mark
  the patches assigned elsewhere.
* **Mixture.** Learn twelve color clusters per region. Average each
  cluster's membership over nine-by-nine neighborhoods on a grid with
  four-pixel spacing. Sum the squared averages. A score below half
  the smallest normal training or validation score, after adding 0.1
  to both, suggests a missing ingredient. This check applies where
  the location check still accepts the region.
* **Variation.** The unrestricted mixture check flagged many normal
  cereal regions. Excluding a strip along each boundary in a pilot
  left most of these alarms. Instead, compare color variance between
  photographs with the mean squared change from smoothing at two
  scales. Only regions where the former exceeds twice the latter
  can produce a whole-region mixture alarm. A prior vacancy mask
  inside the region also takes precedence.
* **Inventory.** When all landmarks fall in one variable region on
  at least 95% of the training images, use the existing CountNet on
  appearance measurements around the detected centers. The learned
  counts must agree on at least 95% of training and validation images
  separately. Both fits found two types with counts of one and two.
  Only a complete set of visible peaks can trigger an exchange alarm.
  Project the typical learned footprint onto the surplus instances,
  or mark the region if every instance belongs to a surplus class.
  An accepted exchange replaces the mixture decision and retains
  prior and location alarms.

### Breakfast-box results

Numbers are seed 42 / seed 7. Pooled Dice includes false positives
on 102 normal images. The mean gives each of 83 logical defects equal
weight. The last column counts logical alarms on 90 structural images.
The confidence margin is the smallest gap between the top two class
scores across the detected instances. The strict check uses the tenth
percentile of normal training margins. The intermediate check uses
half that value.

| Method | Pooled Dice (%) | Mean Dice (%) | Defects with overlap | Normal alarms | Alarms on structural images |
|---|---:|---:|---:|---:|---:|
| Earlier spatial scan | 15.07 / 15.45 | 8.43 / 8.57 | 11 / 11 | 2 / 1 | 2 / 1 |
| Add patch location | 63.86 / 64.32 | 43.49 / 43.92 | 47 / 47 | 2 / 1 | 20 / 18 |
| Unrestricted mixture | 63.92 / 62.88 | 64.99 / 63.61 | 70 / 70 | 18 / 13 | 30 / 26 |
| Restrict mixture by variation and prior | 77.86 / 78.49 | 68.90 / 69.54 | 70 / 70 | 2 / 1 | 22 / 21 |
| Add inventory, no margin | 83.92 / 84.60 | 78.08 / 78.69 | 80 / 80 | 3 / 2 | 24 / 23 |
| Strict margin | 84.33 / 84.54 | 77.29 / 76.97 | 78 / 77 | 2 / 1 | 22 / 21 |
| Intermediate margin | 85.29 / 85.64 | 78.42 / 79.08 | 79 / 79 | 2 / 2 | 22 / 22 |

The intermediate margin produced the highest pooled and mean Dice of
these alternatives. At both seeds it missed the absent ingredient in
006 and spills in 044–046. The full pipeline still needs a way to
distinguish misplaced ingredients from physical damage. These results
do not establish structural or combined Dice for this experiment.

The [per-image archive](normal_parts_patch_origin_results.json) compares
fresh fits against the earlier scan. An independent refit with cached
initial landmarks and in-memory PNG encoding and decoding agreed on
all mask counts across 275 breakfast-box images per seed. The other
four products were checked for activation using their normal splits.
Thresholds, cluster counts, features and fusion rules remain engineered.
Test failures informed the design and margin comparison. Results are
retrospective and do not establish blind transfer.

```bash
python -m normal_parts.patch_origin_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > origins.json
python -m normal_parts.patch_origin_results origins.json
python -m normal_parts.patch_origin_check "$BOX" --replay > replay-box.json
python -m unittest tests.test_patch_origin tests.test_linked_scan
```

## Finding small spills around visible components

Three of the four remaining logical misses showed small amounts of
cereal among the fruit. The landmark inventory was complete. Even
the largest unusual patch could occupy too little of a region to
change its overall composition.

[RegionTransfer](normal_parts/region_transfer.py) trains a binary
classifier on normal patches. One class comes from the region that
contains the inventory. The other comes from outside it, excluding a
narrow band around its edge. We sample the two classes equally. Each
patch contains color and three measures of local contrast. A second
model stores the mean and standard deviation of fine texture at each
position in the inventory region.

We compared three ways to trigger the same localized mask.

1. Average the probability of coming from outside over eleven cells
   in each direction.
2. Average the positive standardized texture deviation over a
   seven-by-seven window.
3. Multiply the probability and deviation before averaging over the
   smaller window.

Each maximum must exceed its own largest normal validation value to
cast a vote. The candidate mask covers locations where the outside
probability averaged over seven-by-seven cells exceeds one half.
All expected centers must be visible and the candidate area must be
smaller than the region area divided by the expected object count.

At seed 42 the product of the two signals recovered all three missed
spills but replaced correct masks on 020, 024 and 068. The final rule
requires at least two votes and keeps any prediction that covers the
entire inventory region. These votes use related inputs and are not
independent evidence. The window sizes, thresholds and voting rule
were chosen during development.

| Trigger | Pooled Dice (%) | Mean Dice (%) | Overlap out of 83 | Normal alarms out of 102 | Alarms on 90 structural images |
|---|---:|---:|---:|---:|---:|
| Previous inventory | 85.29 / 85.64 | 78.42 / 79.08 | 79 / 79 | 2 / 2 | 22 / 22 |
| Outside probability | 85.23 / 86.12 | 79.27 / 81.19 | 80 / 81 | 2 / 2 | 24 / 24 |
| Contrast | 85.16 / 85.56 | 79.35 / 80.29 | 81 / 81 | 2 / 2 | 31 / 30 |
| Product | 84.45 / 85.80 | 77.85 / 79.80 | 80 / 80 | 4 / 3 | 32 / 32 |
| Two votes and complete-region safeguard | 86.28 / 86.70 | 81.16 / 82.04 | 82 / 82 | 2 / 2 | 28 / 28 |

At seeds 42 and 7 the final rule improved images 044–047 with no other
logical changes. Only 006 still had zero overlap. There were six more
logical alarms on damaged boxes per seed. The new results concern
logical localization alone. They cannot establish that the additional
alarms would improve a combined detector.

The [same archive](normal_parts_patch_origin_results.json) retains all
three alternatives and the final decision. The individual controls
agreed between fresh landmark fits and cached-landmark PNG recounts.
Two refits with cached landmarks verified the final decision by direct
counts and a separate PNG round trip across all 275 images per seed.
Use the patch-origin commands above and run
`python -m unittest tests.test_region_transfer` to check the voting rule.

## Checking both sides of a single learned relationship

The experimental spatial scan missed many mismatched bottles. The
full label crop includes some liquid. Even after removing color and
average brightness, a classifier can use the edges of the crop to infer
the surrounding context. This is the shortcut observed in the earlier
[window experiment](#a-shortcut-exposed-by-real-incompatible-combinations).
A second problem is that a missing or displaced label can also disagree
with its surroundings. Treating every disagreement as a mismatch can
mark the entire liquid when only a small component is wrong.

[PartialContext](normal_parts/partial_context.py) applies when the
paired network finds exactly one predictive component among several.
Across all five products only bottles met that condition at either seed.
We group the outside histograms and use the earlier StableView
classifier with its normal validation shift test. It selected 16 and 8
cells at seeds 42 and 7 respectively. We then check each view separately.

* Compare the normalized grayscale crop with its nearest training
  example. The cutoff is the larger of the worst validation distance
  and the worst leave-one-out training distance.
* Compare the outside histogram with its nearest normal training
  example. Use the largest normal validation distance as the cutoff.

If the two predicted types disagree and both views pass, replace the
earlier prediction with the learned context pixel mask and the changing
part of the local template. Otherwise keep the previous prediction.
The local mask is the intersection of common material and between-class
variation from normal registered crops. It adds little on its own.

| Replacement criterion | Pooled logical Dice (%) | Mean per defect (%) | Overlap out of 142 | Improved / worse at seed 42 | Improved / worse at seed 7 |
|---|---:|---:|---:|---:|---:|
| Previous spatial scan | 60.35 / 62.66 | 47.40 / 48.06 | 102 / 102 | 0 / 0 | 0 / 0 |
| Every disagreement | 61.95 / 63.00 | 50.21 / 49.01 | 117 / 114 | 32 / 31 | 28 / 31 |
| Context support only | 67.28 / 66.86 | 54.44 / 52.23 | 117 / 114 | 28 / 11 | 24 / 20 |
| Patch support only | 72.53 / 74.12 | 55.40 / 56.15 | 111 / 112 | 26 / 2 | 26 / 1 |
| Both checks, context pixels only | 72.88 / 74.17 | 56.06 / 56.45 | 111 / 112 | 22 / 0 | 22 / 0 |
| Both checks, context and local pixels | 72.91 / 74.20 | 56.06 / 56.45 | 111 / 112 | 22 / 0 | 22 / 0 |

All 22 changes with both checks were on incompatible combinations.
Logical alarms stayed at 5 / 1 on 94 clean images and 12 / 13 on 94
structural images. Both seeds remain below 80% pooled logical Dice.
The two-seed [archive](normal_parts_partial_context_results.json)
records alternative masks as overlap and predicted pixel counts.
The recount uses the earlier spatial scan when no replacement exists.
Fresh landmark fits and a separate PNG recount using cached landmarks
agreed on all 330 bottle images per seed. The other four products were
checked for eligible links using cached landmarks. The benchmark has
informed development and the results remain retrospective.

```bash
python -m normal_parts.partial_context_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > partial.json
python -m normal_parts.partial_context_results partial.json
python -m unittest tests.test_partial_context
```

## Locating a pattern inside a visible component

A displaced fruit icon can make a centered classifier predict the
wrong type even when the icon itself matches the liquid. A missing
icon and an absent label also need different masks. We tested whether
the normal context classes could supply visual templates for the small
pattern inside the landmark.

[InnerPattern](normal_parts/inner_pattern.py) averages registered
training crops by their outside class. The central half of each mean
crop supplies a grayscale template. A smaller quarter-width template
often matched the label border in normal images. We estimate the
printing surface from opposing edges of each template and threshold
the residual with Otsu's method to estimate the pattern shape.

Each template slides over the whole detected patch. The best
normalized correlation must recover the outside class for every
training and validation image before the model is used. We record
the greatest normal offset, weakest match and lowest local brightness
variation. The offset limits were 6.40 and 5.83 pixels. At inference
we require a familiar outside histogram and check three cases.

* For a confirmed context disagreement, mark the observed pattern
  and the learned context pixels.
* When local variation falls below half the smallest normal value,
  mark where the expected pattern should be.
* If the best match has the expected type, exceeds 90% of the
  weakest normal correlation and lies beyond the normal offset,
  mark both the expected and observed positions.

At seed 7 this last set of checks initially replaced eight correct
large masks with small ones. The centers were unreliable because the
labels themselves were missing. We now require all expected peaks
to exceed the midpoint between the weakest expected peak and the
strongest spare peak on normal training and validation images.

| Version | Logical Dice (%) | Mean per defect (%) | Overlap out of 142 | Regressions vs spatial scan |
|---|---:|---:|---:|---:|
| Both view checks | 72.91 / 74.20 | 56.06 / 56.45 | 111 / 112 | 0 / 0 |
| Pattern on mismatches only | 73.20 / 74.48 | 56.20 / 56.59 | 111 / 112 | 0 / 0 |
| Add missing and observed displaced patterns | 74.37 / 73.84 | 61.98 / 58.55 | 121 / 121 | 0 / 8 |
| Also mark the expected position | 74.44 / 73.91 | 63.20 / 59.75 | 121 / 121 | 0 / 8 |
| Require visible parent components | 74.44 / 76.00 | 63.20 / 63.64 | 121 / 121 | 0 / 0 |

The final version improved 37 logical images relative to the spatial
scan at each seed, including all 15 displaced or missing icons. It
kept the same normal alarm counts and raised one extra logical alarm
on structural image 090 per seed. The two refits and pixel recounts
described above also cover these alternatives. The same commands
reproduce them. Template size, surface interpolation and decision
rules are engineered, and test feedback informed their selection.

## Learning a material boundary from normal variant differences

The context coverage check missed small changes in liquid level.
Most of the expected liquid was still present. A short strip of
unexpected material can be easier to detect along a line through
the product than by counting material across the whole photograph.

[ContextBoundary](normal_parts/context_boundary.py) uses the image
axis along which the learned centers are most spread out. The
profile averages colors in a strip centered across those landmarks.
For each outside appearance class we compute a mean training profile.
We look for the largest change in between-class color variation away
from known landmarks. Both seeds selected position 159 on the
640-pixel axis. Neither a bottle orientation nor a fill coordinate
was supplied. The method assumes an axis-aligned transition.

The average colors on either side provide a direction in color space
for each variant. Project each sample onto this direction and find
the cut with the least total disagreement. At seeds 42 and 7 the
median normal cuts were 156 and 155. The full range of normal cuts
was 16 pixels at each seed. We require displacement greater than
that range and reject cuts at the search limits. At least one normal
example of each variant is required, as are visible parent components.

A strip between the expected and observed positions has two possible
widths. The fixed version uses the median silhouette width at the
expected boundary. The adaptive version uses the median at each
position. We reject the replacement when the outside histogram
is more than twice the worst normal validation distance from the
training set. That allowance and the search window are design choices.

| Alternative | Pooled logical Dice (%) | Mean per logical defect (%) | Overlap out of 142 | Logical alarms on structural images |
|---|---:|---:|---:|---:|
| Visible parent check | 74.44 / 76.00 | 63.20 / 63.64 | 121 / 121 | 13 / 14 |
| Adaptive width without histogram check | 74.47 / 75.59 | 75.11 / 74.57 | 141 / 140 | 30 / 29 |
| Fixed width with histogram check | 76.83 / 78.12 | 77.16 / 76.78 | 141 / 140 | 23 / 24 |
| Adaptive width with histogram check | 76.84 / 78.13 | 77.14 / 76.77 | 141 / 140 | 23 / 24 |

The two width choices performed similarly. The histogram check
prevented ten logical regressions per seed relative to the original
spatial scan. The adaptive version improved 24 additional logical
images at each seed and kept normal alarms unchanged. Ten additional
structural images triggered logical alarms at each seed. That cost
requires attention before combining the logical and structural scans.
The same partial-context commands and archive cover all four versions.
The fresh and PNG counts agreed for both seeds.

## Recognizing labels independently of location

An exchanged pair can occupy two plausible positions. Checking the
strongest identity conflict alone left much of the second label
unmarked. We also observed entire labels missing and intact labels
outside their usual range of movement. These cases are different from
a small pattern moving within a visible label.

[RoleExchange](normal_parts/role_exchange.py) learns from registered
normal images. We assign detected patches to the nearest learned
centers with a one-to-one assignment. Those assignments provide
training labels for a neural network that receives centered grayscale
patches without coordinates. It must reproduce all assignments on
normal validation images. An exchange requires every peak to be
visible and every expected class to appear once, with at least one
class in the wrong position.

To estimate each component's size, average the aligned grayscale
crops within each outside appearance class and take the pixelwise
minimum across classes. This suppresses the bright surroundings in
some variants. Otsu thresholding separates the central material, and
its bounding box supplies a rectangular footprint. If the region
reaches the crop boundary the fit abstains. During a pilot, averaging
all variants together included the background above both labels.

A correlation filter estimates camera translation. The largest and
smallest normal displacements relative to that frame define the range
of motion for each center. A missing component gets the envelope of
its expected positions. A visible displaced or exchanged component
also gets its observed footprint. A displacement must exceed the
range by more than one cell on the landmark grid. The final decision
keeps accepted material-boundary masks and requires a familiar
histogram for displacement alarms. Missing and exchanged components
can themselves change that histogram substantially.

Each comparison starts with the material-boundary result. The first
three changes test one type of event at a time. The next two combine
the event types without giving the boundary priority. The final row
adds the priority and histogram checks.

| Alternative | Pooled logical Dice (%) | Mean per logical defect (%) | Overlap out of 142 |
|---|---:|---:|---:|
| Material boundary | 76.84 / 78.13 | 77.14 / 76.77 | 141 / 140 |
| Missing only | 78.25 / 80.55 | 78.35 / 79.70 | 141 / 140 |
| Exchange only | 80.08 / 80.21 | 79.95 / 78.39 | 141 / 140 |
| Displacement only | 76.41 / 78.11 | 76.73 / 77.20 | 140 / 140 |
| Expected positions only | 79.85 / 81.59 | 79.73 / 80.89 | 140 / 140 |
| Expected and observed positions | 80.99 / 82.53 | 80.74 / 81.75 | 140 / 140 |
| Final registered masks | 82.18 / 83.79 | 82.36 / 83.41 | 142 / 142 |

The exchange check identified 12 of 12 exchanged pairs at seed 42
and 11 at seed 7. Compared with the original spatial scan, the final
version improved 108 and 117 logical images. It reduced individual
Dice on eight at seed 42 and none at seed 7. All eight regressions
involved missing components. The largest was image 005, where Dice
fell from 88.2% to 61.9%. Some overlap on every defect does not imply
a complete or precise mask.

Normal alarms remained at 5 and 1 of 94. Logical alarms on structural
images reached 24 of 94 at both seeds, up from 12 and 13 originally.
Separating physical damage from logical changes remains an open
problem. These are development results on the logical task, with no
new structural or combined Dice claim.

The [archive](normal_parts_partial_context_results.json) retains all
alternatives. A fresh fit and a refit with cached initial landmarks
and PNG encoding and decoding agreed on every replacement count
for all 330 test images per seed. Unchanged images reuse the audited
spatial counts. Use the partial-context commands above followed by
`python -m unittest tests.test_role_exchange tests.test_context_boundary tests.test_partial_context`.

## Running the learned logical checks together

The spatial scan alone missed most trays with an extra pin and every
missing divider. Earlier experiments had learned these checks, but they
ran separately. Other experiments replaced masks only on images where
a new relationship check fired. That left a practical question. Could
one detector choose and execute the relevant checks from normal images
and reproduce those separate results without consulting a product name?

[LogicalScan](normal_parts/logical_scan.py) takes training and validation
arrays. Each fit starts with a new landmark detector. The following
decisions use normal images only.

1. Fit the spatial model. If the learned landmarks lack stable spatial
   roles, try the [mobile inventory](normal_parts/mobile_scan.py).
   If neither fit is available, return an empty mask and report abstention.
2. When some components can predict their surroundings, run the linked
   scan. When just one of several components has a supported link, also
   try the [partial relationship checks](normal_parts/partial_context.py).
3. Otherwise try to learn a partition with stable foreground amounts.
   If a simulated doubling is distinguishable from normal variation,
   combine vacancy and surplus masks. For a vacancy, retain the locations
   visited by foreground in both alternating training subsets. If there
   is no vacancy or surplus, check for missing stationary structure
   after camera registration.
4. If the partition cannot separate a surplus from normal variation,
   try the [patch-origin model](normal_parts/patch_origin.py). When
   validation accepts it, combine the learned material, inventory and
   local transfer checks. Otherwise retain the spatial result.

The route order and acceptance rules are engineered. Different
products receive separate fits with the same code. This is not a
single neural model trained jointly on five products. No product
identifier, component names, annotation files or saved benchmark
outputs enter the detector.

### Using the fitted scan

```python
from pathlib import Path
import cv2 as cv
import torch
from normal_parts.data import load_normals, read
from normal_parts.logical_scan import LogicalScan

torch.set_num_threads(1)
cv.setNumThreads(1)
root = Path("dataset")
scan = LogicalScan.learn(load_normals(root / "train/good"),
                         load_normals(root / "validation/good"), seed=42)
mask = scan.predict(read(root / "test/good/000.png"))
print(scan.route, mask.sum())
```

The prediction is a Boolean mask at the 640-pixel long-edge resolution
used in these experiments. The benchmark loads the annotation only
after prediction. It encodes each mask as PNG in memory, decodes it,
checks every pixel and independently counts the overlap with OpenCV.
The [audit](normal_parts/logical_scan_results.py) compares test keys,
normal split sizes and ground-truth pixel counts with the earlier
composition benchmark. It also checks the chosen route and the counts
for each image against the relevant standalone experiment.

### Reproducing the five-product comparison

Use the five extracted category directories with their original names.
Run from the repository root with the same CPU dependencies as the
component experiments.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.logical_scan_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS" > logical.json
python -m normal_parts.logical_scan_results logical.json
python -m unittest tests.test_logical_scan
```

The [reference counts](normal_parts_logical_scan_results.json) store
annotated pixels, overlapping pixels and predicted pixels for each image.
Agreement on these three counts does not establish that two predicted
masks are identical. Pooled scores include false positives on normal
images. Each per-image mean gives the same weight to every defective
image in the indicated group, including complete misses.

Each pair reports seed 42 followed by seed 7. All Dice scores are percentages.
The same entry point fitted each category separately from normal images.

| Product | Pooled logical Dice | Mean logical Dice | Logical misses | Normal alarms | Pooled combined Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 82.18 / 83.79 | 82.36 / 83.41 | 0 / 0 | 5 / 1 | 76.28 / 77.79 | 25.06 / 28.04 |
| Breakfast box | 86.28 / 86.70 | 81.16 / 82.04 | 1 / 1 | 2 / 2 | 79.50 / 79.30 | 51.59 / 50.51 |
| Screw bag | 96.60 / 95.12 | 83.48 / 82.09 | 7 / 9 | 0 / 2 | 95.55 / 93.97 | 1.59 / 1.39 |
| Pushpins | 87.91 / 87.80 | 83.50 / 83.41 | 0 / 0 | 0 / 0 | 86.92 / 85.24 | 29.19 / 15.10 |
| Splicing connectors | 94.04 / 94.09 | 84.06 / 83.70 | 1 / 0 | 1 / 1 | 89.72 / 90.94 | 11.38 / 16.69 |

All ten fits reproduced the standalone counts. On pushpins the previous
spatial scan overlapped 48 and 47 of 91 logical defects. Measuring how
much foreground occupies each learned region recovered all 91 at both
seeds. The trade-off was more alarms on structurally damaged trays,
rising from 1 and 7 to 15 and 21. A foreign object can add foreground
just as a second pin can. In a follow-up check, only 2 of 14 such
structural cases fell outside the normal validation range for foreground
color distributions at either seed. Color alone left most cases ambiguous.

The logical scan has no dedicated surface-damage detector. Its combined
and structural columns measure incidental coverage from the same masks.
Both seeds missed 79 of 82 structural screw-bag defects despite combined
Dice above 93%. This makes surface damage a priority for the next experiment.
The route choices still depend on engineered criteria. These retrospective
tests establish repeatability on the development categories, leaving
transfer to unseen products unverified.

## Reconstructing missing foreground in mobile scenes

The logical scan missed 79 of 82 structural screw-bag defects at each
seed. A tear can leave both the contents and the inventory unchanged.
A review of annotated development images suggested that exposed background
was a recurring cause. We tested the same prediction rule on all 341
images, including undamaged bags and bags with logical defects.

[OutlineCompletion](normal_parts/outline_completion.py) estimates the
brightness of the background from the outer pixels of normal training
photographs. It turns each image into a coarse silhouette, erases random
polygons and trains a convolutional network to reconstruct the original
silhouette. The training loss gives extra weight to the erased pixels.
At inference a gap is a connected group of background pixels where the
network expected foreground. A broad gap scores higher than a thin fringe
of equal area. The method assumes a darker background around a brighter
product. It does not fit lines, corners or a rectangular template.

The fixed control uses the mean normal silhouette in place of the network.
Both methods use the highest gap score on normal validation images as
their cutoff. A stricter variant also requires the score to exceed all
normal training scores. Each prediction is the union of the gap mask and
the logical mask. This preserves logical hits but can add false positives.

The [per-image archive](normal_parts_outline_completion_results.json)
contains the counts for all four alternatives. To repeat the experiment
from the repository root, set `BAG` to the extracted screw_bag directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.outline_check "$BAG" "$seed" > "outline-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"outline-{s}.json").read_text()) for s in ("42", "7")}
Path("outlines.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.outline_completion_results outlines.json
python -m unittest tests.test_outline_completion
```

Each pair is seed 42 followed by seed 7. Scores include normal false positives.

| Added check | Logical Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|
| None | 96.60 / 95.12 | 1.59 / 1.39 | 0.75 / 0.72 | 79 / 79 | 0 / 2 |
| Fixed outline | 96.55 / 95.06 | 7.96 / 7.31 | 1.68 / 1.65 | 77 / 77 | 0 / 2 |
| Learned outline | 96.57 / 95.10 | 19.72 / 19.76 | 11.84 / 12.12 | 64 / 64 | 6 / 4 |
| Learned with stricter cutoff | 96.59 / 95.11 | 19.48 / 19.01 | 10.88 / 10.70 | 67 / 67 | 0 / 2 |

The learned outline recovered 15 previously missed defects at both seeds.
The stricter cutoff gave up three of those recoveries at each seed but
added no alarms on the 122 clean photographs. We carried that setting
forward to test whether a separate appearance model could find other
defects. The choice followed development-set inspection.

## Learning abnormal colors from corrupted normal samples

The silhouette of a stained component can be intact. To test whether
color helps, [a small neural classifier](normal_parts/color_corruption.py)
learns to distinguish colors sampled from normal images from copies
with random channel shifts. A lookup table evaluates the trained network
on all 64 × 64 × 64 quantized color combinations. Each predicted patch
must contain a score higher than every score on normal validation images.

The control samples every observed color equally. The other model samples
in proportion to the square root of the number of occurrences. This
preserves the distinction between frequent and rare colors while reducing
the influence of large uniform regions. Both versions use the same
network architecture and training budget. The [comparison](normal_parts/mobile_repair_check.py)
refits the logical and outline models from scratch, then adds the color
predictions. No annotation is read until all predictions for an image
are ready.

To reproduce the [color comparison](normal_parts_mobile_repair_results.json),
run the following commands with the same CPU settings and input directory.

```bash
for seed in 42 7
do
  python -m normal_parts.mobile_repair_check "$BAG" "$seed" > "repair-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"repair-{s}.json").read_text()) for s in ("42", "7")}
Path("repairs.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.mobile_repair_results repairs.json
python -m unittest tests.test_mobile_repair
```

The logical and stricter outline counts matched the previous fits on
all 341 photographs at each seed. Every row includes the logical mask.
Each pair gives percentages for seed 42 followed by seed 7, except for
the last two columns, which count images.

| Additional predictions | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Outline | 96.59 / 95.11 | 95.65 / 94.09 | 19.48 / 19.01 | 10.88 / 10.70 | 67 / 67 | 0 / 2 |
| Frequency-weighted color | 96.60 / 95.11 | 95.66 / 94.08 | 22.22 / 18.96 | 18.09 / 18.08 | 59 / 59 | 2 / 4 |
| Outline and uniform color | 96.59 / 95.11 | 95.71 / 94.14 | 28.46 / 26.05 | 22.04 / 19.50 | 50 / 55 | 1 / 3 |
| Outline and frequency-weighted color | 96.59 / 95.11 | 95.75 / 94.19 | 36.20 / 33.28 | 28.16 / 27.97 | 47 / 47 | 2 / 4 |

Relative to the logical scan alone, the two checks recovered 32
previously missed structural defects and added two clean alarms at each
seed. Mean logical Dice fell from 83.48% to 83.25% and from 82.09% to
81.91%. The union can add pixels outside the target even when it
preserves the original detection.

The largest five remaining structural false-negative counts came from
the same images at both seeds (061, 075, 078, 063 and 062). Together
they accounted for 38,554 of 112,530 and 39,298 of 113,039 missed pixels.
Several show large metal parts with familiar colors. Comparing the scale
of each detected component with the normal training distribution could
address these errors. The model still falls far short of the structural
target. These figures measure the new mobile experiment only. The older
hybrid detector remains a separate, stronger benchmark. Development
involved reviewing test errors, so a blind evaluation is still needed.

## Learning to segment oversized components

The previous scan could recognize stains and missing foreground, yet
a large part can have normal colors and leave the packaging intact.
[ScaleTransfer](normal_parts/scale_transfer.py) reuses the recurring
parts found by the mobile inventory model. It aligns normal crops and
estimates their shared foreground from the median image. The model
receives no part names, hand-drawn boundaries or defect labels.

We enlarged normal parts by factors sampled from 1.45 to 3.4, varied
their rotation, thickness and brightness, and pasted them into crops
from other normal views or the same view. A convolutional network
learned to predict the pasted area. One in four crops stayed unchanged.
The augmentation range and loss weights are design choices. Inference
averages logits from four orientations, groups connected predictions
and requires a stronger response than any normal validation image.

The [comparison](normal_parts/scale_transfer_check.py) saves counts for
the previous prediction, the new mask alone and their union. The
[audit](normal_parts/scale_transfer_results.py) checks each previous
prediction against the earlier archive, then checks whether the true
and false positives in the union are possible given its two inputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.scale_transfer_check "$BAG" "$seed" > "scale-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"scale-{s}.json").read_text()) for s in ("42", "7")}
Path("scales.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.scale_transfer_results scales.json
python -m unittest tests.test_scale_transfer
```

The [two fresh fits](normal_parts_scale_transfer_results.json) matched
all 341 previous counts per seed. The rows below compare the same
images with and without the size predictions. Dice values are percentages.

| Seed | Added scale check | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | No | 96.59 | 95.75 | 36.20 | 28.16 | 47 | 2 |
| 42 | Yes | 96.53 | 95.86 | 53.24 | 31.73 | 45 | 5 |
| 7 | No | 95.11 | 94.19 | 33.28 | 27.97 | 47 | 4 |
| 7 | Yes | 95.07 | 94.26 | 47.96 | 30.47 | 45 | 6 |

The size network overlapped four structural defects at each seed.
Two already had some overlap from the other checks. The new predictions
covered 30,956 and 28,170 defective pixels before accounting for that
overlap. The large gains in pooled Dice therefore come from a few images.
No logical-defect masks changed. Extra predictions on normal photographs
slightly reduced pooled logical Dice.

## Verifying size predictions against learned components

The first network raised alerts on normal bags with strong reflections.
It also produced weak responses on some small foreign parts. To address
both errors, [ScaleMatch](normal_parts/scale_match.py) searches around
each proposal for enlarged versions of the normal component prototypes.
It multiplies normalized image correlation by Dice overlap between the
proposal and the projected component. This internal overlap uses two
model predictions and requires no ground-truth mask.

The first cutoff is the highest agreement observed on normal validation
images. A stricter variant also requires agreement above the maximum on
the normal training set. A third variant adds the projected foreground
to the stricter mask. Every variant preserves the logical, outline and
color predictions. The search uses a fixed window and range of scales.
Test errors motivated this experiment, so these results are retrospective.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.scale_match_check "$BAG" "$seed" > "match-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"match-{s}.json").read_text()) for s in ("42", "7")}
Path("matches.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.scale_match_results matches.json
python -m unittest tests.test_scale_match
```

The [fresh comparison](normal_parts_scale_match_results.json) reproduced
the original scale predictions' annotated, overlapping and predicted
pixel counts on all 341 images per seed. Each pair reports seed 42
followed by seed 7. All Dice scores are percentages.

| Scale decision | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Network area score | 96.53 / 95.07 | 95.86 / 94.26 | 53.24 / 47.96 | 31.73 / 30.47 | 45 / 45 | 5 / 6 |
| Template agreement | 96.57 / 95.09 | 95.88 / 94.28 | 55.39 / 50.01 | 32.93 / 32.47 | 43 / 42 | 3 / 5 |
| Stricter agreement | 96.57 / 95.09 | 95.89 / 94.31 | 55.71 / 50.90 | 32.93 / 33.20 | 43 / 42 | 3 / 5 |
| Add projected foreground | 96.55 / 95.07 | 95.87 / 94.32 | 55.36 / 52.62 | 32.98 / 34.23 | 43 / 42 | 3 / 5 |

`ScaleScan.learn(train, val, seed).predict(image)` uses the stricter
agreement rule. It improved both structural metrics and reduced clean
alarms at each seed relative to the network area score. Adding projected
foreground helped seed 7 but reduced pooled structural Dice at seed 42.
The stricter rule also made one prediction worse at seed 42. On image
053 it added 2,604 false-positive pixels to an already localized stain.
Both seeds recovered images 069 and 080. The projected and stricter
variants still miss over half the structural defects. The next limitation
is how to recognize foreign objects whose shapes differ from every
learned component, including thin metal objects and faint textures.
## Learning which texture the normal parts explain

Three screw-bag defects (062, 067 and 068) together accounted for
15,818 missed pixels at each seed after checking enlarged parts.
Objects unlike the recurring motifs can still add detail in places
where normal photographs show mostly packaging. The challenge is to
distinguish that detail from the texture of the expected components.

[TextureResidual](normal_parts/texture_residual.py) compares three
estimates of where the normal parts are visible.

1. **Local alignment** selects an orientation from the neighborhood of
   a learned landmark. The length network estimates the extent of the
   attached part. We project the corresponding normal silhouette.
2. **Full alignment** compares rotated views with the entire learned
   appearance of each length group. It refines the centerline of the
   best match before projecting the silhouette.
3. **Neural segmentation** uses the full alignment masks on normal
   training images as provisional targets. A convolutional network
   learns to recognize the parts from grayscale intensity and fine
   texture. It can cover the visible surface even when the geometric
   projection would be misaligned.

All three estimates exclude neighborhoods around the compact landmarks.
Inside the learned movement region, we group nearby high-frequency
pixels left unexplained by the estimated parts. Each method uses its
own largest group size on normal validation images as a cutoff. We fill
the convex hull of a surviving group. The margins, texture threshold
and grouping rule are engineered. The neural estimate uses a smaller
margin, so the comparison measures the complete methods.

We compared adding each prediction to the previous mask with using it
only when the previous scan returned an empty mask. The latter preserves
every existing prediction but cannot repair a misleading partial alarm.
The [evaluation](normal_parts/texture_residual_check.py) predicts all
seven alternatives before loading the annotation and recounts the masks
after a PNG round trip.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.texture_residual_check "$BAG" "$seed" > "texture-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"texture-{s}.json").read_text()) for s in ("42", "7")}
Path("textures.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.texture_residual_results textures.json
python -m unittest tests.test_texture_residual
```

The [per-image comparison](normal_parts_texture_residual_results.json)
reproduced the previous counts on every image at both seeds. Each
pair gives seed 42 followed by seed 7. Dice scores are percentages.

| Texture method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 96.57 / 95.09 | 95.89 / 94.31 | 55.71 / 50.90 | 32.93 / 33.20 | 43 / 42 | 3 / 5 |
| Local, union | 96.26 / 94.82 | 95.35 / 93.86 | 53.83 / 52.30 | 36.76 / 37.47 | 36 / 35 | 5 / 7 |
| Full alignment, union | 96.20 / 94.94 | 95.01 / 93.83 | 44.86 / 45.53 | 30.63 / 32.92 | 40 / 39 | 5 / 6 |
| Neural, union | 96.36 / 94.92 | 95.57 / 94.09 | 59.47 / 57.47 | 39.52 / 40.61 | 34 / 33 | 3 / 5 |
| Local, empty masks only | 96.53 / 95.05 | 95.85 / 94.30 | 59.60 / 55.97 | 38.24 / 38.52 | 37 / 36 | 5 / 7 |
| Full alignment, empty masks only | 96.50 / 95.03 | 95.66 / 94.20 | 52.60 / 50.56 | 35.13 / 34.72 | 40 / 39 | 5 / 6 |
| Neural, empty masks only | 96.57 / 95.09 | 95.91 / 94.37 | 61.52 / 57.80 | 40.09 / 40.29 | 35 / 34 | 3 / 5 |

Using the neural estimate on empty predictions recovered eight structural
defects and one logical defect per seed without adding any alarms on the
122 clean photographs. The unrestricted union reached one more structural
case at each seed but reduced mean logical Dice from 83.50% to 81.48%
and from 82.23% to 80.10% relative to the empty-mask variant. We kept
the empty-mask rule for the next experiment.

## Refining the outline of an unfamiliar object

The texture network can explain away part of a foreign object that
resembles the normal inventory. On the thin rod in image 062, its
predicted outline overlapped just 3,019 and 2,998 of 5,876 annotated
pixels. The local alignment detected a longer stretch of texture, but
its convex hull also spanned empty space.

[TextureScan](normal_parts/texture_outline.py) first checks that the
previous scan returned an empty mask and that the neural score exceeds
its normal validation maximum. The locally aligned group can then redraw
the alert if its pixel count exceeds the same cutoff and it overlaps the
neural outline. This uses the neural cutoff as a minimum size for
refinement, distinct from the higher cutoff used for independent local
detection. We compared filling the registered group's convex hull,
closing short gaps at the learned landmark scale and limiting the hull
to stronger gradients. All alternatives must preserve the same set of
images with alerts. The [audit](normal_parts/texture_outline_results.py)
also checks every prior count and the three calibration limits.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.texture_outline_check "$BAG" "$seed" > "extent-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"extent-{s}.json").read_text()) for s in ("42", "7")}
Path("extents.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.texture_outline_results extents.json
python -m unittest tests.test_texture_outline
```

The [second pair of fits](normal_parts_texture_outline_results.json)
reproduced the calibration limits and neural fallback counts on every
image. Values are percentages at seeds 42 and 7 respectively.

| Outline | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|
| Original neural hull | 96.57 / 95.09 | 95.91 / 94.37 | 61.52 / 57.80 | 40.09 / 40.29 |
| Registered hull | 96.57 / 95.09 | 95.95 / 94.41 | 63.73 / 59.85 | 40.85 / 41.19 |
| Close short gaps | 96.57 / 95.09 | 95.98 / 94.43 | 64.16 / 59.75 | 40.89 / 41.10 |
| Stronger gradients | 96.57 / 95.09 | 95.97 / 94.43 | 64.14 / 60.11 | 41.04 / 41.42 |

We retained the stronger-gradient variant for its per-image structural
Dice at both seeds. It uses a manually selected gradient cutoff of 20.
On the rod it covered 5,296 of 5,876 pixels at both seeds, with 7,678
and 7,708 predicted pixels. It still missed 35 and 34 of the 82 structural
defects. In particular, 23 of the 25 images numbered 016 through 040
had zero overlap at each seed. This grouping describes a development
observation. Image numbers never enter the detector.

## Looking for damage within an expected part

A correct inventory and a plausible texture can coexist with a broken
component. In the previous experiment, removing all pixels near expected
compact parts from the texture search prevented it from inspecting them
for damage. We therefore applied the existing [patch damage network](normal_parts/patch_break.py)
to the landmarks discovered by the mobile type classifier.

[CompactCompletion](normal_parts/compact_completion.py) registers the
normal crops against their median template. It trains on synthetic
erasures, averages scores over eight flipped or rotated views and
projects the strongest prediction back to the original photograph.
The simulated erasures use a manually chosen family of shapes. This
experiment compares an 11 × 11 averaging window with a 5 × 5 window
for selecting the strongest patch. Each window has its own cutoff
set by the maximum over normal training and validation crops. The
combined rule uses the smaller window only when the larger one is
silent. All three rules preserve the previous scan's nonempty masks.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.compact_completion_check "$BAG" "$seed" > "compact-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"compact-{s}.json").read_text()) for s in ("42", "7")}
Path("compact.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.compact_completion_results compact.json
python -m unittest tests.test_compact_completion
```

The [fresh fits](normal_parts_compact_completion_results.json) matched
the stronger-gradient baseline on every image. Values are percentages
at seeds 42 and 7 respectively, except for image counts.

| Component scan | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 96.57 / 95.09 | 95.97 / 94.43 | 64.14 / 60.11 | 41.04 / 41.42 | 35 / 34 | 3 / 5 |
| Larger window | 96.57 / 95.09 | 95.99 / 94.44 | 65.51 / 61.28 | 50.03 / 49.22 | 25 / 26 | 4 / 5 |
| Smaller window | 96.57 / 95.09 | 95.99 / 94.44 | 65.42 / 61.37 | 48.02 / 48.24 | 27 / 26 | 3 / 5 |
| Larger then smaller | 96.57 / 95.09 | 95.99 / 94.44 | 65.51 / 61.52 | 50.03 / 50.23 | 25 / 24 | 4 / 5 |

`CompactScan.learn(train, val, seed).predict(image)` uses the last row.
It recovered ten previously missed structural defects per seed. The
smaller window contributed two extra recoveries at seed 7. The scan
added a 222-pixel false alarm on normal image 025 at seed 42. Logical
Dice includes this false positive and is unchanged at the precision
shown. The gain in per-image Dice is much larger than the pooled gain
because most recovered defects are small.

The complete sequence improved structural Dice from 55.71% and 50.90%
before texture analysis, yet the 85% goal remains unmet. Some structural
defects already trigger incorrect length alarms. For instance, on
image 020 both seeds placed their entire prediction outside the damaged
area. Preserving every earlier prediction prevents recovery in this
case. The open question is how to use local surface evidence to distinguish
a damaged part from a genuine length violation without suppressing valid
logical detections. No blind evaluation or transfer of the additional
mobile checks to a new product has been demonstrated.
## Distinguishing a damaged surface from a length violation

On structural image 020, the previous scan reported a missing length
of material but missed all 642 annotated pixels. The endpoint predictor
estimated lengths of 34 and 33 units for the affected component at the
two seeds. Genuine short components also received estimates in this
range. Comparing estimates from a second orientation search still gave
33 at each seed. The length estimate alone could not resolve the conflict.

[LengthSurface](normal_parts/length_surface.py) reuses the normal
component silhouettes and the [surface network](normal_parts/mobile_finish.py).
The network trains on normal photographs with artificial changes in
brightness and color inside those silhouettes. A change in the predicted
endpoint can be reconsidered only if the previous output matches the length
alarm pixel for pixel. Inventory alarms, spare-part substitutions and
additional predictions outside the length mask are protected. The
surface score must exceed the maximum on the normal validation split.

A second check asks whether the proposed surface patch contains colors
outside the normal range. The reference palette contains local mean
colors sampled every five pixels within registered parts in normal
training photographs. For each pixel shared by the patch and the
registered part, the model finds the nearest reference color. The two
summaries tested are mean distance and the 75th percentile of distances.
Their cutoffs are the corresponding maxima on normal validation images.
An empty intersection gives zero evidence. The unfiltered control
accepts every eligible surface prediction.

This restriction matters because reflections on genuine short components
also trigger the surface network. Averaging over the entire patch can
include background. A single extreme pixel can dominate a maximum.
Inspection of benchmark failures informed the choice of these controls
and the 17 × 17 smoothing window. The evaluation is retrospective.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.length_surface_check "$BAG" "$seed" > "surface-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"surface-{s}.json").read_text()) for s in ("42", "7")}
Path("surfaces.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.length_surface_results surfaces.json
python -m unittest tests.test_length_surface
```

The [two fresh fits](normal_parts_length_surface_results.json) matched
the prior counts on all 341 images per seed. The table gives seed 42
followed by seed 7. Dice scores are percentages.

| Decision | Logical Dice | Mean logical Dice | Logical misses | Combined Dice | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 96.57 / 95.09 | 83.49 / 82.21 | 6 / 8 | 95.99 / 94.44 | 65.51 / 61.52 | 50.03 / 50.23 |
| Accept every competing surface | 96.38 / 94.97 | 78.18 / 78.65 | 15 / 14 | 95.84 / 94.36 | 67.06 / 63.22 | 52.15 / 52.41 |
| Require unusual mean color distance | 96.55 / 95.07 | 82.87 / 81.58 | 7 / 9 | 96.00 / 94.46 | 67.06 / 63.04 | 52.15 / 52.41 |
| Require unusual upper quartile | 96.57 / 95.09 | 83.49 / 82.21 | 6 / 8 | 96.02 / 94.48 | 67.06 / 63.04 | 52.15 / 52.41 |

`LengthSurface.learn(train, val, seed).predict(image)` uses the upper
quartile. It changed only structural images 020 and 031 at each seed.
On 020, overlap grew from zero to 584 and 555 of 642 pixels. On 031,
it grew from 32 and 11 to 805 and 798 of 929 pixels. Both seeds
recovered one complete miss. At seed 7 the unfiltered control had
slightly higher pooled structural Dice but lost six logical detections.
The upper-quartile rule retained all earlier logical and clean predictions.
The [audit](normal_parts/length_surface_results.py) checks the source
of each candidate and recomputes the selection using recorded distances.

## Using texture around a predicted gap

The learned silhouette typically located the dark core of an opening
but left out damaged material along its edge. In two small examples
(000 and 010), the earlier size cutoff rejected the entire region.
We examined the band surrounding each candidate. Thin gaps along an
intact boundary tended to have smoother surroundings than torn edges.

[GapTexture](normal_parts/gap_texture.py) measures the average absolute
difference between intensity and a smoothed copy in a five-pixel band.
It multiplies the original gap score by the fourth power of that
average. The exponent and band width are design choices informed by
development observations. The new cutoff is the highest resulting score
on the normal training and validation images. Candidates must also
exceed a raw gap score of one.

The first alternative applies this score only to empty masks and
predictions consisting solely of the old gap. The next expands the
result by three pixels on each side to cover the damaged border. The
last alternative also allows a confirmed gap to supersede a spare-part
alarm when those two predictions account for the entire previous mask.
That last rule risks losing a genuine extra part in a damaged package.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.gap_texture_check "$BAG" "$seed" > "gap-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"gap-{s}.json").read_text()) for s in ("42", "7")}
Path("gaps.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.gap_texture_results gaps.json
python -m unittest tests.test_gap_texture
```

The [per-image comparison](normal_parts_gap_texture_results.json)
reproduced the previous counts on every image. Each pair reports
seed 42 followed by seed 7. Dice scores are percentages.

| Gap decision | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous scan | 96.02 / 94.48 | 67.06 / 63.04 | 52.15 / 52.41 | 24 / 23 |
| Include edge texture | 96.02 / 94.49 | 67.26 / 63.49 | 53.07 / 53.93 | 22 / 20 |
| Expand the outline | 96.04 / 94.50 | 69.23 / 65.13 | 55.00 / 55.81 | 22 / 20 |
| Resolve spare conflicts | 96.04 / 94.56 | 69.23 / 67.33 | 55.00 / 56.48 | 22 / 20 |

`GapTexture.learn(train, val, seed).predict(image)` uses the last row.
The spare conflict rule affected just one example, structural image
003 at seed 7. The prediction shrank from 9,748 to 1,691 pixels while
overlap increased from 1,049 to 1,565 of 2,669 pixels. This single case
is weak evidence for the rule's value on a new dataset. All logical
and clean counts were unchanged, with 96.57% and 95.09% logical Dice
and four and five normal alarms respectively.

The 85% structural goal remains open. The largest errors shared by both
seeds include a faint foreign object in 067 (all 4,957 pixels missed)
and an oversized part in 075 (3,558 and 6,305 pixels missed). We ranked
images by total false-positive and false-negative pixels. The two
examples point to different problems, recognizing faint texture and
recovering the extent of an already detected part. The additional
checks have only been evaluated on screw bags. The older hybrid
benchmark is a separate experiment.

## Recovering faint and oversized parts

The previous scan missed a faint object entirely and found only part of
an oversized component. These two errors were among the largest by
misclassified pixel count at both seeds. The first requires a new
detection. The second requires a better outline around an existing
detection. We tested the two changes separately so we could tell which
one affected each image.

**Edge alignment.** A projected normal part supplies an outer contour
and any large holes. A single scale factor can align the outside while
leaving the hole too large. We therefore search separately for each
boundary, comparing the brightness immediately inside and outside it.
The search penalizes large shifts and scale changes. It assumes a bright
part against a darker background. A weak match can suppress a previous
alarm, including a real one. Only previously accepted size proposals
fully contained in the previous prediction are eligible.

**Faint insertions.** We take pixels from parts discovered in normal
training photographs, rotate and resize them, then blend them into
other normal crops at low opacity. Since we know which pixels we copied,
we can teach a segmentation network to find them without labeling real
defects. The strongest response on all normal training and validation
images sets the cutoff. When the prior prediction is empty, the network
can add one connected region. The first experiment averaged positive
scores in a 9 × 9 window on the half-resolution map. It kept only
pixels above half the peak neighborhood score. A second fit repeated
those controls and tested a 17 × 17 average with its own normal cutoff.
We also tested growing that detection to include connected pixels
with positive logits. The window sizes and growth thresholds are
development choices.
This restriction prevents a new detection from growing over an existing
alarm. It can also hide a second defect in the same picture.

The contour search, contrast cutoff, blending ranges and decision to
try faint detection only on empty predictions are manual choices.
We inspected benchmark errors during development. These are retrospective
experiments on the mobile branch, with no evidence yet of transfer to
other products.

### Reproducing the comparison

Set `BAG` to the screw-bag dataset directory. Run from the repository root.
Each fit uses 360 normal training and 60 normal validation images. The
runner predicts all six masks before opening the annotation, then checks
each mask through a lossless PNG round trip and a second pixel count.
The audit compares prior counts per image with the previous archive and
checks that the combined result follows the applicable branch.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7
do
  python -m normal_parts.part_contrast_check "$BAG" "$seed" > "contrast-$seed.json"
done
python - <<'PY'
import json
from pathlib import Path
runs = {s: json.loads(Path(f"contrast-{s}.json").read_text()) for s in ("42", "7")}
Path("contrast.json").write_text(json.dumps({"screw_bag": runs}))
PY
python -m normal_parts.part_contrast_results contrast.json
python -m unittest tests.test_part_contrast
```

### Results on 341 screw-bag images per seed

The [archived counts](normal_parts_part_contrast_results.json) matched
the previous scan for all 341 images at both seeds. Each cell gives
seed 42 followed by seed 7. Dice scores are percentages. Pooled scores
include false positives on normal images. Per-image means use only
defective images in the group.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Normal alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 96.57 / 95.09 | 96.04 / 94.56 | 69.23 / 67.33 | 55.00 / 56.48 | 22 / 20 | 4 / 5 |
| Edge alignment alone | 96.59 / 95.11 | 96.14 / 94.69 | 73.10 / 72.75 | 56.34 / 58.33 | 22 / 20 | 3 / 4 |
| Faint insertions alone | 96.57 / 95.09 | 96.05 / 94.56 | 69.90 / 67.33 | 55.56 / 56.48 | 21 / 20 | 4 / 5 |
| Edges and 9 × 9 detection | 96.59 / 95.11 | 96.15 / 94.69 | 73.77 / 72.75 | 56.89 / 58.33 | 21 / 20 | 3 / 4 |
| Edges and 17 × 17 detection | 96.59 / 95.11 | 96.16 / 94.71 | 74.14 / 73.66 | 57.11 / 59.02 | 21 / 19 | 3 / 4 |
| Also grow to positive logits | 96.59 / 95.11 | 96.17 / 94.72 | 74.64 / 74.43 | 57.32 / 59.36 | 21 / 19 | 3 / 4 |

`PartContrast.learn(train, val, seed).predict(image)` uses the last row.
On structural image 075, edge alignment increased the overlap from
5,881 and 3,134 pixels to 8,717 and 8,629 of 9,439 pixels. On image
078 it trimmed false positives but also lost 890 and 912 true pixels.
Both seeds stopped flagging normal image 079. This explains the slight
increase in pooled logical Dice. Predictions on logical anomalies had
unchanged counts, with means of 83.49% and 82.21%.

Both full fits reproduced all four original sets of per-image counts
at each seed. The 9 × 9 score recovered 1,462 of 4,957 pixels on the
faint object in 067 at seed 42 and none at seed 7. A larger area of
consistent evidence separated the object from narrow peaks on normal
images. The wider window with positive-logit growth covered 3,526 and
3,882 true pixels out of 3,789 and 4,228 predicted. **All of the gain
over edge alignment from this additional detector came from image 067.**
Two seeds on that same example provide limited evidence of transfer.

Pooled structural
Dice remains below 85% and roughly one in four structural images still
has zero overlap. Separate pilots using synthetic erasures of detected
anchors and template matching on the remaining shaft failed to separate
missing attachments from intact parts and packaging seams. Those pilots
are excluded from the reported predictions.

## Detecting mixed materials in learned regions

The [five-product scan](normal_parts_logical_scan_results.json) put
breakfast boxes below 80% combined Dice at both seeds. Sorting structural
images by false-positive plus missed pixels showed a repeated pattern.
When two ingredients were thoroughly mixed, the patch network marked
only the patches assigned to another region. The benchmark marks the
whole affected compartment. In image 075 at seed 42 the detector found
26,811 of 108,224 annotated pixels. Simply expanding every prediction
would also expand ordinary shifts of the boundary between two materials.

### How to distinguish a mixture from a shifted boundary

[RegionContact](normal_parts/region_contact.py) reuses the neural patch
classifier. For each of its learned classes we measure the fraction of
patches in each 7 × 7 neighborhood assigned to that class. For each
pair we multiply those fractions and sum over the image. A single
boundary contributes in a narrow strip. Interleaved materials can
contribute throughout a much wider area.

The normal region map determines which pairs meet. We exclude regions
touching the image border and require a drop in assignment accuracy in
at least one member of the pair. For each pair we measure the largest
contact score over normal training and validation images. One control
marks both expected regions when this maximum is exceeded. A second
also includes the observed patches of both materials. These steps
use no product names, ingredient labels or supplied coordinates.

The two controls sometimes expanded a small error to an entire
compartment. In the stricter version the contact score must exceed
the normal maximum by three standard deviations of the normal scores.
The neighborhood width, border exclusion, multiplier and mask expansion
are manual decisions informed by development results.

### Checking a color alarm against the inventory

Two other large false positives occurred when the color mixture
suggested a missing ingredient but the object classifier found the
expected inventory. In this case we check that all landmarks are
visible, the classification margin passes its normal cutoff and every
predicted count matches its learned target. If all checks pass, we
remove the inferred whole-region absence while retaining direct evidence
of misplaced patches or an earlier spatial alarm. On image 003 this
also loses a small accidental overlap with damage to the divider.
The area of the old prediction was 91,856 pixels at seed 42. Only 149
of those pixels belonged to the 363-pixel defect.

### Measured effect of the contact and count checks

The [contact archive](normal_parts_region_contact_results.json) contains
both runs on 102 clean, 83 logically defective and 90 structurally
defective boxes. The two fits at each seed reproduced the earlier
per-image counts for the shared controls. Each cell gives seed 42
followed by seed 7. Pooled Dice includes false positives on clean images.

| Decision | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|
| Previous logical scan | 86.28 / 86.70 | 79.50 / 79.30 | 51.59 / 50.51 | 14.33 / 14.52 |
| Add expected regions | 86.28 / 86.02 | 83.67 / 82.42 | 74.18 / 70.34 | 17.54 / 17.82 |
| Also include visible material | 86.28 / 86.01 | 83.80 / 82.41 | 74.91 / 70.64 | 17.59 / 17.80 |
| Inventory confirmation alone | 86.28 / 86.70 | 80.78 / 80.56 | 55.93 / 54.43 | 14.76 / 14.95 |
| Contact and confirmation | 86.28 / 86.01 | 85.08 / 83.63 | 79.86 / 74.82 | 18.02 / 18.23 |
| Also require a margin | 86.28 / 86.70 | 85.08 / 85.17 | 79.86 / 78.57 | 18.02 / 18.51 |

The margin changed three predictions at seed 7 and none at seed 42.
It stopped expanding one logical shift in image 049, a foreign material
in structural image 041 and a material substitution in 088. The stricter
scan still missed 67 of 90 structural defects at each seed. The largest
improvement came from eight large mixed compartments, images 075–082.

## Finding surface damage in learned regions

A composition check can accept every ingredient in a box with a cracked
tray or a cut on a piece of fruit. The [surface experiment](normal_parts/region_damage.py)
checks images where the previous mask is empty. It uses three models
trained on the same normal images.

1. **Material context.** The segmentation network sees the photograph and
   one binary channel per region that the patch network discovered.
   It learns from synthetic changes to normal crops. We compare one
   global threshold with the maximum normal validation score for each
   learned region. Both use the same network and smoothing.
2. **Individual objects.** The count network supplies positions, types
   and a typical radius. We keep normal training examples with the expected
   counts. The component surface network learns to find artificial curved
   cuts on crops in this coordinate system. Its score thresholds are
   calibrated per type on normal validation images.
3. **Texture.** A separate network predicts the expected amount and
   variability of detail from position and local color. It looks for
   unexpectedly rough patches, including on smooth packaging.

We evaluate each check separately, then take the first nonempty mask
in the order above. The global threshold is a control. The combined
detector uses the per-region thresholds. The order and artificial
corruptions are design choices. To isolate the effects of surface
detection, the first comparison starts from the contact and confirmation
row without the extra margin.

| Additional check | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|
| None | 79.86 / 74.82 | 18.02 / 18.23 | 67 / 66 | 2 / 2 |
| Global threshold | 80.19 / 75.19 | 23.06 / 22.40 | 61 / 61 | 2 / 2 |
| Per-region thresholds | 80.26 / 75.25 | 23.82 / 23.02 | 60 / 59 | 4 / 3 |
| Object surface | 80.15 / 74.99 | 27.78 / 25.87 | 51 / 54 | 4 / 3 |
| Texture | 79.97 / 74.90 | 21.53 / 21.67 | 59 / 57 | 3 / 3 |
| Three checks in sequence | 80.53 / 75.45 | 35.23 / 33.20 | 39 / 42 | 7 / 5 |

The individual object check recovered the most missed defects on its
own. The extra detections came at a cost. On normal box 023 it predicted
4,368 and 7,690 defective pixels. Both texture models flagged normal
box 084. These alarms count against the pooled logical, structural and
combined scores.

### Reproducing both comparisons

Set `BOX` to the breakfast-box dataset directory. Run from the repository
root with the project environment active. Both commands fit on 351
normal training and 62 normal validation images per seed. The evaluation
code computes all predictions before loading the annotations, checks
lossless PNG round trips and recounts overlaps with OpenCV and NumPy.
The audits compare the previous counts per image and check which
decisions can add or remove pixels.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for experiment in region_contact region_damage
do
  for seed in 42 7
  do
    python -m "normal_parts.${experiment}_check" "$BOX" "$seed" > "$experiment-$seed.json"
  done
  python - "$experiment" <<'PY'
import json
import sys
from pathlib import Path
name = sys.argv[1]
runs = {s: json.loads(Path(f"{name}-{s}.json").read_text()) for s in ("42", "7")}
Path(f"{name}.json").write_text(json.dumps({"breakfast_box": runs}))
PY
  python -m "normal_parts.${experiment}_results" "$experiment.json"
done
python -m unittest tests.test_region_contact tests.test_region_damage
```

### Combined results and remaining failures

The [surface archive](normal_parts_region_damage_results.json) compares
two fits at each seed by recording the shared controls and the final
predictions. We checked the shared control counts against the first fit
on each of the 275 images before keeping the second fit. This checks
pixel counts, not pixel-for-pixel identity.

The final decision also tests whether both materials remain visible.
For each region, its own share must exceed one minus its learned lower
bound on normal coverage. Otherwise, a few stray patches can make a
replacement look like an interleaved mixture. This rule reduced the
predicted area on structural image 088 at seed 42 from 102,400 to
35,712 pixels. The annotated area was 43,108 pixels. The stricter
contact margin at seed 7 removed the accidental overlap on image 041,
where the broad prediction had covered 108,800 pixels for a 3,703-pixel
defect. The remaining prediction there misses the defect entirely.

`RegionDamage.learn(train, val, seed).predict(image)` uses the last row.
The two surface runs reproduced the first six sets of counts in the
surface comparison at both seeds. The supported prediction uses the
stricter contact margin and visibility requirement before surface checks.

| Breakfast-box result | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Original logical scan | 86.28 / 86.70 | 79.50 / 79.30 | 51.59 / 50.51 | 14.33 / 14.52 | 66 / 66 | 2 / 2 |
| Supported mixture and inventory | 86.28 / 86.70 | 85.45 / 85.17 | 81.36 / 78.57 | 18.37 / 18.51 | 67 / 67 | 2 / 2 |
| Add surface checks | 86.22 / 86.61 | 85.59 / 85.30 | 82.03 / 79.18 | 35.58 / 33.49 | 39 / 43 | 7 / 5 |

Mean logical Dice stayed at 81.16% and 82.04%. More clean alarms
slightly reduced pooled logical Dice. The 85% pooled structural goal
remains open at both seeds. The average per-image result and the miss
count show that many small defects remain unresolved. One recurring
problem is an existing large alarm that prevents a local check from
running. For example, on image 024 one seed predicted only 198 pixels
while the other predicted 90,464 for the same 28,275-pixel extra object.

The interface model uses a neural classifier trained with patch
coordinates from normal images. The contact statistic and rules for
combining masks are still manually designed. We inspected test failures
during development. These breakfast-box measurements do not establish
generalization to another category or to a blind test set.

## Verifying object identity and size in breakfast boxes

The previous scan made its largest shared pixel error on structural
image 024. A fourth fruit partly obscured another one. The landmark
network found three centers, as it usually does, and the inventory
classifier reported an unusual combination. It could not identify
which object caused the violation. Seed 42 marked 198 pixels. Seed 7
marked 90,464. The annotated extra object covers 28,275 pixels.

The [crop verifier](normal_parts/region_scale.py) trains two small
convolutional networks from the same confident normal examples. The
original inventory network supplies provisional labels. Training keeps
images where counts match and the classification margin exceeds its
learned cutoff.

* The first network learns to classify cropped objects after translations,
  reflections and transposition. It averages logits over nine crop offsets
  at inference. If the expected counts are present, this second opinion
  can withdraw a spatial alarm or an isolated type alarm. An empty
  prediction then gets the same surface checks as before.
* The second network learns to estimate a random magnification between
  0.85 and 1.55 from a larger crop, amid rotations and small translations.
  We average its estimates over twelve rotations. The largest estimated
  magnification on normal training and validation objects plus twice the
  standard deviation sets the alarm threshold. The size estimate measures
  apparent scale in the photograph, not physical dimensions.

Both decisions require positive landmark scores and centers inside the
learned inventory region. An oversized detection takes priority. We
compare the majority footprint of normal objects with the same footprint
scaled about the observed center. The scale multiplier is the estimated
size divided by the largest normal estimate. This conservative ratio
accounts for uncertainty already included in the normal vacancy masks.
The transformation ranges, thresholds and priority order are manual
choices. The network receives no fruit names or object coordinates from
a human.

### Object verification results

The [per-image archive](normal_parts_region_scale_results.json) reports
seed 42 and seed 7. The prior counts matched the surface archive on all
275 images per seed. The fixed and scaled controls change only the size
decision, leaving identity verification disabled.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 86.22 / 86.61 | 85.59 / 85.30 | 82.03 / 79.18 | 35.58 / 33.49 | 39 / 43 | 7 / 5 |
| Verify identity | 86.96 / 87.17 | 86.34 / 86.03 | 84.01 / 82.04 | 35.27 / 32.95 | 40 / 45 | 6 / 3 |
| Fixed footprint | 86.22 / 86.61 | 85.77 / 85.69 | 82.81 / 80.70 | 36.44 / 33.90 | 39 / 43 | 7 / 5 |
| Scaled footprint | 86.22 / 86.61 | 85.79 / 85.72 | 82.91 / 80.80 | 36.50 / 33.96 | 39 / 43 | 7 / 5 |
| Verify identity and scale | 86.96 / 87.17 | 86.54 / 86.46 | 84.89 / 83.80 | 36.20 / 33.42 | 40 / 45 | 6 / 3 |

The size decision changed only image 024. It identified 24,847 and
25,212 true pixels out of 30,378 and 30,390 predicted pixels. The two
fits agreed on the same single case. This gives limited evidence about
other oversized components. Identity verification removed false positives
on normal images, but also discarded useful overlap on damaged fruit.
For example, the new mask on structural image 036 covered 802 of 6,525
pixels at seed 42 and none at seed 7. A correct count does not guarantee
an intact surface.

## Calibrating unusual patches by learned material

A single cutoff for the whole photograph can hide a foreign object
in the food. An ordinary edge of the tray can produce a stronger
response. The [regional comparison](normal_parts/region_novelty.py)
uses the same features and scores for the global and regional controls.

For each position on an eight-pixel grid we model the color and texture
of normal patches. Features include the inputs to the patch classifier
and local means and log variances of Lab color at three scales. We
estimate the mean and regularized covariance from training photographs.
The Mahalanobis distance measures how unusual a patch is while accounting
for correlations between its features. We examine the raw distance and
averages over three-by-three and seven-by-seven neighborhoods.

The global control divides each response by its maximum on normal
validation images. The regional control computes each maximum separately
within the expected regions discovered by the patch network. We then
look for a peak above one and grow a connected mask around the strongest
nearby unsmoothed response. Both controls apply only to empty prior
predictions. A third experiment allows a replacement when the new mask
is disjoint from the old mask and covers less than 15% of the size of
the peak's expected region. That fraction, the smoothing widths and
the growth cutoffs are manual decisions. The method is a statistical
check on top of neural region discovery.

### Reproducing the size and patch experiments

Set `BOX` to the breakfast-box dataset directory. Run from the repository
root with the project environment active. Both checks use all 351 normal
training images and 62 normal validation images. Each runner finishes
the masks before reading the annotation and checks their PNG round trips
and pixel counts. Each audit compares counts against the previous archive.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for experiment in region_scale region_novelty region_context
do
  for seed in 42 7
  do
    python -m "normal_parts.${experiment}_check" "$BOX" "$seed" > "$experiment-$seed.json"
  done
  python - "$experiment" <<'PY'
import json
import sys
from pathlib import Path
name = sys.argv[1]
runs = {s: json.loads(Path(f"{name}-{s}.json").read_text()) for s in ("42", "7")}
Path(f"{name}.json").write_text(json.dumps({"breakfast_box": runs}))
PY
  python -m "normal_parts.${experiment}_results" "$experiment.json"
done
python -m unittest tests.test_region_scale tests.test_region_novelty tests.test_region_context
```

### Global versus regional calibration

The [patch archive](normal_parts_region_novelty_results.json) reports
seed 42 and seed 7. The earlier predictions reproduced all the counts
in the size comparison. Both calibrations use the same test images.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous scan | 86.96 / 87.17 | 86.54 / 86.46 | 84.89 / 83.80 | 36.20 / 33.42 | 40 / 45 | 6 / 3 |
| Global fallback | 86.94 / 87.16 | 86.53 / 86.45 | 84.84 / 83.74 | 37.23 / 34.44 | 38 / 43 | 8 / 5 |
| Regional fallback | 86.94 / 87.16 | 86.60 / 86.53 | 85.17 / 84.09 | 41.10 / 39.87 | 33 / 36 | 8 / 7 |
| Allow disjoint replacement | 86.94 / 87.23 | 86.66 / 86.97 | 85.44 / 85.99 | 41.80 / 41.36 | 34 / 35 | 8 / 7 |

The replacement recovered 2,919 of 4,310 pixels on image 029 at
seed 7. The previous mask contained 40,464 pixels with no overlap.
This one correction accounts for much of the gain at that seed.
On images 031 and 050, however, replacing a small alarm with a peak
elsewhere lost all overlap at both seeds. The regional cutoff also
increased clean alarms. Passing the three pooled targets at both seeds
therefore leaves important defects undetected.

## Checking evidence around visible objects

The [context check](normal_parts/region_context.py) asks two questions.

**Do different neighborhood sizes agree?** Before replacing a nonempty
prediction with a disjoint one, require the unsmoothed response and
both smoothed responses to exceed their normal limits within the same
learned region. Their peak positions may differ. This restriction
protects earlier detections when only one scale responds.

**What should the material between objects look like?** A color-only
pilot conditioned on observed brightness overlooked dark material
between visible objects. The new network predicts brightness alongside
two color differences. It sees image coordinates, displacement from
the closest learned center in units of the estimated radius, distances
to the two closest centers and the inferred type of the nearest object.
Normal images supply both inputs and prediction targets. The network
estimates a mean and uncertainty for each output. We compare the
standardized errors with normal validation maxima for two window sizes.

The local extension requires a wide response above twice its normal
limit and a nearby finer response above its own limit. We skip images
with a nonpositive landmark score or a mask that already covers at
least half a typical projected object. The growing step can add pixels
to a small detection. An empty-mask control tests how much the result
depends on this behavior. Distance ranges, smoothing, score thresholds
and the order of the checks are still manually selected. All of these
experiments used test failures to guide development.

### Results with spatial agreement and object context

The [context archive](normal_parts_region_context_results.json) matched
the prior counts for every test image at both seeds. The table gives
seed 42 and seed 7. Pooled scores include false positives on normal
images. The structural mean and miss count use the 90 structurally
defective boxes.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Regional novelty with replacement | 86.94 / 87.23 | 86.66 / 86.97 | 85.44 / 85.99 | 41.80 / 41.36 | 34 / 35 | 8 / 7 |
| Require agreement | 86.94 / 87.16 | 86.68 / 86.93 | 85.51 / 85.79 | 42.63 / 42.27 | 31 / 33 | 8 / 7 |
| Add context to empty masks | 86.94 / 87.16 | 86.76 / 86.96 | 85.86 / 85.96 | 44.40 / 43.20 | 29 / 32 | 8 / 7 |
| Also extend small masks | 86.94 / 87.17 | 86.88 / 87.11 | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 | 8 / 7 |

`RegionContext.learn(train, val, seed).predict(image)` uses the last row.
Mean logical Dice was 81.62% and 82.11%. Mean combined Dice was 63.36%
and 63.01%. The model missed one logical anomaly at each seed.

Agreement restored some overlap on images 031 and 050 at both seeds.
It also restored a false alarm of 7,690 pixels on normal image 023 at
seed 7, where the previous mask contained only 220 pixels. This explains
why the number of clean alarms can stay the same while pooled Dice falls.
The context extension covered 4,775 and 4,904 of 5,580 pixels on image
017, previously missed at both seeds. On image 016 it raised overlap
from 327 and 1,288 to 6,329 and 7,084 of 8,149 pixels.

Both seeds passed all three pooled targets on this development category.
About a third of structural defects still have no overlap. These results
do not establish performance on independent data, end-to-end learning
of all decision rules or transfer of the new checks to the other four
products.

## Tracking moving surfaces in the component scan

The partial context scan found all 142 logical anomalies at both seeds
but missed 70 of 94 damaged bottles. It was the only route still below
80% combined Dice. A landmark can tell us where a label is while saying
little about a scratch inside it. The comparison below tests whether
following the surface around each landmark helps.

`VariantScan.learn(train, val, seed)` uses the existing scan when it
cannot establish a fixed landmark inventory and multiple appearance
modes on the partial route. When these checks succeed, it reuses the
landmark motion model. It aligns normal views by each landmark and
measures where that alignment reduces variation within an appearance
group. These regions supply local frames for comparing surfaces. The
registered detector also includes context prediction, frame ranking
and pixel classification, so the comparison cannot isolate alignment
alone. A classifier trained on normal and synthetically altered regions
can recover a faint change if the detector reports neither an event nor
any anomalous pixels. No product name or hand-specified box is supplied.

Both fits used 335 normal training images and 54 normal validation
images. Each evaluation included all 330 test images. Values are pooled
Dice percentages at seeds 42 and 7. Clean images count toward false
positive pixels in each column.

| Prediction | Logical | Combined | Structural | Clean alarms |
|---|---:|---:|---:|---:|
| Previous partial context | 82.18 / 83.79 | 76.28 / 77.79 | 25.06 / 28.04 | 5 / 1 |
| Registered surfaces | 89.07 / 88.28 | 88.76 / 88.07 | 86.63 / 86.55 | 5 / 6 |
| With faint region recovery | 89.23 / 88.44 | 88.90 / 88.21 | 86.63 / 86.55 | 5 / 6 |
| Previous scan first, fill empty masks | 82.17 / 83.76 | 79.76 / 80.36 | 61.21 / 56.54 | 9 / 7 |
| Recovered view first, fill empty masks | 88.51 / 88.02 | 88.27 / 87.85 | 82.39 / 84.02 | 9 / 7 |
| Intersect when masks overlap, otherwise use previous row | 85.37 / 84.70 | 84.29 / 83.63 | 72.73 / 67.51 | 9 / 7 |

`VariantScan.predict` uses the recovered view when available. Recovery
changed only logical image 098, covering 9,273 and 9,110 of 10,263
defective pixels. Filling empty predictions with the previous scan
changed only clean images, adding four and one false alarms. Mean Dice
over defective images was 88.90% / 88.04% logical, 82.69% / 82.13%
combined and 73.30% / 73.21% structural. The sole zero-overlap defect
was structural image 070 at seed 7, with 144 annotated pixels.

Run each fit with the juice bottle directory as the dataset root.
The archive audit checks the previous prediction counts for every image
and recomputes scores from counts. Counts alone cannot verify mask shapes.

```bash
python -m normal_parts.variant_scan_check "$HOME/Downloads/juice_bottle" 42
python -m normal_parts.variant_scan_check "$HOME/Downloads/juice_bottle" 7
python -m normal_parts.variant_scan_results normal_parts_variant_scan_results.json
python -m unittest tests.test_variant_scan
```

This comparison reuses earlier surface models and selects the prediction
rule after inspecting benchmark results. It demonstrates a reproducible
improvement over the partial scan on this development set. The choice of
route remains engineered and transfer to unseen products remains open.

## Learning surface boundaries from nearby landmarks

The linked scan missed 67 and 72 of 85 structural defects in splicing
connectors. In images 062 and 063 at seed 42 it predicted 58,199 and
55,057 pixels for defects covering 7,905 and 7,780 pixels. Damage to one
support could trigger a much larger relationship alarm. Other damaged
supports triggered no alarm at all.

`SurfaceScan.learn(train, val, seed)` checks for two well separated
landmarks on the linked route. A small neural classifier learns to
distinguish locations near those landmarks from distant ones using
color and local variation at three scales. It sees equal numbers of
near and distant examples and skips the ambiguous band between them.
Training uses no defect labels, component masks or product identifiers.

The model groups the foreground into regions and fits oriented
rectangles. It requires two regions in at least 95% of both normal
splits. Each cross section contains four color averages ordered toward
the center of the learned layout. The detector compares these vectors
with a sample of normal training sections. The largest nearest-neighbor
distance on normal validation images sets the alarm threshold. After an
alarm, the local mask covers sections above half that threshold.

Extra regions are matched against typical training positions. Using
the strongest landmarks in the current image instead caused the model
to blame a normal support in image 050. The extra support had attracted
one of those landmarks. When no correction is available, the detector
keeps the previous scan. The other routes pass through unchanged.

Both refits used 360 training and 60 validation images, all normal.
Each run assessed all 312 test images. Values are percentages at seeds
42 and 7. Mean structural Dice gives each damaged image equal weight.

| Prediction | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|---:|
| Previous linked scan | 94.04 / 94.09 | 89.72 / 90.94 | 11.38 / 16.69 | 5.57 / 5.60 | 67 / 72 |
| Extra regions only | 94.04 / 94.09 | 89.87 / 91.18 | 16.24 / 20.15 | 7.70 / 6.87 | 66 / 72 |
| Mark entire affected region | 94.04 / 94.09 | 91.31 / 91.87 | 52.15 / 56.38 | 23.71 / 23.42 | 45 / 49 |
| Mark entire region for high average error | 94.04 / 94.09 | 91.55 / 92.04 | 54.20 / 58.10 | 24.14 / 23.50 | 45 / 49 |
| Mark affected sections | 94.04 / 94.09 | 92.36 / 92.73 | 62.50 / 66.10 | 28.72 / 27.41 | 45 / 49 |

The final three methods also handle extra regions. The average-error
control uses the highest average error among normal validation profiles.
All three recovered overlap on the same number of images. Marking only
affected sections improved precision. `SurfaceScan.predict` uses that
choice. Logical and clean counts matched the previous scan on every
image, including one false alarm among 119 clean images at both seeds.

Run the following with the extracted product directory as the argument.

```bash
python -m normal_parts.surface_scan_check "$CONNECTORS" 42
python -m normal_parts.surface_scan_check "$CONNECTORS" 7
python -m normal_parts.surface_scan_results normal_parts_surface_scan_results.json
python -m unittest tests.test_surface_scan
```

The check fits from images, round-trips binary masks through PNG and
counts overlap after prediction. The archive retains counts, learned
positions and calibration limits. It cannot certify pixelwise identity.
The experiments used benchmark feedback. The two-part assumption,
rectangle fit, sampling scales and mask expansion rule remain engineered.
Structural Dice is below 85% and more than half of the defective images
still have no structural overlap at both seeds.

## Following the appearance of a connection

The support surface check left 45 and 49 of 85 structural defects
without overlap at seeds 42 and 7. A damaged connection can still have
the right length, location and endpoints. The earlier texture network
already found three discolored connections. That information helped
avoid a missing-connection alarm but never reached the final mask.

The new scan uses the texture network trained on normal images to look
for a continuous strip between learned landmarks. Dynamic programming
selects a center at each step, rewarding texture coverage and penalizing
sudden movements. Each inner cross section is paired with the median
color of the observed strip. A nearest-neighbor comparison with normal
training sections allows dark printing on a normal wire to have a
different interpretation from a cut. A three-column median filter
reduces isolated responses. Thresholds for median color and local
appearance use the largest deviations on normal validation images.

If the median color is unfamiliar and every inner section exceeds its
limit, the detector highlights the path at its learned width. For local
damage it checks that median color error stays within twice the normal
limit and marks only the unusual sections. The two tests can disagree
near the threshold. Global changes take precedence. Neither test runs
over a whole-image alarm.

The first version required enough texture evidence to match the
previous minimum pixel count. Damaged segments themselves reduce this
evidence. The revised version accepts 80% of the lowest average path
confidence on normal validation images and requires at least three
unusual columns for a local alarm. They need not be adjacent. A weak
landmark could still direct the search toward a missing support.
The final checks require two positive landmark scores and separation
within the range measured on normal training and validation images.
Existing masks no larger than a strip spanning the two landmarks and
masks with an explicit relationship correction retain priority.

For the final prediction, a whole path that passes both texture checks
and the landmark checks can supersede an earlier compact mask. The rule
addresses a failure where a color change along the wire looked like
local damage to its attachment. The controls retain the earlier options
for comparison.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|---:|
| Previous support scan | 94.04 / 94.09 | 92.36 / 92.73 | 62.50 / 66.10 | 28.72 / 27.41 | 45 / 49 |
| Raw texture mask for a global color change | 93.95 / 94.09 | 92.47 / 92.84 | 65.40 / 68.66 | 32.34 / 30.79 | 41 / 46 |
| Follow the full path for a global change | 93.96 / 94.09 | 92.54 / 92.87 | 66.49 / 69.27 | 33.36 / 31.35 | 41 / 46 |
| Add local sections to empty predictions | 93.96 / 94.09 | 92.56 / 92.89 | 67.00 / 69.68 | 43.55 / 38.99 | 27 / 35 |
| Allow local sections to replace predictions | 93.79 / 93.86 | 92.57 / 92.80 | 69.30 / 71.55 | 45.36 / 40.07 | 27 / 34 |
| Require three unusual columns | 93.79 / 93.95 | 92.57 / 92.88 | 69.30 / 71.56 | 45.36 / 39.69 | 27 / 35 |
| Use average path confidence | 93.43 / 93.73 | 92.22 / 92.85 | 69.30 / 74.75 | 45.36 / 45.26 | 27 / 30 |
| Require credible endpoints | 93.64 / 94.09 | 92.50 / 93.20 | 71.04 / 74.75 | 46.38 / 45.26 | 27 / 30 |
| Protect compact masks and relationship alarms | 94.04 / 94.09 | 92.83 / 93.14 | 69.98 / 73.62 | 44.55 / 43.46 | 27 / 30 |
| Prioritize a confirmed whole path | 94.04 / 94.09 | 92.89 / 93.20 | 70.96 / 74.71 | 45.42 / 44.36 | 27 / 30 |

`PathScan.learn(train, val, seed).predict(image)` uses the last row.
All values are percentages or image counts for seeds 42 and 7. Both
runs used 360 normal training images, 60 normal validation images
and all 312 test images. The final change affected only structural
image 070. It increased overlap from 296 and 291 to 3,256 and 3,342 of
4,261 pixels. Logical and clean counts matched the prior support scan
on every image. Mean logical Dice was 84.06% and 83.70%, with one and
zero misses. Mean combined Dice was 67.05% and 66.38%. Each seed
flagged one of 119 clean images. Those false alarms contributed 13,984
and 10,860 pixels to the structural evaluation.

The refits reproduced all earlier controls for every image at each
seed. Masks were counted after binary PNG round trips. The saved
counts allow a score audit but cannot establish mask identity.
To repeat the experiment, point `CONNECTORS` at the extracted category.

```bash
python -m normal_parts.path_scan_check "$CONNECTORS" 42
python -m normal_parts.path_scan_check "$CONNECTORS" 7
python -m normal_parts.path_scan_results normal_parts_path_scan_results.json
python -m unittest tests.test_path_scan
```

The structural target remains open. Missing supports and background
clutter can still confuse the location checks. The texture predictor
learns from normal data, while path continuity, confidence margins
and the choice of which alarm takes precedence are engineered. These
choices used benchmark feedback. The comparison measures retrospective
progress on connectors and does not establish blind generalization.

## Separating loose material from a patterned backdrop

At seed 42 the largest errors after the path check were a loose
transparent part in structural image 048, a small defect in structural
image 024 and a false alarm on clean image 048. Together they accounted
for 49,531 of 154,773 incorrectly classified pixels in the structural
evaluation, including clean images. The first appeared over a repeating
mesh. In the other two images the spatial check reported an absent
component even though both foreground regions were visible.

The experiment compares two corrections on splicing connectors.

* **Check the absence prediction.** Require two positive landmarks at
  a normal separation and two regions from the learned foreground
  classifier. If the entire previous prediction equals the spatial
  vacancy mask, withdraw it. Preserve whole-image alarms and evidence
  of missing or additional connecting material.
* **Find loose material.** Sample patches far from the line segment
  joining the landmarks in normal training images. Learn ten principal
  components from those patches and measure distance to the nearest
  example in this representation. Set the boundary halfway between
  the 99th percentile of background distances to a second neighbor
  and the median foreground distance to the background collection.
  Decline the check if the two statistics overlap in the wrong order.
  Exclude the two detected supports and the neural texture path with
  a margin of 1.5 learned strip widths. The largest unexplained region
  must exceed both the largest clean validation remainder and the area
  of a square two strip widths across.

Two alternatives exposed important limitations. A nearest-neighbor
check of support size, attachment positions and strip color accepted
some wrong relationships as normal. At seed 42 it erased correct
overlap on logical images 001, 084 and 097. Trimming the remaining
foreground by half a strip width also discarded real defect pixels.
On structural image 046 it reduced overlap from 1,383 to 276 and from
1,423 to 323 pixels at seeds 42 and 7. Both alternatives are retained
as controls.

The comparison uses 360 normal training and 60 normal validation images
per fit. Each run evaluates 312 images. Scores are percentages at seeds
42 and 7. Structural misses count images with no overlap among 85
damaged examples. The pooled scores include clean false positives.

| Prediction | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous path scan | 94.04 / 94.09 | 92.89 / 93.20 | 70.96 / 74.71 | 45.42 / 44.36 | 27 / 30 | 1 / 1 |
| Check visible supports | 94.19 / 94.09 | 93.16 / 93.20 | 74.89 / 74.71 | 45.42 / 44.36 | 27 / 30 | 0 / 1 |
| Also accept nearby relationships | 93.80 / 94.09 | 92.96 / 93.20 | 77.63 / 74.77 | 45.22 / 44.22 | 31 / 32 | 0 / 1 |
| Loose material alone | 94.04 / 94.09 | 93.10 / 93.23 | 74.38 / 75.72 | 48.52 / 47.38 | 26 / 27 | 1 / 1 |
| Trim loose material | 94.04 / 94.09 | 93.09 / 93.22 | 73.97 / 75.31 | 47.27 / 46.12 | 26 / 27 | 1 / 1 |
| Nearby relationships and trimming | 93.80 / 94.09 | 92.99 / 93.22 | 78.18 / 75.31 | 47.12 / 45.99 | 27 / 28 | 0 / 1 |
| Visible supports and loose material | 94.19 / 94.09 | 93.37 / 93.23 | 78.58 / 75.72 | 48.52 / 47.38 | 26 / 27 | 0 / 1 |
| Also fill enclosed holes | 94.19 / 94.09 | 93.38 / 93.24 | 78.66 / 75.82 | 48.65 / 47.54 | 26 / 27 | 0 / 1 |

`PathBackdrop.learn(train, val, seed).predict(image)` uses the last row.
Filling holes increased overlap on image 046 from 1,383 to 1,716 and
from 1,423 to 1,729 of 2,326 pixels. On structural image 048 the final
prediction covered 2,839 and 2,969 of 3,578 defective pixels, up from
225 and zero. The change to pooled logical Dice at seed 42 came entirely
from removing a clean false alarm. Counts for all 108 logical defects
remained unchanged at both seeds. Mean combined Dice was 68.46% and
67.78%. Mean logical Dice was 84.06% and 83.70%.

Two full fits per seed reproduced the six common controls for every
image. The second fits added the final two comparisons. The evaluation
checks binary masks with PNG round trips. The archive stores counts
and calibration values, which cannot verify pixelwise mask identity.

```bash
python -m normal_parts.path_backdrop_check "$CONNECTORS" 42
python -m normal_parts.path_backdrop_check "$CONNECTORS" 7
python -m normal_parts.path_backdrop_results normal_parts_path_backdrop_results.json
python -m unittest tests.test_path_backdrop
```

This retrospective experiment still falls short of 85% structural
Dice. The visibility check cleared the false alarm on structural
image 024 without finding its defect. Clear separation from the normal
assembly matters because the exclusion margin can hide nearby damage.
The background model uses statistical patch comparisons alongside the
neural foreground and texture classifiers. The margins, eligibility
rules and decision to fill holes remain engineered. The experiment
does not measure performance on an unseen product.

## Discovering repeated sections within a support

The previous foreground scan had opposite errors on whole and partial
damage. On structural images 055–066 it missed 20,145 and 28,535 pixels
of affected supports at seeds 42 and 7. On images 073–084 it included
24,094 and 23,370 extra pixels around individual sections. These ranges
were used for diagnosis only. No image identifier enters the predictor.

The new fit takes each of the two regions found by the neural foreground
model and orients its local axes toward the center of the normal layout.
It compares the interior with shifted copies of itself. Both fits found
a peak at a spacing of 31 pixels on the 640-pixel evaluation grid.
Dividing observed heights by this spacing identified groups with two,
three and five sections. The number of groups and their sizes were
estimated from the training photos. Average image gradients supplied
the sides and the internal boundary of the repeating area.

Each section becomes a small color grid. Its nearest normal training
grid gives an appearance error, calibrated against the largest error
on normal validation images. When just one support appears abnormal,
the scan can localize individual sections. If every section is affected,
the prediction can include the entire support. Strong proposals require
twice the validation limit and overlap with a previous alarm.

A denoising network also learns to reconstruct normal sections after
random strips of their color grids are replaced with noise. It sees
no real defects during training. When both appearance and reconstruction
errors exceed the normal limits, the model can highlight portions of
a section. The restoration control adds these smaller predictions only
to empty masks. The seam check measures unusually dark gaps at the
interfaces between repeated sections. It requires every section of
the support to appear abnormal before expanding to the whole support.

The table reports percentages at seeds 42 and 7. Each fit used 360
normal training and 60 normal validation images. Evaluation covered
312 test images per seed. The structural misses are out of 85.

| Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|
| Previous background check | 94.19 / 94.09 | 93.38 / 93.24 | 78.66 / 75.82 | 48.65 / 47.54 | 26 / 27 | 0 / 1 |
| Individual sections only | 94.19 / 94.04 | 93.18 / 92.99 | 73.54 / 70.56 | 52.39 / 50.95 | 20 / 22 | 0 / 3 |
| Include whole supports | 94.19 / 94.04 | 93.61 / 93.41 | 83.53 / 80.17 | 54.98 / 53.31 | 20 / 22 | 0 / 3 |
| Require strong evidence and overlap | 94.19 / 94.09 | 93.67 / 93.63 | 84.03 / 83.35 | 52.38 / 51.97 | 26 / 27 | 0 / 1 |
| Also replace masks using reconstruction | 94.19 / 94.09 | 93.69 / 93.60 | 84.48 / 82.85 | 55.38 / 54.46 | 21 / 23 | 0 / 1 |
| Restore only empty masks | 94.19 / 94.09 | 93.69 / 93.63 | 84.48 / 83.49 | 55.38 / 54.88 | 21 / 23 | 0 / 1 |
| Check seams between sections | 94.19 / 94.09 | 93.76 / 93.67 | 85.99 / 84.21 | 56.22 / 55.19 | 21 / 23 | 0 / 1 |
| Align the outer edge | 94.19 / 94.09 | 93.77 / 93.68 | 86.25 / 84.51 | 56.29 / 55.26 | 21 / 23 | 0 / 1 |
| Confirm attachment pairs | 94.19 / 94.21 | 93.77 / 93.79 | 86.25 / 86.35 | 56.29 / 55.26 | 21 / 23 | 0 / 0 |

The seam check changed structural image 023 at both seeds. It recovered
7,706 of 8,628 pixels, up from 1,099 and 4,320. Aligning the whole mask
with the strongest nearby brightness transition on the outside edge
helped on fully affected supports.

The last control checks a position alarm by estimating which repeated
section the connection touches at either end. It compares colors near
each boundary with the most saturated part of the strip farther out.
It keeps pairs observed at least twice in training where each endpoint
is a most frequent partner of the other. Both fits learned the same
six pairings. A known pairing can withdraw a pure position alarm.
This changed only clean image 086 at seed 7, removing 10,860 false
positive pixels. That one image explains the rise from 84.51% to
86.35% structural Dice. Every logical defect retained its earlier counts.

`RepeatSurface.learn(train, val, seed).predict(image)` selects the last
row. Mean logical Dice was 84.06% and 83.70%, with one and zero misses.
Mean combined Dice reached 71.83% and 71.18%. These results clear all
three pooled targets for this category at both seeds. About a quarter
of the structural defects still have no overlap. The selection rules,
grid size and search margins are engineered. Development used benchmark
feedback, and the zero false alarms apply only to the 119 clean test
images in this category.

The first two fits at each seed reproduced counts for all six shared
controls on every test image. The second fits added the seam, edge
and attachment comparisons. Run the comparison and selected predictor
with the extracted category directory named `splicing_connectors`.
The archive contains counts and learned geometry. Agreement of counts
does not establish pixelwise identity.

```bash
for seed in 42 7; do
    python -m normal_parts.repeat_surface_check "$CONNECTORS" "$seed"
    python -m normal_parts.repeat_surface_replay "$CONNECTORS" "$seed"
done
python -m normal_parts.repeat_surface_results normal_parts_repeat_surface_results.json
python -m unittest tests.test_repeat_surface
```

A third fit from the source images at each seed ran the selected
`predict` method. Both fits recovered the six archived attachment
associations and reproduced all 624 image-level triples of annotated,
overlapping and predicted pixel counts after a binary PNG round trip.

## Checking apparent vacancies and duplicates against normal shapes

On pushpins the earlier scan localized every logical defect at least
partially. Its structural predictions missed 67 of 81 defects at seed 42
and 64 at seed 7. A whole compartment could be marked when a pin was
bent or stained. A foreign object beside a normal pin could cause both
objects to be marked. At seed 7 the scan predicted 134,759 structural
pixels against 32,867 annotated pixels. This made the choice of *what*
to mark a higher priority than refining the edges of existing masks.

The experiment reuses the foreground network and spatial assignments
learned from normal images. It aligns isolated foreground components
by their principal axes and averages the silhouettes. Rotations of
this average give candidate poses. Training examples also determine
the usual component area, how much of a bounding rectangle is filled,
and a lower reference score for matching the silhouette.

When one compartment has excess material, the detector fits one normal
component and checks whether the remainder resembles another. If it
does, the earlier duplicate prediction stands. Otherwise the detector
marks the unexplained material. For an apparent vacancy it checks for
visible foreground within the same compartment and for missing
background structure. Connected patches of colors absent from normal
training images provide separate evidence for local surface changes.
The color check uses a validation maximum and a minimum size relative
to the learned component area.

A rejected version checked only the number of visible components across
the entire image. It lost all overlap on 34 and 35 logical defects at
the two seeds. A surplus in one compartment could mask a shortage
elsewhere. The revised check uses the learned spatial assignments
and preserves alarms involving multiple compartments or large surpluses.
The other branches of the shared predictor pass through unchanged.

| Seed | Method | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---|---:|---:|---:|---:|---:|
| 42 | Previous | 87.91% | 86.92% | 29.19% | 8.82% | 67/81 |
| 42 | Local shape check | 88.21% | 87.90% | 60.67% | 35.96% | 45/81 |
| 7 | Previous | 87.80% | 85.24% | 15.10% | 8.77% | 64/81 |
| 7 | Local shape check | 87.80% | 87.46% | 58.46% | 35.63% | 45/81 |

Both seeds retained overlap on all 91 logical defects and left all
138 clean images unmarked. Only one logical prediction changed, at
seed 42. For a missing divider, the mask shrank from 14,712 to 1,498
pixels and overlap grew from 402 to 1,415 pixels. Mean logical Dice
reached 84.33% and 83.41%.

The structural target remains unmet. At both seeds, all 36 structural
hits were in images 029 through 064. The other 45 received empty masks.
The new checks find stains and foreign material. They still lack a
prediction of what extends beyond the visible body, especially when
a thin part is bent or an end is broken. A useful next experiment
would learn the expected surrounding image conditional on the visible
body and its pose, then measure missing and displaced pixels separately.

Training used 372 normal images and calibration used 69 normal images.
The thresholds, alignment procedure and decision rules are engineered.
Inspection of benchmark failures informed development, so these results
are retrospective. The experiment does not establish blind generalization
or fully neural reasoning.

Reproduce with the extracted pushpins directory as `$PUSHPINS`.

```bash
for seed in 42 7; do
    python -m normal_parts.repeated_material_check "$PUSHPINS" "$seed"
    python -m normal_parts.repeated_material_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.repeated_material_results normal_parts_repeated_material_results.json
python -m unittest tests.test_repeated_material
```

Two independent fits per seed produced byte-identical JSON reports
within each seed. The archive contains 620 image records across both
seeds. Each mask passed a lossless PNG round trip and a separate pixel
recount. The archived prior counts matched the previous logical scan on
every image. The report comparison checks counts, not mask identity
between independent fits.

## Predicting missing and bent parts from the visible body

The previous pushpin model returned an empty mask for 45 structural
defects at each seed. It could locate unexpected colors and extra
material, but a missing end leaves ordinary background in the photograph.
This experiment asks what should be visible beyond each component.

1. Estimate a dominant color direction from high-confidence neural
   foreground pixels. Align components along their principal axis,
   pointing toward the half with more foreground. The median normal
   crop reveals a narrower extension beyond the colored body.
2. Locate that extension in normal crops using local brightness contrast.
   Use the observed direction as a training target for a small neural
   network. Its inputs describe the central color profile, orientation,
   location and spread of the body. The extension lies outside the input
   crop. Learn its typical colors from the central trace and adjacent
   background samples.
3. Calibrate body length and line continuity on normal validation images.
   If a body is shortened, fit the normal silhouette to the remaining
   fragment and mark missing material. If the body is intact but the
   extension is interrupted, compare its expected position with the
   visible trace. A bent part can have both missing and displaced pixels.
4. Only attempt completion on an empty prior mask. Compare the body
   check alone, a straight continuation along the estimated axis, and
   the learned direction correction. All three share the same upstream
   model, calibration and evaluation images.

The experiment uses 372 defect-free training images and 69 normal
validation images. Annotations are used for retrospective evaluation.
Inspection of benchmark errors influenced the choice of approach and
thresholds. Component alignment, the trace search, and the decision
rules remain engineered. The regressor learns a direction correction,
not the entire detection procedure.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 60.67% | 35.96% | 45/81 | 87.90% |
| 42 | Complete body | 68.89% | 49.77% | 29/81 | 87.96% |
| 42 | Add straight extension | 72.93% | 69.77% | 4/81 | 88.00% |
| 42 | Learn direction | 73.45% | 70.86% | 4/81 | 88.00% |
| 7 | Previous | 58.46% | 35.63% | 45/81 | 87.46% |
| 7 | Complete body | 66.87% | 49.46% | 29/81 | 87.53% |
| 7 | Add straight extension | 71.04% | 69.61% | 4/81 | 87.57% |
| 7 | Learn direction | 71.55% | 70.59% | 4/81 | 87.57% |

All 91 logical counts stayed unchanged at each seed, with pooled logical
Dice of 88.21% and 87.80%. None of the 138 clean images triggered an
alarm. Both seeds missed structural images 005, 011, 024 and 067. Even
among hits, a fragment against a divider in 015 was poorly oriented.
The neural correction improved pooled structural Dice by about half a
point over the straight continuation. Most of the gain came from
adding body and extension completion.

The 85% structural target remains unmet. Images 045–064, containing
foreign objects, account for 8,707 of 17,127 incorrect structural pixels
at seed 42 and 10,178 of 18,585 at seed 7. Color novelty often covers
only part of an object. Extra foreground can also include the normal
component beside it. These cases are the largest remaining source of
pixel error despite positive overlap on every one of them.

```bash
for seed in 42 7; do
    python -m normal_parts.axis_completion_check "$PUSHPINS" "$seed"
    python -m normal_parts.axis_completion_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.axis_completion_results normal_parts_axis_completion_results.json
python -m unittest tests.test_axis_completion
```

Two independent fits per seed produced byte-identical reports within
each seed, covering 620 image records and four masks per record. Each
mask passed a lossless PNG round trip and pixel recount. The comparison
between fits verifies the recorded counts and calibration, not identity
of the individual masks across runs.

## Completing partial foreign-object masks

The previous error breakdown identified foreign objects as the largest
remaining source of incorrect pixels. Inspection revealed two different
errors. Color novelty marked only a fraction of some unfamiliar objects.
A loose object beside an expected component could be merged with it.

For a connected color alarm, the model checks whether the material fits
the learned normal silhouette and whether a narrow extension continues
in the fitted direction. Visible normal-colored material inside the fit
is evidence of a stain on an otherwise normal component. In that case
the smaller alarm is retained. For ambiguous excess material, the model
uses the observed normal component to exclude occupied pixels and
retains a coherent residual. Relative size checks protect true duplicates.
These are engineered decisions using the preceding learned appearance
model. No new network was trained for this step.

| Seed | Method | Structural Dice | Mean structural Dice | Combined Dice |
|---|---|---:|---:|---:|
| 42 | Previous | 73.45% | 70.86% | 88.00% |
| 42 | Complete unfamiliar shapes | 78.70% | 73.70% | 88.07% |
| 42 | Also separate loose material | 81.98% | 74.94% | 88.12% |
| 7 | Previous | 71.55% | 70.59% | 87.57% |
| 7 | Complete unfamiliar shapes | 76.87% | 73.45% | 87.64% |
| 7 | Also separate loose material | 81.88% | 75.03% | 87.72% |

At both seeds, 18 structural predictions changed. All were among
images 045–064. Incorrect pixels in that group fell from 8,707 to 3,383
at seed 42 and from 10,178 to 3,390 at seed 7. Both runs retained the
previous logical predictions, zero clean alarms and four structural
misses. Structural Dice remains below 85%. Results reflect retrospective
experimentation on this benchmark.

```bash
for seed in 42 7; do
    python -m normal_parts.foreign_completion_check "$PUSHPINS" "$seed"
    python -m normal_parts.foreign_completion_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.foreign_completion_results normal_parts_foreign_completion_results.json
python -m unittest tests.test_foreign_completion
```

Independent refits of the selected predictor reproduced the calibration,
learned extension range and every archived pixel count across both seeds
and all 310 images per seed after a binary PNG round trip.

## Checking individual ends and short fragments

Four structural images still had empty predictions at both seeds. Three
had lost part of an end while retaining nearly normal body length. For
each end independently, the detector shifts the learned silhouette to
find the closest local match. It gives more weight to missing pixels
away from the central axis and compares the residual with the largest
normal validation error plus a margin. A separate fragment check
uses the short visible trace adjacent to a broken end to orient it
when a longer trace could be obscured. It also checks for barriers
before projecting a missing extension.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 81.98% | 74.94% | 4/81 | 0/138 |
| 42 | Refine fragments | 83.33% | 75.91% | 4/81 | 0/138 |
| 42 | Check ends | 83.74% | 78.42% | 1/81 | 0/138 |
| 7 | Previous | 81.88% | 75.03% | 4/81 | 0/138 |
| 7 | Refine fragments | 83.28% | 76.03% | 4/81 | 0/138 |
| 7 | Check ends | 83.41% | 78.44% | 1/81 | 1/138 |

The local check recovered images 005, 011 and 024 at both seeds.
The remaining miss in 067 contained a shallow bend. At seed 7 the
new check flagged a clean pin partly hidden by a divider in 032.
The pooled scores include any predicted pixels on clean images.
The predictions on logical defects stayed unchanged.

```bash
for seed in 42 7; do
    python -m normal_parts.terminal_completion_check "$PUSHPINS" "$seed"
    python -m normal_parts.terminal_completion_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.terminal_completion_results normal_parts_terminal_completion_results.json
python -m unittest tests.test_terminal_completion
```

## Separating stationary boundaries from bent extensions

A bent extension can touch a divider. Following connected pixels then
marks the divider too. This check aligns the median training backdrop
to the observed image and excludes visible stationary material from
completion masks. For otherwise silent predictions, a quadratic fit
to a narrow intensity ridge measures curvature. A strong but gently
curved line can pass the previous continuity check.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 83.74% | 78.42% | 1 | 0 |
| 42 | Exclude stationary material | 84.46% | 78.26% | 2 | 0 |
| 42 | Also measure curvature | 84.52% | 78.93% | 1 | 0 |
| 7 | Previous | 83.41% | 78.44% | 1 | 1 |
| 7 | Exclude stationary material | 84.43% | 78.43% | 2 | 0 |
| 7 | Also measure curvature | 84.27% | 79.11% | 1 | 1 |

The unchanged miss counts hide a tradeoff. Both seeds recovered 067
but suppressed the correct endpoint prediction in 024. Seed 7 stopped
flagging clean image 032 but flagged 008 for curvature. Two independent
fits per seed produced identical reports covering 620 image records.
These results motivated a separate check for exposed background at a
suspected missing end.

```bash
for seed in 42 7; do
    python -m normal_parts.axis_backdrop_check "$PUSHPINS" "$seed"
    python -m normal_parts.axis_backdrop_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.axis_backdrop_results normal_parts_axis_backdrop_results.json
python -m unittest tests.test_axis_backdrop
```

## Aligning missing material to the surviving centerline

The previous comparison showed that excluding a divider could erase
a real defect. The revised check tests whether the suspected missing
end exposes dark background. An intact part hidden behind a bright
divider can look short without exposing that background. The detector
also requires one pixel of additional curvature beyond the validation
maximum before drawing a new mask.

The last comparison fits a line through the surviving material of a
fragment. Where little remains, the detector estimates the direction
from the short visible segment near the break. It projects the expected
shape along that direction. This matters because a small angular error
near the break can shift the predicted tip by several pixels.

| Seed | Method | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---|---:|---:|---:|---:|
| 42 | Previous | 84.52% | 78.93% | 1 | 0 |
| 42 | Check visibility | 84.68% | 79.99% | 0 | 0 |
| 42 | Align centerline | 85.53% | 80.87% | 0 | 0 |
| 7 | Previous | 84.27% | 79.11% | 1 | 1 |
| 7 | Check visibility | 84.61% | 80.06% | 0 | 0 |
| 7 | Align centerline | 85.33% | 80.84% | 0 | 0 |

For 32,867 annotated structural pixels, seed 42 predicted 31,739
and overlapped 27,630. Seed 7 predicted 31,365 and overlapped 27,406.
The resulting pooled structural Dice exceeded 85% by only 0.53 and
0.33 percentage points. Mean structural Dice remained below 85%.
There was some overlap on all 81 structural and 91 logical defects,
with no alarms on 138 clean images. Logical Dice was 88.21% and 87.80%.
Combined Dice was 88.17% and 87.77%. Independent fits produced
byte-identical reports within each seed, including all 620 image
records across the two seeds. The checks compare mask pixel counts,
not bitwise equality of the masks across fits.

This remains a hybrid experiment. The direction regressor uses
automatically measured training targets. Visibility thresholds,
geometric matching and the sequence of checks were manually designed.
Test failures informed their development, including the choice of
curvature margin. Reproduction on these images does not establish
performance on new production data.

```bash
for seed in 42 7; do
    python -m normal_parts.axis_refinement_check "$PUSHPINS" "$seed"
    python -m normal_parts.axis_refinement_replay "$PUSHPINS" "$seed"
done
python -m normal_parts.axis_refinement_results normal_parts_axis_refinement_results.json
python -m unittest tests.test_axis_refinement
```

## Replaying one predictor across five products

The [replay command](normal_parts/component_replay.py) refits
`AxisRefinement.learn(train, val, seed)` and calls `predict(image)`
for each test photograph. Neither call receives a product identifier.
The evaluator loads the reference counts after prediction. It verifies
the entire test image set and requires an exact match on the number of
annotated, overlapping and predicted pixels for each image. A binary
PNG round trip independently checks each prediction before comparison.

The reference for each category is the last component experiment
selected for that branch. The results are development benchmarks.
Replaying the same implementation across products tests integration
and reproducibility. It does not show blind generalization to a sixth
product or establish that a neural network learned the selection rules.

| Product | Seed | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses | Clean alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | 42 | 89.23% | 88.90% | 86.63% | 73.30% | 0/94 | 5 |
| Juice bottle | 7 | 88.44% | 88.21% | 86.55% | 73.21% | 1/94 | 6 |
| Breakfast box | 42 | 86.94% | 86.88% | 86.38% | 46.53% | 29/90 | 8 |
| Breakfast box | 7 | 87.17% | 87.11% | 86.59% | 45.40% | 32/90 | 7 |
| Screw bag | 42 | 96.59% | 96.17% | 74.64% | 57.32% | 21/82 | 3 |
| Screw bag | 7 | 95.11% | 94.72% | 74.43% | 59.36% | 19/82 | 4 |
| Pushpins | 42 | 88.21% | 88.17% | 85.53% | 80.87% | 0/81 | 0 |
| Pushpins | 7 | 87.80% | 87.77% | 85.33% | 80.84% | 0/81 | 0 |
| Splicing connectors | 42 | 94.19% | 93.77% | 86.25% | 56.29% | 21/85 | 0 |
| Splicing connectors | 7 | 94.21% | 93.79% | 86.35% | 55.26% | 23/85 | 0 |

Each category has three pooled targets. Logical and combined Dice
must each exceed 80%, and structural Dice must exceed 85%. Pooling
sums the pixel counts before computing Dice. Combined Dice includes
both defect classes and clean images. Mean structural Dice averages
individual defective-image scores. A miss means zero intersection
between the prediction and the annotated region.

```bash
for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
    for seed in 42 7; do
        python -m normal_parts.component_replay "$root" "$seed"
    done
done
python -m unittest tests.test_component_replay
```

The [fresh fits](normal_parts_component_replay_results.json) matched all
3,136 archived per-image count triples across both seeds. Matching counts
does not guarantee identical masks. Four products cleared all three
pooled targets at both seeds. Screw-bag structural Dice was the sole
shortfall, leaving 14 of 15 targets met per seed. Mean structural Dice
remained below 85% for every product. These runs reproduce a retrospective
benchmark and leave generalization to unseen products open.

## Recovering missing attachments in screw bags

When an attachment is missing, a detector looking for the attachment
itself can return an empty mask. Can the surviving shaft tell us where
the attachment should have been? We fitted a texture network on normal
images and learned the typical attachment direction and size. We required
exactly one of two landmarks to exceed the tenth percentile of the
second landmark's normal validation score (2.832 and 2.633 at seeds
42 and 7). We also tested excluding compact objects from texture training
to reduce confusion with nearby hardware.

We ran both candidates on all 341 test images per seed. We then used
[their pixel counts](normal_parts_attachment_transfer_results.json)
and the [prior scan](normal_parts_part_contrast_results.json) to evaluate
two decisions. A fallback keeps any nonempty prior prediction. Giving
the candidate priority keeps any nonempty attachment prediction instead.
Neither decision uses the annotation. This separate experiment leaves
the five-product predictor unchanged.

| Method | Structural Dice (42 / 7) | Mean structural Dice (42 / 7) | Misses out of 82 (42 / 7) |
|---|---:|---:|---:|
| Prior scan | 74.64% / 74.43% | 57.32% / 59.36% | 21 / 19 |
| Fallback with all objects | 75.11% / 75.29% | 58.34% / 61.33% | 20 / 17 |
| Fallback excluding compact objects | 75.13% / 75.29% | 58.35% / 61.33% | 20 / 17 |
| Candidate first with all objects | 74.98% / 75.20% | 58.27% / 61.33% | 20 / 17 |
| Candidate first excluding compact objects | 75.01% / 74.53% | 58.32% / 60.34% | 20 / 18 |

Both fallback variants improved structural localization at both seeds.
Excluding compact objects added at most 0.02 percentage points. Keeping
the prior prediction when the two disagree mattered more. Logical Dice
and clean alarm counts stayed unchanged. The remaining gap exceeds nine
percentage points even with the fallback.

Run each fit and audit the archived controls with the following commands.

```bash
for seed in 42 7; do
    python -m normal_parts.attachment_transfer_check "$SCREWS" "$seed"
done
python -m normal_parts.attachment_transfer_results normal_parts_attachment_transfer_results.json
python -m unittest tests.test_attachment_transfer
```

## Testing whether material color explains missed hardware

Several missed objects resembled the normal hardware. We trained a
segmentation network on normal crops by copying high-intensity regions,
changing their intensity and tint, and predicting the pasted pixels.
The color input emphasized differences between channels. A grayscale
control used the same training examples. Each cutoff was the largest
pooled response on normal training and validation images.

The [341-image comparisons](normal_parts_material_shift_results.json)
showed limited additional information. The tables here give seeds 42
and 7 in that order. A fallback acts only when the earlier scan is empty.
A priority rule replaces earlier predictions wherever the candidate fires.

| Rule | Structural Dice | Structural misses | Logical Dice |
|---|---:|---:|---:|
| Previous scan | 74.64% / 74.43% | 21 / 19 | 96.59% / 95.11% |
| Grayscale fallback | 74.04% / 74.43% | 21 / 19 | 96.58% / 95.11% |
| Color fallback | 74.64% / 74.43% | 21 / 19 | 96.59% / 95.11% |
| Grayscale priority | 70.19% / 51.57% | 21 / 20 | 96.46% / 93.47% |
| Color priority | 74.71% / 74.53% | 21 / 19 | 96.57% / 95.11% |

Color priority replaced a correct localization on logical image 019 at
seed 42 with 1,364 unrelated pixels. Neither representation recovered
a previously missed structural image as a fallback. We left this model
out of the combined detector.

```bash
for seed in 42 7; do
    python -m normal_parts.material_shift_check "$SCREWS" "$seed"
    python -m normal_parts.material_shift_check "$SCREWS" "$seed" --gray
done
python -m normal_parts.material_shift_results normal_parts_material_shift_results.json
python -m unittest tests.test_material_shift
```

## Estimating the intact outline from the rest of the product

On a long tear, local reconstruction followed the damaged edge for
part of its length. To estimate the intact edge from more distant
evidence, [OutlineDistance](normal_parts/outline_distance.py) converts
each normal silhouette to a field of signed distances from its boundary.
It fits principal components to variation around the mean boundary.
For a new image it fits those components six times, reducing the weight
of locations where the observation disagrees strongly with the fit.
This lets intact regions guide the estimate when part of an edge is gone.

The score sums squared depth inside the expected silhouette over each
connected gap, clipping depth at five reduced-resolution pixels. A control
also weights the score by texture along the gap boundary. Each cutoff is
the largest score on normal training and validation images. The strongest
gap above this cutoff takes priority over the earlier mask.

The [outline comparison](normal_parts_outline_distance_results.json)
uses one deterministic fit per rank against each of the two previous
neural runs. Structural Dice includes false positives on clean images.

| Variation modes | Depth alone (42 / 7) | Depth with texture (42 / 7) |
|---|---:|---:|
| 4 | 75.38% / 75.28% | 73.03% / 72.92% |
| 6 | 72.41% / 72.52% | 73.00% / 72.90% |
| 10 | 73.09% / 73.17% | 73.07% / 72.98% |

Four modes with depth alone increased overlap on image 009 from
2,933 and 2,849 pixels to 4,312 of 5,008 pixels. The texture variant
replaced a useful prediction on 057 with 3,374 unrelated pixels. More
flexible fits also fired on 057. Rank selection used these development
results. This is a statistical model with engineered settings and assumes
a visible silhouette against a dark background.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for rank in 4 6 10; do
    python -m normal_parts.outline_distance_check "$SCREWS" "$rank"
done
python -m normal_parts.outline_distance_results normal_parts_outline_distance_results.json
python -m unittest tests.test_outline_distance
```

## Combining outline and attachment recovery

[MobileCompletion](normal_parts/mobile_completion.py) fits both additions
when the earlier scan selects a mobile inventory from normal training
images. A four-mode outline prediction has first priority. If neither
the outline nor the previous detector marks anything, the attachment
model checks for a missing end. We used the version trained with all
objects because the exclusion control added little.

[Fresh fits](normal_parts_mobile_completion_results.json) matched all
three expected count triples (prior, outline, full) on every one of
341 test images per seed. The check encoded and decoded each mask as
PNG before counting the pixels. Count agreement alone cannot establish
that masks from different runs are pixel-identical.

| Predictor | Structural Dice | Mean structural Dice | Structural misses | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 74.64% / 74.43% | 57.32% / 59.36% | 21 / 19 | 96.17% / 94.72% |
| With outline | 75.38% / 75.28% | 57.64% / 59.76% | 21 / 19 | 96.18% / 94.74% |
| With both | 75.85% / 76.14% | 58.65% / 61.73% | 20 / 17 | 96.19% / 94.75% |

Logical Dice remained 96.59% and 95.11%. Clean alarms stayed at three
and four. These are screw-bag experiments, separate from the earlier
five-product replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_completion_check "$SCREWS" "$seed"
done
python -m normal_parts.mobile_completion_results normal_parts_mobile_completion_results.json
python -m unittest tests.test_mobile_completion
```

## Comparing local appearance at two scales

On structural image 060, the detector marked only 107 and 122 of
1,259 affected pixels. Color alone had provided little additional
coverage. We compared combinations of color, brightness, texture and
edge direction with 500 sampled patches per normal training image.
At each scale the largest pooled nearest-neighbor distance on normal
validation images sets the alarm cutoff. Connected areas grow above
55% (wide) or 85% (tight) of that cutoff.

[PatchPair](normal_parts/patch_distribution.py) uses 9 and 21 pixel
windows. If the prior mask is empty it accepts the wider region from
the larger window. If the tight region from that window is more than
four times the prior area it replaces the fragment. Otherwise an
expansion needs both peaks above twice their cutoffs and similar
areas across scales (smaller at least 85% of larger). This tests area
agreement only. Two areas of similar size can be in different locations.

We generated [independent patch masks](normal_parts_patch_distribution_results.json)
on all 341 images at both seeds. The audit chooses a whole mask from
the recorded sizes and peaks before scoring the resulting counts. These
are replay estimates for the combined decision. The individual scans
were fitted separately.

| Method | Structural Dice | Mean structural Dice | Misses out of 82 |
|---|---:|---:|---:|
| Outline and attachment | 75.85% / 76.14% | 58.65% / 61.73% | 20 / 17 |
| Large window fallback | 76.18% / 76.14% | 60.20% / 61.73% | 18 / 17 |
| Large window fragment correction | 76.09% / 76.27% | 59.30% / 62.14% | 20 / 17 |
| Two scales | 76.54% / 76.98% | 60.44% / 62.12% | 18 / 17 |

The two-scale decision preserved logical Dice and clean alarm counts.
Combined Dice was 96.19% and 94.76%. The two additional recoveries
at seed 42 did not repeat at seed 7. These manually selected features
and decision rules still fall short of automatic neural reasoning.
Development used test feedback and the structural target remains open.

```bash
for seed in 42 7; do
    for width in 9 21; do
        python -m normal_parts.patch_distribution_check "$SCREWS" "$seed" "$width"
    done
done
python -m normal_parts.patch_distribution_results normal_parts_patch_distribution_results.json
python -m unittest tests.test_patch_distribution
```

## Separating touching shafts and locating a damaged end

Two failure modes appeared when reviewing screw-bag structural errors.
On image 030, neighboring components were joined in the predicted
texture mask. On 040, a damaged end was narrower than the other end,
so the width rule put every predicted pixel on the wrong side.

[EndpointContext](normal_parts/endpoint_context.py) keeps only the
high-confidence core of the neural texture prediction (logit above two)
when proposing axes. It uses normal validation images to estimate the
appearance of the free tip opposite a detected landmark. After aligning
the axes, it takes the median tip image and measures the typical offset
from texture support to landmark center. It uses the learned offset when
one end matches the free tip poorly, below the tenth percentile of normal
similarities. When both ends look like normal tips, the width rule
determines which end receives the projected attachment.

The endpoint prediction can fill a blank mask. Replacing a nonempty
mask requires both an alarm from the earlier logical scan and a second
landmark score below the lowest normal validation value. This preserves
independent surface detections. No part names or annotation coordinates
enter the fit. Thresholds and priority rules were chosen manually.

[Replaying these decisions](normal_parts_endpoint_context_results.json)
over the two-scale patch masks gave the following percentages at seeds
42 and 7. The first three alternatives give any new proposal priority.

| Decision | Structural Dice | Mean structural Dice | Misses out of 82 |
|---|---:|---:|---:|
| Previous | 76.54 / 76.98 | 60.44 / 62.12 | 18 / 17 |
| Width | 76.29 / 77.25 | 61.45 / 62.16 | 17 / 17 |
| Tip template | 76.11 / 77.05 | 61.07 / 61.75 | 17 / 17 |
| Conditional tip template | 76.35 / 78.09 | 61.29 / 63.01 | 17 / 16 |
| Also require a weak landmark for replacements | 76.99 / 78.10 | 62.23 / 63.02 | 16 / 16 |
| Also preserve independent surface alarms | 77.76 / 78.77 | 63.25 / 63.99 | 15 / 15 |

Both runs recovered 1,120 of 1,459 pixels on 030 and about 1,190 of
2,201 pixels on 040. Image 036 illustrates the risk of filling an
empty mask. At seed 42 the proposal added 1,226 false pixels without
overlapping the 32-pixel defect. Logical Dice and clean alarms were
unchanged.

```bash
for seed in 42 7; do
    python -m normal_parts.endpoint_context_check "$SCREWS" "$seed"
done
python -m normal_parts.endpoint_context_results normal_parts_endpoint_context_results.json
python -m unittest tests.test_endpoint_context
```

## Searching for an extra instance after accounting for the inventory

On image 072, one seed found a foreign component while the other
marked 3,213 unrelated pixels. [MotifSurplus](normal_parts/motif_surplus.py)
first matches the learned average component in grayscale. It checks
whether the neural classifier assigns those instances the expected
counts. If so, it searches outside the matched locations for another
instance. Each scale group has a cutoff set by the largest match on
normal validation images.

We compared matching at the learned size, searching for enlarged copies
and checking whether the extra instance was farther from normal training
examples than any validation component. All three produced additional
clean alarms. The restricted rule only narrows a larger existing mask
when the earlier logical detector is silent and a normal-scale match
exceeds its cutoff.

| Decision | Logical Dice | Structural Dice | Clean alarms |
|---|---:|---:|---:|
| Previous | 96.59 / 95.11 | 77.76 / 78.77 | 3 / 4 |
| Learned size | 96.39 / 94.95 | 76.62 / 77.20 | 8 / 8 |
| Enlarged copies | 93.31 / 92.77 | 73.97 / 75.47 | 6 / 8 |
| Appearance distance check | 94.30 / 92.74 | 73.72 / 73.74 | 11 / 12 |
| Restricted replacement | 96.60 / 95.12 | 78.88 / 78.80 | 3 / 4 |

The [per-image controls](normal_parts_motif_surplus_results.json)
show a narrow gain. Only structural image 072 and logical image 048
changed at each seed. The structural overlap on 072 rose from zero to
830 pixels at seed 42. At seed 7 it fell from 979 to 841, while the
prediction shrank from 1,662 to 1,178 pixels. This explains why pooled
Dice rose slightly even as overlap fell.

```bash
for seed in 42 7; do
    python -m normal_parts.motif_surplus_check "$SCREWS" "$seed"
done
python -m normal_parts.motif_surplus_results normal_parts_motif_surplus_results.json
python -m unittest tests.test_motif_surplus
```

## Repeating the complete mobile detector

[MobileContext](normal_parts/mobile_context.py) fits the outline,
attachment, patch, endpoint and extra-instance models from normal
images. The [fresh runs](normal_parts_mobile_context_results.json)
reproduced the independent controls for all 341 screw-bag test images
at each seed. The audit compares annotated area, intersection and
predicted area after a PNG round trip for five outputs per image,
including the earlier logical scan. Counts do not uniquely identify masks.

| Stage | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|
| Outline and attachment | 75.85 / 76.14 | 58.65 / 61.73 | 20 / 17 |
| Two-scale patches | 76.54 / 76.98 | 60.44 / 62.12 | 18 / 17 |
| Endpoint context | 77.76 / 78.77 | 63.25 / 63.99 | 15 / 15 |
| Restricted extra instance | 78.88 / 78.80 | 64.19 / 64.03 | 14 / 15 |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_context_check "$SCREWS" "$seed"
done
python -m normal_parts.mobile_context_results normal_parts_mobile_context_results.json
python -m unittest tests.test_mobile_context
```

## Learning where material should be absent

A component can be in the right place and still have a blocked opening.
The location of that opening changes with the part. We align normal
instances and use the neural type predictions to select their learned
prototypes. Thresholding each prototype identifies dark regions that
are fully enclosed by brighter material. This assumes a visible opening
and a repeatable, aligned appearance.

[CompactInterior](normal_parts/compact_interior.py) measures brightness,
intensity variation and texture away from the boundary. Its joint alarm
requires two measurements above their respective maxima across all
normal training and validation examples. [InteriorNet](normal_parts/interior_net.py)
instead copies material from other normal component views into the
opening with different offsets and contrast. Half of each training
batch stays unchanged. A convolutional network predicts the artificially
blocked region. We average its logits in each opening and apply the
highest normal score as a cutoff. Both methods project the whole
opening when they fire. Their intersection retains only pixels marked
by both.

[Independent fits and a repeat](normal_parts_interior_net_results.json)
include both sets of counts and a fresh pixel-level intersection.
The repeat matched every individual count triple and normal cutoff.
The table reports each proposal taking priority over the mobile detector.

| Method | Logical Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|
| Previous | 96.60 / 95.12 | 78.88 / 78.80 | 64.19 / 64.03 | 14 / 15 |
| Brightness alone | 96.60 / 95.12 | 79.05 / 78.97 | 64.62 / 65.13 | 14 / 14 |
| Joint measurements | 95.63 / 93.09 | 79.17 / 79.09 | 65.67 / 66.17 | 13 / 13 |
| Neural alone | 96.60 / 95.12 | 79.17 / 78.58 | 65.67 / 65.21 | 13 / 14 |
| Intersection | 96.60 / 95.12 | 79.17 / 79.09 | 65.67 / 66.17 | 13 / 13 |

On image 071 the intersection captured 360 and 361 of 364 pixels.
On 074 it captured 435 of 471 at both seeds. The statistical check
also fired on missing inventory, while the network fired on an unrelated
part in 037 at seed 7. These errors did not survive the intersection.
Keeping existing logical alarms ahead of the statistical check alone
produced the same scores. These two examples do not establish an
advantage for the neural approach.

```bash
for seed in 42 7; do
    python -m normal_parts.compact_interior_check "$SCREWS" "$seed"
    python -m normal_parts.interior_net_check "$SCREWS" "$seed"
    python -m normal_parts.interior_replay "$SCREWS" "$seed"
done
python -m normal_parts.interior_net_results normal_parts_interior_net_results.json
python -m unittest tests.test_interior_net
```

## Five-product evaluation with component context

[ComponentContext](normal_parts/component_context.py) uses the same
training and prediction calls for every product. It reuses the learned
component inventory and applies the additional checks only when the
normal training data select the mobile route. The model receives the
normal training and validation arrays and the seed. The evaluator
reads the product directory name for comparison with the archived
counts after generating predictions.

The [ten fresh fits](normal_parts_component_context_results.json)
reproduced the reference counts on all 1,568 test images at each seed.
Four products matched the preceding five-product run. The mobile
predictions matched the independent patch, endpoint, spare instance
and opening experiments. Each pair below gives seed 42 followed by 7.
Dice scores are percentages. The final column counts structural images
with zero overlap, including nonempty predictions in the wrong location.

| Product | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice | Structural misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 89.23 / 88.44 | 88.90 / 88.21 | 86.63 / 86.55 | 73.30 / 73.21 | 0 / 1 of 94 |
| Breakfast box | 86.94 / 87.17 | 86.88 / 87.11 | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 of 90 |
| Screw bag | 96.60 / 95.12 | 96.25 / 94.81 | 79.17 / 79.09 | 65.67 / 66.17 | 13 / 13 of 82 |
| Pushpins | 88.21 / 87.80 | 88.17 / 87.77 | 85.53 / 85.33 | 80.87 / 80.84 | 0 / 0 of 81 |
| Splicing connectors | 94.19 / 94.21 | 93.77 / 93.79 | 86.25 / 86.35 | 56.29 / 55.26 | 21 / 23 of 85 |

Screw-bag structural Dice rose from 74.64% and 74.43% in the
[previous replay](#replaying-one-predictor-across-five-products).
Structural misses fell from 21 and 19 to 13 at both seeds. Clean
alarms remained at three and four. All five products cleared the
80% logical and combined goals. Screw bags still fell short of 85%
structural Dice. The total remains 14 of 15 pooled targets per seed.

Mean structural Dice is below 85% for every product. The common entry
point still dispatches to engineered strategies and uses hand-selected
thresholds. Reviewing annotated test failures informed development, so
repeating this benchmark cannot establish blind generalization.

To repeat all ten fits, use the original category names for the dataset
directories and run from the repository root. The evaluator checks the
per-image counts before writing each summary.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
    for seed in 42 7; do
        python -m normal_parts.component_context_check "$root" "$seed" \
            > "$out/$(basename "$root")_$seed.json" || exit 1
    done
done
python -m normal_parts.component_context_results "$out"
python -m unittest tests.test_component_context
```

## Screw-bag color and faint texture replay

The five-product run left 13 of 82 structural defects with zero overlap at
each seed. Two different errors warranted separate checks. Some color masks
covered much more material than the actual stain. Other defects produced
no mask at all. Tightening existing masks cannot recover the latter.

We fitted both experiments on 360 normal training images and calibrated
them on 60 normal validation images. Each ran on all 341 test images per
seed. We then replayed decisions against the previous component-context
counts. Each decision selects an entire mask using only prediction
information, so its overlap can be recounted without combining masks or
consulting annotations to make the choice. This is a retrospective replay
of separate fits. The subsequent five-product evaluation below checks these decisions
inside the shared predictor.

| Seed | Method | Structural Dice | Mean structural Dice | Zero overlap | Logical Dice | Combined Dice | Clean alarms |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Component context | 79.17% | 65.67% | 13 | 96.60% | 96.25% | 3 |
| 42 | Color refinement | 80.77% | 68.70% | 13 | 96.60% | 96.29% | 3 |
| 42 | Color then texture fallback | 81.50% | 70.76% | 11 | 96.60% | 96.30% | 3 |
| 7 | Component context | 79.09% | 66.17% | 13 | 95.12% | 94.81% | 4 |
| 7 | Color refinement | 80.22% | 68.72% | 13 | 95.12% | 94.84% | 4 |
| 7 | Color then texture fallback | 80.45% | 69.58% | 12 | 95.11% | 94.83% | 4 |

### Color boundaries

A color difference can be unusual in a dark region and ordinary in a
bright one. We estimated the mean and covariance of blue minus green and
red minus green for nearby green levels, using green as a brightness
proxy. A small neural network smoothed these estimates. We scored pixels
by their distance from the local normal color distribution. A proposal
needs a strong local peak supported by the existing color detector. We
grow pixels with a similar direction of color change and accept a mask
only if its area is strictly between half and twice the previous area.

On structural image 046 at seed 42 the prediction shrank from 1,547 to
853 pixels while retaining 761 of 764 true positives. Replacing masks
without the area check gave 79.47% and 76.45% structural Dice. A direct
table with the same checks gave 80.77% and 80.21%. These controls show
little evidence of extra benefit from neural smoothing.

### Faint texture

Two networks trained with artificial waves and transplanted normal crops
searched the learned movement region. We tried the wave detector first,
then the crop detector, only for empty predictions. Giving the new masks
unconditional priority reduced structural Dice to 75.29% and 72.19%.
The crop detector recovered structural image 014 at both seeds. The wave
detector recovered 077 only at seed 42. At seed 7 the crop detector also
added 997 incorrect pixels on logical image 094 without touching the
defect. Clean alarm counts stayed unchanged. Structural Dice remains
below 85% at both seeds. The fallback and area rules are hand-selected,
and the test set informed their selection.

### Reproduction

Run from the repository root with SCREWS pointing to the screw_bag directory.
The first commands regenerate each set of proposals and compare it with
the archived counts. The last two commands recount all alternatives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for study in conditional_color weak_texture; do
    for seed in 42 7; do
        python -m "normal_parts.${study}_check" "$SCREWS" "$seed" |
            python -c 'import json,sys
archive = json.load(open(sys.argv[1]))["screw_bag"][sys.argv[2]]
assert json.load(sys.stdin) == archive' "normal_parts_${study}_results.json" "$seed" || exit 1
    done
done
python -m normal_parts.conditional_color_results normal_parts_conditional_color_results.json
python -m normal_parts.weak_texture_results normal_parts_weak_texture_results.json
```

## Five-product evaluation with surface refinement

We refitted [SurfaceContext](normal_parts/surface_context.py) from normal
training and validation images for every product at seeds 42 and 7. The
model receives the image arrays and seed. When the existing component
model finds freely moving parts, it reuses their movement region and scale
for the texture checks. It refines nonempty color masks and searches
empty masks for faint texture. Other routes keep their original predictions.

All 3,136 evaluations matched the expected ground-truth, predicted and
overlapping pixel counts for each image. The comparison checks counts,
not pixel-for-pixel equality. Annotations were read after each prediction.
Each table entry gives percentages for seed 42 followed by seed 7, except
the final column which counts structural images with no overlap.

| Product | Logical Dice | Combined Dice | Structural Dice | Mean structural Dice per defective image | Structural misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 89.23 / 88.44 | 88.90 / 88.21 | 86.63 / 86.55 | 73.30 / 73.21 | 0 / 1 |
| Breakfast box | 86.94 / 87.17 | 86.88 / 87.11 | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 |
| Screw bag | 96.60 / 95.11 | 96.30 / 94.83 | **81.50 / 80.45** | 70.76 / 69.58 | 11 / 12 |
| Pushpins | 88.21 / 87.80 | 88.17 / 87.77 | 85.53 / 85.33 | 80.87 / 80.84 | 0 / 0 |
| Splicing connectors | 94.19 / 94.21 | 93.77 / 93.79 | 86.25 / 86.35 | 56.29 / 55.26 | 21 / 23 |

Compared with [component context](#five-product-evaluation-with-component-context),
screw-bag pooled structural Dice increased by 2.33 and 1.36 percentage
points. Mean structural Dice increased by 5.09 and 3.41 points. The
extra false region on logical image 094 at seed 7 reduced logical Dice
by 0.01 points. Both runs meet 14 of 15 pooled targets. Screw bags still
fall short of 85% structural Dice. Every product exceeds 80% mean logical
Dice and falls short of 85% mean structural Dice.

The aligned views on missed screw-bag images 021, 022 and 034 still show
the damaged surfaces. Preliminary comparisons of local texture statistics
and networks trained on artificial noise or distortions failed to separate
these examples from normal validation images. We excluded those approaches.
The remaining challenge includes recognizing wear despite normal changes
in reflection and orientation. The existing dispatch, mask selection and
threshold rules are still engineered. Test feedback informed development,
so independent generalization remains unverified.

### Repeat the integrated evaluation

Use the original category directory names. The checker uses them to
retrieve reference counts after fitting and prediction. Each fit must
match every image before it produces a summary.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
    for seed in 42 7; do
        python -m normal_parts.surface_context_check "$root" "$seed" \
            > "$out/$(basename "$root")_$seed.json" || exit 1
    done
done
python -m normal_parts.surface_context_results "$out" > "$out/report.json"
cmp "$out/report.json" normal_parts_surface_context_results.json
python -m unittest tests.test_surface_context tests.test_conditional_color tests.test_weak_texture
```

## Smaller parts and unexplained texture

The surface detector missed three extra objects on images 065, 070 and
076 at both seeds. Together those masks contained 3,936 pixels. Normal
components were already present. The problem was finding a further object
whose size or contrast differed from the normal examples.

We evaluated two corrections using only empty predictions. The first
searches for smaller copies of the learned compact template after excluding
the normal population. We tried widths from half the original patch to
40 of 48 pixels, in four-pixel steps. The correlation must exceed every
normal training and validation maximum. The second uses the observed
normal parts as a reference for local texture contrast. It estimates their
coverage using both local and full alignment, then finds connected texture
with little overlap with those parts.

| Screw-bag replay | Structural Dice, seed 42 | Structural Dice, seed 7 |
|---|---:|---:|
| Surface context | 81.50% | 80.45% |
| Smaller template on empty predictions | 81.71% | 80.66% |
| Add median texture with area test | 81.71% | 80.66% |
| Use upper-quartile texture with area test | 81.96% | 81.10% |
| Require both unusually large area and length | 81.51% | 80.44% |
| Require large area but limit length | 82.16% | 81.33% |
| Also expand the boundary by two pixels | **82.25%** | **81.49%** |

The smaller template recovered image 070. It also proposed an incorrect
region on 027, where the previous mask already covered the defect.
Replacing existing predictions reduced the pooled score at seed 42.
The area threshold alone recovered 065 but also selected a long strip
unrelated to the defect on 076. Restricting length to the validation
maximum rejected that strip. Expanding the boundary increased overlap on
065 from 1,133 to 1,485 of 1,699 pixels. The selected rule still misses
076. The choice of scale range, upper quartile, length restriction and
expansion used retrospective comparisons. These gains depend on a small
number of images.

The two experiment archives include counts for every test image at both
seeds. To repeat the individual fits and compare with the archives, run
the following from the repository root with SCREWS set to the dataset path.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for study in scaled_motif residual_object; do
    for seed in 42 7; do
        python -m "normal_parts.${study}_check" "$SCREWS" "$seed" |
            python -c 'import json,sys
archive = json.load(open(sys.argv[1]))["screw_bag"][sys.argv[2]]
assert json.load(sys.stdin) == archive' "normal_parts_${study}_results.json" "$seed" || exit 1
    done
    python -m "normal_parts.${study}_results" "normal_parts_${study}_results.json"
done
```

## Five-product evaluation with spare object recovery

[SpareContext](normal_parts/spare_context.py) reuses the fitted mobile
models in SurfaceContext. Only empty mobile predictions enter the smaller
template search. If that still finds nothing, the residual texture check
runs. We refitted the same predictor on each product from normal images
at seeds 42 and 7. The [ten reports](normal_parts_spare_context_results.json)
cover 1,568 images per seed. All 3,136 sets of ground-truth, predicted and
overlapping pixel counts matched the separate experiments.

| Screw-bag metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 96.60% | 95.11% |
| Pooled combined Dice | 96.31% | 94.85% |
| Pooled structural Dice | 82.25% | 81.49% |
| Mean structural Dice per defective image | 72.86% | 72.57% |
| Structural images with no overlap | 9/82 | 9/82 |
| Clean images with alarms | 3/122 | 4/122 |

Compared with [surface refinement](#five-product-evaluation-with-surface-refinement),
only two images changed at seed 42 and three at seed 7. Previously empty
masks gained overlap on 065 and 070 at both seeds and on 077 at seed 7.
All counts on the other four products were unchanged. Both runs still
meet 14 of 15 pooled goals. Screw-bag structural Dice remains below 85%.
These checks use learned component appearances and hand-selected rules.
The benchmark informed the design, so the results do not establish blind
generalization or fully learned reasoning.

To repeat all ten fits, use dataset paths ending in their original
category names. The checker uses the names only to select reference
reports after inference.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
    for seed in 42 7; do
        python -m normal_parts.spare_context_check "$root" "$seed" \
            > "$out/$(basename "$root")_$seed.json" || exit 1
    done
done
python -m normal_parts.spare_context_results "$out" > "$out/report.json"
cmp "$out/report.json" normal_parts_spare_context_results.json
python -m unittest tests.test_spare_context tests.test_scaled_motif tests.test_residual_object
```

## Verifying length relationships from normal pairs

The previous screw-bag run predicted 2,155 defective pixels on clean
image 092 at seed 7. Both detected parts appeared long under the original
endpoint estimator. Nearby parts can produce a bright continuation past
the true endpoint. Comparing whole-image scores across seeds would not
resolve which part actually continued.

[PairConfirmation](normal_parts/pair_confirmation.py) ranks orientations
using only the section shared by the two normal length modes. It measures
central brightness and contrast with nearby material, both in this shared
section and where the two modes differ. A small neural classifier learns
the modes from confident normal pairs accepted by the previously learned
relationship model. It receives no defect labels or product names.

The classifier can add a missing prediction if both type probabilities
exceed 99%, both measured lengths are plausible individually, and the two
estimators agree on a relationship violation. It can remove a prediction
only when the entire existing mask matches a length or endpoint proposal.
The classifier must recognize a normal pair and either the alternative
lengths must agree or both types must be confident with plausible lengths.
These are hand-selected safeguards. The 99% cutoff is a model score,
not a measured probability of correctness.

The [independent fits](normal_parts_verified_pair_results.json) checked
all 341 screw-bag images per seed. The following controls change the rule
for removing existing alarms while keeping the same recovery step.

| Rule | Logical misses, 42 / 7 | Mean logical Dice, 42 / 7 | Structural Dice, 42 / 7 |
|---|---:|---:|---:|
| Previous predictor | 6 / 8 | 83.61 / 82.27 | 82.25 / 81.49 |
| No removal | 5 / 5 | 84.20 / 84.09 | 82.25 / 81.49 |
| Alternative measured lengths alone | 5 / 5 | 84.20 / 84.09 | 82.61 / 81.67 |
| Classifier alone | 14 / 12 | 79.20 / 79.93 | 82.61 / 82.74 |
| Combined evidence | **5 / 5** | **84.20 / 84.09** | **82.61 / 82.74** |

The check recovered logical image 037 at both seeds and 006 and 016 at
seed 7. It removed unrelated masks on structural image 036 at both seeds
but still missed its 32 defective pixels. At seed 7 it removed the two
alarms on clean bags 070 and 092. The other four products retained their
earlier counts in fresh fits. The archive stores overlap counts and
decisions for the mobile route and summaries for the unchanged routes.

## Five-product evaluation with learned mask boundaries

The next experiment asked whether normal images could teach a network to
correct coarse outlines. We mixed two normal crops under a generated mask,
then distorted the mask independently by shifting, shrinking or expanding
its edges. A convolutional network learned to reconstruct the original
outline from the altered image and the coarse mask. Training used no real
defect masks.

[ContourContext](normal_parts/contour_context.py) applies the network on
the mobile pair route. It preserves empty predictions. For a nonempty
prediction it adds pixels supported by the network at a logit above −0.7.
A separate contrast check handles oversized masks. If the foreground and
its surroundings differ strongly and only half to three quarters of the
mask has matching brightness, the detector trims the unsupported region
and keeps a two-pixel margin within the original mask. These thresholds
are manual. The controls below come from the same fresh fits, with
percentages given for seed 42 followed by seed 7.

| Screw-bag boundary method | Logical Dice | Mean logical Dice | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|
| Pair verification alone | 96.61 / 95.17 | 84.20 / 84.09 | 82.61 / 82.74 | 72.86 / 72.57 |
| Network alone, logit above 0 | 96.98 / 95.79 | 83.14 / 82.79 | 82.29 / 83.02 | 71.54 / 71.52 |
| Network alone, logit above −0.7 | 97.03 / 95.96 | 84.85 / 84.48 | 83.21 / 84.00 | 72.83 / 72.84 |
| Add network pixels | 96.80 / 95.93 | 85.82 / 85.59 | 83.22 / 83.92 | 73.23 / 73.39 |
| Contrast trimming alone | 96.61 / 95.17 | 84.06 / 83.97 | 82.86 / 82.92 | 72.92 / 72.62 |
| Add pixels or trim | 96.80 / 95.93 | 85.65 / 85.41 | **83.59 / 84.22** | **73.30 / 73.46** |

The selected combination gave up a little mean logical Dice relative to
growth alone. It improved both structural metrics at both seeds. Compared
with spare object recovery, pooled structural Dice rose from 82.25% and
81.49%. Pooled combined Dice reached 96.53% and 95.69%. Mean combined
Dice on the 219 defective bags reached **81.03% and 80.94%**. The model
still missed five logical defects and nine structural defects per seed.
A boundary correction alone cannot recover an entirely missing mask.

The [archived evaluation](normal_parts_contour_context_results.json)
covers 1,568 images per seed across five products. All previous input
counts were checked against the separate pair fits. The four nonmobile
products retained their earlier counts. Fourteen of 15 pooled goals pass
at both seeds. Screw-bag structural Dice remains below 85%. Results remain
retrospective, and the shared predictor still uses engineered routing,
feature choices and selection rules. Blind generalization is unverified.

### Repeat both five-product studies

Use the original category names for the dataset directories. From the
repository root, run the following in Bash with xz installed. The first
study creates the reference used to check the second. The reports include
per-image counts for each mobile control and summaries for the other
routes after checking every image.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for study in verified_pair contour_context; do
    mkdir "$out/$study"
    for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
        for seed in 42 7; do
            python -m "normal_parts.${study}_check" "$root" "$seed" |
                xz -c > "$out/$study/$(basename "$root")_$seed.xz"
        done
    done
    python -m "normal_parts.${study}_results" "$out/$study" > "$out/$study.json"
    cmp "$out/$study.json" "normal_parts_${study}_results.json"
done
python -m unittest tests.test_verified_pair tests.test_contour_context
```

## Five-product evaluation with local depth and color confirmation

Screw bags were the only product below a pooled target in the preceding experiment. Reviewing the masks revealed three errors worth addressing. A shallow packaging tear went undetected, normal reflections triggered alarms, and a discolored screw caused the detector to mark a second screw as well. The model already received the full 640 × 440 image, so increasing input resolution would not recover lost detail.

[LocalDepth](normal_parts/local_depth.py) measures how far a dark gap extends inside the expected packaging outline. It learns how much that depth normally varies at each pixel. It compares both raw depth and depth adjusted for this variation in local windows, with thresholds calibrated on normal validation images. Agreement can recover an empty prediction or help trim a mask that extends beyond the gap.

[EvidenceContext](normal_parts/evidence_context.py) also checks color alarms against a separate model of normal color at the observed brightness. When color evidence supports only a majority subset of the connected regions, it keeps that subset with a small boundary allowance. These changes apply to the mobile-object branch. The other four products retained their previous pixel counts.

### Results across five products

Each cell gives seed 42 followed by seed 7. Dice scores are percentages. Pooled scores include false positives on clean images. The mean gives each structurally defective image equal weight. A miss means the prediction and annotation had no overlapping pixels.

| Product | Logical | Combined | Structural | Mean structural | Structural misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 89.23 / 88.44 | 88.90 / 88.21 | 86.63 / 86.55 | 73.30 / 73.21 | 0 / 1 |
| Breakfast box | 86.94 / 87.17 | 86.88 / 87.11 | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 |
| Screw bag | 96.80 / 95.94 | 96.57 / 95.71 | 85.281 / 85.115 | 75.29 / 74.15 | 8 / 9 |
| Pushpins | 88.21 / 87.80 | 88.17 / 87.77 | 85.53 / 85.33 | 80.87 / 80.84 | 0 / 0 |
| Splicing connectors | 94.19 / 94.21 | 93.77 / 93.79 | 86.25 / 86.35 | 56.29 / 55.26 | 21 / 23 |

All five products exceeded 80% logical, 80% combined and 85% structural pooled Dice in both fresh fits. Each seed covered 1,568 images. The large gap between pooled and mean structural Dice on breakfast boxes makes small defects a priority for further investigation.

### Which changes helped on screw bags?

| Structural Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous predictor | 83.594 | 84.223 |
| Recover empty masks with raw depth alone | 83.926 | 84.223 |
| Recover with adjusted depth alone | 83.462 | 83.750 |
| Require agreement | 83.926 | 84.223 |
| Expand agreed recovery by three pixels | 84.063 | 84.223 |
| Trim existing predictions alone | 84.203 | 84.517 |
| Combine trimming and expanded recovery | 84.675 | 84.517 |
| Also reject unsupported color alarms | 84.840 | 84.689 |
| Also narrow predictions using color support | **85.281** | **85.115** |

Agreement matched raw depth alone in this comparison. At seed 42, recovery on structural image 012 found 1,415 of 1,544 annotated pixels with 1,706 predicted. On image 045, narrowing the prediction increased correctly localized pixels from 1,190 to 1,550 while reducing predicted pixels from 2,410 to 1,729. Clean alarms fell from three to one at seed 42 and two to zero at seed 7 across 122 clean bags.

### How stable is the result?

Removing one image at a time pushed screw-bag structural Dice to 85% or below in five cases at seed 42 and eight at seed 7. The respective minima were 84.19% and 84.04%. Across 5,000 bootstrap samples of whole images drawn with replacement within each split, 55.42% and 52.00% exceeded 85%. The central 95% ranges were 81.81–88.09% and 81.34–88.01%.

These checks describe sensitivity to the benchmark sample. Training and calibration used normal images, but test failures and annotations informed development. The checks cannot account for this feedback. Strategy selection and mask combination still involve hand-designed rules. A blind evaluation and learned component reasoning remain open research goals.

### Reproduce the evaluation

From the repository root, set the five variables to dataset directories with their original category names. Use Bash with the project environment active.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for root in "$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS"; do
    for seed in 42 7; do
        python -m normal_parts.evidence_context_check "$root" "$seed" |
            xz -c > "$out/$(basename "$root")_$seed.xz"
    done
done
python -m normal_parts.evidence_context_results "$out" | cmp - normal_parts_evidence_context_results.json
python -m normal_parts.evidence_sensitivity | cmp - normal_parts_evidence_sensitivity.json
python -m unittest tests.test_evidence_context
```

## Thin foreign objects inside learned material regions

The five-product evaluation missed 29 and 32 of 90 structurally defective breakfast boxes. Several contained thin objects against textured cereal. Short edge fragments looked ordinary in isolation, and a global length threshold allowed the long edges of the tray everywhere.

We refit [PatchOrigin](normal_parts/patch_origin.py) on normal boxes at each seed. Its neural classifier learns where patches come from. We group positions with similar predictions into material regions. [RegionLines](normal_parts/region_lines.py) estimates typical colors separately for each region from normal training pixels. It samples 24 points along each detected line and checks parallel offsets up to five pixels away. A sustained strip of unusual color adds more evidence than one unusual pixel.

For each line, we sum the lengths of nearby aligned fragments, weighting each length by its strip's average color rarity. The threshold is the highest score observed in that region across normal training and validation images. Alignment tolerances, color quantization and stroke thickness are hand-selected. The network learns the regions, while this scoring rule remains engineered.

### Breakfast-box replay

The [archive](normal_parts_region_lines_results.json) records changes to previously empty masks. All nonempty predictions retain their verified pixel counts. Each pair shows seeds 42 and 7 respectively.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Misses out of 90 | Clean alarms out of 102 |
|---|---:|---:|---:|---:|
| Previous predictor | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 | 8 / 7 |
| Global grouped length | 86.38 / 86.59 | 46.53 / 45.40 | 29 / 32 | 8 / 7 |
| Regional single length | 86.36 / 86.57 | 47.03 / 45.90 | 28 / 31 | 8 / 7 |
| Regional grouped length | 86.31 / 86.53 | 47.69 / 46.61 | 27 / 30 | 9 / 8 |
| Regional grouped length with color | **86.44 / 86.66** | **49.11 / 48.04** | **25 / 28** | **8 / 7** |

Color weighting recovered overlap on structural images 022, 023, 033 and 043 at both seeds. It removed the extra clean alarm on 080. On 005 it marked 2,001 incorrect pixels and missed the entire 283-pixel defect. Only five structural masks changed. Logical predictions stayed unchanged and combined pooled Dice reached 86.89% and 87.13%.

This retrospective replay tests the new fallback on breakfast boxes. The earlier five-product results remain the reference for the complete pipeline. The small number of changed images limits conclusions about transfer. Many missed defects are punctures and cuts on fruit, which need a model that can distinguish damage from ordinary stems and dimples.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.region_lines_check "$BREAKFAST" | cmp - normal_parts_region_lines_results.json
python -m unittest tests.test_region_lines
```

## Learning to localize changes in surface shading

The edge experiment left many fruit defects unexplained. A puncture can have nearly the same color as the surrounding skin. The visible difference often comes from the way light falls across it. Ordinary stems and dimples also create dark spots.

[SurfaceRelief](normal_parts/surface_relief.py) uses the positions and scale learned by the landmark detector. We refit that detector on normal boxes and extract one 128 × 128 view per proposed object, excluding the spare proposal. For training, we generate an uneven depression on a random crop. Its depth and slope under a randomized lighting direction change the image brightness. The simulated depth supplies a soft segmentation target. One third of each batch stays unaltered so the classifier also sees natural surface detail without a target.

The network sees the original colors and the difference between each pixel and its local average. We fit for 1,100 updates and calibrate the highest interior response per image on 62 normal validation boxes. We compare the maximum with the 97th percentile. We also compare a single view with four quarter turns, undoing each rotation before averaging the scores. Both approaches use the same trained weights. We grow a prediction around each peak within the connected response and project it back onto the photograph.

The [evaluation](normal_parts/surface_relief_check.py) starts from verified counts after the color-weighted edge experiment. Only previously empty masks can change. Ground truth enters after prediction to measure overlap. The choice of synthetic damage followed inspection of missed test examples, so this is a retrospective evaluation.

### Surface relief results on breakfast boxes

The [results archive](normal_parts_surface_relief_results.json) gives seeds 42 and 7. We repeated the complete landmark and surface fits at both seeds. The threshold values, changed pixel counts and reports reproduced byte for byte.

| View and threshold | Pooled structural Dice (%) | Mean structural Dice (%) | Misses out of 90 | Clean alarms out of 102 |
|---|---:|---:|---:|---:|
| Previous edge experiment | 86.444 / 86.662 | 49.11 / 48.04 | 25 / 28 | 8 / 7 |
| Single, validation maximum | 86.455 / 86.676 | 50.23 / 49.06 | 23 / 26 | 9 / 7 |
| Four rotations, validation maximum | 86.427 / 86.670 | 50.83 / 49.69 | 22 / 25 | 11 / 8 |
| Single, 97th percentile | 86.424 / 86.689 | 51.78 / 50.31 | 21 / 23 | 14 / 9 |
| Four rotations, 97th percentile | 86.427 / 86.693 | 52.37 / 50.13 | 20 / 23 | 14 / 8 |

The single view with the validation maximum improved pooled and mean structural Dice at both seeds with the fewest additional clean alarms. It recovered structural image 069 at both seeds. At seed 42, 450 of its 452 predicted pixels were correct, but the mask covered only 450 of 1,191 annotated pixels. The remaining error includes underestimating the extent of damage even when its center is clear.

The four-view 97th-percentile setting recovered five defects per seed. It added six clean alarms at seed 42 and one at seed 7. More sensitive thresholds also affect logical and combined pooled scores because clean false positives count against both. These comparisons do not establish that the additional sensitivity is appropriate for deployment. No other category was retested here.

To reproduce the archive, set BREAKFAST to the breakfast_box dataset directory and run from the project root.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.surface_relief_check "$BREAKFAST" "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_surface_relief_results.json
import json
import sys
from pathlib import Path
runs = {s: json.loads((Path(sys.argv[1]) / f"{s}.json").read_text()) for s in ("42", "7")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_surface_relief
```

## What determines the boundary of a dent?

The preceding network found the center of some punctures while covering less than half their annotated area. On breakfast-box image 069, almost every predicted pixel was correct at both seeds. The question was how far to follow the weaker response around that center.

We held the previous single-view alarms fixed. The [boundary experiment](normal_parts/relief_extent.py) compares the original segmentation with four alternatives and a union control.

* **Fixed expansion** dilates the mask by two cells on the network grid.
* **Lower boundary threshold** retains the original mask and follows the main peak's connected response down to a logit of −2. The existing distance limit still applies.
* **Learned depth** trains a small neural network on simulated dents. Each pixel supplies its distance from the strongest interior response, absolute and relative response, color, local contrast and texture. The training label is the original soft depth target.
* **Learned footprint** repeats the same fit with a different label. It includes every pixel changed by the simulated lighting, even when the underlying depression is shallow.
* **Union** keeps every pixel from either the original mask or the learned depth prediction.

Both learned models use the same initialization, examples and sampling order. Training retains simulations where the highest interior response landed on the synthetic depression. This gives 1,049 examples at seed 42 and 1,050 at seed 7. We generated another 186 simulated dents per seed on the normal validation boxes. We report mean synthetic Dice only on the 156 and 159 crops that triggered the validation-maximum alarm. The validation photographs also supplied the original thresholds, so this check measures agreement with the simulated target.

### The label changed what the network learned

Each pair below gives seed 42 followed by seed 7. The synthetic columns use the same predicted masks scored against two different definitions of damage. The real columns use the validation maximum as the alarm threshold and all 90 structurally defective boxes for the mean. Pooled scores include clean false positives.

| Method | Synthetic depth Dice (%) | Synthetic footprint Dice (%) | Real mean structural Dice (%) | Real pooled structural Dice (%) |
|---|---:|---:|---:|---:|
| Original | 84.61 / 88.27 | 76.57 / 73.99 | 50.23 / 49.06 | 86.455 / 86.676 |
| Fixed expansion | 56.16 / 58.80 | 85.23 / 87.85 | 50.55 / 49.32 | 86.448 / 86.679 |
| Lower boundary threshold | 69.21 / 74.51 | 88.10 / 86.93 | 50.75 / 49.49 | 86.463 / 86.690 |
| Learned depth | 89.37 / 91.34 | 66.15 / 68.38 | 50.05 / 49.04 | 86.454 / 86.679 |
| Learned footprint | 67.97 / 67.23 | 89.97 / 91.29 | 50.78 / 49.46 | 86.470 / 86.693 |
| Union | 84.62 / 88.25 | 76.58 / 74.20 | 50.23 / 49.06 | 86.455 / 86.676 |

Training against depth alone improved the synthetic depth score but reduced real mean Dice at both seeds. Including all pixels that changed during simulation improved mean and pooled structural Dice at both seeds compared with the original. A lower boundary threshold was competitive and had slightly higher mean Dice at seed 7.

On structural image 069, the learned footprint increased overlap from 450 to 694 of 1,191 pixels at seed 42 and from 374 to 763 at seed 7. At seed 42 the false alarm on clean image 003 expanded from 749 to 1,131 pixels. Clean alarm counts stayed at 9 and 7. Structural misses stayed at 23 and 26. Only two real defective masks changed per seed. The experiment gives limited evidence about real damage, and a larger mask can amplify mistakes.

The [full archive](normal_parts_relief_extent_results.json) includes a second comparison using the 97th percentile. The learned footprint raised mean structural Dice from 51.78 / 50.31 to 52.41 / 51.12, while pooled structural Dice fell at seed 42 from 86.424 to 86.394. No changes were made to the five-product reference predictor.

### Reproduce the boundary comparison

Two independent runs of the [evaluation](normal_parts/relief_extent_check.py) produced byte-identical reports at each seed. The check refits landmarks, surface scores and boundary networks. It verifies the original surface predictions against their archive before reporting the changes.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.relief_extent_check "$BREAKFAST" "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_relief_extent_results.json
import json
import sys
from pathlib import Path
runs = {s: json.loads((Path(sys.argv[1]) / f"{s}.json").read_text()) for s in ("42", "7")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_relief_extent
```

## Predicting an unordered set of components

Can a shared neural objective distinguish a normal component from a visually plausible replacement? [SetContext](normal_parts/set_context.py) starts with landmark locations learned from normal photographs. It uses the same architecture and training procedure for each category. Each category gets new weights. No product identifier, part names, fixed count or product coordinates enter the network.

Each component has a small color patch and an image position. We shrink the crops when necessary to prevent overlap. A second view pools colors in a 4 × 4 grid after excluding all component crops. To predict one component, the network sums embeddings of the other components and excludes the query's own embedding. Reordering the input components reorders the predictions. During training the network matches a query to its own appearance among 64 sampled examples. During scoring, it compares that match with all training component appearances.

Four models use the same objective. All see the query position. The other inputs are either absent, the other components, the surroundings, or both. Selection minimizes the mean anomaly score on normal validation images before the test images are read. The highest component score gives the image score. The maximum validation score sets the alarm threshold.

### Relationship checks

In a controlled test, two components always share a color. Exchanging one component changes their agreement while preserving each position's color distribution. Position alone gives 50% AUROC. The network with access to the other component gives 100%. The [tests](tests/test_set_context.py) also change the query pixels and check that its predicted embedding stays unchanged for fixed positions.

On real validation images, we match each pair of photographs by minimizing total component distance. We compare the genuine appearance with its matched donor from the other image, holding the query fixed. Ties count as half a win. A donor can be compatible, and matching positions approximately still leaves position information. This preference measures predictability, not the percentage of defective products detected.

| Product | Selected inputs beyond position, seeds 42 / 7 | Position-only logical image AUROC (%) | Selected logical image AUROC (%) | Matched donor preference for original (%) |
|---|---|---:|---:|---:|
| Juice bottle | Surroundings / surroundings | 61.2 / 59.4 | 82.1 / 84.0 | 88.3 / 89.5 |
| Breakfast box | Both / both | 52.1 / 57.0 | 80.5 / 77.3 | 86.5 / 86.6 |
| Screw bag | None / none | 54.1 / 54.6 | 54.1 / 54.6 | 69.9 / 71.7 |
| Pushpins | Other components / both | 73.6 / 64.6 | 62.0 / 72.2 | 62.5 / 68.0 |
| Splicing connectors | Both / both | 63.6 / 59.4 | 86.5 / 84.4 | 95.0 / 94.3 |

The model learned useful associations on bottles, boxes and connectors. On pushpins the validation choice reduced test AUROC at one seed. On bags the landmark detector supplied only two locations, and the selector kept position alone. The gains do not establish that the associations are semantic. Lighting and camera pose can also help match photographs.

### How much can a landmark center explain?

We asked whether the annotated defect contained the center of the most surprising component, before thresholding. We also counted images where *any* candidate center fell inside the annotation. This second measure is an upper bound for a method that must choose one of those centers. A missing part may have no corresponding center.

[GridContext](normal_parts/grid_context.py) tests the coverage explanation by providing 256 query locations on every image. Each cell records the mean and standard deviation of each color channel. A neural network predicts alternating groups of 2 × 2 cells from the other half of the grid. A second pass reverses the visible and hidden groups. We compare these predictions with the training mean at each position. Both methods scale errors by the typical residual per feature and location on normal validation images.

| Product | Logical images | Any landmark hit | Selected landmark hit | Any grid hit | Spatial mean peak hit | Masked prediction peak hit |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 142 | 89 / 83 | 81 / 71 | 136 | 89 | 118 / 120 |
| Breakfast box | 83 | 14 / 14 | 14 / 13 | 83 | 45 | 45 / 45 |
| Screw bag | 137 | 15 / 14 | 6 / 7 | 134 | 20 | 28 / 24 |
| Pushpins | 91 | 61 / 59 | 30 / 28 | 88 | 21 | 28 / 20 |
| Splicing connectors | 108 | 33 / 33 | 29 / 26 | 104 | 57 | 57 / 53 |

A grid center reached the annotation on 545 of 561 logical images. The network picked a correct center 276 and 262 times compared with 232 for the spatial mean. The breakfast-box increase over landmarks came from the grid itself. On juice bottles, predicting hidden patches also improved selection with the same grid. The screw-bag results demonstrate the remaining challenge. Even when a cell covers the right area, the network rarely distinguishes a missing part from ordinary movement.

These are point hits, not Dice scores. The raw grid masks use a bilinearly interpolated score field and the maximum validation score. For bottles, masked prediction raised standalone logical Dice from 8.5% to 28.7% and 27.1%. On breakfast boxes it fell from 41.1% to 35.8% and 35.3%. Neither model approaches the reference pipeline's localization scores.

### Calibration and the empty-mask check

A validation outlier increases the estimated scale used to score itself. This suppresses the apparent size of the outlier relative to a new test image. We recalculated each validation score with its own squared residual excluded from the scale estimate. Test scores still use all validation images. Training, test rankings and peak locations are unchanged.

Across 575 clean images, the masked model's false alarms fell from 69 to 11 at seed 42 and from 79 to 10 at seed 7. The position-only model fell from 100 to 26 at both seeds. The stricter thresholds also reduced coverage. Masked logical Dice on bottles fell to 9.22% and 9.27%.

We tried the grid masks only when the five-product reference predictor returned no pixels. Neither grid method recovered any annotated pixels in this replay. Even after the calibration correction, the masked model added ten false alarms on previously clean predictions at each seed. We therefore kept the reference predictor unchanged. The next limitation is the representation of absent and mobile components. A useful prediction must distinguish the expected inventory from changes in where the parts happen to lie.

### Reproduce the context experiments

The [set results](normal_parts_set_context_results.json) matched across cached landmark coordinates and fresh normal-only landmark fits for all five products at both seeds. The [grid results](normal_parts_grid_context_results.json) include standalone and fallback metrics, both calibrations and all changed pixel counts. Repeated fits reproduced the original grid results before and after adding the calibration control. These experiments used the existing development benchmark.

Use Bash from the repository root with dataset variables pointing to the original category directories.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$JUICE" "$BREAKFAST" "$SCREWS" "$PUSHPINS" "$CONNECTORS")
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.set_context_check "${roots[@]}" --seed "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_set_context_results.json
import json
import sys
from pathlib import Path
runs = {}
for seed in ("42", "7"):
    for name, result in json.loads((Path(sys.argv[1]) / f"{seed}.json").read_text()).items():
        runs.setdefault(name, {})[seed] = result
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m normal_parts.grid_context_check "${roots[@]}" | cmp - normal_parts_grid_context_results.json
python -m unittest tests.test_set_context tests.test_grid_context
```

## Learning a stable sum over freely moving parts

The landmark context network selected position alone on screw bags. Its two selected centers rarely landed on a logical defect. A second population had previously been discovered by searching normal images for a repeated visual motif. We asked whether the network could learn what combinations of those patches are normal without assigning type labels, selecting the number of types or specifying counts for each type.

[BalanceNet](normal_parts/set_balance.py) maps each aligned patch to one number. The same small network processes every patch, without coordinates or detection rank. It learns from four requirements.

1. The sum of the numbers should vary little across normal bags.
2. Individual numbers should have enough spread to prevent a constant solution.
3. Their overall average should stay near zero.
4. Rotating a patch and adding noise should have little effect on its number.

For example, a learned assignment near +1 for one family and −1 for another lets the network distinguish a balanced set from one containing three of one family and one of the other. The signs can reverse without changing the decisions. We do not supply those values or names. A sign split after training found two positive measurements in 59 of 60 validation bags at both seeds. The sign split is diagnostic only.

The detector measures the difference between the observed sum and the median training sum, normalized by the spread of individual training values. Its alarm threshold is the maximum normal validation difference. The patch search and center network supply the group size. The same search accepted four instances in screw bags and abstained on the other four categories. This experiment targets one family of moving parts. It does not discover every component in a bag.

### Does the grouping matter?

We reran training with the same patches, initial weights and random draws, shuffling components across bags before computing the loss. We separately shuffled the validation measurements 100 times to see how stable their sum would be if bag membership were lost.

| Training | Standard deviation of validation sums in component units | After regrouping validation patches | Pooled logical Dice (%) | Mean logical Dice (%) |
|---|---:|---:|---:|---:|
| Count shortages alone | — | — | 37.18 / 36.97 | 8.56 / 8.53 |
| Shuffled training sets | 0.48 / 0.66 | 1.99 / 2.00 | 75.32 / 69.44 | 22.66 / 21.19 |
| Original training sets | 0.24 / 0.26 | 1.99 / 2.00 | 80.71 / 80.36 | 25.48 / 25.39 |

Each pair gives seeds 42 and 7. The network trained on real sets added 24 substitution decisions to the 12 shortage detections at both seeds. The shuffled control still learned a substantial visual distinction. Its unthresholded image AUROC even exceeded that of the original grouping at seed 42. The evidence supports more stable sums and better localization at the normal validation threshold. It does not show that the learned number depends solely on inventory.

### Which extra parts could explain a conflict?

When the center network finds an additional confident component, we temporarily remove each candidate's measurement and recompute the sum. All candidates whose removal would restore a normal sum can explain the surplus. We estimate each candidate's shape from the median of its 15 nearest normal patches and register it to the observation. The alternatives mark every candidate or only the one minimizing the error.

| Extra-part rule | Pooled logical Dice (%) | Mean logical Dice (%) | Logical misses out of 137 |
|---|---:|---:|---:|
| Skip surplus checks | 80.71 / 80.36 | 25.48 / 25.39 | 101 / 101 |
| Mark every candidate | 80.89 / 80.55 | 31.55 / 31.50 | 89 / 89 |
| Mark the single best removal | 80.83 / 80.48 | 29.57 / 29.42 | 89 / 89 |
| Mark all valid removals | 81.06 / 80.73 | 33.39 / 33.41 | 89 / 89 |

All three surplus checks recovered overlap on 12 additional logical images. None flagged any of the 122 clean bags. Each also flagged structural image 072, where an unfamiliar component resembles a normal part. Marking all valid removals extended that prediction to several ordinary parts.

The optional novelty check prefers a single unfamiliar candidate if removing it restores the learned sum. On structural image 072 it kept all 957 correct pixels and reduced the predicted area from 3,882 to 1,279 at seed 42 and from 3,870 to 1,268 at seed 7. But on logical image 048 at seed 7 it reduced the overlap from 3,227 to 1,168 pixels. The experimental predictor therefore retains all valid removals by default.

### Comparison with the earlier inventory experiment

The [replay](normal_parts/set_balance_replay.py) checks that the new network and the earlier model with discrete types made identical substitution decisions on all 341 images per seed. The two-population detector also checked another family of moving parts. To isolate the effect of replacing its compact-part checks, we kept the earlier shortage masks and used its empty-space estimates for the unchanged substitution decisions. We replaced the surplus decisions and masks with the new valid-removal predictions.

| Two-population comparison | Logical Dice (%) | Mean logical Dice (%) | Logical misses |
|---|---:|---:|---:|
| Previous discrete types and surplus masks | 95.22 / 93.69 | 41.49 / 40.63 | 78 / 79 |
| Continuous balance and valid removals | 95.22 / 93.71 | 41.96 / 41.20 | 77 / 78 |

The replay recovered image 048 but introduced an alarm on structural image 072. The standalone experiment still misses 89 logical defects per seed and only addresses compact parts. The five-product reference system includes additional evidence and remains unchanged. This retrospective comparison tests a possible replacement for one inventory calculation. It does not establish a general solution for mobile components.

### Reproduce the balance experiment

Two fresh fits per seed produced byte-identical [evaluation](normal_parts/set_balance_check.py) reports. The [archive](normal_parts_set_balance_results.json) contains the validation controls, per-image pixel counts, standalone results and replay. Use the original screw_bag directory for SCREWS.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.set_balance_check "$SCREWS" "$seed" > "$out/$seed.json"
done
python -m normal_parts.set_balance_replay "$out" | cmp - normal_parts_set_balance_results.json
python -m unittest tests.test_set_balance
```

## Transferring the balance objective to elongated components

The compact-part experiment left 89 of 137 logical defects without overlap at each seed. Its repeated patches did not include the elongated parts. We tested the same BalanceNet architecture, objective, optimizer and number of updates on a second set of observations. This is a new fit with the same learning procedure. It uses a different, existing method of obtaining the views.

[AxisBalance](normal_parts/axis_balance.py) takes two automatically detected landmarks and learns a common orientation template from normal images. It standardizes each aligned grayscale view and pools it to 16 × 16. The network gets neither the object coordinates nor measurements of its length. It learns one number per view and tries to keep their sum stable across normal images.

| Training arrangement | Opposite signs on normal training pairs | Opposite signs on validation pairs | Validation spread of sums in component units |
|---|---:|---:|---:|
| Shuffled pairs | 162 / 232 of 360 | 23 / 41 of 60 | 1.42 / 1.20 |
| Original pairs | 347 / 350 of 360 | 57 / 55 of 60 | 0.54 / 0.54 |

The network discovered complementary appearances. At both seeds, comparing the median aligned views on the two sides of zero identified the same 25 × 15 region starting at column 55 and row 18 in the aligned frame. We used the ends of this region as provisional supervision for the existing [endpoint network](normal_parts/paired_extent.py). The median sorted endpoints on validation images were 54 and 80 cells at seed 42 and 55 and 81 at seed 7.

### Learning how to localize an incorrect pair

[IntervalNet](normal_parts/axis_correction.py) trains on endpoint measurements from the normal training images. We leave some pairs intact, replace one endpoint with its partner or randomly change the endpoint toward the start of the part. Each query asks whether a location along the part lies between the original and modified endpoints. The same network evaluates both orders. The independent control hides the other endpoint.

Two parts of equal length can each plausibly explain a mismatch. A synthetic test checks that the network can flag both candidates, while a distinctly shortened part receives a different proposed repair depending on its partner. The direct matching control instead compares the two assignments to the median normal endpoints and retains plausible ties. Each method uses a common width derived from the learned region. The projection still uses an engineered centerline correction.

### Checking whether nearby components confuse alignment

Several false alarms occurred when the two detected heads were close together. The original template measures only a short section near the landmark. We trained [AxisRank](normal_parts/axis_rank.py) to compare 120 candidate orientations using the longer section shared by both normal appearances. Its input stops at the beginning of the learned difference region. It receives provisional directions from normal pairs with opposite signs and both endpoint estimates within the validation tolerance. This retained 326 and 324 training images. The comparison below keeps IntervalNet weights unchanged when switching alignment.

| Screw-bag method | Logical Dice (%) | Mean logical Dice (%) | Misses out of 137 | Clean alarms out of 122 |
|---|---:|---:|---:|---:|
| Compact parts alone | 81.06 / 80.73 | 33.39 / 33.41 | 89 / 89 | 0 / 0 |
| Fixed difference region on sign conflict | 81.47 / 81.18 | 57.22 / 58.16 | 27 / 26 | 9 / 12 |
| Direct assignment | 81.59 / 81.33 | 64.68 / 64.30 | 19 / 17 | 14 / 12 |
| Direct assignment with centerline correction | 81.78 / 81.53 | 67.88 / 67.55 | 19 / 16 | 14 / 12 |
| Learned intervals, partner hidden | 80.99 / 80.78 | 46.95 / 45.56 | 38 / 40 | 98 / 60 |
| Learned intervals, partner visible | 81.85 / 81.55 | 66.17 / 65.95 | 21 / 17 | 10 / 9 |
| Learned intervals and learned direction | 81.94 / 81.69 | 67.73 / 67.78 | 18 / 16 | 4 / 3 |
| Direct assignment and learned direction | 81.96 / 81.70 | 69.32 / 69.17 | 16 / 15 | 6 / 5 |

The partner comparison shows why looking at each length separately is inadequate. A normal length can be wrong in combination. The learned direction reduced false alarms for both decision methods. Direct assignment recovered more overlap, while the learned interval model flagged fewer clean bags. The same alignment procedure also depends on the initial landmark being present. It cannot reliably identify absent anchors or an extra elongated component.

This is a logical detector. Its combined pooled Dice of 80.87% and 80.61% hides structural Dice of only 2.75% and 3.04% for the learned interval and direction model. It has no dedicated surface damage prediction. The full five-product reference system remains unchanged and is stronger on screw bags. The pair assumption, pose search, synthetic alterations and projection geometry remain designed choices. The retrospective experiment supports transfer of a training objective across two families within one category.

### Reproduce the paired experiment

The [evaluation](normal_parts/axis_balance_check.py) preserves nonempty masks from the compact-part archive and evaluates the new methods only on its empty predictions. The [results archive](normal_parts_axis_balance_results.json) stores changed counts and metrics for every method. Runs with freshly learned landmarks reproduced the cached-coordinate reports byte for byte. Set SCREWS to the original screw_bag directory.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.axis_balance_check "$SCREWS" "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_axis_balance_results.json
import json
import sys
from pathlib import Path
runs = {s: json.loads((Path(sys.argv[1]) / f"{s}.json").read_text()) for s in ("42", "7")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_axis_balance tests.test_paired_extent
```

## Checking the number of elongated parts before comparing lengths

The paired model always evaluates two candidates. With one part missing it can compare a real part with background. With three present it can select a normal pair and ignore the extra part. Both failures survive even a perfect length comparison.

[AxisInventory](normal_parts/axis_inventory.py) learns to check the proposals using only normal images. A small convolutional network sees the two highest-ranked patches as positive examples and the spare as a noisy negative. It averages four rotations and sorts the scores again, so a valid spare can replace a weak proposal. The weakest accepted score and strongest spare on normal validation images set the limits, widened to include zero for neural logits.

A damaged end can also look absent. We require a second signal before marking the learned free space as a possible location for a missing part. The total area with familiar part texture must fall below its validation minimum at the most stable response level. For an extra part we use the existing aligned silhouette matcher with the two learned endpoint groups. It highlights interchangeable surplus candidates and rejects overlapping projections. The controls replace neural scores with landmark confidence, remove the texture check, or allow overlap.

The [evaluation](normal_parts/axis_inventory_check.py) preserves compact predictions, then gives nonempty count masks priority over paired length predictions. These experiments use the same test images as earlier development. The archived results measure this logical branch in isolation.

| Count method, seeds 42 / 7 | Logical Dice (%) | Mean logical Dice (%) | Misses out of 137 | Clean alarms out of 122 | Combined Dice (%) |
|---|---:|---:|---:|---:|---:|
| Paired baseline | 81.94 / 81.69 | 67.73 / 67.78 | 18 / 16 | 4 / 3 | 80.87 / 80.61 |
| Landmark confidence with texture check | 96.40 / 95.10 | 81.47 / 80.78 | 6 / 6 | 4 / 3 | 95.29 / 93.98 |
| Neural scores without texture check | 95.54 / 94.32 | 82.24 / 82.78 | 4 / 4 | 4 / 5 | 88.64 / 86.14 |
| Neural scores with texture check, overlap allowed | 96.50 / 95.20 | 83.19 / 82.50 | 3 / 3 | 4 / 3 | 95.40 / 93.99 |
| Neural scores with texture check, overlap rejected | 96.49 / 95.19 | 82.77 / 82.08 | 4 / 4 | 4 / 3 | 95.38 / 94.01 |

Checking counts explains most of the gain. Neural rescoring recovered two more logical cases per seed than landmark confidence. The texture check excluded large absence masks on seven and nine structurally defective bags. It also suppressed a valid shortage on logical image 085 at seed 7. Allowing overlap recovered another logical case at each seed but produced extra masks on structural images. Even with the texture check and overlap rejection, seed 7 incorrectly flagged 8,655 pixels on structural image 003.

Structural Dice remained 2.75% / 2.89% with overlap rejection. This branch cannot replace the stronger full reference detector. The experiment still assumes a pair and a spare, uses engineered pose and mask rules and has no blind test.

### Reproduce the count experiment

Use the compact and paired archives above. Compare fresh runs against the [per-image changes and reports](normal_parts_axis_inventory_results.json).

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.axis_inventory_check "$SCREWS" "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_axis_inventory_results.json
import json
import sys
from pathlib import Path
runs = {s: json.loads((Path(sys.argv[1]) / f"{s}.json").read_text()) for s in ("42", "7")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_axis_inventory
```

## When should a learned length prediction change the full detector?

We compared the preceding compact, paired and count predictions with the [five-product reference](normal_parts/evidence_context.py). Giving every nonempty logical prediction priority reduced screw-bag structural Dice to 71.67% / 71.24%. On damaged parts, an inaccurate endpoint can create a length alarm far from the damage. Giving existing masks priority still produced three additional clean alarms per seed. All of the new predictions on previously empty images came from the paired length network. No count or compact prediction filled an empty reference mask.

### Measuring sensitivity to pose

A small change of angle sometimes moves the estimated endpoint from one object to another. For example, on clean image 067 at seed 7 the apparent length ranged from 14 to 37 cells. On logical image 089 the shortened part ranged from 36 to 37 cells. A proposed repair can cover many of the same pixels across angles even when the endpoint itself is unstable.

[AxisConsensus](normal_parts/axis_consensus.py) evaluates the two aligned views at the learned angle and offsets of ±3 and ±6 degrees. It intersects the learned repair intervals separately for each part before projecting them back onto the image. Validation supplies the minimum direction score and the longest common repair on normal images, 17 cells at both seeds. The stability check requires the endpoint range to fit within the tolerance already learned for normal lengths. The final control accepts only endpoints that remain below the shorter normal mode by more than that tolerance. This last restriction excludes apparent extensions into neighboring objects.

The optional ConsensusContext adapter preserves every nonempty mask and only tries this fallback on the mobile route. The angle offsets, intersection and decision rules are engineered. The network learns the direction, endpoints and proposed repair. Test observations informed the design, so the results are retrospective.

### Screw-bag replay at seeds 42 / 7

| Fallback | Logical Dice (%) | Mean logical Dice (%) | Logical misses | Clean alarms | Structural Dice (%) |
|---|---:|---:|---:|---:|---:|
| None | 96.803 / 95.937 | 85.65 / 85.41 | 5 / 5 | 1 / 0 | 85.281 / 85.115 |
| Single direction | 96.779 / 95.916 | 86.78 / 86.03 | 3 / 4 | 4 / 3 | 84.182 / 84.040 |
| Common interval | 96.796 / 95.936 | 86.83 / 86.03 | 3 / 4 | 2 / 1 | 84.456 / 84.825 |
| Require normal direction confidence | 96.815 / 95.936 | 86.83 / 86.03 | 3 / 4 | 1 / 1 | 85.281 / 84.825 |
| Also exceed normal repair size | 96.825 / 95.936 | 86.86 / 86.03 | 3 / 4 | 1 / 1 | 85.281 / 84.825 |
| Also require stable endpoint | 96.825 / 95.943 | 86.86 / 86.03 | 3 / 4 | 1 / 0 | 85.281 / 85.115 |
| Also require shortening | 96.825 / 95.948 | 86.86 / 86.03 | 3 / 4 | 1 / 0 | 85.281 / 85.115 |

The last control added overlap on logical image 089 at both seeds and 093 at seed 42. It avoided an incorrect extension on 110 at seed 7. Combined Dice moved from 96.568% / 95.714% to 96.590% / 95.725%. No structural or clean prediction changed. The improvement is small and rests on very few images.

The [replay](normal_parts/axis_consensus_check.py) reuses the archived reference counts, refits the new branch and reads ground truth only to score its changes. Fresh landmarks reproduced the cached-landmark [reports](normal_parts_axis_consensus_results.json) byte for byte. This does not constitute a fresh end-to-end fit of the five-product adapter.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.axis_consensus_check "$SCREWS" "$seed" > "$out/$seed.json"
done
python - "$out" <<'PY' | cmp - normal_parts_axis_consensus_results.json
import json
import sys
from pathlib import Path
runs = {s: json.loads((Path(sys.argv[1]) / f"{s}.json").read_text()) for s in ("42", "7")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_axis_consensus
```

## Does a wider component view recover small surface defects?

We checked where the five-product reference missed structural defects. For each missed image we measured the fraction of defective pixels within one and two learned radii of the nearest landmark, excluding the spare. The mean fractions rose from 60% to 90% and 56% to 88% on connectors at seeds 42 and 7. On breakfast boxes they rose from 45% to 73% and 54% to 78%. These are diagnostic coverage measurements using the annotations.

[ReliefRange](normal_parts/relief_range.py) fits the same synthetic shading network on both products. Each view spans four radii and is resized to 256 × 256. This doubles the earlier width while preserving the number of pixels per radius. The network trains on random 64 × 64 patches from these wider views. We hold its weights fixed across five comparisons. On the 128 × 128 output grid the inner region has radius 27 cells and the outer ring extends to 54. These regions select peaks, and the final connected masks can extend past their edges.

[Evaluation](normal_parts/relief_range_check.py) starts with empty predictions from EvidenceContext. We repeated the initial controls using freshly learned landmarks in place of cached rows. The validation limits, changed counts and metrics agreed exactly. The last control also includes training images in the reference maxima. A higher threshold can shrink a mask because growth distance is measured from the surviving peaks.

| Connector control, seeds 42 / 7 | Pooled structural Dice (%) | Mean structural Dice (%) | Misses out of 85 | Clean alarms |
|---|---:|---:|---:|---:|
| Reference | 86.254 / 86.345 | 56.29 / 55.26 | 21 / 23 | 0 / 0 |
| Inner only | 86.029 / 86.303 | 58.60 / 55.64 | 15 / 22 | 6 / 0 |
| Outer only | 86.081 / 86.313 | 57.55 / 56.25 | 18 / 21 | 3 / 2 |
| Both, shared validation maximum | 86.032 / 86.273 | 58.07 / 56.63 | 17 / 20 | 4 / 2 |
| Both, separate validation maxima | 85.906 / 86.270 | 59.23 / 56.62 | 14 / 20 | 8 / 2 |
| Both, separate training and validation maxima pooled per region | 86.412 / 86.305 | 56.85 / 55.65 | 20 / 22 | 0 / 0 |

The wider view supplied additional evidence but normal texture also triggered new alarms. Training and validation maxima retained only image 022 at seed 42 and 054 at seed 7. The two recovered masks covered 748 of 2,308 pixels and 120 of 228 respectively. On breakfast boxes separate validation limits reduced misses from 29 / 32 to 29 / 31. Including training maxima erased that gain. These results do not support deploying the wider view across products. Predicting which local patterns are normal remains a larger issue than the crop radius alone.

To reproduce the [changed counts and controls](normal_parts_relief_range_results.json), set WORK to a directory containing both product directories and run from the repository root.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in breakfast_box splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.relief_range_check "$WORK/$name" "$seed" > "$out/${name}_$seed.json"
    done
done
python - "$out" <<'PY' | cmp - normal_parts_relief_range_results.json
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
runs = {name: {s: json.loads((out / f"{name}_{s}.json").read_text()) for s in ("42", "7")}
        for name in ("breakfast_box", "splicing_connectors")}
print(json.dumps(runs, separators=(",", ":"), allow_nan=False))
PY
python -m unittest tests.test_relief_range
```

## Fresh five-product evaluation with pose consensus

We trained [ConsensusContext](normal_parts/axis_consensus.py) independently on each product at seeds 42 and 7. The same code received only normal training and validation arrays and the seed. It enabled the paired fallback only on screw bags. The wider surface experiment remains separate.

For every test image the [runner](normal_parts/consensus_check.py) predicted before loading the annotation and encoded and decoded the binary mask in memory. The [comparison](normal_parts/consensus_results.py) verified every image identifier, annotated area, predicted area and overlap against the earlier replay. All 1,568 records per seed agreed exactly. Equal pixel counts do not guarantee identical mask locations. The [archive](normal_parts_consensus_results.json) stores a digest of the ordered counts for each run alongside the metrics.

The columns show percentages at seeds 42 / 7. Pooled Dice includes false positives on clean images. Per-image means give equal weight to each defective image.

| Product | Images | Logical | Combined | Structural | Mean logical | Mean structural |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 330 | 89.233 / 88.442 | 88.896 / 88.209 | 86.629 / 86.549 | 88.90 / 88.04 | 73.30 / 73.21 |
| Breakfast box | 275 | 86.944 / 87.166 | 86.875 / 87.113 | 86.377 / 86.593 | 81.62 / 82.11 | 46.53 / 45.40 |
| Screw bag | 341 | 96.825 / 95.948 | 96.590 / 95.725 | 85.281 / 85.115 | 86.86 / 86.02 | 75.29 / 74.15 |
| Pushpins | 310 | 88.208 / 87.800 | 88.171 / 87.766 | 85.534 / 85.334 | 84.33 / 83.41 | 80.87 / 80.84 |
| Splicing connectors | 312 | 94.189 / 94.206 | 93.774 / 93.790 | 86.254 / 86.345 | 84.06 / 83.70 | 56.29 / 55.26 |

All 15 pooled goals passed at each seed. Mean logical Dice also exceeded 80% in every run. Mean structural Dice remained below 85% in every run. Breakfast boxes and connectors accounted for 50 of 58 structural misses at seed 42 and 55 of 65 at seed 7. The small gap above 85% on screw bags warrants caution. The dataset guided development, and the unchanged program still contains engineered routing, shape checks and thresholds. Fresh fits confirm reproducibility on these five products. Generalization to unseen products remains untested.

### Reproduce the end-to-end fits

Set WORK to the parent of the five dataset directories. The archives enter only in the comparison step.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.consensus_check "$WORK/$name" "$seed" |
            xz -c > "$out/${name}_$seed.xz"
    done
done
python -m normal_parts.consensus_results "$out" | cmp - normal_parts_consensus_results.json
python -m unittest tests.test_consensus_results tests.test_axis_consensus
```

## Learning whether a small patch fits its surroundings

The wider component crops exposed more real defects and more ordinary texture. The detector needed to distinguish a locally unexpected patch from an unusual but consistent edge. [PatchAgreement](normal_parts/patch_agreement.py) learns this distinction without landmarks or an assumed product outline.

Each grid cell represents roughly four pixels along each dimension. Its six features are the mean and twice the standard deviation of each color channel after scaling the image. An encoder reads eight neighbors one cell away and eight more at three cells. It excludes the central feature vector, including at the image boundary. A second network compares that context with the center. For training we pair each context with its real center and with an altered center. Half of the alterations exchange feature vectors and half perturb them with noise. Two models share the seed and sampling schedule. One also sees normalized image coordinates.

The [experiment](normal_parts/patch_agreement_check.py) starts from verified empty predictions of the five-product pose consensus run. It evaluates individual model scores, averages of their logits and two spatial standardizations of the average. It calibrates each maximum on normal validation images. In all comparisons below the peak is measured over a 7 × 7 neighborhood of the averaged logits.

### Identifying the boundary error

The broad alarm often covered the defect and substantial intact material. On breakfast-box image 023 at seed 42, growing the region from the broad score recovered all 1,032 annotated pixels while predicting 5,564. Restricting the mask to positive individual logits within the triggering windows recovered 643 pixels while predicting 1,078. Precision rose as recall fell.

A learned boundary control uses the same triggering windows. We alter a random 128 × 128 crop in each normal training image and predict the synthetic blending mask from nearby averaged logits with three convolutional layers. The network receives the scores at their original scene positions. Detection thresholds remain unchanged.

| Method | Breakfast-box pooled structural | Breakfast-box mean structural | Connector pooled structural | Connector mean structural |
|---|---:|---:|---:|---:|
| Prior | 86.377 / 86.593 | 46.53 / 45.40 | 86.254 / 86.345 | 56.29 / 55.26 |
| Broad region growth | 86.211 / 86.282 | 47.73 / 47.12 | 85.930 / 86.254 | 57.90 / 57.75 |
| Positive patch logits | 86.413 / 86.619 | 48.62 / 48.06 | 86.276 / 86.611 | 57.96 / 58.13 |
| Learned boundary | 86.361 / 86.614 | 48.16 / 48.14 | 86.222 / 86.583 | 58.15 / 58.15 |

The learned boundary recovered more true pixels on both products but also admitted more false pixels. The simpler rule improved pooled and mean structural Dice over the prior at both seeds for the two products that motivated the study. A wider evaluation found a cost. With validation maxima alone, positive patch logits introduced 14 / 18 extra clean alarms on screw bags and 0 / 9 on pushpins. Structural Dice fell below 85% in three of those four runs.

### Normal calibration and incomplete neighborhoods

[Calibration](normal_parts/agreement_calibration.py) compares three thresholds for each score. The first is the highest validation peak. The second includes all unaltered training images as well. The third estimates how much the strongest normal score changes across groups of images. Concatenate training and validation scores in file order within each split, divide them into approximately validation-sized groups and compute the maximum in each group. Take the higher of the second threshold and the mean of those maxima plus three population standard deviations. This last margin is an engineered precaution. It provides no statistical guarantee.

Using all normal images removed the nine extra pushpin alarms at seed 7. Five extra screw-bag alarms remained at that seed. The largest responses on clean images 033, 038, 068, 070 and 071 all occurred on row zero in one of the last two columns. At image boundaries the patch encoder has to reuse neighboring features, and the averaging operation reflects scores from inside the image. An unusual corner can therefore contribute repeatedly.

Each broad response needs three grid cells in every direction for its context and another three for the averaging window. We require the entire six-cell margin at inference. The new fallback cannot initiate an alarm in that border. The existing detector still covers the full image. Recomputing the maximum on the interior alone lowered the threshold enough to introduce two extra clean screw-bag alarms at seed 7, reducing structural Dice to 84.839%. We retained full-image calibration.

| Threshold and inference support | New structural overlaps, seed 42 / 7 | Additional clean alarms, seed 42 / 7 |
|---|---:|---:|
| All normal images, complete neighborhoods | 5 / 7 | 0 / 4 |
| Group maximum margin, complete neighborhoods | 4 / 5 | 0 / 0 |

We selected the second option, called `guard_tail`, to preserve logical performance and limit clean alarms. The choice followed retrospective comparisons. The same code and settings apply on every product.

| Product | Structural misses before | Structural misses after | Mean structural Dice before (%) | Mean structural Dice after (%) | Pooled structural Dice after (%) |
|---|---:|---:|---:|---:|---:|
| Breakfast box | 29 / 32 | 27 / 30 | 46.53 / 45.40 | 47.64 / 46.71 | 86.397 / 86.613 |
| Splicing connectors | 21 / 23 | 19 / 20 | 56.29 / 55.26 | 56.88 / 56.83 | 86.241 / 86.612 |

The other three products had no changes. Across the five products, structural misses fell from 58 to 54 and from 65 to 60. The change left logical counts intact and preserved all 15 pooled goals at each seed. The connector pooled score at seed 42 declined from 86.254% to 86.241%. A recovered overlap can still be small. For instance, on connector 017 the new mask covered just 90 / 70 of 2,228 annotated pixels.

### Reproduce the patch experiments

The [patch archive](normal_parts_patch_agreement_results.json) stores all calibration limits and sparse changes for the 36 initial controls. Its summary is for the initial validation-only positive patch rule. The [calibration archive](normal_parts_agreement_calibration_results.json) records the 21 calibration comparisons and summarizes the selected guarded rule. Their auditors reconstruct the remaining metrics from the same five-product counts. For each run only the new neural branch was fitted from scratch. Existing predictions came from the verified pose consensus archive. The optional AgreementContext adapter has a separate test for precedence and fallback selection.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for study in patch_agreement agreement_calibration; do
    out=$(mktemp -d)
    for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
        for seed in 42 7; do
            python -m "normal_parts.${study}_check" "$WORK/$name" "$seed" |
                xz -c > "$out/${name}_$seed.xz"
        done
    done
    python -m "normal_parts.${study}_results" "$out" |
        cmp - "normal_parts_${study}_results.json"
done
python -m unittest tests.test_patch_agreement tests.test_agreement_calibration
```

The independent rerun of the calibration experiment reproduced all ten per-product, per-seed reports byte for byte, including thresholds and per-image overlap counts. This check compares reports and does not establish mask identity or performance on an unseen product.

## Discovering compartments from quantities that stay constant

The previous detector often marked too much of a pushpin tray. A pin can move inside its compartment without changing the amount of material there. Counting the whole tray can hide a missing pin in one compartment when another has an extra pin. Can a network find the compartments by learning which measurements stay stable as objects move?

### Why measure locally?

[SceneBalance](normal_parts/scene_balance.py) first learned 12 measurements per cell on a 16 by 16 grid. Training rewards sums that vary less across intact normal images than across images with a horizontal or vertical section exchanged. A covariance penalty discourages duplicate measurements. Each cell's contribution to the squared deviation is its centered output dotted with the total deviation. These contributions sum to the score.

The whole-image objective admitted shortcuts. On juice bottles, adding six units to three mean channels of each validation descriptor yielded 100% probe AUROC at both seeds. Augmentation reduced this sensitivity but also reduced logical AUROC from 80.4 / 79.3% to 66.9 / 73.4%. This artificial probe tests feature sensitivity, without establishing the cause of individual errors on real images. On breakfast boxes even the randomly initialized network outperformed the trained one on logical AUROC (80.3 / 82.9% versus 68.0 / 59.7%). Results below use seeds 42 / 7 in that order.

[MaterialBalance](normal_parts/material_balance.py) instead maps each pixel's three color channels to one number using a shared network with 12 hidden units. It gets no coordinates. Over 400 updates on resized 96 by 96 normal images, it minimizes the variance of the total relative to the sum of individual pixel variances. A second term rewards pixel variation so a constant response is unattractive.

We look for cuts where the two sides each retain predictable quantities. We group minima within one continuous low-variance interval to avoid counting a wide divider twice. On synthetic layouts with randomly moving squares, this recovered the dividers of uneven 2 by 4 and 3 by 2 grids within one pixel at both seeds. Each resulting rectangle must have positive pixel variation and a variance ratio below one on held-out normals.

Only pushpins passed on this benchmark. Both seeds discovered row cuts at 35 and 63 and column cuts at 21, 39, 57 and 75. For a common standardized deviation rule, pooled logical Dice was 21.76 / 21.92% for the whole image, 59.00 / 58.91% for a uniform grid of the same size and 60.06 / 59.98% for learned cuts. Much of the gain came from measuring locally. Splicing normal images before training still worked at one seed. These controls limit what we can infer about semantic learning.

### Locating missing material and missing dividers

[MaterialPartition](normal_parts/material_partition.py) uses the less prevalent response polarity. Each cell's normal amount is its training median. The permitted range includes all validation ratios and extends at least from half to one and a half times the median. This assumes discrete changes. For excess material the mask follows visible pixels. For a shortage it covers the region where the material normally moves, trimming 0.5% of variation at either end of each axis.

| Pushpin proposal | Pooled logical Dice (%) | Mean logical Dice (%) |
|---|---:|---:|
| Expected footprint or visible excess | 93.21 / 93.23 | 77.46 / 77.50 |
| Also check dividers | 93.35 / 93.37 | 86.92 / 86.96 |
| Previous complete detector | 88.21 / 87.80 | 84.33 / 83.41 |
| Complete detector with selective replacement | 93.49 / 93.51 | 89.55 / 89.68 |

The quantity check missed 13 logical defects at each seed. A divider can disappear while every pin stays in place. [Seam](normal_parts/partition_seam.py) learns to distinguish profiles at the discovered cuts from nearby displaced profiles. It also measures contrast along a color direction estimated from normal dividers. When no quantity alarm fires, both signals must fall below their normal minima. Intact segments estimate how far the expected divider shifted. The neural check alone flagged 6 / 5 clean images, contrast alone flagged 1 / 1 and their intersection flagged none. The resulting standalone proposal overlapped every logical defect, but also fired on 12 structural images.

Replacing every prediction with an available proposal reduced structural Dice to 64.56 / 64.46%. [PartitionContext](normal_parts/partition_context.py) accepts a smaller nonempty proposal only when the previous mask exceeds twice the typical material area learned from normal cells. We compared thresholds of zero, one, two and three such areas retrospectively. One area still reduced structural Dice below target. The two-area rule changed 77 masks per seed, preserved structural Dice at 85.53 / 85.33% and yielded combined Dice of 93.37 / 93.39% (mean 85.46 / 85.52%).

All 15 pooled targets remain satisfied at both seeds. The other four products keep the earlier predictions. This is an optional refinement with engineered assumptions about rectangular compartments and replacement. It cannot catch an image missed completely by the prior detector. The benchmark informed these choices and does not establish blind transfer.

### Reproduce the partition study

The [archive](normal_parts_partition_context_results.json) includes scene controls, material controls, fitted boundaries, mask comparisons and replay against previous per-image counts. Set WORK to the parent of the five extracted category directories.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        stem=${name}_${seed}
        python -m normal_parts.scene_balance_check "$WORK/$name" "$seed" > "$out/scene_$stem.json"
        python -m normal_parts.material_balance_check "$WORK/$name" "$seed" > "$out/mass_$stem.json"
        python -m normal_parts.partition_seam_check "$WORK/$name" "$seed" | xz -c > "$out/seam_$stem.xz"
    done
done
python -m normal_parts.partition_context_results "$out" | cmp - normal_parts_partition_context_results.json
python -m unittest tests.test_partition_context
for seed in 42 7; do
    python -m normal_parts.partition_context_check "$WORK/pushpins" "$seed" --verify > "$out/live_$seed.json"
done
```

Fresh end-to-end fits at both seeds matched the replay on all 310 pushpin test images each. The check compares the active branch and each image's annotated, overlapping and predicted pixel counts. Equal counts do not guarantee identical mask locations. Neither run flagged a clean test image, and each found some overlap on all 91 logical and 81 structural cases.

## Distinguishing ingredient substitutions from local changes

After the partition experiment, logical breakfast-box image 006 still had zero overlap at both seeds. The compartment contained banana slices without the usual nuts. A patch can look ordinary in isolation while the collection of patches is unusual. The earlier mixture study recovered this case on a different region segmentation. The question here is whether the same idea works with the regions learned by PatchOrigin in the current pipeline.

### A neural control without spatial information

[BagNet](normal_parts/region_balance.py) sees a collection of 128 patches from one learned region. We create an imbalanced collection by projecting the features onto a random direction and resampling from the lowest quarter to three quarters of that ranking. A small network learns to distinguish these examples from intact collections, averaging its patch embeddings before classification. It has no access to the order of the patches. A second control measures the Mahalanobis distance of their average features. We use maximum scores on intact training and validation images as limits.

| Features and method | Standalone clean alarms (42 / 7) | Recovered 006 (42 / 7) | Pooled logical Dice after fallback (%) |
|---|---:|---|---:|
| Color and texture, BagNet | 0 / 8 | No / No | 86.94 / 83.00 |
| Color and texture, mean | 0 / 0 | No / No | 86.94 / 87.17 |
| Fine color and channel shares, BagNet | 6 / 40 | No / Yes | 84.23 / 70.39 |
| Fine color and channel shares, mean | 0 / 0 | No / No | 86.94 / 87.17 |

On a synthetic example the network distinguished two collections with exactly the same mean. The real-image results show why this is insufficient evidence for use in the detector.

### Keeping spatial evidence

[RegionSubstitution](normal_parts/region_substitution.py) uses the existing normal-only patch location model and its variable-region check. Only breakfast boxes passed the location reliability gate at both seeds. Within each variable region we fit the earlier four-class neural mixture model. A class can describe part of an ingredient or several similar materials. Its score measures how strongly neighboring patches belong to that class, averaged over three window sizes.

The earlier check shared the lowest relative coverage across all classes. At seed 7, the low class on 006 scored 0.006175, just above the shared limit of 0.006168. We instead require one class below its own normal minimum and another above its own normal maximum. This recovered 006 twice. Requiring only an excess added clean alarms at both seeds.

A large change can also occur in one small area. At seed 42, structural image 037 triggered the paired check. Marking the whole region covered 40,444 pixels for a 4,034-pixel annotation and lowered pooled structural Dice from 86.40% to 85.43%. We measure the largest local class probability averaged over a nine-by-nine window on the quarter-resolution grid. If the class with the greatest relative excess exceeds its own normal peak, we abstain from a whole-region substitution. The separate local mask control covered 3,860 annotated pixels but predicted 10,764. It is excluded from the selected rule.

[SubstitutionContext](normal_parts/region_substitution.py) preserves any previous nonempty prediction. The selected rule, called `supported` in the [comparison archive](normal_parts_region_substitution_results.json), changed just one of 275 breakfast-box predictions per seed. The new masks overlapped 38,342 / 38,339 of 40,299 annotated pixels on 006. The full detector still flagged 8 / 7 clean boxes.

| Breakfast-box metric (%) | Prior, 42 / 7 | With substitution, 42 / 7 |
|---|---:|---:|
| Pooled logical Dice | 86.94 / 87.17 | 87.40 / 87.62 |
| Mean logical Dice | 81.62 / 82.11 | 82.76 / 83.25 |
| Pooled combined Dice | 86.88 / 87.12 | 87.23 / 87.47 |
| Pooled structural Dice | 86.40 / 86.61 | 86.40 / 86.61 |

All 83 logical cases had some overlap. Structural misses remained at 27 / 30 of 90. The other four products abstained during the normal fit, so their results are carried forward. This is a retrospective improvement on one previously studied case. The neural networks learn appearance and region identity. The paired decision, local peak check and fallback order remain engineered.

### Reproduce the substitution comparison

Use the five extracted product directories under WORK. The comparison fits each added branch and replays its proposals against verified counts. The last command refits the entire assembled detector on breakfast boxes.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        stem=${name}_${seed}
        python -m normal_parts.region_substitution_check "$WORK/$name" "$seed" | xz -c > "$out/coverage_$stem.xz"
        if [[ $(xz -dc "$out/coverage_$stem.xz") != null ]]; then
            python -m normal_parts.region_balance_check "$WORK/$name" "$seed" | xz -c > "$out/patch_$stem.xz"
            python -m normal_parts.region_balance_check "$WORK/$name" "$seed" --color | xz -c > "$out/color_$stem.xz"
        fi
    done
done
python -m normal_parts.region_substitution_results "$out" | cmp - normal_parts_region_substitution_results.json
python -m unittest tests.test_partition_context tests.test_region_substitution
for seed in 42 7; do
    python -m normal_parts.substitution_context_check "$WORK/breakfast_box" "$seed" --verify > "$out/live_$seed.json"
done
```

The separate coverage, patch and color experiments reproduced their breakfast-box reports byte for byte at both seeds. Run `python -m normal_parts.region_substitution_results` without arguments for the five-product replay, including per-image means, misses and clean alarm counts.

Fresh end-to-end fits with three clustering attempts matched the archived replay for all 275 breakfast-box test images at each seed, including all 102 clean images. Each predicted binary mask was encoded as PNG and decoded before counting. We compared the annotated, predicted and overlapping pixel counts per image. Different masks can have identical counts.

### How sensitive is region discovery to clustering initialization?

We repeated the isolated substitution check with seeds 0, 1, 11 and 123. The check abstained at seed 123. It split the tray into regions of 3,660, 5,761, 4,995 and 6,064 cells. Agreement on normal validation images fell to 84.59%, below the unchanged 90% gate.

The [fixed-feature control](normal_parts/region_restart_check.py) holds each neural patch model and its predictions fixed. It changes only the initialization of four-region clustering. For each of three networks we tested seeds 0 through 15 plus the network seed, deduplicating seed 7. Increasing k-means attempts from three to twelve lets the algorithm keep the partition with the lowest squared distance on training features. Across 50 trials, 48 passed the normal validation gate with three attempts and all 50 passed with twelve. For the seed 123 network and initialization, mean squared distance fell from 0.473 to 0.430 and agreement rose to 91.99%.

With twelve attempts, all six independently fitted substitution branches detected logical 006 (94.64% to 94.99% Dice). None fired on clean boxes. Each branch changed only 006 when replayed separately against each of the two previous full detectors. Other products abstained at seeds 42 and 7. The [sensitivity archive](normal_parts_region_restart_results.json) records per-image proposals and both replays. The six runs cover the substitution branch alone. They do not represent six whole-detector refits or independent categories.

Use `SubstitutionContext.learn(train, val, seed, region_attempts=12)` for the additional attempts in this branch. The default stays at three for the published full-detector comparisons. The following commands reproduce the sensitivity analysis.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 123 42 7; do
    python -m normal_parts.region_restart_check "$WORK/breakfast_box" "$seed" > "$out/features_$seed.json"
done
for seed in 42 7 0 1 11 123; do
    for attempts in 3 12; do
        python -m normal_parts.region_substitution_check "$WORK/breakfast_box" "$seed" --attempts "$attempts" |
            xz -c > "$out/breakfast_box_${seed}_$attempts.xz"
    done
done
for name in juice_bottle screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.region_substitution_check "$WORK/$name" "$seed" --attempts 12 |
            xz -c > "$out/${name}_${seed}_12.xz"
    done
done
python -m normal_parts.region_restart_results "$out" | cmp - normal_parts_region_restart_results.json
python -m unittest tests.test_region_restart
```

## Localizing unfamiliar material within a learned compartment

A compartment can contain approximately the usual amounts of light and dark material while one object is foreign. In breakfast-box image 004 a patterned brown object covered 13,863 annotated pixels. Individual dark patches also appear on normal nuts. The current substitution detector left this image unmarked. An earlier geometry-dependent experiment had also identified the importance of comparing similar materials on this case.

### What changes in a neighborhood?

[RegionEmbedding](normal_parts/region_embedding.py) starts with the normal patch location network. Its predictions define regions of similar appearance. As in the previous experiment, we only examine regions with substantial variation between normal images and require reliable location prediction. No product name or compartment coordinates enter the model.

For each eligible region we sample 200 patches per training image, standardize their features and map them to 48 random Fourier features. We estimate the mean and regularized covariance of these features and whiten the deviations. Neighboring patches now each have a vector describing how their appearance differs from normal. Two scoring rules answer different questions.

* Averaging vector lengths measures how unusual individual patches look.
* Taking the length of the average vector measures how consistently nearby patches differ in the same direction. Opposing deviations can cancel.

We evaluated both rules on windows of 5, 11 and 19 cells on the quarter-resolution grid. Outside the learned region the contribution is zero. The initial validation maximum was too permissive. For example, the 19-cell coherent score on hidden neural features triggered nine additional clean alarms at both seeds. The selected rule uses the highest score on all training and validation images, separately for each region and scale.

[MaterialNeighborhood](normal_parts/embedding_extent.py) first checks the five-cell coherent score using color, relative channel brightness and local contrast. Connected areas above 55% of the normal limit must contain a peak above the limit. If this finds nothing, a second check uses the location network's input measurements averaged at two scales. It finds the largest validation-normalized 19-cell response, requires that same location to exceed the all-normal limit and grows a connected mask down to 35% of the peak. These fractions and the priority order are retrospective choices. The [archive](normal_parts_embedding_extent_results.json) retains alternative scales, mask thresholds and local projections onto the direction of the strongest response.

### What did the network contribute?

The following comparisons keep the fine-scale decision fixed and change the broad-scale representation. Each uses the same regions learned by the location network. Values are pooled structural Dice for seeds 42 / 7.

| Broad representation | Dice (%) |
|---|---:|
| Trained hidden layer | 86.902 / 87.045 |
| Same architecture with initial random weights | 86.888 / 87.079 |
| Network input features | 86.904 / 87.064 |

Training the hidden representation gave no consistent advantage in this comparison. We chose the input features to avoid an extra network evaluation for each image. The question of whether the learned region boundaries matter is separate.

Two controls combined all eligible regions. The first sampled 200 patches per image overall. The second combined the exact patches from the separate fits after sampling. Both used one distribution and one set of calibration limits per feature type across eligible regions.

| Region treatment | Recovered misses, 42 / 7 | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|---:|
| Previous detector | 0 / 0 | 86.397 / 86.613 | 47.64 / 46.71 |
| Pooled before sampling | 1 / 0 | 86.452 / 86.613 | 48.22 / 46.71 |
| Pooled after sampling | 2 / 1 | 86.470 / 86.691 | 49.18 / 47.57 |
| Separate learned regions | 5 / 2 | 86.904 / 87.064 | 51.42 / 48.28 |

Separate fits recovered 004 and 028 at both seeds, plus 021, 027 and 037 at seed 42. A pooled fit recovered 051 at seed 7, which the separate fits missed. Neither pooling control establishes that these particular boundaries are optimal. Separate fits change both the appearance model and its calibration.

[NeighborhoodContext](normal_parts/embedding_extent.py) preserves every nonempty prior mask. Logical counts and clean alarms were unchanged. Combined Dice rose from 87.23 / 87.47% to 87.34 / 87.57%. Structural misses fell to 22 / 28 of 90. The gap between pooled and mean structural Dice remains large. The other four products abstained during fitting at both seeds. All 15 pooled goals remain satisfied per seed.

The independent two-scale branch refit matched the separately evaluated proposals on every breakfast-box test image at each seed, before any previous mask took precedence. The comparison checks annotated area, predicted area and overlap after encoding and decoding binary masks. We replayed the final fallback against earlier counts. These numbers do not represent fresh end-to-end retraining of every stage. Both the benchmark examples and their annotations informed development.

### Reproduce the neighborhood checks

Run `python -m normal_parts.embedding_extent_results` for the archived five-product replay. To regenerate the archive with the five prepared directories under WORK, run the following from the repository root.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        stem=${name}_${seed}
        python -m normal_parts.neighborhood_check "$WORK/$name" "$seed" | xz -c > "$out/$stem.xz"
        if [[ $(xz -dc "$out/$stem.xz") == null ]]; then continue; fi
        for control in pooled merge; do
            python -m normal_parts.neighborhood_check "$WORK/$name" "$seed" "--$control" |
                xz -c > "$out/${control}_$stem.xz"
        done
        for mode in color texture neural; do
            python -m normal_parts.region_embedding_check "$WORK/$name" "$seed" "$mode" |
                xz -c > "$out/initial_${mode}_$stem.xz"
        done
        for mode in color texture input random neural; do
            python -m normal_parts.embedding_extent_check "$WORK/$name" "$seed" "$mode" |
                xz -c > "$out/extent_${mode}_$stem.xz"
        done
    done
done
python -m normal_parts.embedding_extent_results "$out" | cmp - normal_parts_embedding_extent_results.json
python -m unittest tests.test_embedding_extent
```

## Learning which way a component extends

The previous detector missed 3 of 137 logical screw-bag defects at seed 42 and 4 at seed 7. The misses involved shortened parts with nearby attachment points. The existing alignment used the expected appearance of a whole intact part. A shortened part can make that alignment unreliable. At seed 7 two predictions already contained pixels, but none landed on the defect. Simply filling empty masks could never fix those two cases.

### Learning from the attached end

I used the existing alignment to obtain training examples from normal images. Both measured lengths had to agree with the learned pair of lengths within six pixels. That retained 334 of 360 training images at seed 42 and 330 at seed 7. A small convolutional network learned to rank 120 directions using only a 17 × 30 patch near each attachment. The detector then measured where the part ended along the predicted direction and used the previous joint length model to infer which interval was missing.

One problem remained. When the direction was reversed, the back of the attachment could look like the end of a very short part. I trained another network on 49 × 24 patches around proposed ends. Positive examples came from the measured normal tips with two pixels of jitter. For half the negative examples I turned the view around by 180 degrees and ran the endpoint detector again. This gave the network examples of the exact mistake it needed to recognize.

| Held-out normal probe | Seed 42 | Seed 7 |
|---|---:|---:|
| Intact tips accepted | 101/102 | 99/100 |
| Reversed views accepted with random negatives alone | 12/102 | 11/100 |
| Reversed views accepted with reverse negatives included | 1/102 | 1/100 |
| Artificially shortened to 45%, end measured within tolerance | 79/102 | 96/100 |
| Artificially shortened to 45%, measured and accepted | 50/102 | 54/100 |
| Artificially shortened to 70%, measured and accepted | 99/102 | 97/100 |

For the shortening probe I removed an interior strip after alignment, keeping the attachment and tip. Percentages refer to the shorter normal length. A simple half-length cutoff also rejected all but one reversed view at each seed and matched the learned check when filling empty masks on this benchmark. It rejected every measured 45% example. The synthetic probe tests the endpoint decision in isolation. It provides no evidence about how reliably the detector would find and align such short parts in new photographs.

### Which predictions should change?

| Filling empty masks only | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Previous detector | 85.281% | 85.115% |
| Local direction alone | 83.860% | 83.771% |
| Restrict to unusually short components | 83.885% | 84.005% |
| Also check the tip with random negatives | 84.703% | 84.547% |
| Include reversed negatives | 85.281% | 85.115% |

The direction model alone triggered three additional alarms on good images at each seed. Restricting the repair to short parts and learning to reject reversed views removed all three. Giving every verified proposal priority over existing predictions still reduced structural Dice to 79.798% and 83.864%. The tip classifier can tell us that a part ends somewhere without telling us whether the old prediction was wrong.

I kept an existing mask when it overlapped the proposed repair. For a disjoint replacement, both attachment scores had to exceed the strongest third candidate on normal validation images, and both measured lengths had to supply all 16 columns of upstream context. Disjointness alone reduced structural Dice to 83.340% and 83.986%. These safeguards are engineered decisions.

| Screw-bag metric | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Logical images with zero overlap | 3 → 0 | 4 → 0 |
| Mean logical Dice per defective image | 86.858% → 88.272% | 86.025% → 88.055% |
| Pooled logical Dice | 96.825% → 96.834% | 95.948% → 95.991% |
| Mean combined Dice per defective image | 82.527% → 83.412% | 81.580% → 82.850% |
| Pooled combined Dice | 96.590% → 96.599% | 95.725% → 95.767% |
| Pooled structural Dice | 85.281% → 85.281% | 85.115% → 85.115% |
| Good images with alarms | 1 → 1 | 0 → 0 |

At seed 42 the detector filled three empty masks. At seed 7 it filled two and replaced two misplaced predictions. Every one of the 137 logical defects had some overlap at both seeds. Overlap can still be partial. Structural misses remained at 8 and 9 of 82.

### Verification and scope

I refit the previous detector and the local direction branch separately for both seeds. I decoded the masks, checked the previous counts against the archive on all 341 images per seed, checked candidate counts against the independent branch run, and measured the intersections before choosing replacements. The commands below fit both branches together for the conflict check and separately refit the local branch for the controls. The results archive retains positive proposals, conflict measurements and control summaries.

Only screw bags activated this route in the earlier five-product evaluation. Replaying the other four products unchanged gives 15 passing pooled targets per seed across 1,568 images. The remaining zero-overlap logical case is a splicing connector at seed 42. Breakfast boxes still account for 22 and 28 structural misses. Test failures informed the design, so these results are retrospective. Generalization and fully learned selection remain open.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.attachment_rank_check "$WORK/screw_bag" "$seed" |
        xz -c > "$out/rank_screw_bag_$seed.xz"
    python -m normal_parts.attachment_context_check "$WORK/screw_bag" "$seed" |
        xz -c > "$out/full_screw_bag_$seed.xz"
done
python -m normal_parts.attachment_rank_results "$out" | cmp - normal_parts_attachment_rank_results.json
python -m normal_parts.attachment_rank_results
python -m unittest tests.test_attachment_rank
```

## Learning to distinguish a lasting offset from a wobble

The last logical mask with no overlap was a small interruption in the connection between two parts. On connector 007 both landmark fits measured a jump of roughly half a material width. The earlier profile network used absolute differences. A shift followed by a return and two successive shifts in the same direction can produce identical inputs. The earlier displacement score was below the validation cutoff at seed 42 and above it at seed 7.

[StepContext](normal_parts/span_step.py) reuses the fitted logical detector and runs only on empty predictions with a learned material span on the linked route. A one-dimensional convolutional network sees the width and signed changes in center position. During training it sees normal traces, artificial lasting shifts and brief excursions lasting one to four samples. Only lasting shifts receive positive labels around the change. The network learns from normal profiles without image coordinates. The perturbation design, use of the linked route, calibration and fallback order remain engineered.

| Check on previously empty masks | Additional good-image alarms at 42 / 7 | Logical misses at 42 / 7 |
|---|---:|---:|
| Previous detector | 0 / 0 | 1 / 0 |
| Absolute changes, validation calibration | 1 / 3 | 0 / 0 |
| Absolute changes, training and validation calibration | 1 / 2 | 0 / 0 |
| Signed changes, validation calibration | 0 / 2 | 0 / 0 |
| Signed changes, training and validation calibration | 0 / 0 | 0 / 0 |

All four variants recovered the missed case. The signed representation helped suppress false alarms. Two normal seed-7 test traces exceeded the validation limit of 0.999 but stayed below the training maximum of 2.687. Using the greater of zero and both normal maxima removed these alarms. This choice was informed by development failures.

For a separate diagnostic I shifted each of 60 validation traces in both directions by half its usual width. At each seed the signed model rejected all 120 temporary two-sample excursions. It found 81 and 91 of 120 persistent shifts. The absolute model detected more persistent shifts (109 and 107) but also flagged 13 and 14 temporary excursions. This probe uses synthetic changes to calibration traces and measures the local decision only.

The selected check changed one prediction across both runs. At seed 42, 53 of the 80 predicted pixels fell inside the 90-pixel annotation, giving 62.35% Dice on that image. Mean connector logical Dice rose from 84.06% to 84.64%. Pooled logical Dice changed from 94.18938% to 94.18972%. At seed 7 the previous prediction already overlapped the annotation, so it was preserved. No structural predictions changed.

The [archive](normal_parts_span_step_results.json) contains measurements from fresh landmark and span fits on all 312 connector images per seed. Refitting from cached landmark rows reproduced the two reports byte for byte. The five-product replay uses earlier counts for the existing detector and applies only the new fallback to empty masks. It is a retrospective evaluation. Across 1,568 images per seed all 15 pooled goals passed. All 561 logical cases had some overlap at both seeds. Structural misses remained at 49 and 58 of 432, concentrated in breakfast boxes and connectors.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.span_step_check "$WORK/splicing_connectors" "$seed" > "$out/splicing_connectors_$seed.json"
done
python -m normal_parts.span_step_results "$out" | cmp - normal_parts_span_step_results.json
python -m normal_parts.span_step_results
python -m unittest tests.test_span_step
```

## Checking surface damage at multiple scales

After the logical offset study, breakfast boxes and connectors accounted for 41 of 49 and 48 of 58 structural misses. Some annotated marks spanned only a few pixels across. A preliminary classifier using the mean and variation of color in two-pixel and four-pixel blocks recovered just one connector case at seed 42 with a threshold based on all normal images. It did not recover any missed breakfast-box defects. Finer color samples alone appeared insufficient.

### Training from normal surfaces

[StrokeSurface](normal_parts/stroke_surface.py) trains the existing convolutional SurfaceNet on normal 64 × 64 crops. One training distribution adds elongated marks with random orientation, shading, color and blur. The other uses the original broader corruptions, including reflected material and brightness changes. Both use 1,100 optimization steps per fit. The distributions differ in appearance as well as geometry, so the comparison cannot isolate the effect of width.

The network predicts a score every two pixels. For each normal training and validation image, I recorded its largest response before averaging and after averaging over windows of 3, 7 and 13 cells. The detector first requires the seven-cell average to exceed its maximum over all normal images. It also requires one of two signals somewhere in the same image.

- A single-cell score above the validation maximum.
- A 13-cell average above the maximum across training and validation.

This checks agreement at image level. The two peaks can be in different locations. Without this check a normal pushpin image triggered an additional alarm at both seeds, lowering pooled structural Dice to 84.545% and 84.305%. A normal breakfast box also triggered an alarm at seed 7.

The detector grows a mask around the seven-cell peaks. For the narrow-mark model it keeps that mask if there is a sharp peak. Otherwise it retains only pixels with interpolated raw logits above one. The broader model always uses this tighter boundary. [StrokeContext](normal_parts/stroke_surface.py) keeps previous nonempty masks, tries the narrow model first and consults the broad model if needed. The same procedure runs on every product. The training distributions, thresholds, mask growth and order remain design choices informed by this benchmark.

### What changed

| Connector surface check | Structural misses at 42 / 7 | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|---:|
| Previous detector | 19 / 20 | 86.241 / 86.612 | 56.88 / 56.83 |
| Narrow model only | 16 / 19 | 86.630 / 86.611 | 59.00 / 57.50 |
| Broad model only | 18 / 18 | 86.359 / 86.695 | 57.31 / 58.22 |
| Both, grow every mask | 16 / 17 | 86.630 / 86.444 | 59.00 / 58.32 |
| Both, trim every mask at one | 16 / 17 | 86.416 / 86.694 | 58.15 / 58.90 |
| Selected boundaries | 16 / 17 | 86.630 / 86.694 | 59.00 / 58.90 |

The new masks overlapped connector defects 012, 022 and 036 at seed 42 and 018, 036 and 054 at seed 7. On 036 at seed 7, unrestricted growth covered all 190 true pixels but marked 1,168 pixels. Trimming retained 166 hits in 391 predicted pixels. The two runs recovered different cases, so the number of hits alone overstates consistency.

On screw bags the narrow model recovered 026 at seed 7, with 1,195 hits among 1,568 predicted pixels and 1,416 annotated pixels. Pooled structural Dice rose from 85.115% to 85.476% and mean structural Dice from 74.15% to 75.13%. Screw bags at seed 42, breakfast boxes, juice bottles and pushpins were unchanged. In particular, **the new models did not solve the breakfast-box problem**. The detector still missed 22 / 28 of 90 structural defects there.

Across all five products the number of zero-overlap structural cases fell from 49 to 46 and from 58 to 54 out of 432. There were no additional clean alarms, and all 561 logical cases retained overlap per seed. All 15 pooled goals passed at both seeds. The [archive](normal_parts_stroke_surface_results.json) retains calibration limits and every change proposed on an empty prior mask. This evaluation combines fresh surface fits with previously verified per-image counts. Test results informed development and selection, so a blind evaluation remains necessary.

I repeated both connector fits at each seed and the narrow screw-bag fit at seed 7. The calibration limits and all reported counts matched exactly across 312 connector images per fit and 341 screw-bag images. Pixel-for-pixel identity was not checked.

### Reproducing the surface comparison

Run the following with the five prepared product directories under WORK. The two fits per seed score all test images independently of the earlier detector. The replay applies precedence using the earlier archived counts. Use the same CPU settings as the previous experiments.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.stroke_surface_check "$WORK/$name" "$seed" |
            xz -c > "$out/stroke_${name}_$seed.xz"
        python -m normal_parts.stroke_surface_check "$WORK/$name" "$seed" --broad |
            xz -c > "$out/basic_${name}_$seed.xz"
    done
done
python -m normal_parts.stroke_surface_results "$out" | cmp - normal_parts_stroke_surface_results.json
python -m normal_parts.stroke_surface_results
python -m unittest tests.test_stroke_surface
```

## Learning how dark marks vary by component type

The previous whole-image networks left 22 and 28 of 90 structural breakfast-box cases with zero overlap. A small dark speck on one normal validation fruit produced a stronger response than many real defects. A single threshold would let normal variation on that kind of fruit hide damage on another kind.

[ComponentShadow](normal_parts/component_shadow.py) uses the landmark detector's centers and radius to extract 128 × 128 views. CountNet discovers two appearance groups with typical counts of one and two per box. No fruit names or region coordinates enter training. I drew 7,000 normal 32 × 32 patches and made a second copy of each with an irregular shaded area. A convolutional network learned to distinguish the two sets.

Each update includes 96 intact examples and 32 altered examples. I compared averaging the loss on all intact patches with averaging it on the 32 intact patches the network found hardest to distinguish from damage. Both fits use the same generated patches, initialization and sampling order. The selected model scores the component interior every four pixels and averages neighboring scores over three by three cells.

### Separating detection from extent

Each appearance group has its own cutoff, the largest smoothed score on that group's normal validation examples. At seed 42 the two limits were 4.31 and 10.75. The weaker of the two recovered responses peaked at 4.86, so it cleared the first cutoff but would have failed a shared cutoff. Including all training peaks raised the first cutoff to 10.34 and removed both recoveries. This sensitivity to calibration is an important limitation.

On image 071 the annotation has two separate marks of 164 and 386 pixels on one fruit. The largest score located the smaller mark. I therefore compared keeping just that peak, using all positive peaks on the same component, and using positive peaks within one training-patch width of the strongest one. The last approach captures a second nearby mark while limiting expansion to unrelated locations. A color threshold estimates the boundary around each peak. The selected masks extend by half a scoring step to account for the coarse grid.

| Breakfast-box comparison | Misses at 42 / 7 | Good images flagged at 42 / 7 | Mean structural Dice (%) |
|---|---:|---:|---:|
| Previous detector | 22 / 28 | 8 / 7 | 51.42 / 48.28 |
| Uniform normal loss, separate cutoffs | 22 / 27 | 10 / 7 | 51.42 / 49.17 |
| Hard normal examples, shared cutoff | 22 / 28 | 8 / 7 | 51.42 / 48.28 |
| Hard examples, separate cutoffs, single peak with margin | 20 / 27 | 8 / 7 | 52.53 / 48.76 |
| Hard examples, separate cutoffs, all peaks without margin | 20 / 27 | 8 / 7 | 52.46 / 48.73 |
| Hard examples, separate cutoffs, nearby peaks without margin | 20 / 27 | 8 / 7 | 52.74 / 49.16 |
| Hard examples, separate cutoffs, nearby peaks with margin | 20 / 27 | 8 / 7 | 52.94 / 49.17 |

On 071 the selected rule covered 519 of 550 true pixels in a 737-pixel mask at seed 42 and 495 in a 684-pixel mask at seed 7. Keeping just the strongest peak with the same margin covered 164 true pixels at each seed. The extra seed-42 recovery on 060 covered 208 of 506 pixels. No other previous predictions changed. Breakfast-box pooled structural Dice rose from 86.904% to 86.926% and from 87.064% to 87.078%.

[ShadowContext](normal_parts/component_shadow.py) uses this model only when the earlier scan learned an inventory within a region and returned an empty mask. Only breakfast boxes activated that route. Across five products, structural misses fell to 44 and 53 of 432. All 561 logical cases retained overlap per seed and all 15 pooled goals passed. The gains depend on two distinct defective images. The corruption model, threshold selection and nearby-peak rule were informed by retrospective experiments. Transfer to unseen products remains unverified.

### Reproducing the component comparison

I refit the landmarks, appearance groups and surface models from normal photos at each seed. Separate fits using cached landmarks reproduced the complete reports byte for byte, including all 275 test images per seed. The five-product replay applies these proposals to the earlier archived counts. It does not retrain the full detector.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.component_shadow_check "$WORK/breakfast_box" "$seed" > "$out/breakfast_box_$seed.json"
done
python -m normal_parts.component_shadow_results "$out" | cmp - normal_parts_component_shadow_results.json
python -m normal_parts.component_shadow_results
python -m unittest tests.test_component_shadow
```

## Where structural localization loses pixels

I separated the structural cases in the component shadow replay by whether the predicted mask had any overlap with the annotation and, when it did, which mask was larger. The comparison uses all 432 structural images at each seed. It excludes good images, so the error totals below cannot reconstruct pooled Dice on their own.

| Prediction | Cases at 42 / 7 | Extra pixels at 42 / 7 | Missed pixels at 42 / 7 | Sum of per-image Dice losses at 42 / 7 |
|---|---:|---:|---:|---:|
| Empty | 42 / 51 | 0 / 0 | 61,819 / 78,653 | 42 / 51 |
| Nonempty with no overlap | 2 / 2 | 12,944 / 6,712 | 1,974 / 7,038 | 2 / 2 |
| Overlap, smaller prediction | 218 / 207 | 70,164 / 39,635 | 269,908 / 231,901 | 58.63 / 55.24 |
| Overlap, larger prediction | 170 / 171 | 141,171 / 160,929 | 45,616 / 68,962 | 35.43 / 33.09 |
| Overlap, equal areas | 0 / 1 | 0 / 40 | 0 / 40 | 0 / 0.45 |

The loss in the final column is the sum of one minus Dice on each image, using Dice on a zero-to-one scale. Smaller predictions account for more of this loss than all zero-overlap cases combined at both seeds. On breakfast boxes alone these predictions missed 174,807 and 136,224 pixels. Some also contained substantial areas outside the annotation. Simply enlarging every mask could increase false positives. This motivated testing whether local image evidence can guide a correction.

Run `python -m normal_parts.extent_audit` to reproduce the partition by product. The tests in `tests.test_extent_audit` check that each partition reconstructs the earlier defect count, miss count and mean Dice.

## Learning how far a small defect extends

A detector can find the center of a mark and miss its edges. I trained two convolutional networks on the same 10,800 synthetic edits per fit. Each saw the image, its local contrast and a rough mask. One received masks with shifted edges, erosion or dilation. The other also received deliberately truncated masks in about 40% of examples. Both learned to recover the outline of the edit.

On 512 paired edits of normal validation crops I compared the two networks under each kind of mask error. The first rule required the edge model to beat both the initial mask and the fragment model on both comparisons, using mean Dice after growth. This failed on screw bags. Pooled structural Dice dropped from 85.28 to 84.74 and 85.48 to 84.73. The fragment model itself scored below the initial mask on the edge probe at both seeds. I therefore tightened the rule to require both models to improve over the initial mask on both probes, with the edge model winning each time. This extra condition was chosen after seeing the screw-bag failure. This rule uses no product names or real defect labels at inference. I chose the rule after examining benchmark results, so the comparison is retrospective. The synthetic probes use a single orientation. At inference I average logits over four quarter turns and add pixels with positive average logits. The crop spans twice the longest mask dimension, with a minimum side of 40 pixels. The 160-pixel training limit caps the original mask at 80 pixels along either axis.

| Breakfast-box structural Dice | Pooled, seed 42 / 7 | Mean per image, seed 42 / 7 |
|---|---:|---:|
| Previous prediction | 86.93 / 87.08 | 52.94 / 49.17 |
| Expand by one pixel | 86.93 / 87.07 | 53.54 / 49.60 |
| Network trained with fragments | 86.92 / 87.04 | 53.54 / 49.55 |
| Network trained on edge errors | 86.98 / 87.09 | 53.76 / 49.83 |

The selected network recovered 2,388 and 1,789 additional true pixels on structural cases. It improved 32 and 24 of the 90 images and hurt 4 and 10. The remaining images tied. Resampling paired structural images 10,000 times gave 95% percentile intervals of +0.36 to +1.42 and +0.20 to +1.31 points for the mean gains. These describe variation across these images conditional on the fitted models. They exclude uncertainty from choosing the rule and retraining.

No logical defect mask changed on breakfast boxes. Existing alarms on good boxes grew by 491 and 683 pixels, reducing pooled logical Dice by 0.005 and 0.007 points. Mean combined Dice rose from 67.25 to 67.67 and 65.52 to 65.87. Growth cannot recover an empty prediction.

Unconditional growth within the same size limit cost 3.28 and 3.81 points of pooled structural Dice on pushpins. On connectors it reduced mean structural Dice by 0.89 and 0.30 points. Both products failed the validation comparison at both seeds. These controls illustrate why improving a simulated mask alone is insufficient evidence of transfer.

The stricter rule enabled growth only for breakfast boxes at both seeds. All 15 pooled goals passed at each seed, with 44 and 53 structural misses and zero logical misses. All earlier counts matched on 1,568 images per seed. I used separate fits and losslessly saved masks for breakfast boxes and connectors and ran the full pipeline in one process per fit for the other three products. The rule still needs a blind evaluation. It may simply separate these five products by chance.

To reproduce, point `WORK` at the directory containing the five extracted categories. The archive stores validation scores and per-image overlap counts for 26 controls on nonempty masks up to 192 pixels. The wider range records the exploratory comparisons. Replay uses only the smaller training range. Building the archive checks the original counts against the preceding detector on every image.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.fragment_extent_check "$WORK/$name" "$seed" | xz -c > "$out/${name}_$seed.xz"
    done
done
python -m normal_parts.fragment_extent_results "$out" | cmp - normal_parts_fragment_extent_results.json
python -m normal_parts.fragment_extent_results
python -m unittest tests.test_fragment_extent
```

## Predicting a hidden pixel from its surroundings

The extent model cannot find a defect when the original mask is empty. Inspection of the remaining breakfast-box failures showed two distinct problems. Small pits can look like normal stems, and several defects lie outside the fruit crops entirely. Comparing internal features of the shadow network with nearby textures did not consistently recover the pits across seeds. A crack in the tray, however, interrupted a normally smooth area. I tested whether a single local prediction task could find this kind of change anywhere in an image.

[PixelContext](normal_parts/pixel_context.py) samples 1,024,000 five-by-five grayscale patches per fit from normal training photographs. A small convolutional network predicts the hidden center pixel from its 24 neighbors. It learns the difference from the average of the four adjacent pixels. The center weight is zero during inference. Changing the hidden value leaves the prediction unchanged, which the unit test checks directly.

For comparison I also measured the difference from a Gaussian blur. Both methods average absolute errors over nine-by-nine windows. Each position has its own scale, the largest training response plus half a grayscale level. The largest normalized response on normal validation images sets the alarm threshold for each method, with a minimum of one. This allows different levels of detail on a tray divider and on cereal without drawing their boundaries.

When the earlier mask is empty, each method follows its strongest peak through connected pixels above the training scale, up to 18 pixels away. If the two regions overlap, the detector returns their union. The window sizes, calibration and agreement rule are engineered. Both methods use the same settings across all five products.

| Method | Additional clean alarms across five products, seeds 42 / 7 | Pushpin pooled structural Dice (%) | Breakfast-box mean structural Dice (%) |
|---|---:|---:|---:|
| Previous predictor | 0 / 0 | 85.53 / 85.33 | 53.76 / 49.83 |
| Neural prediction alone | 7 / 9 | 84.36 / 83.74 | 54.35 / 50.40 |
| Blur alone | 3 / 3 | 85.34 / 85.14 | 54.29 / 50.36 |
| Overlapping regions | 0 / 0 | 85.53 / 85.33 | 54.37 / 50.42 |

Only breakfast-box structural image 003 changed after requiring agreement. The two fits covered 144 and 137 of the 363 annotated pixels with 16 extra pixels each. The method located part of the crack. It still missed most of its area. Breakfast-box structural misses fell from 20 to 19 and 27 to 26. Across all five products the counts fell from 44 to 43 and 53 to 52 out of 432. All 561 logical cases retained their previous masks and all 15 pooled targets passed at each seed.

The [archive](normal_parts_pixel_context_results.json) contains the validation thresholds and separate proposal counts for all 1,568 test images per seed. I refit the new predictor on all five categories and replayed the preceding detector from archived counts. Independent breakfast-box refits reproduced both reports byte for byte. I examined test errors while selecting the method. The two seeds recovered the same example, so these results cannot establish transfer to new defects or products.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.pixel_context_check "$WORK/$name" "$seed" > "$out/${name}_$seed.json"
    done
done
python -m normal_parts.pixel_context_results "$out" | cmp - normal_parts_pixel_context_results.json
python -m normal_parts.pixel_context_results
python -m unittest tests.test_pixel_context
```

## Learning when neighboring materials share space

All 561 logical cases had some overlap, but overlap alone hid a large error on breakfast-box image 048. The previous mask covered 1,772 of 24,526 annotated pixels at seed 42. The detector marked the boundary between two foods while overlooking much of the exposed tray. Images 049 through 051 showed a similar problem. In normal boxes one food can spread into the space occupied by its neighbor. A shortage of both foods changes their outside boundary.

### Discovering the relationship

[SharedCoverage](normal_parts/shared_coverage.py) starts with the existing PatchOrigin network. Its normal-image predictions give each patch a likely region of origin. For each pair of regions I measured how many disagreements with the usual layout remain when patches from either region count as compatible. The model picks the unique pair with the smallest remaining fraction when merging removes more than half of the disagreements. This criterion is hand-designed. The network supplies the regions and their patch assignments without product names, ingredient labels or coordinates.

For breakfast boxes the selected pairs were numbered 0 and 2 at seed 42 and 1 and 3 at seed 7. They retained only 24.11% and 21.17% of their original disagreements. For each side, I counted patches assigned to neither region. A partial shortage requires both sides to exceed their respective maxima across normal training and validation images. Each side must still have a majority of patches matching its own region. This keeps complete substitutions and one-sided changes with the preceding detector.

### Learning the outside boundary

A second network learns to recognize the shared material from color and fine texture. Training targets come from the pair's usual positions. The network receives no position inputs, so it has to use appearance to distinguish food from exposed tray. I ran it on normal training photographs to estimate how often material covers each position. The selected mask marks places covered in more than a quarter of normal images that now look empty within eight patch cells of a coarse shortage. The area and distance cutoffs are engineering choices.

| Logical image | Previous Dice at 42 / 7 (%) | Shared coverage at 42 / 7 (%) |
|---|---:|---:|
| 048 | 9.66 / 15.91 | 85.09 / 86.12 |
| 049 | 40.96 / 45.72 | 88.06 / 88.79 |
| 050 | 53.12 / 56.20 | 89.23 / 89.52 |
| 051 | 40.17 / 50.59 | 88.67 / 89.17 |

### What contributed to the gain?

The controls below use the same shortage decision. Separate scoring marks disagreements with each region's own label. Coarse scoring ignores exchanges between the pair. The last three rows use the second network with different minimum normal coverage frequencies. Results include all 83 logical breakfast-box defects. Pooled scores also include clean predictions.

| Mask | Pooled logical Dice at 42 / 7 (%) | Mean logical Dice at 42 / 7 (%) |
|---|---:|---:|
| Previous | 87.39 / 87.61 | 82.76 / 83.25 |
| Separate regions | 87.45 / 87.67 | 83.03 / 83.50 |
| Coarse pair | 87.57 / 87.79 | 83.11 / 83.62 |
| Neural boundary, 50% | 88.33 / 88.46 | 84.99 / 85.27 |
| Neural boundary, 10% | 88.46 / 88.53 | 85.28 / 85.43 |
| Neural boundary, 25% | 88.46 / 88.56 | 85.26 / 85.48 |

Most of the gain came from estimating the boundary with the appearance network. The 10% and 25% cutoffs traded places across seeds. Breakfast-box pooled combined Dice rose from 87.36% to 88.18% and from 87.58% to 88.31%. The other four products fell below the existing PatchOrigin reliability requirement. Their predictions stayed unchanged, as did all clean and structural predictions on breakfast boxes. All 15 pooled targets passed at both seeds.

I refit the region discovery stage on all five products and replayed the previous masks from counts. Independent breakfast-box refits reproduced the two [reports](normal_parts_shared_coverage_results.json) byte for byte. The test cases informed the design, and the gain comes from just four examples in one category. Transfer to other products with shared compartments remains unverified.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle breakfast_box screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.shared_coverage_check "$WORK/$name" "$seed" > "$out/${name}_$seed.json"
    done
done
python -m normal_parts.shared_coverage_results "$out" | cmp - normal_parts_shared_coverage_results.json
python -m normal_parts.shared_coverage_results
python -m unittest tests.test_shared_coverage
```

## Counting texture outside a visible component

I ranked all 561 logical cases by their change in Dice between the two fits. Screw-bag image 085 changed by 94.76 percentage points. At seed 42 the detector highlighted possible locations of a missing screw. At seed 7 it marked just 2,528 pixels on the remaining part, giving 3.36% Dice. Both neural center detectors found weak evidence of a second screw. The original texture check then counted 5,845 active cells at seed 7, above the minimum of 5,768 on normal validation images. Enough familiar texture on the visible part can hide the absence of another.

[ResidualInventory](normal_parts/residual_inventory.py) reuses the learned center and texture networks on the mobile route. Around the strongest landmark in each normal validation photograph it counts texture responses in concentric rings, one feature cell wide. The first ring where fewer than half the available cells respond sets the exclusion radius. It learns a second lower bound from the minimum amount of texture outside that radius. The majority cutoff and use of a circular neighborhood are engineering choices.

If the center detector finds too few parts and the global texture count passes, the new check asks whether there is enough texture outside the visible core. If that count is too low, the existing free-space network highlights plausible positions for an absent part. This protects the earlier shortage decisions. Replacing the whole-image test outright would lose image 079 at seed 7.

| Measurement on logical image 085 | Seed 42 | Seed 7 |
|---|---:|---:|
| Learned exclusion radius in image pixels | 36 | 42 |
| Total texture cells / validation minimum | 5,181 / 5,367 | 5,845 / 5,768 |
| Outside cells / validation minimum | 4,259 / 4,556 | 4,684 / 4,768 |
| Previous Dice (%) | 98.12 | 3.36 |
| Updated Dice (%) | 98.12 | 98.13 |

### Distinguishing missing parts from damage

The controls use the same free-space mask and apply only to new alarms. Accepting every weak center or raising the global threshold to the fifth percentile of validation counts also marks large areas of damaged bags. The existing detector already handles many such images with a smaller structural mask.

| Additional check | Pooled logical Dice at 42 / 7 (%) | Pooled structural Dice at 42 / 7 (%) | Pooled combined Dice at 42 / 7 (%) |
|---|---:|---:|---:|
| None | 96.83 / 95.99 | 85.28 / 85.48 | 96.60 / 95.77 |
| Weak center alone | 96.83 / 96.98 | 25.64 / 30.45 | 92.21 / 82.23 |
| Fifth percentile | 96.83 / 96.98 | 58.28 / 44.98 | 95.69 / 95.00 |
| Outside texture | 96.83 / 96.98 | 85.28 / 85.48 | 96.60 / 96.75 |

Only image 085 at seed 7 changed in the full replay. Mean screw-bag logical Dice rose from 88.06% to 88.75% at that seed. No structural or clean masks changed. All five products passed their three pooled targets at both seeds. The other four products retained their earlier predictions because the original normal-image fit selected a different route.

### Additional training seeds

I repeated the isolated mobile shortage check on all 341 bags with three additional random seeds. These counts refer only to this branch. They do not measure performance of the full system at those seeds.

| Seed | Whole-image alarms | Alarms including outside check | New logical alarms | New structural or clean alarms |
|---|---:|---:|---:|---:|
| 42 | 12 | 12 | 0 | 0 |
| 7 | 11 | 12 | 1 | 0 |
| 0 | 5 | 10 | 5 | 0 |
| 11 | 2 | 3 | 1 | 0 |
| 123 | 10 | 11 | 1 | 0 |

All additional proposals exceeded 90% Dice individually. The same test images recur across seeds. Seed 11 still produced only three shortage alarms and failed to recover image 085. The variation in the learned texture model warrants further investigation.

I refit the landmarks, movement region, density, center and free-space networks. At seeds 42 and 7 the [records](normal_parts_residual_inventory_results.json) matched independent runs using cached landmarks byte for byte. Replay checks all original center, whole-image and percentile counts against the earlier mobile scan before applying the changes. The remaining pipeline uses archived counts. These are retrospective tests on the same development benchmark.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7 0 11 123; do
    python -m normal_parts.residual_inventory_check "$WORK/screw_bag" "$seed" > "$out/$seed.json"
done
python -m normal_parts.residual_inventory_results "$out" | cmp - normal_parts_residual_inventory_results.json
python -m normal_parts.residual_inventory_results
python -m unittest tests.test_residual_inventory
```

## Stabilizing the learned movement area and shortage counts

The preceding mobile shortage check found 12 logical cases at seed 42 and only three at seed 11. I compared the two leading landmarks on each of the 60 normal validation bags across seeds 42, 7, 0, 11 and 123. After matching their order, even the largest mean displacement of a pair was under five image pixels. The movement areas differed much more. At seed 11 the learned area included the printed strip on the bag. It covered 180,924 pixels, compared with 152,071 to 154,623 in the other four fits. This matters because the area determines where the texture network draws its training examples and counts responses.

[InventoryVote](normal_parts/inventory_vote.py) holds the landmarks fixed and trains the movement-area network three times with consecutive seeds. A pixel belongs to the new area when at least two networks include it. At seed 11 the area shrank to 153,872 pixels. I refit three texture models on this common area. Each chooses its own response threshold and estimates its own minimum texture counts on normal validation images, both across the area and outside the strongest landmark. A fourth network estimates free space using the new area.

An extra shortage requires a weak score from the original landmarks or the rotation-averaged center network, plus agreement from at least two texture models. The check preserves existing shortage alarms. This is a hand-selected voting rule on learned predictions. The models share data and landmarks, so they can still make correlated errors.

### Results across training seeds

Each row counts logical images receiving a shortage mask from this branch among 341 test bags. The same images recur across seeds. I fixed the voting rule before checking seeds 19, 29 and 37. These are additional training runs on the same development benchmark.

| Seed | Previous logical alarms | Updated logical alarms | Added alarms on structural or clean images |
|---|---:|---:|---:|
| 42 | 12 | 12 | 0 |
| 7 | 12 | 12 | 0 |
| 0 | 10 | 12 | 0 |
| 11 | 3 | 11 | 0 |
| 123 | 11 | 11 | 0 |
| 19 | 12 | 12 | 0 |
| 29 | 6 | 11 | 0 |
| 37 | 7 | 11 | 0 |

The 19 additional logical predictions had mean Dice of 98.16% and minimum Dice of 97.63%. These statistics describe only the new alarms. The counts range from 11 to 12 after the change, compared with 3 to 12 before. The correction still missed image 085 at seed 11. At seed 37 the preceding detector already issued a false shortage on structural image 056. All three new texture models rejected it. The rule preserved that alarm, and the replay records it under `unsupported_prior`.

### Which decisions mattered?

These controls use the same common movement area and free-space masks. They give the total additions across the eight runs.

| Rule | Added logical predictions | Added structural alarms | Added clean alarms |
|---|---:|---:|---:|
| First texture model only | 18 | 2 | 0 |
| Any texture model | 22 | 4 | 0 |
| All three texture models | 9 | 0 | 0 |
| Two votes, rotation-averaged center required | 14 | 0 | 0 |
| Two votes, either center detector | 19 | 0 | 0 |

At seed 11, retraining the first texture model with the corrected movement area and the original initialization added eight logical predictions and one structural error. The majority retained the eight and rejected the error. Refits with saved landmarks reproduced the complete reports at seeds 0 and 11 byte for byte.

The [archive](normal_parts_inventory_vote_results.json) stores the three area sizes, common area, fitted limits, per-candidate counts and mask overlaps. For seeds 42 and 7 the full five-product replay used the previous counts and found no mask changes. All 15 pooled goals still passed. For the other six seeds I evaluated the mobile shortage branch alone. This experiment provides evidence of improved stability on one category. It leaves the generalization question open.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7 0 11 123; do
    python -m normal_parts.inventory_vote_check "$WORK/screw_bag" "$seed" > "$out/$seed.json"
done
for seed in 19 29 37; do
    python -m normal_parts.residual_inventory_check "$WORK/screw_bag" "$seed" > "$out/prior_$seed.json"
    python -m normal_parts.inventory_vote_check "$WORK/screw_bag" "$seed" --reference "$out/prior_$seed.json" > "$out/$seed.json"
done
python -m normal_parts.inventory_vote_results "$out" | cmp - normal_parts_inventory_vote_results.json
python -m normal_parts.inventory_vote_results
python -m unittest tests.test_inventory_vote
```

## Distinguishing broken and missing connections

Two connector predictions changed sharply between training seeds. In logical image 006, the measured median wire width moved from nine samples to eight. The earlier detector marked the entire wire as missing, even though its local gap estimate was accurate. In image 095, a change from eleven to twelve samples made a single misplaced wire look like an extra one.

[SupportDetector](normal_parts/span_support.py) uses the entire sequence of widths between learned endpoints. A small convolutional network trains on normal sequences with width variation, simulated interruptions, nearly empty sequences and sums of two sequences. It receives no product names, absolute coordinates or real defect labels.

The earlier detector stays in control unless the expected endpoints are present, there is no spare endpoint and median width falls outside the normal range. For a narrow span, a predicted gap needs compatible endpoints and a local gap mask. For a wide span, a predicted single connection needs two position estimates that agree there is a placement error. Their masks are combined. These arbitration rules are still engineered.

| Connector logical Dice | Seed 42 pooled | Seed 42 mean | Seed 7 pooled | Seed 7 mean |
|---|---:|---:|---:|---:|
| Previous detector | 94.19% | 84.64% | 94.21% | 83.70% |
| Allow every proposed correction | 93.29% | 82.67% | 92.99% | 81.39% |
| Require learned agreement | 94.35% | 85.18% | 94.35% | 84.46% |

At seed 42 the model accepted one of six proposals. Image 095 improved from 20.71% to 79.23% Dice. At seed 7 it accepted one of seven. Image 006 improved from 14.82% to 96.75%. Each rejected proposal would have reduced Dice. The mean includes all 108 logical defects. No clean or structural prediction changed. Mean structural Dice remains low at 59.00% and 58.90%.

A simpler control rounded the upper quartile of normalized width to zero, one or multiple connections and used a lower quartile below half a normal width to flag gaps in single connections. It made exactly the same decisions as the network. On 60 validation traces per seed, both methods classified all four conditions correctly, including a simulated gap covering the middle 60%. Median width alone confused every such gap with absence. These results support using more of the width profile. They establish no advantage for the neural classifier over the quartile rule.

The [archive](normal_parts_span_support_results.json) covers all 312 connector images at each seed. Fresh landmark fits and refits with saved landmarks produced byte-identical reports. The five-product replay combines these proposals with previous counts for 1,568 images per seed. All 15 pooled goals passed at each seed. The experiment followed inspection of test failures and remains retrospective.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.span_support_check "$WORK/splicing_connectors" "$seed" > "$out/$seed.json"
done
python -m normal_parts.span_support_results "$out" | cmp - normal_parts_span_support_results.json
python -m normal_parts.span_support_results
python -m unittest tests.test_span_support
```

## Learning where edges usually appear

Breakfast boxes still had 19 and 26 structural misses at seeds 42 and 7. The earlier regional line experiment found thin objects, but also marked 2,001 unrelated pixels on structural image 005. Relearning the material regions at seeds 11 and 19 repeated that error. The strongest line followed a recurring edge of the tray.

[EdgeDetector](normal_parts/edge_presence.py) reuses the neural patch classifier and material regions from the earlier detector. For every normal training image it draws the line segments that stay in one learned region. Averaging the binary drawings estimates the probability of seeing an edge at each position. Overlapping segments in one photograph only count once.

Each segment contributes its length times its regional color rarity to the original score. For the second score we discount that contribution by the average edge probability at 24 points along the segment. We sum the contributions of neighboring aligned segments. Each score has a separate cutoff per region, the largest value across normal training and validation images. Both scores must exceed their cutoffs on the same segment. The detector draws that segment and its aligned neighbors only if the previous prediction was empty.

### Comparing spatial estimates

I also trained a neural network to predict edge frequency from position using sinusoidal features. I tested the complement of that prediction as a weight, then squared the weight to discount familiar edges more strongly. The neural estimate still flagged the tray on 005 at both seeds with linear weighting. Squaring removed this error at seed 7 alone. The simpler frequency estimate removed it at both seeds. The deployed detector skips the neural approximation.

| Breakfast-box structural localization | Pooled Dice, 42 / 7 | Mean Dice, 42 / 7 | Misses, 42 / 7 | Clean alarms, 42 / 7 |
|---|---:|---:|---:|---:|
| Previous detector | 86.98 / 87.10 | 54.37 / 50.42 | 19 / 26 | 8 / 7 |
| Regional color score | 87.02 / 87.15 | 55.61 / 52.41 | 17 / 23 | 8 / 7 |
| Frequency weighting alone | 86.95 / 87.08 | 55.61 / 52.41 | 17 / 23 | 9 / 8 |
| Neural weighting alone | 86.89 / 86.89 | 55.61 / 52.41 | 17 / 23 | 9 / 9 |
| Squared neural weighting alone | 86.94 / 87.27 | 55.79 / 52.59 | 16 / 22 | 9 / 7 |
| Regional color and frequency agreement | **87.09 / 87.22** | **55.61 / 52.41** | **17 / 23** | **8 / 7** |

The selected rule recovered 2,509 of 8,878 annotated pixels on 022 and 368 of 456 on 043 at both seeds. It also recovered 869 of 1,032 pixels on 023 at seed 7. Seed 42 already had a nonempty prediction on 023, which stayed unchanged. Suppressing the incorrect edge on 005 still leaves its true defect undetected.

The [archive](normal_parts_edge_presence_results.json) includes proposals on all 275 boxes per seed. Two fits agreed on every threshold and overlap count. The other four products followed different routes and retained their archived predictions. Replaying all 1,568 images per seed preserved every logical prediction and all 15 pooled goals. I chose this rule after inspecting test errors. Its benefit depends on stable camera positioning and a small set of recurring cases. Segment detection, grouping and the agreement requirement remain engineered.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.edge_presence_check "$WORK/breakfast_box" "$seed" > "$out/$seed.json"
done
python -m normal_parts.edge_presence_results "$out" | cmp - normal_parts_edge_presence_results.json
python -m normal_parts.edge_presence_results
python -m unittest tests.test_edge_presence tests.test_region_lines
```

## Comparing dark spots with their surroundings

On a normal fruit the stem can be darker than a real puncture. A classifier trained on generic image patches gets many easy examples of unmarked skin. I instead collected up to six local brightness minima from each normal component view. This deliberately includes stems and dimples. A preliminary convolutional classifier on these close-ups still confused normal and damaged spots.

[SpotContext](normal_parts/spot_context.py) uses the centers, scale and appearance types learned from normal components. Each 128-pixel view supplies 41-pixel patches around local minima. I generated a second copy of each training patch with an irregular shaded area near its center. The networks learn to distinguish those edits from intact patches. Each training step emphasizes the 64 hardest of 256 normal examples alongside 64 simulated edits.

I compared three ways to describe the center and three surrounding rings. The first uses their color averages and standard deviations. The second measures color changes relative to the center and retains local variation. The third divides those changes by surrounding variation plus a small constant. Each network has two hidden layers of 32 units. Its cutoff for each component type is its highest score on normal training and validation spots of that type.

When the earlier prediction is empty, the two contrast networks can each propose one location. The detector combines their connected color masks. I also compared filling an entire disk and adding a small margin around the color masks. The unexpanded color masks gave the highest mean Dice. Candidate selection, ring sizes and the final color segmentation are engineered.

| Breakfast-box result at seed 7 | Structural Dice | Mean structural Dice | Misses out of 90 |
|---|---:|---:|---:|
| Previous prediction | 87.217% | 52.41% | 23 |
| Absolute color statistics | 87.217% | 52.41% | 23 |
| Center-relative differences | 87.237% | 53.39% | 21 |
| Differences divided by local variation | 87.229% | 53.22% | 21 |
| Both networks, full disks | 87.221% | 53.73% | 20 |
| Both networks, expanded masks | 87.239% | 53.96% | 20 |
| Both networks, connected color masks | 87.239% | 53.98% | 20 |

The selected masks covered 104 of 195 annotated pixels on 034, 362 of 3,257 on 051 and 304 of 506 on 060. Seed 42 already had nonempty predictions for all three and retained its previous results of 87.085% pooled and 55.61% mean structural Dice. Across both seeds no logical or clean mask changed. The new branch alone flagged clean image 023 at seed 7, which was already a false alarm.

### Stability of the spot networks in isolation

I kept the selected rule fixed and refit the branch at seeds 11 and 19. The table counts structural proposals that touched the annotated defect, structural proposals entirely outside it and alarms on normal boxes. These figures describe the branch in isolation. They do not measure added recoveries over the full pipeline.

| Seed | Structural hits | Disjoint proposals | Clean alarms |
|---|---:|---:|---:|
| 42 | 7 | 2 | 0 |
| 7 | 8 | 1 | 1 |
| 11 | 11 | 4 | 2 |
| 19 | 9 | 1 | 0 |

All four fits found 034 and 060. Only two found 051. All four marked an unrelated spot on 080. The sensitivity to initialization and limited coverage on 051 leave substantial room for improvement.

The [archive](normal_parts_spot_context_results.json) contains 275 records per fit. At seeds 42 and 7, refitting with saved landmark rows reproduced the fresh reports byte for byte. The five-product replay at those two seeds preserved all 15 pooled goals using archived predictions for the other routes. The experiment is retrospective because I used benchmark failures to develop the representation and select the boundary rule.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7 11 19; do
    python -m normal_parts.spot_context_check "$WORK/breakfast_box" "$seed" > "$out/$seed.json"
done
python -m normal_parts.spot_context_results "$out" | cmp - normal_parts_spot_context_results.json
python -m normal_parts.spot_context_results
python -m unittest tests.test_spot_context
```

## Learning both ends of a displaced join

Every logical defect had some overlap with the earlier prediction, but on connector 007 the second seed located only 22 of 90 annotated pixels. The two sides of the break were offset by about half a wire width. A mask centered on the material visible in each column could miss the end on the opposite side.

[JoinExtent](normal_parts/join_extent.py) trains a one-dimensional convolutional network on the normal width and center traces between learned landmarks. Synthetic examples shift one end of the trace, sometimes with an interval where the ends overlap. The network predicts which columns contain the join and how far its upper and lower boundaries extend from each observed center. The loss combines column classification with absolute boundary error on the affected columns. All distances across the connection are relative to its typical width.

The network also sees normal traces, brief deviations that return to the original center and intervals with little material. Those examples have no join target. The detector skips spans with abnormal median widths, incompatible attachment positions or less than half the usual material at any sampled column. A replacement must be larger than the previous mask and cover more than half of it. This prevents a second finding elsewhere from replacing a prior detection. The eligibility rules and synthetic changes remain design choices.

### Simulated offsets on normal validation images

I shifted the trace by half a width in both directions on 60 normal validation images. In one test the ends met at a step. In another they overlapped for six samples. Each control used the same predicted columns. The observed-width control centered the mask at the measured position with a minimum of one normal width. The learned alternative predicted both boundaries. Dice here integrates the interval lengths on the sampled trace before projection to image pixels.

| Change | Observed width, 42 / 7 | Learned boundaries, 42 / 7 |
|---|---:|---:|
| Step | 77.65% / 78.20% | 93.93% / 95.32% |
| Overlap | 86.47% / 90.22% | 87.75% / 92.65% |

Training with temporary changes lasting one to four samples reduced alarms on two-sample excursions from 80 to 26 and 117 to 29 out of 120 compared with training on one to seventeen samples. This change also shortened the simulated gaps. Each fit still marked one of 60 intact validation traces, counted twice because both directions use the same intact inputs. The network therefore only refines existing detections.

### Connector benchmark

| Method | Mean logical Dice, 42 / 7 | Pooled logical Dice, 42 / 7 |
|---|---:|---:|
| Previous predictor | 85.18 / 84.46 | 94.35324 / 94.35146 |
| Observed width | 85.32 / 84.95 | 94.35351 / 94.35233 |
| Learned boundaries, no overlap margin | 85.29 / 85.11 | 94.35330 / 94.35314 |
| Learned boundaries, two extra samples per side | 85.45 / 84.92 | 94.35313 / 94.35199 |
| Learned boundaries, one extra sample per side | 85.40 / 85.08 | 94.35379 / 94.35334 |

All scores are percentages. I chose one extra sample on each side of an overlap after examining these results. The wider target reduced pooled Dice slightly at seed 42. A stricter rule requiring a proposal twice as large as the original mask discarded useful corrections. For a step with no overlap the training target always includes two samples on each side.

| Logical image | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| 000 | 52.17 → 62.72 | 60.38 → 80.67 |
| 001 | 87.82 → 91.65 | 86.79 → 90.66 |
| 007 | 62.35 → 71.54 | 30.99 → 70.78 |
| 010 | 90.42 → 89.94 | 88.75 → 91.22 |

The largest gain was on 007 at seed 7. The replacement covered 86 of 90 annotated pixels but also included 67 extra pixels. On 010 at seed 42 the additional false positives outweighed the recovered pixels. The small areas explain why the pooled scores moved by less than 0.002 percentage points despite larger changes in the means across 108 images.

### Sensitivity to initialization

Holding the landmarks, normal profiles and earlier masks fixed, I retrained the join network with seeds 11, 19 and 37. All six comparisons selected the same four logical images. Mean logical Dice ranged from 85.42% to 85.61% on the seed-42 pipeline and from 85.14% to 85.24% on the seed-7 pipeline. Each refit improved the corresponding prior mean and pooled Dice. The seed-42 regression on 010 also repeated in all three refits. These checks measure sensitivity to the new network's initialization and generated examples. They do not measure performance on new products.

Fresh full connector fits reproduced the prior pixel counts and both the observed-width and learned-boundary corrections on all 312 test images at each seed. The [archive](normal_parts_join_extent_results.json) includes the earlier mask counts and the candidate replacements. Agreement here means identical true area, predicted area and overlap, which cannot prove pixel-for-pixel identity. I ran the margin and initialization controls separately on saved landmark rows and previous masks. The other four products retained their archived predictions. No clean or structural counts changed and all 15 pooled goals passed at both seeds. The benchmark informed the choice of training examples and margin, so the results remain retrospective.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.join_extent_check "$WORK/splicing_connectors" "$seed" > "$out/$seed.json"
done
python -m normal_parts.join_extent_results "$out" | cmp - normal_parts_join_extent_results.json
python -m normal_parts.join_extent_results
python -m unittest tests.test_join_extent
```

## Calibrating small mask expansions

A boundary network can recover pixels around an incomplete detection. The earlier acceptance test measured how well it repaired simulated mistakes, but gave no direct penalty for enlarging a perfectly correct outline or expanding a false alarm on normal material. This is a narrow correction for partial detections. It cannot recover an entirely missed defect.

[CalibratedGrowth](normal_parts/growth_calibration.py) reuses the edge network trained on synthetic boundary errors when the earlier expansion step was disabled. It draws 1,024 examples from normal validation images. In 256 examples the starting mask is exact. Another 256 put a false alarm on a clean crop. The remaining 512 have synthetic defects with noisy starting masks. The network scores each crop in four rotations.

For each of five score thresholds we estimate the precision of newly added pixels. We also resample each control group 1,000 times and take the 95th percentile of its mean unwanted additions. We use the larger estimate and scale it up by the crop area relative to 64 × 64 when the crop is larger. The least restrictive threshold with at least 80% synthetic precision and at most half an estimated unwanted pixel per crop wins. If none qualifies, the mask stays unchanged. These limits and the 80-pixel maximum mask dimension are design choices. The estimate gives no guarantee on real defects.

| Product | Seed | Changed masks | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|---:|---:|
| Pushpins | 42 | 21 | 85.534 → 85.633 | 80.873 → 81.098 |
| Pushpins | 7 | 22 | 85.334 → 85.440 | 80.843 → 81.126 |
| Juice bottle | 42 | 8 | 86.629 → 86.631 | 73.296 → 73.334 |

The other seven product and seed pairs retained their previous counts. No logical or clean counts changed. All 15 pooled targets still passed at both seeds. Breakfast boxes already use the earlier expansion step and remain the weakest category by mean structural Dice at 55.61% and 53.98%.

### Calibration sensitivity

Drawing new synthetic examples from the same validation images raised pushpin mean structural Dice to 81.057% and 80.981% from the same baselines. This second draw also slightly reduced connector logical Dice on comparable masks. Requiring one threshold to pass both draws left pushpins unchanged at seed 7. Removing area scaling lowered pushpin logical Dice slightly at both seeds. Using the sample mean instead of the bootstrap estimate lowered it at seed 42. The first draw remains the default. These comparisons informed development, so this is a retrospective benchmark.

The [calibration archive](normal_parts_growth_calibration_results.json) stores both draws. A fresh pushpin edge network fit at seed 42 reproduced both reports byte for byte. The five-product evaluation replays previously measured network outputs on archived masks. It checks earlier pixel counts and rejects a missing replacement for a changed, potentially eligible prediction under the default policy. The repeat comparison leaves four changed connector predictions at seed 42 and five at seed 7 untouched because their new proposals were unavailable. The mean comparison has the same limitation for four at seed 42. The report lists these under `unavailable`. Equal counts alone cannot establish identical masks. This was not a fresh end-to-end fit of all five detectors.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for name in juice_bottle screw_bag pushpins splicing_connectors; do
    for seed in 42 7; do
        python -m normal_parts.growth_calibration_check "$WORK/$name" "$seed" > "$out/${name}_$seed.json"
    done
done
python -m normal_parts.growth_calibration_results "$out" | cmp - normal_parts_growth_calibration_results.json
python -m normal_parts.growth_calibration_results
python -m unittest tests.test_growth_calibration
```

## Which errors persist across both fits?

Run `python -m normal_parts.paired_errors` after the calibration replay. This pairs each image at seeds 42 and 7. A miss means zero overlap with the annotation. An empty prediction is one way to miss. Each column counts images that meet its condition at **both** seeds, so the columns overlap.

| Structural defects | Images | Both empty | Both missed | Both below 50% Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 94 | 0 | 0 | 13 |
| Breakfast box | 90 | 15 | 16 | 29 |
| Screw bag | 82 | 8 | 8 | 8 |
| Pushpins | 81 | 0 | 0 | 3 |
| Splicing connectors | 85 | 14 | 14 | 23 |

Of 38 shared structural misses, 37 produced empty masks twice. Across 561 logical defects, none missed at both seeds and only one fell below 50% Dice twice. A nonzero overlap alone does not establish correct reasoning.

For each defective image we divide the number of missed pixels and the number of extra pixels separately by the sum of predicted and annotated areas. The two fractions sum to one minus Dice. Averaging over images gives each defect equal weight. Missing pixels cost breakfast boxes 35.67 and 38.37 mean structural Dice points, compared with 8.72 and 7.65 points from extra pixels. On connectors the corresponding losses were 30.19 and 30.97 points from missing pixels and 10.80 and 10.14 from extra pixels.

The next diagnostic should trace candidate generation and rejection on breakfast boxes and connectors. These account for 29 of the 37 persistent empty predictions. The final masks alone cannot tell whether the model failed to propose a region or a later filter discarded it.

## Tracing a curved cut

The previous audit identified 15 breakfast-box structural images and 14 connector images with empty predictions in both runs. The archived pixel-context and shared-coverage checks returned no masks for those cases. An alternate edge score on breakfast boxes overlapped defect 006 but marked unrelated pixels on 005. The [new audit](normal_parts_crease_context_results.json) checks a step earlier for the component spot detector. On nine of the 15 boxes at each seed, a candidate center landed inside the annotated defect. The radial networks rejected those candidates. In six cases even the candidate centers missed. This distinction matters because changing a score cannot create a missing candidate.

### From spot to direction

A cut may be darker than the material on both sides while resembling a normal shadow when averaged over a ring. [CreaseContext](normal_parts/crease_context.py) examines 24 directions through each candidate and compares 15 samples along the center with two parallel lines four pixels away. It divides the average difference from the darker flank by the standard deviation of that difference plus eight. The channel with highest average intensity on normal training patches is selected separately for each learned component type.

Using either a single raw maximum or separate maxima per type marked an unrelated crease in 005 at both seeds. Instead we measure how many training standard deviations the response lies above its type's mean. We require this score to exceed the largest standardized response across all types in normal training and validation images. This kept 049 and rejected 005. The earlier component network supplies the types and locations. Direction sampling and this decision rule remain engineered.

### Learning the outline

[The trace network](normal_parts/crease_trace.py) learns from randomly rotated normal component views with artificial curved shadows of varying lengths, widths, depths and roughness. Three convolutional layers use color, local contrast and distance from the crop axes to predict a mask. At inference we align a 96 × 48 crop to the strongest direction and map its prediction back to the image. Only an empty earlier prediction can change.

| On structural image 049 | Dice at 42 | Dice at 7 |
|---|---:|---:|
| Short straight line | 24.35% | 23.10% |
| Longer straight line | 38.28% | 37.05% |
| Connected color region | 33.04% | 34.39% |
| Neural trace at logit 0 | 37.75% | 38.59% |
| Neural trace at logit −2 | 43.51% | 43.12% |

At the selected threshold, the network covered 414 and 439 of 1,052 annotated pixels and predicted 851 and 984 pixels respectively. It still missed more than half the defect. The longer line achieved slightly higher pooled Dice across the dataset. We selected the neural trace for its higher per-image Dice while retaining a small pooled gain over the previous detector.

| Breakfast-box result | Seed 42 | Seed 7 |
|---|---:|---:|
| Structural misses out of 90 | 17 → 16 | 20 → 19 |
| Mean structural Dice | 55.61% → 56.10% | 53.98% → 54.46% |
| Pooled structural Dice | 87.0854% → 87.0885% | 87.2385% → 87.2392% |

The branch alone made disjoint proposals on logical image 060 at both seeds and 058 at seed 7. The existing masks took precedence. No clean or logical predictions changed. The other four products have no active component spot model in this replay. All 15 pooled goals passed at both seeds.

Fresh landmark, inventory and trace fits reproduced the reports obtained with cached landmarks byte for byte on all 275 breakfast-box test images per seed. The earlier pipeline was replayed from counts. Only one distinct defect improved, and viewing the test cases informed both the direction measurements and the logit cutoff. This retrospective comparison cannot establish generalization.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.crease_context_check "$WORK/breakfast_box" "$seed" > "$out/breakfast_box_$seed.json"
done
python -m normal_parts.crease_context_results "$out" | cmp - normal_parts_crease_context_results.json
python -m normal_parts.crease_context_results
python -m unittest tests.test_crease_context
```
