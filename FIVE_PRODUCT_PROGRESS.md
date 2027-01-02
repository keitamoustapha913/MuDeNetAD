# How well can MuDeNetAD inspect five products?

Imagine an inspector who learns by looking at good products. A scratch is a physical problem. A perfectly printed banana label on a bottle of orange juice is a logical problem. In both cases the inspector must highlight the part of the photograph that explains the problem.

We tested 1,568 photographs. There were 575 good products, 561 with logical problems and 432 with physical damage. We ran the evaluation with two different starting points for training, called seeds 42 and 7. Both use the same test photographs.

| Product | Good | Logical defects | Physical damage | Total |
|---|---:|---:|---:|---:|
| Juice bottle | 94 | 142 | 94 | 330 |
| Breakfast box | 102 | 83 | 90 | 275 |
| Screw bag | 122 | 137 | 82 | 341 |
| Pushpins | 138 | 91 | 81 | 310 |
| Splicing connectors | 119 | 108 | 85 | 312 |
| **Total** | **575** | **561** | **432** | **1,568** |

## Latest results for the shared inspector

**All 15 pooled Dice targets were met in both runs.** The [latest results and photo counts](#shared-inspector-results) show how often the inspector actually found a defect. Both runs highlighted at least one correct pixel in **all 561 photos with logical defects**. They still missed 11 and 14 of the 432 physically damaged products. Large defects contribute more pixels to the scores.

The shared inspector learns from healthy photos and uses hand-designed checks. Benchmark failures guided development. Generalization to unfamiliar products remains unproven. The earlier hybrid inspector below is a separate comparison.

The [patch detector](SHARED_SURFACE_SWAP.md) learned by pasting small patches from healthy photos onto automatically discovered items. It found three additional damaged breakfast boxes in each run, with no new false alarms. The [warning classifier](SHARED_SURFACE_RANK.md) learned to recognize the shape and strength of warnings from simulated damage. It found one additional damaged box per run without increasing healthy alarms. The [outline study](SHARED_SURFACE_EXTENT.md) used simulated damage to learn how much of each warning to highlight. The [material and inventory check](SHARED_SURFACE_ORIGIN.md) learned to recognize food from another compartment and measured how much space familiar items occupied. It recovered three and one logical misses, reaching 79 of 83 in both runs. Only breakfast boxes qualified for these checks.

The [mixture and coverage checks](SHARED_SURFACE_PRESENCE.md) recovered all four remaining logical breakfast box misses in both runs. Three boxes lacked a recurring ingredient and one was underfilled. Both runs now highlight part of every logical breakfast box defect. Mean logical Dice per photo rose from 79.704 / 77.681% to 83.369 / 81.299%. Physical predictions and healthy alarms stayed unchanged.

The [label study](SHARED_NESTED_MOTION.md) tracked the fruit picture separately from its frame. Both runs recovered all ten shifted icons and one displaced label without adding healthy alarms. The remaining 11 / 13 logical bottle misses all involved fill levels.

The [fill study](SHARED_MATERIAL_EDGE.md) learned where liquid usually starts by comparing healthy photos. Both runs now highlight part of all 142 logical bottle defects. Mean logical Dice per photo rose from 78.302 / 77.054% to 84.708 / 84.766%. If the entire scene moves too far, the inspector skips this check and can miss a genuine fill problem.

The [screw length and inventory study](SHARED_OCCUPANCY_STRIP.md) learned how far each part extends. Both runs recovered two bags with extra screws. They also recovered three and four bags with unusually short screws. Mean logical Dice per bag rose from 73.385 / 70.724% to 76.303 / 74.238%. Neither run added healthy alarms.

The [duplicate part study](SHARED_REPEAT_POSE.md) learned to tell the two normal screw lengths apart and used the thread pattern to correct each outline. Mean logical Dice per bag rose to **83.068 / 81.019%**. The first run improved 39 logical photos and worsened three. The second improved 40 and worsened one. Neither changed any healthy or physical prediction.

The [connector study](SHARED_CONTACT_PATH.md) learned where each end of a wire should connect and how to recognize a break near the opening. It found all remaining logical connector misses and nine additional damaged connectors per run.

The [surface shading study](SHARED_RELIEF.md) trained on healthy items with simulated changes in light and shadow. Both runs recovered the same previously missed cut on a piece of fruit. No other prediction changed. In each run, 21 missed defects still touched an area the network inspected.

The [small mark study](SHARED_SPOT.md) compared a spot's color with the surrounding surface. It recovered three and four more damaged breakfast boxes without adding healthy alarms. Simply showing the previous network larger images recovered none.

The [paired mark study](SHARED_REPEAT_MARK.md) trained a network to recognize a second mark by comparing it with the first. On box 071 it raised coverage from 117 of 550 damaged pixels to 406 / 438. It improved outlines on two and three photos without finding a new damaged box.

The [packaging study](SHARED_TRIM.md) learned which edges stay in place and which surfaces normally stay bright. It recovered two edge tears in both runs and one and two missed divider cracks. A direct measurement of the usual edge located both tears as reliably as the neural check.

The [loose material study](SHARED_LOOSE_PATCH.md) learned which colors are rare and how large dark patches usually get among loose food pieces. It found two and five more damaged boxes without adding healthy alarms. The neural check contributed one extra detection in the second run.

The [gap study](SHARED_GAP.md) inspected the exposed tray between moving pieces of fruit. It recovered four damaged boxes in both runs. Requiring the same spot to look unusual at three levels of detail prevented five new false alarms per run.

The [gap outline network](SHARED_GAP_EXTENT.md) learned from simulated translucent objects on healthy trays. It improved the average outline across the same four boxes in both runs. It drew too wide an outline on photo 019 in both runs and found no additional defects.

The [learned gap alarm](SHARED_GAP_TRIGGER.md) found 72 and 78 additional simulated inserts on 255 held-out trays. It also flagged one and three unedited trays. It reproduced the existing masks on real test boxes, so it remains an experiment and the headline results are unchanged.

The [housing study](SHARED_HOUSING.md) aligned the two ends of each connector with healthy examples of the same size. It found 11 more damaged connectors per run without flagging any of the 119 healthy connectors. A network trained on simulated marks improved the average outline. The smallest remaining defects include marks along wires.

The [wire surface study](SHARED_STRAND.md) followed the curve of each wire and trained a network on simulated marks. Both runs recovered five missed surface defects. A statistical check recovered one additional break in the second run. Neither run flagged any of the 119 healthy connectors. The four remaining misses involve housing damage and foreign objects.

The [repeating background study](SHARED_LATTICE.md) learned how the mesh behind the connectors repeats. Both runs found two foreign objects that covered part of that pattern. Neither run flagged a healthy connector. The two remaining misses involve damage to the housing.

The [screw tip study](SHARED_TIP_WINDOW.md) learned what the end of a healthy screw looks like, then searched for that pattern earlier along the shaft. It found two and three additional logical defects without changing any healthy or physically damaged prediction. Both runs still missed the extra compact part in bag 057.

The [part verification study](SHARED_SPOKE_GROUPS.md) found that both runs counted the extra part in 057 correctly but rejected the warning. Healthy examples favored checking opposite sides of each part together. Both runs recovered 057 and the second also recovered 127. At that stage the second run still missed two short screws. No healthy or physical prediction changed.

The [center prediction study](SHARED_CENTER_HEATMAP.md) taught a network to separate touching screw heads. The second run recovered bags 095 and 096 with 92.24% and 89.40% Dice. Both runs improved mean logical Dice per bag, although some outlines grew too large.

The [inner landmark study](SHARED_INNER_LANDMARK.md) learned the usual shape of a dark spot on a recurring piece of fruit. A brightness check found one more damaged breakfast box in both runs. A network trained on simulated darkening helped draw the outline. No other box prediction changed.

The [learned landmark filter](SHARED_LANDMARK_FILTER.md) learned how to weight colors and neighboring pixels when locating the mark. On box 061 the outline improved from 83.51 / 79.58% to 86.51 / 80.43% Dice. No additional defects were found. The filter and the earlier rule each performed better in one of two simulated trials.

The [narrow cut study](SHARED_FISSURE.md) trained one network on simulated cuts across both fruit groups. It recovered a different damaged breakfast box in each run, with no additional healthy alarms. Neither new detection repeated across runs.

The [texture and shape study](SHARED_CUT_TEXTURE.md) put training crops in a consistent order and taught a second network to recognize ordinary creases. Both runs now find boxes 055 and 074. The first also finds 054 but outlines less of 055. Healthy test alarms stayed unchanged.

The [silhouette network](SHARED_CUT_SILHOUETTE.md) replaced the hand-written roundness check. It learned from the shapes of warnings on healthy crops, simulated cuts and simulated dents. Both runs preserved every real box mask. They found nine and three more simulated dents, respectively, on 763 additional crops.

The [patch completion study](SHARED_PATCH_COMPLETION.md) taught a network to trace the rest of a damaged patch from a partial warning. It improved the outline on box 055 in both runs. No other photo changed. A stricter setting performed better on simulated patches and dents.

The [overlay study](SHARED_OVERLAY.md) taught the inspector to recognize a transparent strip while ignoring reflections. It recovered box 013 at 91.74 / 94.57% Dice without changing any other test mask. On separate simulated strips the learned check reduced false alarms in both runs, but missed more strips in the second.

The [overlay detail study](SHARED_OVERLAY_DETAIL.md) gave the reviewers a finer grid and four simulated edits per crop. On fresh placements they found 24 and 96 more simulated strips out of 763 at the same clean alarm counts. Every real test prediction stayed unchanged.

The [missing material study](SHARED_PART_LOSS.md) taught the inspector to distinguish a gap in a part from another object covering it. Both runs recovered three damaged bags with no extra healthy alarms. The detector still missed most of the bent material on bag 016.

The [bend study](SHARED_PART_BEND.md) taught the inspector to follow the metal that moved when a part bent. On bag 016 the outline improved from 29.03 / 27.46% to 73.34 / 78.00% Dice. All other predictions stayed unchanged.

The [protrusion study](SHARED_PROTRUSION.md) taught the inspector to recognize pieces sticking out from an edge. Dice on box 008 rose from 22.49 / 0.00% to 66.06 / 38.86%. Requiring agreement with the shape of the item prevented two additional healthy alarms per run compared with the shape check alone.

The [edge depth study](SHARED_EDGE_DEPTH.md) replaced the previous protrusion check. The network now compares five estimates of the outline and learns which warnings to keep. Both runs recovered boxes 045 and 056 without additional healthy test alarms. The second run scored only 7.42% Dice on 056 because it retained a large unrelated warning.

The [composition warning review](SHARED_TILE_REVIEW.md) checked whether the network had enough evidence to support a separate block of highlighted pixels. It cleared one healthy bottle in both runs and two healthy boxes in the second. Both runs now flag 7 of 575 healthy products. On box 056 in the second run it removed 3,840 unrelated pixels, raising Dice from 7.42% to 26.13%. The review also suppressed some simulated changes.

The [second look at surface damage](SHARED_SURFACE_RETRY.md) gave two fine checks a chance to run after an earlier warning had blocked them. Each run improved seven damaged breakfast box outlines. The second run recovered two complete misses. No logical or healthy prediction changed. Only breakfast boxes qualified for both checks.

The [outline selection network](SHARED_OUTLINE_CHOICE.md) learned from simulated defects when a tighter outline was likely to fit better. It replaced a fixed agreement rule. On box 035 it removed over a thousand incorrectly highlighted pixels in each run. Two outlines improved in the first run. Three improved and one got worse in the second. The number of defects found stayed the same.

The [thread damage study](SHARED_THREAD_DAMAGE.md) taught two networks to recognize a chip along the side of a screw and trace the missing material. Both runs recovered bag 021 and changed no other test prediction. A check for continuing threads and damage near the center eliminated warnings on 264 additional healthy training photos but rejected many simulated chips. Only screw bags qualified.

The [opposite-side check](SHARED_THREAD_CONTEXT.md) looked for intact threads across from each proposed chip. It recovered bag 034 in both runs and left every other test prediction unchanged. Simulated chip hits rose from 30 to 115 and from 47 to 131, with no alarms on the same 264 additional healthy bags. Most simulated chips still went undetected. The latest evaluation carries forward the other four products’ results.

The [distorted thread study](SHARED_THREAD_EXTENT.md) taught the inspector to outline bent threads beside a chip. It improved the outlines on both affected bags in both runs. The number of defects found stayed the same. The new outlines were less accurate on simple simulated chips.

The [patch training comparison](SHARED_PATCH_MIXTURE.md) improved where the strongest warning landed, but raised too many healthy alarms on its own. The [color and context check](SHARED_CHROMA_CONTEXT.md) requires unusually strong color and neural support at the same point. It recovered two damaged bottles in the first run and one in the second. No new healthy alarms appeared. At that stage the inspector found part of 414 / 410 of 432 physical defects.

The [fragment outline study](SHARED_FRAGMENT_EXTENT.md) trained a network on the other four products to choose how far a color warning should extend. It improved average overlap on simulated fragments across all five products. Only two real bottles qualified. Mean structural Dice per bottle improved in both runs, while pooled structural Dice slipped 0.006 percentage points in the second run. Detection counts stayed the same.

The [reference comparison study](SHARED_FRAGMENT_MATCH.md) let the network choose whether to compare with the usual color, another healthy appearance or a nearby pixel. It removed 349 incorrectly highlighted pixels from bottle 024 while losing 15 correct pixels. Dice on that photo rose from 65.78% to 79.55% in both runs. No other real prediction changed. All five products improved in the simulated outline exercises.

The [shading study](SHARED_SURFACE_SHADING.md) taught a network to recognize uneven lighting across simulated cuts. Checking fine texture and calibrating on 255 more healthy boxes recovered a gouge on box 059 in both runs without adding healthy alarms. This stricter check missed more simulated damage. At that stage the inspector found part of 415 / 411 of 432 physical defects.

The [shading confidence experiment](SHARED_SHADING_CONFIDENCE.md) learned how much weight to give shading and texture. It found 41 and 96 additional simulated defects but no extra real defects. It also flagged one and two more healthy boxes. We kept the earlier rule. Before filtering, the network proposed marks that touched six of eight missed defects in the first run and only two of ten in the second.

The [split study](SHARED_SURFACE_SHAPES.md) taught the network to recognize thin curved cuts on healthy items. Both runs recovered a split on box 052 without adding healthy alarms. Following weaker neighboring scores recovered another 408 / 362 correct pixels on that box. Only that photo changed. At that stage the inspector highlighted part of **416 / 412 of 432** physical defects.

The [pairing experiment](SHARED_SPLIT_PAIRS.md) showed that enlarging two already strong marks can cover healthy pixels. Expanding only when a pair adds a weaker mark improved mean Dice on fresh simulated double cuts by 2.051 / 2.092 percentage points. All 550 real box masks stayed the same. A learned pairing check did slightly better on those simulated cuts but flagged one additional healthy box in the second run, so it remains experimental.

The [inventory view study](SHARED_ROLE_VIEWS.md) removed a manual choice about how to recognize items. Both runs chose surface color and texture for breakfast boxes and brightness around each center plus size for screw bags. The same test ran on all five products. Only those two supplied stable inventories. The selected models reproduced the earlier inventory warning areas and overlaps on 616 test photos per run.

The [free space study](SHARED_FREE_SPACE.md) improved the outline on 47 of 48 screw bags with broad inventory warnings in both runs. The inspector follows the bag and leaves out places already occupied by visible parts. One outline got slightly worse. All other products kept their previous results.

The [occupancy network](SHARED_OCCUPANCY_NET.md) learned to use local texture to choose which edges belong to visible parts. This made the inspector less sensitive to simulated glare. Of the same 48 bags, 44 / 45 outlines improved and 4 / 3 got slightly worse. All physical damage and healthy predictions stayed unchanged.

The [thin object study](SHARED_STROKE_RANK.md) recovered a nail on breakfast box 031 in the second run. A network learned to compare each mark with the material on both sides. The first run already found it. No healthy prediction changed. Both runs now highlight part of **416 / 413 of 432** physical defects respectively.

The [stroke weighting study](SHARED_STROKE_WEIGHTS.md) learned how much to trust a thin mark's shape and appearance. All 550 real box masks stayed unchanged. In a separate five-product exercise, refitting both scoring steps on healthy examples increased mean overlap on artificial strokes, with more false alarms on clean patches. Splicing connectors remained the hardest in that exercise.

The [full-resolution stroke study](SHARED_STROKE_DETAIL.md) taught the network to predict each pixel in a two by two block separately. It improved three existing outlines across the two runs, adding 84 correctly marked pixels and three incorrect pixels. Simply expanding by one pixel achieved higher Dice on these three warnings but added 119 incorrect pixels. No new defect was found.

The [predictive group study](SHARED_PREDICTIVE_GROUPS.md) learned which locations help explain one another without predefined product regions. On all five products the learned connections predicted hidden healthy patches better than immediate neighbors. The standalone model still missed most real anomalies. It remains separate from the scores below.

The [healthy reference study](SHARED_GROUP_REFERENCE.md) asked whether one healthy photo could explain a whole group of related patches. This improved logical overlap on connectors and physical overlap on breakfast boxes, but increased false alarms across the five products. A network trained on the other four products struggled to combine the clues. These experiments remain separate from the main inspector.

The [stable totals experiment](SHARED_CONSERVED.md) trained a network to find measurements that stay constant as parts move. On all five products it distinguished healthy photos from artificial mixtures better than both controls in both runs. It also improved average logical ranking on real photos, but still missed most logical screw bag defects. Lowering its warning threshold raised false alarms. The main inspector stayed unchanged.

The [moving parts experiment](SHARED_MOBILE_TEMPLATES.md) found four recurring items in screw bags and learned two pairs without supplied item labels. Checking the pairs separately raised logical hits from 26 to 50 of 137 in both runs. The search abstained on the other four products. This standalone experiment did not change the main inspector.

The [remaining material check](SHARED_MOBILE_REMAINDER.md) learned how much texture and brightness usually remain outside those four matches. The standalone inventory experiment now overlaps 66 / 65 of 137 logical bag defects, up from 50 / 50. It added no new healthy alarms. Pooled logical Dice reached 88.628 / 88.266%, while mean logical Dice per bag remained below 40%. The main inspector stayed unchanged.

The [paired length study](SHARED_MOBILE_LENGTHS.md) found two recurring lengths in healthy bags. A neural classifier learned which elongated regions to compare. Marking missing or extra ends raised logical hits in the standalone experiment from 66 / 65 to 120 / 116 of 137. Mean logical Dice rose to 61.001 / 58.493%. Each run added one healthy alarm. The main inspector stayed unchanged.

The [extra part study](SHARED_MOBILE_EXTRA.md) trained a convolutional network to find a third elongated item in bags. Checking the three matches against healthy examples raised logical hits in the standalone experiment to 123 / 121 of 137 without adding healthy alarms. Mean logical Dice reached 64.490 / 62.229%. The main inspector stayed unchanged.

The [directional coverage study](SHARED_MOBILE_RAYS.md) trained a network to follow a part from its visible end. Filling empty predictions with confident warnings raised logical hits in the standalone bag experiment to 131 / 132 of 137 without adding healthy alarms. Mean logical Dice reached 67.350 / 67.444%. The main inspector stayed unchanged.

The [tip alignment experiment](SHARED_MOBILE_ALIGNMENT.md) compared the neural direction estimate with aligned healthy shapes. Combining the original and corrected outlines raised mean logical Dice in the standalone bag experiment to 72.008 / 71.376%. It improved 51 / 47 logical photos and worsened 5 / 8. Logical hits, healthy alarms and the main inspector stayed unchanged.

The [simulated damage study](SHARED_MOBILE_DAMAGE.md) taught a network to recognize partially erased parts. The standalone bag experiment found five more damaged bags in each run without adding healthy alarms. It still found only 14 / 16 of 82, compared with 78 in both runs for the main inspector. The main inspector stayed unchanged.

The [part visibility study](SHARED_MOBILE_VISIBILITY.md) adjusted for lighting on each moving part and checked where surface detail disappeared. In each run eight damaged bag outlines improved, including two new detections. No physical outline worsened. The standalone experiment still missed 66 / 64 of 82 damaged bags. The main inspector stayed unchanged.

The [local color study](SHARED_LOCAL_PALETTE.md) tested the same procedure on all five products. With the same neural outlines, checking whether colors belonged near each location raised physical hits from 88 to 136 of 432 and reduced healthy alarms from 11 to five in both runs. Pushpins lost two hits. This standalone check leaves the main inspector unchanged.

The [color refinement study](SHARED_PALETTE_REFINE.md) compared the local network with frozen main inspector predictions on all 1,568 photos. Adding every warning found one extra damaged bottle in the second run but added three healthy alarms per run. Allowing confident one-pixel extensions improved 45 / 43 physical outlines and worsened 14 / 14. Detection counts stayed unchanged. This optional review leaves the main results below unchanged.

The [alignment study](SHARED_POSE_ANCHOR.md) trained a network to locate a product even when familiar parts were hidden. It corrected six misplaced bottle warnings in both runs. All other predictions stayed unchanged. An average healthy image did slightly better on real bottles, while the network located simulated shifts more accurately.

The [component recheck](SHARED_POSE_RECHECK.md) runs the component network again after correcting alignment. It cleared an incorrect warning on an intact label in bottle 075 while keeping every correctly marked pixel. The other 1,567 photos stayed unchanged per run. The updated results below include both alignment and the recheck on frozen earlier predictions.

The [material outline study](SHARED_MATERIAL_OUTLINE.md) used the learned appearance of each loose mixture to trim broad warnings. It improved 18 / 19 logical breakfast-box outlines without lowering Dice on any photo. A separate check for unusually smooth patches improved the outline of one foreign object. That one box accounts for the entire structural gain. The updated results below include this review.

The [connector study](SHARED_PARTNER_EXTENT.md) learned which housing sizes usually go with each wire color. Protecting the occupied opening while considering either end of each housing improved 12 logical outlines in both runs. Every other prediction stayed unchanged. The tables use the neural version. Comparing the five closest healthy colors scored slightly higher.

The [independent connector check](SHARED_LINK_MEMORY.md) learned when a wire color provides reliable evidence about housing size. It flagged the same 12 mismatches directly from the photos without reading an earlier warning. All final masks stayed identical in both runs.

The [surface contrast check](SHARED_SURFACE_CONTRAST.md) recovered damaged fruit on box 047 in both runs. Every other test prediction stayed unchanged. The color check alone matched the combined network and color result on the test photos.

The [puncture study](SHARED_SURFACE_PIT.md) recovered damaged fruit on boxes 066 and 069 in both runs. Checking four sizes together suppressed extra healthy alarms, and a network trained on synthetic pits drew better outlines than a fixed circle. A fixed color comparison found the same cases as the learned direction.

The [mark profile study](SHARED_MARK_PROFILE.md) recovered a cut on box 049 and a puncture on 063 in both runs. A neural classifier and a contrast check reviewed marks that were strong at only some sizes. Tracing the connected mark improved both outlines. The isolated review still rejected most simulated cuts and cavities.

The [five-product transfer study](SHARED_DENSE_TRANSFER.md) trained a surface network on four products at a time and tested it on the fifth. Additional practice on healthy target photos improved simulated detection in aggregate. The adapted network found only 5 / 1 of 432 real defects on reduced full photos. This experimental network stays separate from the inspector below.

The [image size study](SHARED_DENSE_SCALE.md) tested why the separate surface network missed real damage. Enlarging the view from 160 to 640 pixels on the long edge improved its strongest guesses from 27 / 15 to 58 / 37 correct locations out of 432. Most guesses still missed. The main inspector stayed unchanged.

The [nearby patch study](SHARED_DENSE_NEIGHBORS.md) let the separate network match healthy patches a few pixels away. Neural hits increased from 22 / 17 to 28 / 19 out of 432 damaged photos. Direct color matching improved from 20 to 64. Most of the gain came from bottles. The main inspector stayed unchanged.

The [shared color network](SHARED_DENSE_FUSION.md) learned from artificial changes to healthy photos. Separate networks trained on color differences found 73 / 80 damaged photos, up from 64 with direct matching. Healthy alarms rose from four to 6 / 13. A single set of weights for all five products found 49 / 62 of 432 damaged photos. These experiments remain separate from the main inspector.

The [hidden region study](SHARED_DENSE_ATTENTION.md) compared a patch with what the rest of the product predicted. A 4 × 4 grid raised logical hits from 69 / 75 with position alone to 86 / 107 of 561, while healthy alarms fell from 19 / 24 to 12 / 17. Equal region weights produced almost as many logical hits. Most gains came from bottles. The main inspector stayed unchanged.

The [learned grouping study](SHARED_DENSE_SLOTS.md) used one network to group patches across five products. Comparing the amount of each color inside these groups raised logical hits from 144 / 150 with a grid to 159 / 192 with learned groups, using the same reference weighting. Healthy alarms fell from 67 / 74 to 62 / 70. Pushpins accounted for 60 in each run, even after extra calibration. The main inspector stayed unchanged.

The [lighting study](SHARED_DENSE_TONES.md) found that brightening healthy pushpin photos by two color levels triggered alarms on all 69 validation photos in both runs. Estimating brightness from stable areas and sharing evidence between similar shades cut healthy test alarms from 60 to eight on pushpins. Physical pushpin hits also fell from 38 / 27 to 3 / 4. This experiment remains separate from the main inspector.

The [object occupancy study](SHARED_DENSE_OBJECTS.md) learned 15 pushpin positions and rechecked the count at higher resolution. Logical pushpin hits rose from 9 / 13 to 78 / 78 of 91 and healthy alarms fell from 8 / 8 to 3 / 2. Simple color contrast matched the neural hit count. Only pushpins qualified for the recheck and physical damage remains difficult. This study is separate from the main inspector.

The [moving inventory study](SHARED_DENSE_MOBILE.md) taught a network to recognize removals, additions and replacements by editing healthy sets of detections. Only screw bags qualified. Logical hits rose from 0 / 1 to 51 / 50 of 137, with no additional healthy alarms. Structural Dice fell because the network sometimes treated damaged parts as missing. This experiment remains separate from the main inspector.

The [recount study](SHARED_DENSE_RECOUNT.md) trained a second network to recognize partially hidden parts. Compared with intact training, structural Dice rose from 2.910 / 6.108% to 4.410 / 7.587% on screw bags. The change came from two photos and one photo respectively. Logical Dice stayed just above 80% in both runs. The main inspector stayed unchanged.

The [color review](SHARED_DENSE_REPAIR.md) used simulated tints and healthy color distributions to find stains. Physical screw bag hits rose from 12 / 12 to 26 / 24 of 82. The neural score alone found one more damaged bag per run than raw color distance. Calibrating on all remaining healthy training photos eliminated a new healthy alarm on the development benchmark. The main inspector stayed unchanged.

The [damage classifier](SHARED_DENSE_CORRUPTION.md) learned from artificial holes in healthy components. Averaging three classifiers and checking identity uncertainty raised physical screw bag hits to 35 / 32 of 82 without new healthy alarms. The 516 of 531 damaged pixels covered on bag 016 came with a large rectangle. A separate [segmentation study](SHARED_DENSE_CUTOUT.md) used the simulated holes to train a pixel classifier. Mean structural Dice rose from 25.020 / 22.716% to 27.113 / 24.289% with no change in detection counts. These results belong to the experimental inspector.

The [long part study](SHARED_DENSE_SPANS.md) discovered one 57-pixel and one 83-pixel component per healthy bag at half resolution. The experimental inspector learned from 78 automatically aligned sets. Logical hits rose from 51 / 50 to 97 / 103 of 137. Checking remaining material alongside the number of visible ends protected damaged bags from broad shortage warnings. Structural Dice still fell slightly after adding extra-part and length warnings. The main inspector stayed unchanged.

The [endpoint study](SHARED_DENSE_EXTENT.md) learned how far each long part extends. The direct check found 131 / 128 of 137 logical defects with 3 / 6 healthy alarms. Calibration reduced healthy alarms to 1 / 2 and logical hits to 130 / 117. Pooled combined Dice reached 92.254 / 91.334%, while structural Dice remained at 37.475 / 26.729%. This experimental result is separate from the main inspector.

The [torn packaging experiment](SHARED_DENSE_SILHOUETTE.md) recovered ten damaged bags per run in the separate experimental inspector. Comparing the outline with healthy bags found the extra cases. A network trained on simulated cuts improved the outlines. Structural Dice rose from 37.475 / 26.729% to 47.636 / 41.901%. The main results below are unchanged.

The [opening boundary experiment](SHARED_DENSE_RIM.md) used repeated brightness changes around healthy openings to teach a network where a part ends. An unusually large opening identified seven bags in both runs. Combining the network and brightness evidence raised experimental structural Dice from 47.636 / 41.901% to 62.834 / 57.360%. This remains separate from the main inspector.

The [line position study](SHARED_DENSE_LINES.md) taught a network to ignore recurring markings. It found two missed long objects in both runs, bringing experimental structural Dice to 65.996 / 60.419%. Counting recurring lines gave the same result. The main results below are unchanged.

The [faint texture study](SHARED_DENSE_TEXTURE.md) found two damaged bags by checking the spacing of repeated stripes. A network trained on dimmed healthy measurements recovered one more. Experimental structural Dice rose to 69.995 / 64.138%. The extra gain from dimming depends on one photo. The main results below are unchanged.

The [inventory recheck](SHARED_DENSE_RESIDUAL.md) looked for thread patterns outside the strongest long part and checked that a third proposed part occupied a distinct area. Each run recovered two shortages and one extra part. Experimental logical Dice reached 95.294 / 94.956% with unchanged structural scores. The main inspector below is unchanged.

The [color and texture study](SHARED_DENSE_TINT.md) recovered four and six damaged bags while preserving previous logical hits. Teaching a network to outline gradually fading stains helped slightly when combined with the existing outlines. Experimental structural Dice reached 73.635 / 71.018%. The main results below are unchanged.

The [rim study](SHARED_DENSE_SECTOR.md) taught the experimental network to find gaps by dimming pieces of intact parts. Checking the opening separately helped it distinguish blocked centers from broken edges. It found three additional damaged bags in each run, reaching 65 / 64 of 82 without changing healthy or logical predictions. This study remains separate from the main inspector.

The [pair ranking study](SHARED_DENSE_PAIR_RANK.md) separated warnings for two short parts from warnings for two long ones. Requiring agreement with a network trained on healthy pairs raised logical hits from 120 to 128 of 137 in the second run. Separate cutoffs alone recovered the same eight cases. The first run stayed at 133. The agreement check changed no physical or healthy predictions. This study remains separate from the main inspector.

The [tip study](SHARED_DENSE_TIP.md) learned what the end of a part looks like from healthy pairs. It recovered one and five more logical screw bags, reaching 134 / 133 of 137. Mean logical Dice per bag rose to 80.574 / 78.477%. No physical or healthy mask changed. This experiment remains separate from the main inspector.

The [direction study](SHARED_DENSE_AXIS.md) estimated the center of the visible shaft before projecting the missing section. Combining a neural estimate with a median healthy profile raised mean logical Dice per screw bag from 80.574 / 78.477% to 85.369 / 83.416%. It improved existing outlines without finding additional bags. This experiment remains separate from the main inspector.

The [unexplained material study](SHARED_DENSE_UNEXPLAINED.md) checked for groups of sharp edges outside the predicted inventory. It recovered eight and seven damaged bags. Measuring the width of exposed shafts helped place warnings on missing heads. Pooled structural Dice rose to 79.797 / 78.336% without changing any healthy or logical mask. This experiment remains separate from the main inspector.

The [second end study](SHARED_DENSE_SECOND_END.md) set aside the weaker head prediction so it could examine the shaft again. A network checked for a missing head and a separate size comparison found an unusually broad damaged end. The experiment recovered two and three damaged bags, reaching 75 / 74 of 82 and 81.530 / 80.397% pooled structural Dice. No logical or healthy mask changed. This experiment remains separate from the main inspector.

The [stand-alone inventory review](SHARED_DENSE_CONFLICT.md) cleared the remaining false alarms on 122 healthy screw bags in both runs and found one additional logical defect in run 7. Physical damage outlines stayed unchanged. Applying the same stricter color check by itself lost hits on every product, so the main inspector remains unchanged.

The [color and shape study](SHARED_DENSE_COLOR_CONTEXT.md) removed incorrect highlights on two damaged bags without losing any correctly highlighted pixels. Stand-alone structural Dice rose to 83.016 / 82.653%. On an earlier five-product snapshot, checking for repeated outlines protected rows of pins and wire ends from incorrect removal. The main inspector remains unchanged.

The [smaller part experiment](SHARED_DENSE_MINIATURE.md) found an extra ring missed in both runs. Searching several sizes recovered the part. The brightness method drew the best outline on that photo. With neural outlines the experimental inventory detector now finds damage in 76 / 75 of 82 bags. It still misses six / seven. The main inspector is unchanged.

The [short and duplicate length study](SHARED_DENSE_PREFIX.md) recovered the last three missed logical defects per run in the experimental screw bag detector. Both runs now overlap all 137 logical defects and flag zero of 122 healthy bags. Mean logical Dice rose to 87.098 / 85.449%. The main inspector and all physical predictions stayed unchanged.

The [damage along each side](SHARED_DENSE_FLANK.md) and [color changes along a shaft](SHARED_DENSE_GRADIENT.md) studies recovered three damaged bags in each run. The experimental inventory detector now overlaps 79 / 78 of 82 physical defects with pooled structural Dice of 83.832 / 83.398%. Both runs retained all 137 logical hits and zero alarms on 122 healthy bags. The main inspector is unchanged.

The [broken ring study](SHARED_DENSE_ARC_VOTE.md) used the remaining curved edges to find the center of a damaged part. It improved three screw bag outlines in the first run and four in the second, including one complete miss. Standalone structural Dice rose to 84.569 / 84.401%. The main inspector stayed unchanged.

The [torn edge study](SHARED_DENSE_FRAY.md) learned from exposed edges on intact bags. Five damaged outlines improved per run. Standalone structural Dice reached 85.067 / 85.003%. When we retrained just the edge classifier, only two of ten trials exceeded 85% on the second set of saved predictions. Both main inspector runs remain unchanged.

The [edge calibration study](SHARED_DENSE_EDGE_RANK.md) reviewed more torn bags and used healthy validation photos to judge which edge scores were unusual. Standalone structural Dice rose to 85.497 / 85.367%. All 20 classifier starts exceeded 85% on both frozen inputs. Reviewing more tears explained most of the gain. The same three physical misses remain in each run. The main inspector stayed unchanged.

The [erasure study](SHARED_DENSE_ERASURE.md) trained one network on simulated removals across all five products. It recovered all 13 missing-divider photos that the standalone pushpin counter missed. Mean logical Dice on pushpins rose from 67.534 / 67.314% to 79.212 / 78.408% after alignment and erasure review. A brightness check recovered the same photos with less accurate outlines. Transfer to other products remains weak. The main inspector stayed unchanged.

The [compartment study](SHARED_DENSE_COMPARTMENT.md) learned where whole parts belong and practiced predicting the missing ends of healthy parts. Standalone pushpin logical Dice rose to 92.322 / 91.800%. Both runs kept all 91 logical hits and cleared both healthy alarms. Physical hits rose to 21 / 22 of 81. Structural Dice remains low at 33.910 / 33.758%. The main inspector stayed unchanged.

The [color study](SHARED_DENSE_REPAINT.md) trained one network across five products using simulated paint marks. Adding its warnings to the standalone pushpin detector raised structural Dice to 57.784 / 56.900%. Both runs located 45 of 81 damaged trays, retained all 91 logical hits and flagged no healthy trays. A network trained on the other four products scored similarly when given a healthy pushpin palette. The main inspector stayed unchanged.

The [crowded compartment study](SHARED_DENSE_RESIDENT.md) separated eight foreign objects from nearby healthy pins in both runs. Standalone pushpin structural Dice rose to 65.150 / 64.083%. A simple shape rule matched the neural decisions. Both runs still missed 36 of 81 damaged trays. The main inspector stayed unchanged.

The [extension study](SHARED_DENSE_EXTENSION.md) estimated how far a thin part normally continues beyond its colored body and trained a classifier on simulated bends and cuts. Standalone pushpin damage hits rose from 45 to 70 / 69 of 81, with zero healthy alarms. Structural Dice reached 68.977 / 67.167%. All logical predictions and the main inspector stayed unchanged.

The [fragment orientation study](SHARED_DENSE_FRAGMENT_POSE.md) compared remaining pieces with rotated and shortened versions of the healthy outline. Its saved standalone pushpin masks recovered five and four additional damaged trays. Structural Dice reached 73.221 / 71.197%. A brightness check scored slightly higher than the learned direction check. The main inspector stayed unchanged.

The [fine texture study](SHARED_DENSE_FLECK.md) recovered a missed metal screw and improved several partial outlines. Standalone pushpin structural Dice reached 79.056 / 77.810%, with 76 / 74 hits among 81 damaged trays. The same check also found one damaged screw bag already covered more accurately by the bag inspector. The main inspector stayed unchanged.

The [handle end study](SHARED_DENSE_CAP.md) trained a classifier on simulated chips and checked unusually colored stains separately. Standalone pushpin damage hits rose to 79 / 78 of 81. Mean combined Dice per defective photo reached 81.309 / 80.102%. Pooled structural Dice reached 80.849 / 80.233%, below the 85% target. The main inspector stayed unchanged.

The [bend study](SHARED_DENSE_CURVE.md) trained a network to outline both the displaced tip and its expected path. Combined with a centerline check and a dark gap check, the standalone detector now finds part of all 81 physical and 91 logical defects in both runs, with no healthy alarms. Structural Dice reached 83.142 / 83.098%, still below the 85% target. The main inspector stayed unchanged.

The [whole object study](SHARED_DENSE_WHOLE.md) completed eight partial color warnings per run. Standalone pushpins now meet all three pooled targets, with structural Dice of 85.217 / 85.353%, logical Dice of 92.322 / 91.800% and combined Dice of 92.206 / 91.695%. A brightness check tied the learned direction check on these photos. Mean structural Dice per damaged tray remains 81.162 / 81.090%. The main inspector stayed unchanged.

### How well does the outline fit a typical defective photo?

**Every product now exceeds 80% mean logical Dice in both runs.** Each defective photo has the same weight, and a complete miss scores zero. No product reaches 85% mean structural Dice. These are additional checks on consistency, separate from the pooled targets. Each pair shows seeds 42 and 7.

| Product and source reports | Mean logical Dice | Mean structural Dice |
|---|---:|---:|
| Juice bottle [both runs](shared_pose_recheck.txt) | 85.831 / 85.731% | 76.484 / 75.159% |
| Breakfast box [both runs](shared_mark_profile.txt) | 84.144 / 82.203% | 76.248 / 73.745% |
| Screw bag [42](shared_occupancy_net_42.txt) / [7](shared_occupancy_net_7.txt) | 86.837 / 87.315% | 77.202 / 76.769% |
| Pushpins [42](shared_curvature_42.txt) / [7](shared_curvature_7.txt) | 83.500 / 83.630% | 80.242 / 80.441% |
| Splicing connectors [both runs](shared_partner_extent.txt) | 87.225 / 87.201% | 73.268 / 73.169% |

### What that means for each product

Imagine drawing around a defect with a marker. Dice measures how closely the drawing matches the correct outline. Pooled Dice puts all the photos together, so large defects have more influence. The last column below gives every damaged photo an equal vote and counts complete misses. The ranges cover both training runs.

| Product | What the inspector checks | Physical defects missed entirely |
|---|---|---:|
| Juice bottles | Do the label, its position and the fill level look right? | 3–5 of 94 |
| Breakfast boxes | Is each food in the right compartment, and is anything unusual mixed in? | 2–3 of 90 |
| Screw bags | Are the right kinds and lengths of parts present in the right quantities? | 4 of 82 |
| Pushpins | Are the pins in their expected places, and do they look intact? | 0 of 81 |
| Splicing connectors | Are the wires arranged correctly, and are there gaps or damage? | 2 of 85 |

A photo escapes the miss count if even one highlighted pixel is correct. The strongest evidence of consistency comes from pushpins, where both runs also found part of all 91 logical defects. Smaller physical defects in breakfast boxes and connectors still need attention.

### Experiments toward learning more of the inspection rules

The [training order study](SHARED_FISSURE_ORDER.md) found that swapping the two fruit groups changed real detections even with the same random seed. Averaging the networks improved simulated outlines in both runs. It lost a real detection in one run and added healthy alarms in the other. A learned combination also added alarms, so the shared inspector remains unchanged.

The [surviving tip study](SHARED_SITE_ANCHOR.md) trained a network to reject misleading directions when estimating where a piece broke off. Experimental pushpin structural Dice rose from 74.338 / 70.563% to 74.513 / 72.206%. Both runs preserved all earlier hits and the second recovered one more damaged tray. The shared inspector remains unchanged.

The [fragment study](SHARED_SITE_FRAGMENT.md) used simulated breaks to teach a network which side of a surviving piece was missing. Experimental pushpin structural Dice rose from 70.818 / 66.818% to 74.338 / 70.563%. Both runs reached 71 of 81 damaged trays. One gained and one lost detection canceled out in the second run. The shared inspector remains unchanged.

The [contact study](SHARED_SITE_CONTACT.md) separated foreign objects from healthy pins touching them on four trays. A network decided when to replace the earlier warning, and an average healthy shape helped draw the outline. Experimental structural Dice rose from 67.916 / 64.282% to 70.818 / 66.818% with the same 71 of 81 damaged trays reached. The shared inspector remains unchanged.

The [direction study](SHARED_SITE_DIRECTION.md) learned which end should have a tip from the body of a pin. Checking the predicted end recovered six more damaged trays per run than checking the most visible end at the same false alarm counts. With extended calibration the experiment reached 71 of 81 damaged trays in both runs, with 7 / 2 healthy alarms. The shared inspector remains unchanged.

The [shuffled silhouette study](SHARED_SITE_SHUFFLE.md) trained a network to distinguish intact objects from pictures cut into strips and rearranged. With a check against the usual object count, it matched the hand-designed shape rule pixel for pixel on all 310 pushpin trays in both runs. It retained the same misses. Only pushpins qualified for this experiment.

The [shape study](SHARED_SITE_SOLIDITY.md) separated foreign objects from healthy pins on four trays. Checking for an extra object before comparing outlines raised experimental pushpin structural Dice from 63.538 / 60.467% to 66.200 / 62.789%. It found no additional damaged trays. The shared inspector remains unchanged.

The [border study](SHARED_SITE_GROWTH.md) learned to distinguish a separate object from a partial color change using healthy component examples. Following connected pixels without bridging gaps raised experimental pushpin structural Dice from 51.227 / 50.020% to 63.538 / 60.467%. It kept the same 59 / 63 structural hits and two healthy alarms per run. The shared inspector remains unchanged.

The [material study](SHARED_SITE_MATERIAL.md) recovered 21 more damaged pushpin trays in each run by adding unusual colors to existing predictions. Structural Dice rose from 32.962 / 32.774% to 51.227 / 50.020% with two healthy alarms per run. Prioritizing a learned material mask gave higher structural Dice but lower logical and combined Dice. The shared inspector remains unchanged.

The [simulated bend study](SHARED_SITE_BENDS.md) recovered 8 / 12 of 51 missed pushpin trays when brightness and color networks independently flagged the same component. Structural Dice rose to 32.962 / 32.774%, with one healthy alarm per run. Color alone recovered more damage but raised 15 / 12 healthy alarms. This is separate from the shared inspector.

The [alignment study](SHARED_SITE_POSE.md) trained on silhouettes recentered after simulated cuts. With an average shape choosing the part, structural Dice improved from 26.505 / 25.147% to 31.017 / 29.549% at the same 0 / 1 healthy alarms. This experimental model reached 30 of 81 damaged trays in both runs. The shared inspector remains unchanged.

The [body reconstruction study](SHARED_SITE_BODY.md) traced 32 of 43 pushpin misses to damage outside all proposed exterior regions. Adding body and exterior masks to the experimental position model increased structural hits from 14 / 16 to 31 / 30 of 81. A mean shape matched the neural hit counts with fewer healthy alarms. Reconstruction gave better mean structural Dice. The shared inspector remains unchanged.

The [candidate ranking study](SHARED_SITE_RANK.md) found that 43 of 81 damaged pushpin trays had no overlapping exterior outline at any rank. The earlier score already placed a useful outline in the top three on all 38 remaining trays. Two learned alternatives failed to improve calibrated results consistently. The shared inspector remains unchanged.

The [exterior prediction study](SHARED_SITE_COMPLETION.md) learned where bright features extend beyond colored parts. Compared with an average template, neural predictions increased uncalibrated structural hits from 24 to 37 / 34 pushpin trays. Calibration reduced this to 3 / 4 of 81, with no healthy alarms. This remains separate from the shared inspector.

The [background experiment](SHARED_SITE_BACKGROUND.md) showed that the original brightness model detected only 5 / 11 of 1,035 simulated vacancies when the surrounding photo stayed intact. Preserving background during training restored experimental pushpin logical Dice to 85.20 / 85.04% on real trays. Physical damage remains poorly localized. The shared inspector is unchanged.

The [brightness comparison](SHARED_SITE_DETAIL.md) improved simulated cut outlines but reduced real pushpin logical Dice from about 85% to 17–18% when the network saw fine brightness across each position. Restricting brightness to the foreground restored logical performance without a consistent structural gain. The shared inspector remains unchanged.

The [simulated damage study](SHARED_SITE_EDITS.md) found that a network could recognize simulated cuts and still miss every affected pixel. Training its outline predictor only on partial damage with an added Dice loss improved simulated Dice from zero to 13.55 / 12.08%. That predictor alone reached just 2 / 4 of 81 real damaged trays. The shared inspector remains unchanged.

The [pushpin occupancy study](SHARED_SITE_LIMITS.md) compared counting centers with measuring how much color appeared in each learned position. Learning the limits from healthy examples kept 78 of 91 logical hits in both runs. It found more physical defects but drew less accurate outlines. The shared inspector is unchanged.

The [counting comparison](SHARED_COUNT_ROUTE.md) found that only screw bags qualified for the earlier individual part inventory. Giving it priority recovered 98 / 104 logical misses over regional composition. Adding the regional fallback to the inventory alone yielded just one extra logical hit per run at the cost of 7 / 10 healthy alarms. The inventory alone had better pooled Dice.

The [regional composition study](SHARED_REGIONAL_TALLY.md) evaluated every photo independently of the earlier alarm. Regional matching with learned material outlines touched 91 / 87 additional logical defects and raised 33 / 64 additional healthy alarms. Most of the gain came from pushpins. Broad masks lowered logical Dice on bottles and breakfast boxes.

The [pixel error audit](SHARED_FINE_MARGIN.md) found that the experimental photo alarm excludes enough defect pixels to put 10 / 11 of the 15 targets out of reach, even with perfect outlines on alerted photos. Harder healthy examples helped some structural outlines but reduced recall. These limits apply only to the experimental branch.

The [192 by 192 decoder](SHARED_FINE_DECODE.md) combines learned coarse context with fine image measurements. With the earlier alarm it reached 138 / 140 damaged photos compared with 116 / 118 originally. Averaging the same fine logits back to 24 by 24 changed pooled structural Dice by less than 0.6 percentage points on every product. Accurate boundaries remain unresolved.

The [outline and resolution study](SHARED_PATCH_CONTOUR.md) found a hard limit on the experimental grid. Even perfect selection of whole cells at 24 by 24 cannot reach 85% structural Dice on pushpins, screw bags or connectors. Of four sizes tested, 192 by 192 was the first with enough resolution for all five. These are theoretical limits, separate from measured predictions.

The [separate output study](SHARED_PATCH_HEADS.md) trained a classifier to distinguish copied material from surface changes. Its highest score touched 157 / 163 real physical defects, up from 151 / 147 for patch matching. After thresholding it reached fewer damaged photos, 116 / 118 versus 129 / 132. It remains separate from the inspector.

The [common alarm budget study](SHARED_TALLY_GATE.md) found that learned totals improved logical ranking from 196 / 196 to 234 / 226 touches when each product had the same 5% allowance across methods. This was an evaluation-only comparison. With healthy validation thresholds the weighted method raised 60 / 83 false alarms, down from 154 / 154 for the earlier fallback, but also found fewer defective photos.

The [patch tally study](SHARED_PATCH_TALLY.md) learned appearance groups whose totals stay stable in healthy photos. Copying a large block scored higher than swapping the same two blocks in 1,976 / 2,081 of 2,440 trials. Adding this check after patch matching reached 116 / 115 more real logical defects but added 86 / 84 healthy alarms. It remains experimental.

The [patch matching study](SHARED_SITE_EXCHANGE.md) trained a classifier to find alternative locations for healthy examples. With the same error scoring, physical touches rose from 134 to 167 / 172 and healthy alarms fell from 73 to 68 / 70. This method still struggles to outline small defects and allows multiple patches to reuse one reference.

The [patch prediction audit](SHARED_WITNESS_AUDIT.md) found that 228 / 229 of 432 damaged photos had no overlapping proposal even before the photo alarm. Accounting for color and texture changes that normally occur together improved structural Dice on all five products in both runs. Logical Dice fell on four products, so this remains an experiment.

The [distant patch experiment](SHARED_WITNESS.md) learned which areas vary together on healthy products. Across five collections the neural predictor touched 200 logical defects versus 174 for the local check. It improved healthy prediction on every product but lost ten logical hits on connectors. It remains separate from the shared inspector.

A [standalone network trained across all five collections](SHARED_STROKES.md) located thin marks in a few photos. It touched only 5 and 13 of 432 physical defects across the two runs. It remains separate from the inspector above.

Two follow-up experiments tested how to predict missing information. [Hidden tiles](SHARED_CONTEXT_TILES.md) improved prediction of healthy regions, and [appearance groups](SHARED_ROLE_CONTEXT.md) let us compare coverage even when parts moved. The latter still missed most screw bag inventory errors. Both are separate from the inspector above.

The [repeated part experiment](SHARED_OCCURRENCES.md) inferred a group of four moving parts in screw bags. Both neural runs found four in 57 of 60 healthy validation bags. The same procedure rejected unstable counts on all other collections. Its standalone logical Dice reached 28.604 / 28.563% on screw bags.

The [part identity experiment](SHARED_PART_MIX.md) learned a two-and-two split from the four detected parts. It raised standalone screw bag logical Dice to 78.525 / 77.219% while finding part of 48 / 46 of 137 logical defects. The large search region still caused poor structural localization. This study leaves the main results unchanged.

The [remaining texture experiment](SHARED_RESIDUAL_SETS.md) checks what is left after covering the four compact parts. It found 12 more logical defects per run and raised standalone screw bag logical Dice to 89.837 / 88.817%. A simple texture cutoff scored higher at 90.751 / 89.730%. Neither improved physical damage localization. The main inspector is unchanged.

The [length comparison](SHARED_RESIDUAL_LENGTHS.md) learned two sizes from isolated pieces and looked for the same size twice. Standalone logical hits rose from 60 / 58 to 106 / 72 of 137 bags. Mean logical Dice rose from 39.702 / 38.425% to 62.247 / 45.562%. The large difference between runs remains a concern. This check is separate from the main inspector.

The [overlapping part study](SHARED_RESIDUAL_LABELS.md) found that two estimated outlines could claim the same material. Discounting overlaps raised standalone screw bag logical hits from 106 / 72 to 106 / 106, with 1 / 0 healthy alarms. Requiring a second appearance check gave 106 / 101 hits and kept physical damage scores unchanged. Both methods still miss most physical damage and remain separate from the main inspector.

The [extra part experiment](SHARED_RESIDUAL_COUNT.md) kept searching after two matches and learned repeating surface patterns from healthy bags. Both runs located 115 of 137 logical defects, up from 106. Mean logical Dice reached 67.921 / 67.163% with 1 / 0 healthy alarms. This standalone model still found only 4 of 82 physical defects per run and leaves the main inspector unchanged.

The [partial component review](SHARED_RESIDUAL_REPAIR.md) checked for surviving pieces before marking a whole bag and learned which colors appeared in healthy photos. Standalone physical hits rose from 4 to 15 of 82 per run. Structural Dice reached 13.572 / 13.582%. Logical hits stayed at 115 of 137. Simulating partial occlusion did not improve real benchmark scores over the intact training control. The main inspector is unchanged.

The [extra material study](SHARED_RESIDUAL_MATERIAL.md) taught a small network to tell part surfaces from packaging. Combining it with a texture check and expanding supported outlines raised standalone screw bag structural Dice from 13.572 / 13.582% to 36.682 / 38.027%. Physical hits rose from 15 / 15 to 23 / 25 of 82 without new healthy alarms. This branch still misses most damage and leaves the main inspector unchanged.

The [package outline study](SHARED_SILHOUETTE_COMPLETION.md) learned how an intact bag changes shape. On healthy photos with hidden edges, a linear shape model reconstructed the missing foreground more accurately than a neural network. With a four-pixel margin it recovered the same ten previously missed tears in both runs. Standalone structural Dice rose to 50.875 / 51.818% with 33 / 35 hits of 82. Healthy and logical predictions stayed unchanged. The main inspector is separate.

The [texture study](SHARED_TEXTURE_CONSISTENCY.md) trained a network to recognize which colors, contrast and fine details go together. It outperformed a statistical distance on all five products in both runs, yet found only 73 / 68 of 432 physical defects on its own. A simpler texture check recovered two large screw bag misses and raised standalone structural Dice to 55.673 / 56.460% without new healthy alarms. Its position filter left no eligible area on pushpins or connectors. The main inspector is unchanged.

The [location study](SHARED_COORDINATE_FIELD.md) learned the expected appearance and variation at every grid location from healthy photos. Across all five products the neural model found 66 / 63 of 561 logical defects, compared with 22 for the location-free control. Breakfast box logical Dice reached 56.096 / 55.727%, up from 2.098%. Physical hits fell from 26 to 8 / 8 of 432. This is a separate experiment and leaves the main results unchanged.

The [regional calibration study](SHARED_FIELD_REGIONS.md) checked why defects were missed. The location model had ranked the correct region first but rejected it on 237 / 244 logical photos. Two extra checks against normal variation raised standalone logical hits from 66 / 63 to 131 / 131 and physical hits from 8 / 8 to 27 / 28. Healthy alarms rose from one to four per run. Every damaged connector was still missed. The main inspector is unchanged.

The [measurement agreement study](SHARED_FIELD_CHANNELS.md) learned which color, texture and contrast readings go together. Keeping extra warnings when two networks pointed to a common location raised standalone physical hits from 27 / 28 to 68 / 69 of 432. Logical hits rose from 131 / 131 to 134 / 133 of 561 and healthy alarms from four to five per run. Pooled structural Dice improved on every product, but both runs missed 358 physical defects. The main inspector is unchanged.

The [moving object study](SHARED_MOBILE_SITES.md) learned 15 pushpin regions from healthy object positions without specifying a grid. Combining that model with the earlier appearance and screw bag inventory detectors raised standalone logical hits to 326 of 561 and physical hits to 101 of 432 in both runs, with 4 / 3 healthy alarms. This experiment clears the logical and combined targets for pushpins and screw bags. No structural target was met. The main inspector is unchanged.

The [connected parts experiment](SHARED_THICK_PARTS.md) separated the two thick ends in all 156 healthy connector examples examined. Learning how wire color predicts end size raised logical hits from 53 with geometry alone to 72 of 108 in both runs. Pooled logical Dice reached 86.299%, but mean logical Dice per photo was only 46.369 / 46.371%. It found just 16 of 85 physical defects. The shared inspector remains unchanged.

The [hidden part experiment](SHARED_HIDDEN_END.md) learned where the other end should be when only one end was visible. Allowing extra exposed wire during training raised standalone connector logical hits from 72 to 84 of 108 and physical hits from 16 to 21 of 85. Mean logical Dice rose from 46.369 / 46.371% to 52.982 / 53.253%. The new check still misses most physical damage and leaves the main inspector unchanged.

The [texture experiment](SHARED_TEXTURE_BODY.md) learned to recognize the rest of a part even when it lost most of its color. Standalone connector structural Dice rose from 24.407 / 24.311% to 54.732 / 54.052%. Better outlines accounted for most of the gain. The neural version found 22 of 85 physical defects in each run, while a linear classifier found 24 / 23. The main inspector is unchanged.

The [repeated section experiment](SHARED_PART_ROWS.md) found a 15-pixel spacing inside healthy connector parts in both runs. Comparing each section with its training average recovered 11 / 12 physical misses and raised standalone structural Dice to 59.665 / 58.661%, with 0 / 1 healthy alarms. Predicting from the opposite section improved healthy prediction error but gave weaker pooled localization. The main inspector is unchanged.

The [connection experiment](SHARED_LINK_TRACE.md) learned to follow a wire from grayscale texture and checked for local gaps. Standalone connector logical hits rose from 84 to 92 of 108 in both runs. Physical hits rose from 33 / 34 to 38 / 40 of 85 and structural Dice reached 75.370 / 73.657%, with no extra healthy alarms. Most of the pooled improvement came from better outlines. The main inspector is unchanged.

The [attachment experiment](SHARED_CONTACTS.md) learned which positions on the two ends normally connect. It recovered 11 logical misses per run, reaching 103 of 108 and 91.360 / 91.381% logical Dice on standalone connectors. A same-position rule tied it. When one end’s measurements were reversed, the retrained network matched all 60 validation examples versus 12 for the fixed rule. Physical scores and the main inspector are unchanged.

The [extra object experiment](SHARED_PAIR_SELECTION.md) selected an expected pair and highlighted remaining regions when previous checks were silent. Standalone connector logical hits rose from 103 to 106 of 108 in both runs. Physical hits rose to 43 / 44 of 85 and structural Dice reached 80.096 / 77.985%. Healthy alarms rose from 0 / 1 to 0 / 2. Distance alone tied the learned ranking on the real photos. The main inspector is unchanged.

The [internal split experiment](SHARED_PART_SPLIT.md) recovered one large physical defect in both runs. Standalone connector structural Dice rose to 81.948 / 79.898%, with 44 / 45 hits of 85 and no added healthy alarms. Testing length alone matched the combined network and length check. The main inspector is unchanged.

The [wire tip study](SHARED_LINK_TIPS.md) compared the two ends of a connection and traced loose material. It recovered seven physical misses in each standalone connector run with no additional healthy alarms. Including the predicted contact area raised mean structural Dice from 39.157 / 38.301% to 43.651 / 42.794% and pooled structural Dice to 82.381 / 80.374%. The neural predictor estimated healthy distances more accurately but added alarms in the second run. The main inspector is unchanged.

The [wire profile study](SHARED_LINK_PROFILE.md) predicted how each slice of a wire should look from neighboring slices and checked for loose material beside an intact wire. The standalone neural version located all 108 logical connector defects and 62 / 63 of 85 physical defects, up from 106 and 51 / 52. Healthy alarms stayed at 0 / 2. Structural Dice reached 82.668 / 80.688%. Averaging neighboring slices found one more damaged photo per run with slightly lower pooled overlap.

The [part boundary study](SHARED_PART_BOUNDARY.md) refined 12 housing outlines and 12 lever outlines in each standalone connector run. Following visible edges worked better than the neural shift predictor. The detector learned where the lever material starts and used the spacing between repeated parts to size each warning. Pooled structural Dice rose to **86.288 / 85.234%**, meeting all three pooled connector targets in both runs. Mean structural Dice per damaged photo was 52.031 / 51.754%. Both runs still missed more than 20 damaged photos.

The [local patch study](SHARED_PART_PATCH.md) trained a network to recognize unusual combinations of color, texture and position on aligned parts. Together with a brightness check it recovered three damaged connectors per standalone run without adding healthy alarms. Structural Dice reached 86.416 / 85.410%, with 65 / 66 of 85 physical defects located. Two recoveries were common to both runs. Some outlines cover only a small fraction of the damage.

The [whole-photo transfer comparison](SHARED_PATCH_TRANSFER.md) measured how well a single learning procedure worked without first locating parts. With each target excluded from neural training, simulated transfers of healthy material produced 89 / 96 logical hits across 561 defective photos. Only four of those hits per run came from screw bags and pushpins combined. Healthy target photos were still used for reference and calibration. This comparison leaves all earlier inspector predictions unchanged.

The [visual inventory study](SHARED_PATCH_INVENTORY.md) checked how much of each learned color and texture appeared across the photo. Compared with checking the same patterns at fixed locations, logical hits rose from 98 / 89 to 162 / 177 of 561. Healthy alarms changed from 14 / 15 to 14 / 18 of 575. The new check found only 0 / 1 logical screw bag defects. The main inspector stayed unchanged.

The [shared counter experiment](SHARED_PATCH_COUNTER.md) compared a neural network trained across products with one trained separately on each collection. Only screw bags had a reliable repeating count. The local counter touched 21 / 15 of 137 logical defects, up from 0 / 1 with visual area alone. A shared network passed the healthy count check in only one run. Excluding bags from network training failed in both runs. These are standalone results.

The [many-patch matcher](SHARED_PATCH_QUERIES.md) trained a network to recognize transformed copies of healthy patches. With screw bags excluded from encoder training, a classifier fitted on healthy bag features counted correctly on 58 / 57 of 60 validation photos. Adjusting the shortage threshold gave 24 / 26 logical hits of 137. A pixel classifier found 25 / 25. Only bags qualified, and the main inspector stayed unchanged.

The [identity study](SHARED_PATCH_IDENTITIES.md) learned a two-and-two inventory from healthy bags. Using intact groups to train the classifier raised logical hits from 26 / 25 to 50 / 48 of 137 with the shared encoder. Shuffling the groups gave 26 / 26. Healthy alarms rose from 2 / 0 to 5 / 2 with intact training. Only bags qualified, and the main inspector stayed unchanged.

The [centering experiment](SHARED_PATCH_CENTER.md) checked nearby positions for each recurring part. Refining the crops and ranking them again reduced healthy alarms from 5 / 2 to 0 / 0 of 122 screw bags with the shared encoder. Pooled logical Dice rose to 76.839 / 76.883%, but logical hits fell from 50 / 48 to 48 / 47 of 137. The main inspector stayed unchanged.

The [second family study](SHARED_PATCH_FAMILY.md) found one part of each of two recurring sizes after accounting for the compact items. Checking remaining material with learned outlines raised pooled logical Dice to 81.348 / 81.418% with 73 / 73 hits and no healthy alarms. Including size conflicts found 86 / 85 logical defects but flagged three healthy bags per run. Only screw bags qualified. Combined and structural scores remain below target for this standalone detector.

The [replacement study](SHARED_PATCH_ANCHOR.md) marked the interval between the observed and expected ends of a part. With the previous alarms this raised mean logical Dice per bag from 41.471 / 41.673% to 48.452 / 47.895%. A neural landmark check reached 49.816 / 48.574%. Measuring material beyond the best match reached 85.460 / 85.522% pooled logical Dice but only 79.202 / 80.080% combined Dice. Physical localization remains weak. The main inspector stayed unchanged.

The [second count](SHARED_PATCH_RECOUNT.md) learned to recognize partly hidden items. Requiring agreement on their location narrowed two whole-bag warnings per run. Combined screw bag Dice in this standalone experiment reached 80.805 / 81.721% with logical Dice unchanged. Structural Dice remains only 1.868 / 1.655%. This experiment has no general physical damage detector yet.

The [shared color experiment](SHARED_PATCH_PALETTE.md) learned from simulated stains across all five products. It touched 140 / 143 of 432 damaged photos, up from 55 / 61 with the same network trained on relocated material. Leaving the target product out of neural training gave 142 / 142 hits with healthy target photos for reference and calibration. Direct color distance still beat the tint network on mean Dice per damaged photo. These standalone results leave the main inspector unchanged.

The [shared texture study](SHARED_PATCH_GRAIN.md) measured fine detail before reducing the image size. Adding its predictions to the standalone color detector found 15 / 16 more logical defects and 8 / 10 more physical defects. It also flagged 6 / 7 additional healthy photos. Removing position-dependent features reduced the extra logical bottle hits from four to one in both runs. Screw bag structural Dice fell despite additional hits, so combining every warning remains unreliable.

The [material mixture study](SHARED_PATCH_MATERIAL.md) learned how much of each patch appearance normally occurs in nearby areas. Comparing bottles with their nearest healthy color group raised the mixture network’s pooled logical Dice from 36.206 / 36.786% to 56.792 / 56.712%. The same change lost all 4 / 5 logical connector hits. Across all five products the combination with the color network found 176 / 178 logical and 160 / 165 physical defects, with 33 / 24 healthy alarms. This standalone experiment remains well below the main inspector.

The [reference choice study](SHARED_PATCH_RELEVANCE.md) found that changing the allowed variation alone lost all logical connector hits. Using only the group mean found six per run. A separate rule that requires improvement at all four scales on healthy photos kept the bottle gains and restored 4 / 5 logical connector hits in the mixture network. Combined with color, the five-product experiment reached 177 / 182 logical and 160 / 166 physical hits. It flagged 35 / 27 healthy photos, and connector structural Dice fell.

The [joint evaluation](SHARED_PATCH_JOINT.md) integrated the learned inventory check with color and material inspection. Only screw bags qualified for inventory checks. Giving color priority raised five-product logical hits from 177 / 182 to 265 / 266, with three more healthy alarms per run. Screw bag logical Dice reached 85.431 / 85.470% and combined Dice reached 81.469 / 82.422%. Structural Dice fell to 13.641 / 16.998%. Three / two whole-bag warnings accounted for 73.61 / 66.89% of the false positive pixels in the structural evaluation.

The [surviving part study](SHARED_PATCH_SURVIVAL.md) checked for a broken rim, a blocked opening or a remaining screw shaft before highlighting an entire bag. Standalone screw bag structural Dice rose to **30.641 / 32.211%**. The checks recovered four / seven more damaged bags with unchanged logical scores and healthy alarm counts. Including the four unchanged categories gives 171 / 178 physical hits out of 432. The main inspector above is unchanged.

The [regional prediction study](SHARED_PATCH_BALANCE.md) discovered 15 regions on pushpin trays and two on connectors. Healthy validation favored a fixed average on trays and a network predicting from the opposite side on connectors. With the surface fallback, the standalone experiment reached **348 / 349 logical hits** and **195 / 202 physical hits**, with 40 / 34 healthy alarms. This recovered 83 logical misses per run. Connector structural Dice fell to 13.944 / 14.011% because most pixels in the new warnings were healthy.

The [grayscale part study](SHARED_PATCH_BODY.md) used strong color in healthy examples to teach a network how to find parts from brightness and texture. Following the visible end of a connection helped locate a missing partner. The standalone connector scores rose to **22.872 / 25.578% logical**, **38.625 / 38.871% structural** and **25.998 / 28.371% combined Dice**. The refined network retained every previous hit and cut structural false positive pixels by about 73%. Most logical connector defects still receive no correct warning.

The [connector relationship study](SHARED_PATCH_RELATION.md) learned to predict body width and material coverage from the color between two parts. It raised standalone connector logical hits from 28 / 30 to **97 / 98 of 108**. Logical Dice reached **87.156 / 87.043%**, combined Dice **83.446 / 83.401%** and structural Dice **38.653 / 38.765%**. Without full-frame overrides for short or missing assemblies, the near-end check achieved only 43.164 / 45.214% logical Dice. Across five products, the standalone experiment reached 417 logical hits in both runs and 200 / 208 physical hits. Healthy alarms stayed at 40 / 34.

The [continuity study](SHARED_PATCH_CONTINUITY.md) trained on simulated breaks, shifts and overlaps in healthy connections. Filtering out stray color matches helped the standalone detector find part of **all 108 logical connector defects in both runs**. Mean logical Dice per connector rose from 62.421 / 62.370% to 69.510 / 68.995%. Physical hits rose to 61 / 62 of 85. Healthy connector alarms increased from 3 / 4 to 5 / 5. Across five products, the standalone experiment reached 428 / 427 logical hits and 209 / 218 physical hits.

The [shaft length study](SHARED_PATCH_SHAFT.md) learned to measure an individual screw from its head to its tip. It used the repeating thread texture to choose the direction and rejected pairs that appeared to measure one screw twice. Logical screw bag hits rose from 88 / 85 to **105 / 105 of 137**. Mean logical Dice per bag rose to 56.056 / 56.795%. Healthy and physical predictions stayed unchanged. Across all five products the standalone detector reached **445 / 447 logical hits**, with 209 / 218 physical hits and 42 / 35 healthy alarms.

## Earlier hybrid inspector with separate surface checks

**Both runs meet all 15 pooled targets.** The [new surface specialists](SHARED_SPECIALIST.md) learned separate warning limits for the two groups of items discovered in breakfast boxes. They recovered three missed damage cases per run. Only one of those photos was recovered by both runs. Healthy and logical results stayed unchanged.

The [surplus check](SHARED_SURPLUS.md) searches for extra elongated parts even when touching objects merge into one outline. It improved six / eight logical bag photos, including two / one complete misses. Mean logical Dice exceeds 80% across 561 photos. At that stage three products were below 80% individually.

The [previous inventory network](SHARED_ROLES.md) learned two groups for breakfast boxes and four for complete screw bags. Only 163 of 341 bag test photos had complete sets. The additional check still uses engineered shape measurements and thresholds. These results are retrospective. Generalization to unseen products remains open.

Dice measures how closely the highlighted area matches the annotated defect. A perfect outline scores 100%. The targets are above 80% for logical mistakes, above 85% for physical damage and above 80% for both types combined. Each pair shows seeds 42 and 7, in that order. The last column counts damaged photos where the prediction missed every defective pixel.

| Product | Logical Dice | Structural Dice | Combined Dice | Complete damage misses |
|---|---:|---:|---:|---:|
| Juice bottle | 86.82 / 86.99% | 85.75 / 86.09% | 86.71 / 86.90% | 1 / 0 of 94 |
| Breakfast box | 85.090 / 85.166% | 87.768 / 86.999% | 85.738 / 85.632% | 27 / 27 of 90 |
| Screw bag | 90.595 / 89.841% | 85.455 / 85.176% | 90.493 / 89.749% | 3 / 3 of 82 |
| Pushpins | 93.76 / 93.68% | 85.05 / 85.07% | 93.62 / 93.54% | 0 / 0 of 81 |
| Splicing connectors | 89.784 / 89.835% | 86.494 / 86.292% | 89.614 / 89.649% | 19 / 21 of 85 |
| **All five** | **88.950 / 88.771%** | **87.022 / 86.588%** | **88.773 / 88.569%** | **50 / 51 of 432** |

Pooling gives large defects more influence. When every damaged photo counts equally, structural Dice falls to 67.550 / 67.109%. Pushpins have the lowest pooled structural score. Breakfast boxes and connectors together account for 46 / 48 complete damage misses. Improving outlines on already detected defects cannot recover these missed cases.

### What happens when every defective photo counts equally?

| Product | Mean logical Dice | Mean structural Dice | Mean combined Dice |
|---|---:|---:|---:|
| Juice bottle | 87.18 / 86.01% | 72.53 / 73.12% | 81.35 / 80.88% |
| Breakfast box | 79.507 / 79.081% | 48.005 / 47.094% | 63.119 / 62.440% |
| Screw bag | 79.139 / 79.974% | 77.39 / 76.71% | 78.483 / 78.753% |
| Pushpins | 85.16 / 84.94% | 79.87 / 80.58% | 82.67 / 82.89% |
| Splicing connectors | 77.762 / 78.509% | 61.503 / 59.556% | 70.601 / 70.162% |
| **All five** | **81.940 / 81.894%** | **67.550 / 67.109%** | **75.680 / 75.462%** |

The pooled scores include false alarms on healthy images. The per-photo means cover defective images only. The detector marked 9 / 15 of 575 healthy products and completely missed 6 / 3 logical cases out of 561. A useful next test is whether a common model can learn which small regions matter without a separate set of inspection rules for each type of product.

## Can one network transfer to a different product?

A [separate four-to-one transfer study](SHARED_ATLAS.md) excluded each product in turn from neural weight updates. It used healthy photos of that product to estimate where visual patterns normally appear. The network matched healthy locations better than shuffled training on all five products at both seeds. The mean of the five combined Dice scores reached only 15.72 / 8.85%. On screw bags, position matching exceeded 84% while logical Dice stayed below 1%. The hybrid inspector above remains unchanged.

A [second transfer experiment](SHARED_TALLY.md) compares each photo with three intact examples and trains a network to outline simulated changes using the quantities of visual patterns in several regions. The mean combined Dice across products rose to 25.49 / 20.43%. Regional measurements improved it over a local control in nine of ten comparisons. This is still far below the hybrid results. On pushpins the new model ranked damaged photos well but highlighted very little of the actual damage.

A [fine color detector](SHARED_PIGMENT.md) improved mean structural Dice from 9.18 / 9.64% to 17.34 / 15.66% in the transfer study. It increased damage hits from 50 / 61 to 124 / 126 of 432, with healthy alarms rising from 17 / 15 to 28 / 28 of 575. Mean combined Dice reached 26.56 / 21.35%. These results remain separate from the hybrid inspector.

A [learned mask selector](SHARED_CHOICE.md) improved mean structural Dice to 17.93 / 16.16% at the same structural hit counts. Mean combined Dice changed to 26.58 / 20.89%, an inconsistent result. We kept the earlier transfer baseline. The selector cannot recover a missed defect if neither candidate covers it.

The [repeated region study](SHARED_TERRITORIES.md) found 15 compartments in pushpin photos without searching for straight divider lines. It raised transfer logical Dice on pushpins to 86.48 / 86.58% and combined Dice to 85.99 / 86.08%. Structural Dice reached 46.43 / 46.62%. Simple clustering slightly outperformed the neural encoder. Only pushpins qualified, so the five-product transfer mean of combined Dice rose to 42.90 / 37.65% using saved results for the other four products.

The [boundary check](SHARED_SEAMS.md) recovered all 13 previous logical pushpin misses in both transfer runs. The detector found 22 boundaries from healthy references. Logical Dice reached 86.73 / 86.83% with no additional healthy alarms. Structural Dice stayed at 46.43 / 46.62%. The other four products did not qualify. The boundary rules are still engineered.

A separate [normal-only adaptation experiment](SHARED_ROAMING.md) trains an additional network on healthy target photos. It discovered a recurring group of four freely moving parts in screw bags. Logical Dice rose from 1.14 / 1.09% to 28.23 / 28.52%, with 12 more logical hits per run. Structural scores stayed unchanged. Only bags qualified. The five-product mean combined Dice reached 47.79 / 42.74% under this new protocol.

The [substitution experiment](SHARED_SUBTYPES.md) learned that healthy bags contain two groups of two compact parts. Checking that each group has the right count raised logical Dice to 62.31 / 61.22% and combined Dice to 58.08 / 58.09%. Directional checks prevented a drop in structural Dice. Logical predictions still missed 98 / 99 of 137 bags. Only screw bags qualified.

The [surplus experiment](SHARED_EXTRAS.md) outlines the members of an overrepresented group. Mean logical Dice per defective bag rose from 20.60 / 19.98% to 27.02 / 27.03%. Both runs overlapped 49 of 137 logical defects. Skipping verification scored slightly higher but incorrectly attributed some damage to excess parts. The other four products were unchanged.

The [enclosure experiment](SHARED_ENCLOSURE.md) found a boundary around the normal part centers. It improved logical Dice on screw bags to 79.22 / 78.00% and combined Dice to 74.36 / 74.38%. All 88 previous logical misses remain. A neural network trained to reproduce the region from single photos scored lower than the direct estimate. Only screw bags qualified.

The [length experiment](SHARED_LENGTHS.md) found two recurring lengths in healthy screw bags. Marking the differing section of duplicate lengths increased logical hits from 49 in each run to 77 / 78 of 137. Mean logical Dice rose to 46.58 / 46.97% and pooled logical Dice to 79.64 / 78.46%. We kept the geometric check because a neural verification step lost one hit per run. Only bags qualified.

The [second-part experiment](SHARED_SECONDSPAN.md) trains a texture network on approximate masks from normal pairs. It checks how much evidence remains after accounting for a single elongated part. Screw-bag logical Dice reached 91.41 / 90.49% and combined Dice reached 86.35 / 86.70%. Both runs recovered 11 more logical cases. Mean logical Dice was 54.15 / 54.54%, and structural Dice stayed at 9.67 / 10.33%. The threshold was selected retrospectively. Only screw bags qualified.

The [oversized object experiment](SHARED_OUTSIZE.md) learned outlines from healthy compact parts and removed coarse regional predictions for qualifying bags. The latter change contributed most of the improvement. Screw-bag structural Dice rose to 35.76 / 35.25%, logical Dice to 92.08 / 91.15% and combined Dice to 91.38 / 90.46%. Only 17 of 82 damaged photos had any overlap, down from 24 / 23. The four other products were unchanged.

The [exposed background check](SHARED_RIMLOSS.md) learns where intact products always cover the backdrop. It recovered 12 damaged bags in both runs. Structural Dice rose to 50.19 / 49.77%, with overlap on 29 of 82 damaged bags. It recovered one additional damaged breakfast box and one logical bottle defect per run. This remains a separate experimental inspector with engineered distance rules. The hybrid results above are unchanged.

The [material mixture experiment](SHARED_BLENDS.md) discovered three large breakfast-box regions in both runs. Logical Dice improved from 54.14 / 13.77% to 75.30 / 75.67%, structural Dice from 6.42 / 5.63% to 55.13 / 55.21%, and combined Dice from 45.45 / 11.88% to 70.76 / 70.85%. Healthy alarms stayed at 1 / 3. Both runs still missed 64 of 90 damaged boxes. The healthy-image check kept the previous inspector on the other four products.

The [texture and ingredient study](SHARED_GRAIN.md) trained a classifier to recognize which region a patch resembles and measured shortfalls in recurring appearances. Breakfast-box logical Dice reached 80.803 / 77.666%, structural Dice 79.299 / 78.714% and combined Dice 80.442 / 77.975%. Only the first run passed the logical and combined targets. Healthy alarms stayed unchanged, but 59 / 62 of 90 damaged boxes had no overlap. The earlier detectors stayed active on the other four products.

The [item count experiment](SHARED_PORTIONS.md) found three separate pieces in one breakfast-box region and learned a recurring two-to-one split. Both runs now clear the logical target at 85.329 / 83.991% and the combined target at 84.251 / 83.220%. Structural Dice reached 80.786 / 80.572%, with overlap still limited to 31 / 28 of 90 damaged boxes. Each run recovered four logical cases with no increase in healthy alarms. The other four products kept their previous detectors.

The [local appearance study](SHARED_INTERIORS.md) recovered 18 / 16 more damaged breakfast boxes. Both runs now meet all three pooled breakfast-box targets at 86.070 / 84.692% logical, 87.544 / 86.945% structural and 86.432 / 85.269% combined Dice. Healthy alarms stayed at 1 / 3. Mean structural Dice per damaged photo remains 41.945 / 38.180%. The other four products retained their earlier detectors. This brings the shared experimental inspector to **7 of 15 pooled targets** in both runs.

The [pair separation study](SHARED_PAIRSPAN.md) improved connector logical Dice from 32.289 / 37.424% to 75.027 / 68.038% and combined Dice to 72.296 / 64.541%. A simple distance check matched the neural predictor. Fourteen whole-image annotations drove the gain. Neither run recovered a missed photograph. The newer approach still meets seven of fifteen targets in both runs.

The [link compatibility study](SHARED_LINK.md) recovered 55 / 51 previously missed logical connector defects. Connector logical Dice now passes in both runs at 84.477 / 83.210%. Combined Dice reached 81.281 / 79.165%, and structural Dice reached 16.695 / 21.104%. Clearing broad warnings lost three damage detections in the second run. The newer approach now clears eight of fifteen targets consistently across both runs.

The [casing study](SHARED_CASING.md) separates missing parts from visible parts that have lost their color. Connector logical Dice rose to 86.482 / 87.312%, combined Dice to 84.899 / 85.260% and structural Dice to 53.250 / 57.161%. The newer approach now clears nine of fifteen targets in both runs. Juice bottles remain below the logical target. Only breakfast boxes clear the structural target.

The [variant study](SHARED_VARIANTS.md) found three healthy appearance groups and a small predictive region inside the surrounding product. Juice-bottle logical Dice rose to 68.026 / 69.665% and combined Dice to 66.359 / 67.441%. A template comparison alone matched or exceeded the neural agreement check. Nine targets still pass consistently.

### Where does the newer learning approach stand?

The [placement experiment](SHARED_PLACEMENTS.md) learned to find both bottle labels. The [orientation study](SHARED_ORIENTATION.md) then recovered nine / eight previously missed photos of turned labels. The [discoloration study](SHARED_DISCOLORATION.md) improved liquid outlines and raised bottle structural Dice by 9.183 / 13.045 percentage points. The [print alignment study](SHARED_IMPRINT.md) recovered all 27 previously missed small label defects in photos 058–084. Mean structural Dice per damaged bottle rose from 32.224 / 31.507% to 62.267 / 62.396%. The [exterior check](SHARED_EXTERIOR.md) followed foreign objects from the neck into the liquid. Damage overlap rose from 79 to 88 of 94 bottles in both runs, with six healthy alarms each.

All five products now clear the pooled logical and combined targets in both runs. The [print and color review](SHARED_CONTRAST.md) recovered a small printing defect in one run and removed excess pixels around stains in both. At that stage bottles and breakfast boxes cleared the structural target, bringing the total to 12 of 15. Each pair shows seeds 42 and 7.

The [fragment completion study](SHARED_FRAGMENTS.md) aligned surviving pieces of broken pushpins and trained a network to predict what was missing. Both runs recovered eight more damaged photos. Most of the gain came from matching the fragment to a typical shape. Neural completion added 1.116 / 1.034 percentage points of structural Dice.

The [additional material study](SHARED_ADDITIONS.md) trained a network on simulated insertions and compared each crowded region with a rotated healthy silhouette. Pushpin structural Dice rose from 55.671 / 55.737% to 70.834 / 73.895%.

The [extension study](SHARED_ENDS.md) learned which end normally carries a thin extension and trained on simulated cuts and bends. It recovered 19 more damaged photos per run, including 12 of the last 16. Pushpin structural Dice reached 74.941 / 77.760%.

The [width profile study](SHARED_FLARES.md) used simulated damage viewed in both directions to teach the network which end was missing. It recovered five more photos in each run. Pushpin structural Dice reached 76.283 / 79.000%.

The [additional object review](SHARED_RECAST.md) recovered weak warnings with broad support and fitted the learned shape to extra components of unfamiliar colors. Pushpin structural Dice rose to 79.668 / 79.909%. Both runs overlapped 71 of 81 damaged photos.

The [thickness study](SHARED_BULK.md) separated an extra object from a touching healthy pin. On one damaged photo the number of incorrect pixels dropped from 1,030 to 190. The other 309 predictions stayed unchanged in each run.

The [stain study](SHARED_BLEED.md) used the color network to narrow overly broad warnings and recovered edges supported by unusual colors. Structural Dice reached 82.356 / 82.593%. Each run improved 15 damaged photos and worsened one. Both still missed ten damaged photos.

The [native resolution study](SHARED_RIDGE.md) checked both ends of each well-matched component and learned the color contrast of a narrow extension. Both runs recovered six previously missed damage photos. Four of 81 remain completely missed.

The [fragment alignment study](SHARED_REFIT.md) refined the angle and break position of partial components. Five damage outlines improved and one got worse in each run. Structural Dice reached 84.183 / 84.400%.

The [end profile study](SHARED_CHIPS.md) learned separate width expectations for the two ends of each component and recovered three chips. Both runs overlapped 80 of 81 damaged photos.

The [curvature and color study](SHARED_CURVATURE.md) recovered the last missed pushpin photograph and removed the remaining healthy pushpin alarms. Pushpins now clear all three pooled targets. At this stage both runs met 13 of 15 targets. Screw bags and splicing connectors were below 85% structural Dice.

The [connection color study](SHARED_CONDUIT.md) learned where the connecting material is visible inside each paired component. It reduced oversized warnings on unusual wire colors. Only the first run recovered additional damage photos.

The [extra component study](SHARED_UNPAIRED.md) used the partner network to find an unmatched object and learned how far its casing extends beyond its colored surface. It improved two large outlines in both runs. The number of completely missed defects stayed unchanged.

The [orientation study](SHARED_LATCH.md) learned the spacing of repeating rows and trained a network on reversed normal appearances. Both runs recovered nine damage photos. A direct color comparison recovered the same photos. Seven healthy images contributed 74,600 false-positive pixels in the first run and none in the second.

The [composition warning review](SHARED_QUORUM.md) required both an unusual distance and unusually strong neural evidence for broad connector warnings. It removed all seven healthy alarms and lost two partial damage hits in the first run. The second run stayed unchanged. Disabling those warnings tied the review in both runs. The tally stayed at 13 of 15 targets.

The [loose wire study](SHARED_STRANDS.md) trained a classifier on shortened copies of healthy connections. It separated two loose pieces from intact wires while preserving logical scores. Mean structural Dice per damaged connector rose by 1.260 percentage points in each run. Both still miss 43 of 85 damage photos.

The [split housing study](SHARED_RUPTURE.md) recovered three damaged connectors per run by comparing the gap between colored rows with healthy examples. It used the whole housing for a split and local outlines for two chips. At that point both runs missed 40 of 85 damaged connectors.

At this stage both runs met 14 of 15 pooled targets. The [disconnected wire study](SHARED_OVERRUN.md) followed wire color through shadows and estimated the missing attachment from the opposite end. It recovered a complete miss and improved a second outline. Structural Dice exceeded 86% on connectors, though both runs missed 39 of 85 damaged photos. Screw bags were still below the structural target.

The [opening study](SHARED_APERTURE.md) found four previously missed foreign objects in screw bags. The network used healthy parts to learn how far the material extends around a circular opening. Structural Dice rose by 9.715 / 9.773 percentage points. Both runs still missed 49 of 82 damaged bags.

The [parallel edge study](SHARED_RAILS.md) found two long foreign objects and followed their brightness beyond the strongest reflections. Both runs now overlap 35 of 82 damaged bags. The statistical check still leaves 47 complete damage misses.

The [repeating texture study](SHARED_RHYTHM.md) recovered two faint threaded objects. Following the surface beyond the strongest repeating pattern improved both outlines. The inspector still misses 45 of 82 damaged bags.

The [missing arc study](SHARED_ARCS.md) trained a classifier on simulated losses of material around a detected center. Together with a check for blocked openings, it recovered 13 previously missed bags in each run. Mean structural Dice per damaged photo rose from 34.164 / 33.783% to 46.314 / 45.333%. At that point both runs missed 32 of 82 damaged bags.

The [missing head study](SHARED_HEADLESS.md) trained a classifier on cropped copies of healthy parts. Requiring a clear preference between the two ends recovered three damaged bags without adding healthy alarms. Structural Dice rose from 69.477 / 68.970% to 71.517 / 71.025%. At that point both runs missed 29 of 82 damaged bags.

The [extra material study](SHARED_RESIDUE.md) trained a convolutional network on 71 healthy photos with automatically labeled heads and shafts. Looking for texture outside the fitted parts recovered five damaged bags in both runs. Structural Dice rose from 71.517 / 71.025% to 76.479 / 76.036%. At that point both runs missed 24 of 82 damaged bags.

The [edge reconstruction study](SHARED_BORDER.md) taught a network to estimate how much material was missing from simulated cuts in healthy outlines. Requiring agreement with a local bend recovered three tears without adding healthy alarms. Structural Dice rose from 76.479 / 76.036% to 78.513 / 78.249%. At that point both runs missed 21 of 82 damaged bags.

The [local color study](SHARED_SHADE.md) learned which color differences occur at each brightness and trained a classifier on simulated tints. Together the checks recovered seven previously missed damaged bags without adding healthy alarms. Structural Dice rose from 78.513 / 78.249% to 82.244 / 82.320%. At that point both runs missed 14 of 82 damaged bags.

The [shaft and head study](SHARED_ENDCAP.md) inferred the expected end location from a visible shaft and compared the appearance there with healthy examples. It recovered two damaged bags and improved a third outline. Structural Dice rose from 82.244 / 82.320% to 83.642 / 83.727%. At that point both runs missed 12 of 82 damaged bags.

The [unusual parts study](SHARED_UNUSUAL.md) recovered three missed defects by checking for small openings, repeating rim texture and thin foreign objects. Structural Dice reached 84.572 / 84.653%. Both runs missed nine damaged bags.

The [corner study](SHARED_CORNER.md) extended two incomplete tear outlines to nearby intact edges. This lifted screw bag structural Dice above 85% in both runs without recovering a new photo.

### Shared inspector results

Each pair shows seeds 42 and 7. All five products exceeded 80% logical, 85% structural and 80% combined Dice. The smallest structural margins were 0.065 percentage points for pushpins and 0.724 for screw bags. The [surface network](SHARED_SCARS.md) learned simulated damage on 288 automatically located items. It recovered four and two previously missed breakfast boxes without adding healthy alarms. The [spatial support experiment](SHARED_DEPTH.md) replaced fixed circular weighting with a learned depth estimate and calibrated the outline using artificial damage. A median depth estimate performed just as well. The [group-specific comparison](SHARED_EXPERTS.md) recovered one more damaged box per run, on different photos. It also found part of a logical defect in the first run. The [independent endpoint study](SHARED_SHORTFALL.md) measured each shaft before using the pair relationship. It recovered 19 and 15 logical screw bag misses without adding healthy alarms. Mean logical Dice per bag rose from 58.996 / 59.814% to 67.668 / 66.476%. The [shaft pairing study](SHARED_PAIRING.md) learned which terminal appearances occur together. It recovered nine and seven more logical defects, raising mean logical Dice per bag to 73.385 / 70.724%. The [wire interruption study](SHARED_BREAKS.md) recovered 12 logical connector defects in each run and 10 and 9 physical defects. The [thin object study](SHARED_FILAMENTS.md) recovered three damaged breakfast boxes in the first run and one in the second. The [surface patch study](SHARED_SURFACE_SWAP.md) recovered three more damaged boxes per run without adding healthy alarms. The composition review refit the shared composition models and reviewed saved predictions on four products. Pushpins use a different model for layouts, so their archived scores stayed unchanged. The label and fill checks together raised mean logical Dice per bottle from 71.985 / 70.737% to 84.708 / 84.766%.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 88.222 / 87.491% | 86.685 / 86.496% | 88.027 / 87.367% |
| Breakfast box | 89.419 / 88.096% | 90.369 / 90.326% | 89.659 / 88.629% |
| Screw bag | 96.331 / 96.393% | 85.724 / 85.850% | 96.117 / 96.180% |
| Pushpins | 86.732 / 86.828% | 85.065 / 85.272% | 86.708 / 86.804% |
| Splicing connectors | 94.752 / 94.751% | 88.341 / 88.528% | 94.407 / 94.416% |

### How often did the newer inspector find any part of the defect?

Each entry counts photos with at least one correctly highlighted pixel in runs 42 and 7. A single correct pixel counts as a hit even if the rest of the outline is wrong. The last column counts good products that triggered a warning.

| Product | Logical hits | Physical damage hits | False alarms |
|---|---:|---:|---:|
| Juice bottle | 142 / 142 of 142 | 91 / 89 of 94 | 5 / 5 of 94 |
| Breakfast box | 83 / 83 of 83 | 88 / 87 of 90 | 1 / 1 of 102 |
| Screw bag | 137 / 137 of 137 | 78 / 78 of 82 | 1 / 1 of 122 |
| Pushpins | 91 / 91 of 91 | 81 / 81 of 81 | 0 / 0 of 138 |
| Splicing connectors | 108 / 108 of 108 | 83 / 83 of 85 | 0 / 0 of 119 |

Breakfast boxes show why both measures matter. The inspector exceeded 85% structural Dice in both runs while missing every damaged pixel in 2 and 3 of the 90 photos. The [warning classifier and outline check](SHARED_SURFACE_RANK.md) raised mean Dice per damaged photo from 50.117 / 43.477% to 50.649 / 43.752%. Each run recovered a different photo. The [learned outline](SHARED_SURFACE_EXTENT.md) then raised mean Dice to 51.080 / 44.562% with unchanged hit counts. Logical Dice fell by 0.016 percentage points in the second run. A simpler calibrated rule performed similarly. The subsequent [material and inventory check](SHARED_SURFACE_ORIGIN.md) raised mean logical Dice per photo from 76.229 / 75.039% to 79.704 / 77.681%. One large defect accounted for more than half of the pooled logical gain in each run.

These pooled results give more weight to large defects. The detector still missed 3 / 5 of 94 damaged bottles. It also relies on engineered rules for finding candidate regions and combining predictions. Blind generalization remains unproven.

## How did the results change?

A [network trained on intact sets](SHARED_BALANCE.md) learned a two-to-one split within normal breakfast boxes and recovered four logical misses per run. A [neural surface detector](SHARED_INJURY.md) recovered two / five missed damaged boxes. The [continuity check](SHARED_CONTINUITY.md) recovered four logical and two physical connector defects per run. Mean logical Dice over 561 photos now exceeds 80% in both runs. At that stage three products were below 80% individually. The [attachment check](SHARED_ATTACHMENT.md) recovered 16 / 17 missed connectors. A direct distance comparison matched the neural alarms at the learned location. The [texture estimate](SHARED_AMOUNT.md) recovered four more missed bags in the first run and three in the second. It only acts on empty predictions. The earlier [length review](SHARED_MATE.md) recovered 13 / 16 missed logical screw bag defects. It infers missing length from the other parts and checks whether the expected space is empty. Simple counting matched the neural inventory predictions on accepted projections.

The [shared region classifier](SHARED_ZONE.md) recovered two previously missed breakfast boxes in both runs without adding healthy alarms. It used the same training task on every product.

The [periodic texture review](SHARED_STRIPE.md) improved two faint screw bag outlines, bringing both runs above all 15 pooled thresholds.

The [opening review](SHARED_OPENING.md) recovered a missed obstruction and changed two other outlines. The first run passes all 15 pooled targets by a narrow margin. The second misses screw bag structural Dice. A simple variation check matched the neural classifier.

The [outline experiments](SHARED_OUTLINE.md) improved simulated mask repair on healthy regions across all five products. Neural refinement reduced real screw bag Dice. A statistical color correction improved two incomplete warnings and left the four complete damage misses unchanged. Both runs still pass 14 of 15 pooled targets.

The [rim deformation review](SHARED_FLEX.md) recovered four previously missed damaged screw bags per run without adding healthy alarms. Screw bags still fall short of the structural target in both runs.

The [patch comparison](SHARED_PORTABLE.md) removed two healthy bag alarms per run. Screw bag structural Dice rose to 83.41 / 83.05% through fewer false positives. Both runs still miss eight of 82 damaged bags.

The [packaging review](SHARED_FRAY.md) extended three incomplete outlines per run. Screw bag structural Dice rose to 83.00 / 82.44%. The 85% target remains open. This review requires an existing warning, so it leaves complete misses unchanged.

The [end surface review](SHARED_CAP.md) improved two damaged bags at both seeds. Structural Dice reached 82.55 / 81.15%. A simpler comparison with healthy patches produced identical counts when given the same color filter. Both runs still miss eight of 82 damaged bags.

The [shortened component review](SHARED_STUB.md) recovered a logical error at both seeds. It recovered two and three complete physical misses, respectively. Screw bag structural Dice reached 81.62 / 80.38%, still short of 85%.

The [aligned surface review](SHARED_FINISH.md) recovered two completely missed damaged bags at seed 42 and four at seed 7. Both runs now find at least one defective pixel on 71 of 82 damaged bags. Neither added healthy alarms. The 85% structural target remains open.

The [color review](SHARED_TINT.md) expanded two incomplete warnings. Screw bag structural Dice rose to 80.22 / 78.30%. The 85% target remains open and 13 / 15 damaged bags still have no overlap.

The [rim texture review](SHARED_RIPPLE.md) narrowed a group warning to one unfamiliar part in both runs. Screw bag structural Dice rose to 79.29 / 77.33%. The gain comes from one image. Complete misses remain unchanged.

The [diameter review](SHARED_DIAMETER.md) completed one large ring in both runs. Screw bag structural Dice rose to 78.71 / 76.75%. This improved one outline and recovered no additional missed photographs.

The [partial rim review](SHARED_ARC.md) found three previously missed damaged parts per run. It raised screw bag structural Dice from 76.84 / 74.46% to 78.02 / 75.50%. Healthy and logical predictions stayed unchanged. The 85% structural target remains open.

The [inventory review](SHARED_RERANK.md) recovered 22 / 19 logical screw bag cases by checking all proposed parts. It also cleared a false alarm caused by a packaging reflection. Mean logical Dice on these bags rose from 50.33 / 51.63% to 61.78 / 61.46%. The structural gain came entirely from removing that false alarm.

The [paired opening check](SHARED_ANNULUS.md) recovered most of one missed metal object. It left every other prediction unchanged. Screw bag structural Dice remains below the 85% target in both runs.

The [neural assortment check](SHARED_ASSORTMENT.md) cleared one large warning on a healthy breakfast box. It preserved all earlier defective-image predictions. Both runs now clear the three pooled breakfast box targets, although the detector still misses many individual defects. Screw bag structural Dice remains below 85% in both runs.

The [loose material review](SHARED_REMAINDER.md) revised three breakfast boxes. Structural Dice passed 85% by 0.08 percentage points in the first run and fell 0.68 points short in the second. This result is sensitive to training variation. Screw bags still fall short in both runs.

The [breakfast box review](SHARED_OVERHANG.md) tightened large warnings and located an oversized fruit on photo 024. It preserved logical and healthy counts. At that stage the large difference between runs included a whole-compartment warning for a small piece of peel on 017.

The [section review](SHARED_SECTION.md) brought connector structural Dice above 85% in both runs. The inspector learned where sections repeat, then checked whether one section or the entire end piece had changed. The neural classifier and a color comparison produced identical final pixel counts. Breakfast boxes and screw bags still fall short of the structural target.

The [neural strip review](SHARED_LINE.md) found part of the damage on 16 / 17 more connectors and recovered five logical cases in both runs. Mean Dice per damaged connector rose from 40.69 / 36.20% to 54.18 / 50.15%. One healthy connector triggered a new alarm in the first run.

The [periodic texture and ridge review](SHARED_PERIOD.md) raised screw-bag structural Dice to 73.99 / 71.54%. It recovered a further six / five completely missed photos. One new warning landed entirely outside the actual defect. The neural texture control increased false alarms, so the selected review uses statistical comparisons and engineered measurements.

The [opening and end review](SHARED_MOBILE_EDGES.md) recovered seven completely missed damaged screw bags per run. It raised structural Dice from 57.64 / 56.69% to 68.26 / 66.10%. A network trained on synthetic additions failed to recover any additional damaged bags and was excluded.

The [two-way material check](SHARED_SCATTER.md) improved the outlines of eight mixed breakfast boxes. Structural Dice reached 81.73 / 80.59%. All 38 complete damage misses remain in each run, so the improvement mostly benefits large defects.

The [material review](SHARED_PATCHWORK.md) improved breakfast box structural Dice from 76.30 / 75.38% to 78.34 / 77.18%. It recovered three completely missed cases in each run, though the photos differed between runs. It preserved logical and healthy counts.

The [color and shape review](SHARED_RECOLOR.md) raised pushpin structural Dice to 85.051 / 85.068%. All 81 damaged pushpin photos have some overlap. The pass is fragile. Reverting the stain correction on one photo puts both runs below 85%.

The [earlier hybrid system](#latest-audited-shared-inventory-results) passed 15 of 15 targets using more hand-designed checks. The [shared inspector](SHARED_LIVE.md) with the optional reviews passes all 15 in both runs while exploring how much the system can learn from healthy examples. It still uses human-designed rules to choose an inspection method. Both experiments used feedback from this benchmark during development.

## Can a healthy body predict the direction of its tip?

The [trace review](SHARED_TRACE.md) raised pushpin structural Dice to 84.03 / 84.15% with neural regression. Linear regression reached 84.11 / 84.24%. Both found at least one defective pixel on all 81 damaged photos and kept all 138 healthy photos clear. This stage alone fell short of the structural target. Fresh neural fits reproduced the counts on all 310 photos at both seeds.

## Which object was added?

The [insertion review](SHARED_INSERT.md) separated extra objects from normal pins. Pushpin structural Dice rose from 67.40 / 67.92% to 81.83 / 82.25%. Both runs changed only 18 damaged photos. Healthy and logical results stayed unchanged. The pushpin structural target remains open.

## Where should a moving part end?

The [tip localization experiment](SHARED_SITE_TIP.md) learned to mark bent and shortened tips relative to the body of each pin. Pushpin structural Dice rose from 62.04 / 62.01% to 67.40 / 67.92%. Mean Dice per damaged pushpin photo rose from 47.00 / 47.43% to 65.23 / 67.04%. All 138 healthy pushpin images stayed clear. The newer experimental inspector passes 11 of 15 pooled targets.

## Does turning patches the same way help?

The [aligned patch comparison](SHARED_POSE.md) recovered five missed screw bag defects in both runs. Structural Dice on bags rose from 49.95 / 53.42% to 57.64 / 56.69% with no changes to logical or healthy results. The experiment still passes 11 of 15 pooled targets. Thirty / 31 damaged bags remain complete misses.

## Can the inspector recognize an unfamiliar size?

The optional [scale experiment](SHARED_DENSITY.md) recovered one large screw bag anomaly in both runs. Screw bag structural Dice rose from 45.79 / 49.11% to 49.95 / 53.42%. The other 1,567 results stayed unchanged. The improvement depends on a single photograph. The experiment still passes 11 of 15 pooled targets.

## Can the inspector spot a new color or a hole in a bag?

The [color and enclosure review](SHARED_INTRUSION.md) raised screw bag structural Dice from 14.21 / 24.39% to 45.79 / 49.11%. Across all five products the experiment reached 11 of 15 pooled targets. The [earlier hybrid system](#latest-audited-shared-inventory-results) passed all 15 with more hand-designed checks.

## What if only part of an object is missing?

The optional [aligned cell review](SHARED_CELL_DETAIL.md) raised pushpin structural Dice from 16.76 / 14.59% to 62.04 / 62.01%. Both runs overlapped 50 of 81 damaged products, preserved all 91 logical results and left all 138 healthy photos clear. The structural target is still open.

## Can a visible link look missing?

The optional [part and grayscale review](SHARED_FACE.md) raised connector structural Dice from 18.27 / 15.01% to 78.83 / 77.77%. The inspector found some damage on 44 / 38 of 85 connectors and kept all 119 healthy connectors clear. Four structural targets remain below 85%.

## How much of a compartment changed?

The optional [material review](SHARED_TRANSFER.md) raised breakfast-box combined Dice to 80.61 / 80.35%. Both runs now clear all five logical and all five combined targets, plus structural Dice on bottles. The remaining four structural targets are still open. The new outlines improved accuracy on existing warnings and left 42 damaged boxes completely missed in each run.

## Is a weak candidate damaged or missing?

The optional [mobile damage review](MOVING_DAMAGE.md) reduced three whole-bag warnings to local outlines and raised screw-bag structural Dice to 14.21 / 24.39%. Physical hits rose to 26 / 24 of 82. One large defect explains most of the difference between runs.

## Can a shared appearance model recover missed damage?

The optional [local appearance study](SHARED_LOCAL_FLOW.md) recovered 37 / 32 more damaged photos at the cost of 4 / 7 more healthy alarms. Mean structural Dice rose to 27.88 / 26.96%. Replacing existing warnings hurt logical accuracy, so the review only fills empty predictions.

## What happens when two compartments contain mixed materials?

The [exchange and texture study](SHARED_BLEND.md) raised breakfast-box structural Dice from 52.86 / 52.17% to 64.12 / 62.68%. The inspector found some damage on 46 of 90 boxes in both runs. Across all five products the newer inspector passes 10 of 15 pooled targets. The [earlier hybrid system](#latest-audited-shared-inventory-results) passed all 15 with more hand-designed checks.

## Can the model narrow down a warning inside a compartment?

The [patch origin study](SHARED_ORIGIN.md) brought breakfast-box logical Dice to 81.33% and 80.19%. Both runs now pass the logical target on all five products and 10 of 15 targets overall. Breakfast-box combined Dice and four structural targets remain below goal. The new comparison reuses the four unchanged products from the direct evaluation below.

## How well does the experimental inspector work directly from photographs?

The [full five-product evaluation](SHARED_LIVE.md) refit the same selection procedure on each collection and tested 1,568 photographs at two seeds. Pooled logical Dice reached 83.96% and 84.12%. Both runs passed 9 of 15 product targets. Only juice bottles exceeded 85% structural Dice. This experimental inspector uses hand-designed selection criteria and is separate from the hybrid benchmark.

## What can the ends of a connection tell us?

The [span study](SHARED_SPAN.md) learned how component dimensions, connection color and attachment positions relate. Only connectors qualified. The experimental inspector reached 86.63% and 86.66% logical Dice with 80 of 108 logical defects touched in each run. Physical localization remained below 15%.

## Can a full compartment be missing a material?

The [presence study](SHARED_PRESENCE.md) learned separate regions and checked for missing color patterns. On breakfast boxes the experimental model overlapped 75 of 83 logical defects and flagged one healthy photo in each run. Its logical Dice reached 75.70% and 76.22%. The training objective did not consistently beat shuffled examples.

## How much belongs in each compartment?

The [repeated compartment study](SHARED_CELLS.md) learned from healthy pushpin cells and checked the dividers between them. The experimental model overlapped all 91 logical defects and kept 138 healthy photos clear at both seeds. Pushpin structural Dice remained below 12%. Only pushpins qualified for the new check.

## Can a network estimate how much of a product changed?

The [extent experiment](SHARED_EXTENT.md) learned from artificial changes to healthy photographs. The experimental review improved pooled logical Dice to 55.84% and 53.40% in two runs. It recovered one additional connector defect per run. Structural Dice declined in both runs.

## Does looking at neighboring patches help?

The [neighborhood study](SHARED_WINDOWS.md) improved experimental pooled logical Dice from 49.58% to 55.35% and from 50.01% to 51.77%. Bottles and breakfast boxes benefited. Connector outlines got worse and each run added eight false alarms. This remains separate from the hybrid benchmark.

## Can the system learn which pieces belong together?

The [moving object experiment](MOVING_ROLES.md) learned consistent counts from healthy bags. In two runs, the detector overlapped 89 and 92 of 137 logical defects, up from 52. Each run also flagged one healthy bag. The other four products did not qualify for this check.

## Can one region help predict another?

The [paired prediction study](SHARED_PAIRS.md) trained a common patch encoder on three products and used healthy reference images from each of the five. Under the same cross-entropy scoring procedure, predicting a region using its learned partner improved pooled logical Dice over position alone on all five products at both seeds. Overall logical Dice reached 22.33% and 23.77% in this standalone test. Screw bags and pushpins remained especially difficult. These scores are separate from the hybrid system.

## What can a single neural model learn on its own?

A [standalone test of shared neural weights](SHARED_TOTALS.md) found that regional changes cancel more consistently across healthy photographs when the model sees real combinations during training. That effect weakened when we withheld pushpins and connectors from neural training. Single-image checks reproduced both transfer runs across 622 target photos. With all five categories in training, the one-total model still left 385 or 411 of 561 logical defects completely unmarked. Learning that a quantity stays stable does not ensure that the model recognizes a wrong arrangement. The hybrid results below remain separate.

## Can we improve existing outlines after the earlier checks?

The [integrated edge experiment](BOUNDARY_CHAIN.md) refit the reviews on 1,568 archived starting masks and verified the earlier per-photo counts. Letting any of four neural networks add pixels while rejecting growth above 10% raised pooled structural Dice from 88.73% to 88.90% and mean structural Dice from 75.77% to 75.91%. Logical and combined pooled Dice reached 94.08% and 93.55%. All 15 targets passed. The same 14 physical defects remained missed. Pushpin structural Dice fell slightly to 85.10%. A learned alternative to the size limit did well on artificial examples and hurt the real average. This remains an optional retrospective result.

## What happens when we double-check outlines and empty predictions?

The [combined replay](CONTEXT_RESCUE.md) checks disputed edges and asks whether two detectors agree about a possible defect on an otherwise clear photo. This recovered one more damaged connector, 044. The replay starts from archived predictions and is separate from the single-photo outline experiments below.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 88.59% | 87.14% | 88.40% | 78.83% | 2/94 |
| Breakfast boxes | 92.81% | 89.52% | 92.00% | 69.32% | 5/90 |
| Screw bags | 96.13% | 85.26% | 95.91% | 75.95% | 4/82 |
| Pushpins | 94.43% | 85.18% | 94.28% | 80.66% | 0/81 |
| Splicing connectors | 95.86% | 89.61% | 95.52% | 74.37% | 3/85 |
| All photos | 94.05% | 88.73% | 93.52% | 75.77% | 14/432 |

All 15 pooled targets passed. The predicted area touched the marked defect on all 561 logical cases and 418 of 432 damaged products. All 575 healthy photos stayed clear. Even a single correct pixel counts as a touch. Dice measures how closely the full outlines agree. Pooling gives large defects more influence, which explains why a high pooled score can coexist with poor outlines on individual photos.

The hybrid inspector still uses hand-designed rules. We used feedback from these photos during development, so success on unfamiliar products needs a separate blind test.

## Can a learned outline reduce a large false warning?

On breakfast box 024 the detector marked much of a compartment around one extra fruit. A [neural review trained on artificial overlays](SPILL_OBJECT.md#which-method-worked-best) raised that photo's Dice from 45.77% to 87.52% and 85.67% in two groups of fits. Replacing just that mask in the recorded results raised five-product structural Dice from 88.70% to 89.65% and 89.64%. Both groups preserved all logical and healthy predictions. The earlier hand-designed circle detector performed better on this comparison and reached 89.89% structural Dice with two changed masks. These are optional replays on the same development photos. They leave the following direct evaluation unchanged.

## Did direct inspection reproduce the mixed surface result?

We [refitted the optional reviews on all five collections](SURFACE_JOINT.md) and ran them on all 1,568 archived starting masks. The direct results matched the earlier replay, including 417 of 432 damaged products with some correct localization and 75.55% mean structural Dice per damaged photo. Only breakfast boxes qualified for the surface vote. Across the five products, another 28 physical cases had some overlap but less than 50% Dice. The upstream masks remain fixed and the test photos informed development.

## Which missed defect did the latest review recover?

The [mixed surface vote](SURFACE_TRANSFER.md#five-product-replay) located the damage on breakfast box 066 while retaining 069. The network learned from healthy components altered with curved marks, shaded dents and textures borrowed from other healthy photos. A pixel had to be selected by at least two different training seeds. Two groups of four seeds each located both defects and left every healthy breakfast box clear.

Replaying this optional review in place of the earlier surface agreement reduced complete physical misses from 16 to **15 of 432** across all five products. Mean structural Dice per damaged breakfast box rose from 68.30% to 69.26%. Both groups gave 94.05% pooled logical Dice, 88.70% structural Dice and 93.51% combined Dice across all five products, with no alarms on the 575 healthy photos. The upstream results came from the same development benchmark. Only the breakfast-box review was refitted.

## What reproduced with a new training run?

We [refitted the inventory and outline inspector](JOINT_INSPECTOR.md#fresh-seed-7-evaluation) with seed 7 and evaluated all 1,568 photographs. All 15 pooled metrics improved over its starting predictions. Overall Dice rose from 92.28% to 93.47%, logical Dice reached 94.00% and structural Dice reached 88.69%. The same 19 physical defects had no correct overlap, and 146 changed outlines got worse. The review helped most on screw bags. This comparison uses fresh initial predictions and excludes the optional context and moving surface reviews below. It still uses the same development photographs.

## How much can the network learn without product-specific instructions?

A separate [normal-only network](MASKED_INVENTORY.md) learned to predict what belongs in a hidden region using the rest of each photograph. A second [encoder](MASKED_PARTITION.md) grouped locations by how their appearance varied across good products. Neither received product names or supplied part coordinates. The model still uses 16 equal-sized groups and 32 appearance types. These groups can include unrelated objects.

We [highlighted appearances present in excess](MASKED_EXCESS.md) and extended the warnings over connected evidence. Under that rule, [learned grouping](MASKED_ABLATION.md) improved combined Dice over squares from 24.76% to 30.61% at seed 42 and from 26.30% to 34.60% at seed 7. A direct split of uncompressed observations did better on individual photos. A [position comparison](MASKED_SPATIAL.md) recovered only part of the accuracy lost on pushpins.

The clearest remaining gap was logical inspection of screw bags. The standalone model scored zero logical Dice at both seeds. A [threshold sweep](MASKED_THRESHOLD.md) could not fix the problem without false alarms. Counting how many pixels resemble metal does not establish how many separate washers are present. This research branch remains separate from the much more accurate hybrid inspector.

## Recovering a missed mark on moving fruit

The [surface review](CURVED_CONSENSUS.md) gives an empty prediction a second chance. Two networks trained on artificially marked healthy components both highlighted the same damaged fruit on breakfast box 069. Keeping their combined outline scored 87.69% Dice on that photograph. The networks disagreed on a healthy box and the review left it clear.

| Seed 42 comparison | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Physical misses |
|---|---:|---:|---:|---:|---:|
| Breakfast boxes | 92.81% | 89.48% | 91.99% | 68.30% | 6/90 |
| All five products | 94.05% | 88.68% | 93.51% | 75.35% | 16/432 |

All other products retained the scores below. All 561 logical cases still had some correct overlap and all 575 healthy photographs remained clear. The result combines recorded counts from separate paths in the [optional inspector](surface_inspector.py). The surface networks used seeds 42 and 7. A new pair trained with seeds 13 and 29 failed to agree on the damage, so this recovery remains sensitive to initialization. We selected this approach after finding a successful earlier experiment on this same photograph.

The [local comparison](SURFACE_NEIGHBORS.md) found points on six missed defects but ranked normal features higher. In a separate [test of competing warnings](REGION_COMPARISON.md), summing neural evidence preserved six of eight threatened logical localizations. Two were still lost, so the existing size safeguard remains in place.

## What happens when two warnings point to different places?

The [latest comparison](JOINT_CONFLICT.md) recovered one damaged bottle by replacing a misplaced warning. The table uses seed 42 for both the starting inspector and the boundary network. Dice measures how closely the highlighted area matches the annotated defect. The first three scores pool pixels across photographs. The fourth gives each damaged photograph equal weight.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per photo | Physical defects missed entirely |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 88.59% | 87.13% | 88.40% | 78.80% | 2/94 |
| Breakfast boxes | 92.81% | 89.44% | 91.98% | 67.32% | 7/90 |
| Screw bags | 96.13% | 85.23% | 95.91% | 75.85% | 4/82 |
| Pushpins | 94.43% | 85.19% | 94.28% | 80.66% | 0/81 |
| Splicing connectors | 95.86% | 89.42% | 95.51% | 73.46% | 4/85 |
| **All products** | **94.05%** | **88.66%** | **93.51%** | **75.15%** | **17/432** |

All 561 logical warnings overlapped the real defect to some extent. All 575 healthy photographs stayed clear. Breakfast boxes had the most complete physical misses and the lowest average physical overlap per picture. They are the clearest next priority. The system still uses hand-designed checks and these photographs informed development. Performance on unseen products remains unknown.

## Inventory and outline predictions together

The [complete comparison](BOUNDARY_JOINT.md#screw-bags-and-the-complete-five-product-comparison) used verified seed 42 inspector masks. It applied the inventory review first, then a shared neural network that removes pixels near an outline when it has strong evidence they fall outside the defect. Each pair shows boundary training seeds 42 and 7. Both use the same starting masks.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottles | 88.59 / 88.66 | 86.96 / 87.06 | 88.38 / 88.46 |
| Breakfast boxes | 92.81 / 92.83 | 89.44 / 89.46 | 91.98 / 92.01 |
| Screw bags | 96.13 / 96.19 | 85.23 / 85.25 | 95.91 / 95.96 |
| Pushpins | 94.43 / 94.43 | 85.19 / 85.23 | 94.28 / 94.29 |
| Splicing connectors | 95.86 / 95.92 | 89.42 / 89.49 | 95.51 / 95.57 |
| **All products** | **94.05 / 94.10** | **88.63 / 88.67** | **93.51 / 93.55** |

Both comparisons improved all 15 pooled scores over the starting inspector. Large defects have more influence on these numbers. Mean structural Dice per damaged photo was 74.96% and 75.02%. The same 18 physical defects still received no overlap. The method retains engineered rules and was developed with feedback from these test photographs. These results establish a repeatable improvement on this benchmark. Generalization to unfamiliar products remains unproven.

## Combining missing positions with inventory checks

The [optional inspector](partial_inventory.py) uses one fitted layout for two questions. When some items are missing, it estimates which positions are empty and excludes visible items from the [area occupied in training](ROLE_SHORTAGE.md). When the expected number is present, it checks for conflicting identities. Products without a qualifying layout can use the [travel forecast](TRAVEL_FORECAST.md). The design still uses engineered rules to choose these checks.

The [count replay](partial_inventory_audit.py) checked that no photograph received two replacements. Of 57 logical warnings, 55 improved in each run. Screw bag 113 and breakfast box 062 worsened. The other 1,511 records retained their original counts, including every physical and healthy photograph.

| Seed | Logical Dice | Structural Dice | Combined Dice | Mean combined Dice per defective photo |
|---|---:|---:|---:|---:|
| 42 | 93.92% | 88.58% | 93.38% | 82.68% |
| 7 | 93.81% | 88.60% | 93.29% | 82.72% |

Both passed all 15 pooled targets. The historical footprint option was chosen after reviewing benchmark results. Restricting the estimate to the compartment instead gave 93.36% and 93.28% combined. These are retrospective comparisons of saved counts. No improvement in physical localization follows from these changes.

Use the [five directories](LIVE_INVENTORY.md) and [paired checkpoints](PAIRED_LIVE.md) for reproduction. The last command checks the combined review on all 275 breakfast box photos for each seed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m partial_inventory_audit role_territory_results.txt travel_forecast_results.txt role_shortage_results.txt
python -B -m unittest tests.test_partial_inventory tests.test_role_shortage tests.test_role_territory tests.test_inventory_review
for seed in 42 7; do
  python -B -m partial_inventory_live ".artifacts/five/live-both-$seed" "$seed" 1 "${roots[@]}"
done | cmp - partial_inventory_live_results.txt
```

### Fresh breakfast box inspections

Both [fresh runs](partial_inventory_live_results.txt) reproduced all nine changes in the combined inventory replay. On the 275 breakfast box photos, logical Dice rose from 92.00% to 92.79% at seed 42 and from 92.03% to 92.79% at seed 7. Eight logical outlines improved and one worsened in each run. All 266 other masks stayed identical. This verifies the combined inventory review on breakfast boxes. The five-product numbers above still describe a count replay.

## Combined inventory reviews

The [paired replay of both reviews](ROLE_TERRITORY.md#combined-replay) improved 50 logical outlines and worsened one in each run. Pooled combined Dice reached 93.33% and 93.24% at seeds 42 and 7. The new breakfast box review estimates the space occupied by items of an overrepresented type. The bag review estimates where an absent item might fit. Neither changed any healthy or physical mask in replay. The results below isolate earlier versions.

## Travel review on screw bags

The [relative position experiment](TRAVEL_SUPPORT.md#extending-the-observed-range-to-nearby-edges) estimates where parts can move from intact examples. On each replay it improved 47 of 48 broad screw-bag warnings. Bag 113 regressed. The overall logical, structural and combined scores respectively were 93.76%, 88.58% and 93.23% for seed 42 and 93.66%, 88.60% and 93.15% for seed 7. Both retained all 15 pooled targets. The physical misses remain unchanged. The optional review uses the earlier inspector's warning area and re-estimates the outline from the image. These comparisons use the existing development benchmark.

## Missing inventory experiment

The [optional occupancy review](VACANT_AREA.md) learns which parts are still present and removes them from broad missing-part warnings. The count replay raised screw-bag logical Dice from 92.85% to 95.58% at seed 42 and from 92.79% to 95.36% at seed 7. Pooled combined Dice across all five products reached 93.17% and 93.04%. All physical results stayed unchanged. The tables below retain the original integrated inspector for comparison.

## Integrated inspector across both training runs

The [second full evaluation](PAIRED_LIVE.md#full-five-product-comparison-at-seed-42) confirmed all 15 pooled targets. The two fits improved the same 24 logical outlines and worsened the same four relative to their own baselines. Both kept all 575 healthy photos clear and overlapped every logical defect. Physical damage remains the main weakness. The [shared patch classifier](PEAK_DISCRIMINATOR.md) recovered one defect at the expense of false alarms and is excluded here.

| Training seed | Logical Dice | Structural Dice | Combined Dice | Structural misses |
|---|---:|---:|---:|---:|
| 42 | 92.78% | 88.58% | 92.36% | 18/432 |
| 7 | 92.68% | 88.60% | 92.28% | 19/432 |

## Integrated inspector at seed 7

The [completed comparison](PAIRED_LIVE.md#full-five-product-comparison-at-seed-7) checks the learned material, divider and attachment changes together. The final column counts damaged photos where the inspector missed the marked area entirely.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per photo | Physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 87.83% | 86.84% | 87.70% | 77.64% | 3/94 |
| Breakfast box | 92.03% | 89.44% | 91.39% | 66.51% | 7/90 |
| Screw bag | 92.79% | 85.52% | 92.65% | 76.27% | 5/82 |
| Pushpins | 94.36% | 85.36% | 94.22% | 80.89% | 0/81 |
| Splicing connectors | 95.94% | 89.25% | 95.58% | 73.15% | 4/85 |
| **All products** | **92.68%** | **88.60%** | **92.28%** | **74.79%** | **19/432** |

All 15 pooled targets passed. The changes improved 24 logical outlines and worsened four. Physical outlines stayed unchanged. Large defects carry more weight in pooled Dice. The breakfast box scores show how this can hide trouble with individual defects. [Small patch experiments](TILE_EXPECTATION.md) have yet to resolve those misses. Training uses good examples, while development has used feedback from benchmark failures. Performance on unseen products remains open.

## Latest five-product replay
An [optional boundary review](MATERIAL_BOUNDARY_REVIEW.md) improved the isolated outline on breakfast box 080. The baseline table below excludes that experiment.

Each pair shows seed 42 first and seed 7 second. Dice measures how closely the highlighted area matches the annotated defect. A perfect outline scores 100%. Pooled Dice adds up pixels across photographs, so large defects have more influence.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Physical defects with zero overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.90 / 86.84 | 88.30 / 87.70 | 3 / 3 |
| Breakfast box | 91.54 / 91.57 | 89.40 / 89.44 | 91.00 / 91.05 | 7 / 7 |
| Screw bag | 92.85 / 92.79 | 85.19 / 85.52 | 92.70 / 92.65 | 4 / 5 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 0 / 0 |
| Splicing connectors | 95.57 / 95.66 | 89.38 / 89.25 | 95.24 / 95.32 | 4 / 4 |
| **All products** | **92.62 / 92.52** | **88.58 / 88.60** | **92.22 / 92.13** | **18 / 19** |

Both replays passed all 15 pooled targets. All 575 good photographs stayed clear and every one of the 561 logical cases had some overlap. Even a single correct pixel counts as overlap. On breakfast box logical image 080, the detector covered only 1,806 of 17,754 annotated pixels in both runs.

Giving each damaged photograph equal weight puts structural Dice at 74.92% and 74.79%. Breakfast boxes remain the hardest by that measure at 67.22% and 66.51%. The [surface coverage check](MARK_SUPPORT.md) reduced misplaced suggestions without changing final Dice.

These are retrospective results reconstructed from saved stage measurements through commit 540c6b4. Development used feedback from test errors. Fresh evaluation at seed 42 reproduced all three pixel counts on all 1,568 photographs. The [fresh paired evaluation at seed 7](PAIRED_LIVE.md#full-five-product-comparison-at-seed-7) also matched every baseline triple on all 1,568 photographs. The optional integrated inspector improved 24 logical outlines and worsened four. Matching counts do not guarantee identical pixel locations.

The separate [learned divider experiment](DIVIDER_PRESENCE.md#full-scene-measurements-on-pushpins) improved mean logical Dice on trays from 87.06% to 89.35% at seed 42 and from 87.41% to 89.65% at seed 7. A [paired material review](MATERIAL_PAIR.md#fresh-breakfast-box-measurements) raised pooled logical Dice on breakfast boxes to 92.00% and 92.03%. The five-product table excludes both experiments. The entries below describe earlier stages.

## Fresh five-product baseline at seed 42

The [fresh measurements](five_fresh_42.txt) contain a JSON report on the first line followed by one line per photograph. The columns are collection, split/image, annotated area, overlapping area and predicted area in pixels. For a pooled score, sum each area across the chosen anomaly split and healthy images. Divide twice the overlap by the sum of annotated and predicted areas. Use both anomaly splits together with healthy images for the combined result.

| Localization | Pooled Dice | Mean Dice per defective photo | Photos with overlap |
|---|---:|---:|---:|
| Logical | 92.62% | 87.50% | 561/561 |
| Structural | 88.58% | 74.92% | 414/432 |
| Combined | 92.22% | 82.03% | 975/993 |

All 15 per-product pooled targets passed. There were 17 empty predictions on damaged photographs and one prediction entirely outside the marked damage. No healthy image triggered an alert. The matching scores establish reproducibility on the development data. They do not measure performance on new products. These measurements exclude the optional material, separator and attachment experiments.

## How well did the inspector outline a typical defect?

Imagine a large spill and a tiny scratch. When we pool pixels, the spill can dominate the score. Here each defective photo gets one vote. The last column counts physical defects where the predicted outline touched the damage at least once. Even a very poor outline can pass that check.

| Product at seed 42 | Mean logical Dice | Mean structural Dice | Mean combined Dice | Physical defects touched |
|---|---:|---:|---:|---:|
| Juice bottle | 87.02% | 77.96% | 83.41% | 91/94 |
| Breakfast box | 88.54% | 67.22% | 77.45% | 83/90 |
| Screw bag | 88.13% | 75.80% | 83.52% | 78/82 |
| Pushpins | 87.06% | 80.65% | 84.04% | 81/81 |
| Splicing connectors | 86.87% | 73.41% | 80.94% | 81/85 |

All five products cleared 80% mean logical Dice. None cleared 85% mean structural Dice. Breakfast boxes had the most complete misses and the lowest average quality on physical damage. These per-photo checks supplement the pooled targets.

## Reconstructing damaged rims

The [edge reconstruction check](EDGE_AGREEMENT.md) recovered a missed chip and corrected a partial outline in both runs. Structural overlap on breakfast boxes reached 76 of 90. Mean structural Dice per damaged box rose from 62.08% / 61.84% to 63.66% / 63.43%. No other photograph changed.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 561/561 |
| Structural photos with any overlap | 403/432 | 402/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.42% | 88.44% |
| Pooled combined Dice | 91.82% | 91.41% |
| Mean structural Dice per damaged photo | 73.28% | 73.29% |
| Mean combined Dice per defective photo | 80.83% | 80.72% |

All 15 pooled thresholds passed in both replays. All 575 healthy photographs stayed clear. The edge networks were refit for both seeds. Earlier stages used archived counts. These measurements remain retrospective.

## Missing surface material

The [surface loss experiment](ITEM_PEEL.md) restored one missed breakfast box in run 7. Both runs now touch the annotated damage on 75 of 90 damaged boxes. Mean structural Dice per damaged box is 62.08% / 61.84% for runs 42 / 7. The earlier outline for photo 064 remained in place in run 42. Every other photo stayed unchanged.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 561/561 |
| Structural photos with any overlap | 402/432 | 401/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.38% | 88.41% |
| Pooled combined Dice | 91.82% | 91.41% |
| Mean structural Dice per damaged photo | 72.95% | 72.95% |
| Mean combined Dice per defective photo | 80.68% | 80.57% |

All 15 pooled targets still passed in both replays. All 575 healthy photos stayed clear. The two replays share the new networks and use archived results from previous stages. The test set informed development.

## Moving labels

The [moving label experiment](PANEL_DISPLACEMENT.md) lines up recurring panels before checking for damage. It recovered eight missed bottles in run 42 and seven in run 7. Both runs now cover 91 of 94 damaged bottles. Only bottles qualified for the extra check.

The first three scores pool pixels across photos. The last score gives each defective photo equal weight. Each pair shows run 42 followed by run 7. All scores are percentages.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean combined per photo |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.82 / 86.77 | 88.28 / 87.69 | 83.25 / 82.67 |
| Breakfast box | 89.56 / 89.64 | 89.22 / 89.24 | 89.48 / 89.54 | 72.98 / 72.86 |
| Screw bag | 92.83 / 91.67 | 85.19 / 85.52 | 92.68 / 91.55 | 83.52 / 82.67 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 84.04 / 84.34 |
| Splicing connectors | 95.55 / 95.65 | 88.87 / 88.72 | 95.19 / 95.28 | 78.25 / 78.83 |
| **All products** | **92.19 / 91.73** | **88.38 / 88.40** | **91.82 / 91.41** | **80.68 / 80.51** |

All 15 pooled thresholds passed in both replays. Both touched at least one correct pixel on all 561 logical cases and left all 575 healthy photos clear. Structural overlap reached 402 / 400 of 432. Mean structural Dice per damaged photo was 72.95% / 72.81%. Breakfast boxes accounted for 15 / 16 misses and connectors for eight in each run. Benchmark feedback informed the design, including a false alarm on a healthy tray. Earlier stages use archived counts.

## Checking whether a dent response is expected

The [context experiment](INDENT_CONTEXT.md) estimates how strongly healthy material would trigger the surface network. It keeps the three newly recovered breakfast boxes when the cutoff includes both training and validation scores and five-fold checks of the context model. The weakest recovery narrowly clears the cutoff. Changing the fold count can lose one or two recoveries. On 186 simulated dents, acceptance fell from 180 to 174. This remains an alternative to the earlier detector. The five-product results below are unchanged.

## Small pits on individual items

The [indentation exercise](ITEM_INDENT.md) recovered three damaged breakfast boxes in both replays. Box structural overlap rose to 75 / 74 of 90 and mean structural Dice per damaged box reached 62.08% / 61.13%. Only breakfast boxes qualified. The two replays share the same new pair of networks and reuse earlier counts.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 561/561 |
| Structural photos with any overlap | 394/432 | 393/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.27% | 88.29% |
| Pooled combined Dice | 91.81% | 91.40% |
| Mean logical Dice per logical photo | 86.64% | 86.44% |
| Mean structural Dice per damaged photo | 71.37% | 71.45% |
| Mean combined Dice per defective photo | 79.9973% | 79.9155% |

All 15 pooled thresholds passed in both replays. Mean combined Dice per defective photograph remains below 80% in both. All 575 healthy test photos stayed clear. The new inspector exceeded its validation threshold on three training photos, and removing the strongest validation example would flag one healthy test photo. The benchmark informed development. Overlap requires at least one correct pixel.

## Damage at the edges of recurring parts

The [local displacement experiment](PART_DISPLACEMENT.md) recovered nine damaged connectors in each run, taking structural coverage from 68 to 77 of 85. Mean structural Dice per damaged connector rose from 62.54% in both runs to 69.31% / 69.26%. Pooled structural Dice on connectors reached 88.87% / 88.72%. The other four products and all logical predictions stayed unchanged.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 561/561 |
| Structural photos with any overlap | 391/432 | 390/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.25% | 88.27% |
| Pooled combined Dice | 91.80% | 91.39% |
| Mean logical Dice per logical photo | 86.64% | 86.44% |
| Mean structural Dice per damaged photo | 70.96% | 71.04% |
| Mean combined Dice per defective photo | 79.82% | 79.74% |

Both replays kept all 575 healthy photos clear and passed all 15 pooled thresholds. Overlap requires at least one correct pixel. Earlier stages used archived counts. Benchmark feedback informed this experiment.

## Checking pairs of mobile parts

The [pair classifier](PAIR_COMPATIBILITY.md) recovered the remaining logical screw bag in run 7 with 84.23% Dice. Both runs now overlap all 561 logical defects, meaning at least one correct pixel on each photo. Only one prediction changed. All 15 pooled thresholds passed in both replays and all 575 healthy photos stayed clear. Earlier stages used archived counts. These results reflect development on this benchmark.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 561/561 |
| Structural photos with any overlap | 382/432 | 381/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.17% | 88.19% |
| Pooled combined Dice | 91.80% | 91.39% |
| Mean logical Dice per logical photo | 86.64% | 86.44% |
| Mean structural Dice per damaged photo | 69.63% | 69.71% |
| Mean combined Dice per defective photo | 79.24% | 79.16% |

## Following overlapping connections

The [learned material classifier](PATH_MATERIAL.md) recovered the last logical connector misses in both runs. Mean logical Dice on the 108 connector photos rose from 84.53% / 84.85% to 85.28% / 86.37%. Only connectors qualified. All 15 pooled thresholds passed in both replays, with zero alarms on 575 healthy photos. The remaining logical miss in run 7 is a screw bag. Structural predictions stayed unchanged.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical photos with any overlap | 561/561 | 560/561 |
| Structural photos with any overlap | 382/432 | 381/432 |
| Pooled logical Dice | 92.19% | 91.73% |
| Pooled structural Dice | 88.17% | 88.19% |
| Pooled combined Dice | 91.80% | 91.38% |
| Mean logical Dice per logical photo | 86.64% | 86.29% |
| Mean structural Dice per damaged photo | 69.63% | 69.71% |
| Mean combined Dice per defective photo | 79.24% | 79.08% |

These results use archived earlier predictions summarized as pixel counts. Benchmark failures influenced the design. Overlap means at least one correct pixel.

## Recognizing misplaced item crops

The [learned placement check](ITEM_ALIGNMENT.md) replaces the fixed central square in an experimental film inspector. Across 558 simulated overlays on 62 healthy photos, it accepted 514 of 517 detectable changes, up from 469. Mean simulated Dice rose from 77.49% to 85.28%. Both trained versions preserved the overlap and predicted area for every photo in both five-product replays. Only breakfast boxes qualified. The real-image results below are unchanged.

## Recognizing translucent changes on individual items

The [film experiment](ITEM_FILM.md) improved four breakfast-box outlines. Previously missed box 013 reached 90.52% Dice. Box 036 reached 86.87% from zero in one run and 25.35% in the other. Box structural overlap reached 72 / 71 of 90 and mean structural Dice per damaged box reached 60.11% / 59.15%. Pooled box structural Dice reached 89.19% / 89.21% and combined Dice reached 89.47% / 89.54%.

Both replays share the new film networks and use archived earlier counts. All other products and all logical results stayed unchanged. Both passed all 15 pooled thresholds with 575 healthy photos clear. The simulated film study also found that requiring a well-centered crop suppressed some true changes.

| Five products | Run 42 | Run 7 |
|---|---:|---:|
| Logical overlap | 560/561 | 558/561 |
| Structural overlap | 382/432 | 381/432 |
| Pooled logical Dice | 92.19% | 91.72% |
| Pooled structural Dice | 88.17% | 88.19% |
| Pooled combined Dice | 91.80% | 91.38% |
| Mean structural Dice per damaged photo | 69.63% | 69.71% |
| Mean combined Dice per defective photo | 79.16% | 78.91% |

## Checking individual items for small surface defects

The [item detail experiment](ITEM_DETAIL.md) located three more damaged breakfast boxes. Box structural overlap rose from 67 to 70 of 90. Mean Dice per damaged box increased from 55.46% / 54.81% to 57.01% / 56.33%. The two columns use the same pair of surface networks in opposite orders after the respective earlier runs. All 15 pooled thresholds passed, with no alarms on 575 healthy photos. The other four products were unchanged.

| Five products | Seed 42 first | Seed 7 first |
|---|---:|---:|
| Logical overlap | 560/561 | 558/561 |
| Structural overlap | 380/432 | 380/432 |
| Pooled logical Dice | 92.19% | 91.72% |
| Pooled structural Dice | 87.68% | 87.71% |
| Pooled combined Dice | 91.75% | 91.34% |
| Mean structural Dice per damaged photo | 68.99% | 69.13% |
| Mean combined Dice per defective photo | 78.88% | 78.66% |

## Learning when to expand an outline

The [outline selection experiment](MATERIAL_OUTLINE_CHOICE.md) replaces a fixed area cutoff in the local texture inspector. On 248 simulated edits it raised mean Dice from 50.44% to 54.68% / 54.48%. Keeping the rough outline every time scored 54.09%. Both learned selectors preserved the real-image counts below. Only two real images needed this choice, and inspection of one informed the training simulation.

## Recognizing unusual patches in mixed materials

The [local texture experiment](MATERIAL_PATCH.md) recovered two previously missed physical defects in breakfast boxes. Box structural overlap rose from 65 to 67 of 90. Box structural Dice reached 88.36% / 88.40% and combined Dice reached 89.28% / 89.34%. All other products and all logical results below stayed unchanged. Both earlier runs use the same new ensemble. All 15 pooled targets passed with 575 healthy photos clear.

| Five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Physical damage with overlap | 377/432 | 377/432 |
| Pooled logical Dice | 92.19% | 91.72% |
| Pooled structural Dice | 87.66% | 87.69% |
| Pooled combined Dice | 91.75% | 91.33% |
| Mean structural Dice per damaged photo | 68.66% | 68.81% |
| Mean combined Dice per defective photo | 78.74% | 78.52% |

## Learning when a mixture has too little of one material

The [single early mixture check](MIXTURE_DEPLETION.md#replacing-both-mixture-decisions-with-a-single-early-check) removes the fixed half-minimum cutoff and the second mixture pass in an alternative replay. It preserved every final overlap and predicted area below in both runs. Requiring agreement between two checks remains a design choice.

The [new mixture check](MIXTURE_DEPLETION.md) recovered the last two missed logical box defects in both runs. Each pair below gives seed 42 followed by seed 7. Dice measures how closely the highlighted area matches the annotated defect. Overlap counts a photo even if just one pixel matches.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical overlap | Damage overlap |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.24 / 86.25 | 88.21 / 87.63 | 142 / 142 of 142 | 83 / 84 of 94 |
| Breakfast box | 89.56 / 89.64 | 87.90 / 87.94 | 89.17 / 89.24 | 83 / 83 of 83 | 65 / 65 of 90 |
| Screw bag | 92.83 / 91.66 | 85.19 / 85.52 | 92.68 / 91.54 | 137 / 136 of 137 | 78 / 77 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 91 / 91 of 91 | 81 / 81 of 81 |
| Splicing connectors | 95.55 / 95.64 | 88.10 / 87.93 | 95.16 / 95.24 | 107 / 106 of 108 | 68 / 68 of 85 |
| All five | 92.19 / 91.72 | 87.37 / 87.40 | 91.72 / 91.31 | 560 / 558 of 561 | 375 / 375 of 432 |

Both replays passed all 15 pooled targets and left all 575 healthy photos clear. Large defects carry more weight in these scores. Giving each defective photo equal weight yields 86.49% / 85.99% logical, 68.29% / 68.44% structural and 78.57% / 78.36% combined Dice. Boxes and connectors account for 42 of 57 complete damage misses in each run. Earlier stages use saved counts. These are development results from a hybrid system with manually designed checks and benchmark feedback.

## Selecting the extra check from healthy validation photos

The [outline validation experiment](OUTLINE_UTILITY.md) replaces the requirement for competing surfaces with a test of whether color improves simulated defect outlines. Across 39,040 edits, only breakfast boxes showed a positive average change. Both halves of the simulation seeds selected the same region. A fresh fit reproduced the previous selected records exactly. All five product scores below are unchanged, with all 15 pooled thresholds passing and zero healthy alarms. Leaving out simulated patch transfers caused two healthy alarms. The choice of edits remains an important limitation.

## Inspecting the second material region

The [additional texture check](REMAINING_REGIONS.md) examines regions that lost the earlier surface comparison. It learns a separate texture model and color distribution for each. Only breakfast boxes qualified. The detector found a thin strand and an unexpected food piece in the cereal region. One run had already partially located the strand. Both runs now locate 65 of 90 damaged boxes. All nine changed box outlines improved in both runs.

| Standalone pipeline with the additional region | Seed 42 | Seed 7 |
|---|---:|---:|
| Mean structural Dice per damaged box | 53.68% | 53.03% |
| Pooled box structural Dice | 87.90% | 87.94% |
| Damaged products with overlap | 375/432 | 375/432 |
| Mean structural Dice per damaged product | 68.29% | 68.44% |
| Mean combined Dice per defective product | 78.41% | 78.19% |
| Pooled logical Dice | 92.06% | 91.59% |
| Pooled structural Dice | 87.37% | 87.40% |
| Pooled combined Dice | 91.60% | 91.19% |
| Healthy alarms | 0/575 | 0/575 |

All 15 pooled thresholds passed in both replays. The new stage shares models between runs. Its area protection and restriction to competing surfaces were chosen after inspecting benchmark outcomes. Extending it to single regions raised five healthy alarms. Earlier stages used archived counts.

## Moving pixels to improve rough outlines

A [shared outline network](ROUGH_REFINEMENT.md) learned from artificial damage on healthy images. When its training excluded breakfast boxes, it improved three of the four real box warnings from the learned depth stage. Mean Dice on those four rose from 59.38% / 59.13% to 61.35% / 61.60%. Only the refiner excluded this category. The earlier detector still used healthy boxes. The shared model trained on all five products also improved those four on average, with smaller gains.

| Standalone pipeline with transferred outlines | Seed 42 | Seed 7 |
|---|---:|---:|
| Mean structural Dice per damaged box | 50.09% | 50.08% |
| Pooled box structural Dice | 87.61% | 87.65% |
| Mean structural Dice per damaged product | 67.54% | 67.82% |
| Mean combined Dice per defective product | 78.08% | 77.92% |
| Pooled logical Dice | 92.06% | 91.59% |
| Pooled structural Dice | 87.19% | 87.22% |
| Pooled combined Dice | 91.59% | 91.17% |

All 15 pooled thresholds passed in both replays. The count of damaged products with overlap stayed at 373 / 374 of 432. All 575 healthy products remained clear. The four real examples share refinement networks across both runs. Earlier stages used archived counts. A separate simulation on 640 patches showed no clear improvement on splicing connectors.

## Learning the search area from healthy colors

The [learned interior experiment](REGION_DEPTH.md) replaces the saturation check and fixed margin in the previous experiment. Only breakfast boxes qualified. The new method located damage on one additional box in each run, with slightly lower Dice for the three previous recoveries. Pooled structural Dice on boxes fell by about 0.01 percentage points in each run. All 15 pooled thresholds still passed. Logical predictions and the four other products were unchanged.

| Standalone result | Seed 42 | Seed 7 |
|---|---:|---:|
| Damaged boxes with overlap | 63/90 | 64/90 |
| Mean structural Dice per damaged box | 50.00% | 49.97% |
| Pooled box structural Dice | 87.60% | 87.64% |
| Damaged products with overlap | 373/432 | 374/432 |
| Mean structural Dice per damaged product | 67.53% | 67.80% |
| Mean combined Dice per defective product | 78.07% | 77.91% |
| Pooled logical Dice | 92.06% | 91.59% |
| Pooled structural Dice | 87.19% | 87.22% |
| Pooled combined Dice | 91.59% | 91.17% |
| Healthy alarms | 0/575 | 0/575 |

These results use archived earlier counts and test-informed design choices. The two region classifiers share the same pair of density models.

## Finding small defects inside a learned region

The [interior texture check](INTERIOR_FLOW.md) located damage in three more breakfast boxes in both runs. It learns normal color and texture together and avoids treating the edge of a cropped photograph as the middle of a fruit. Only breakfast boxes qualified. The two runs share this check and use earlier saved counts. All 15 pooled thresholds still pass. Logical results and the other four products are unchanged.

| Standalone result | Seed 42 | Seed 7 |
|---|---:|---:|
| Damaged boxes with overlap | 62/90 | 63/90 |
| Mean structural Dice per damaged box | 49.46% | 49.45% |
| Pooled box structural Dice | 87.61% | 87.65% |
| Pooled box combined Dice | 88.59% | 88.66% |
| Damaged products with overlap | 372/432 | 373/432 |
| Mean structural Dice per damaged product | 67.41% | 67.69% |
| Mean combined Dice per defective product | 78.02% | 77.86% |
| Pooled logical Dice | 92.06% | 91.59% |
| Pooled structural Dice | 87.19% | 87.22% |
| Pooled combined Dice | 91.59% | 91.17% |
| Healthy alarms | 0/575 | 0/575 |

The remaining 28 / 27 missed damaged boxes are still the largest source of physical misses. The search rules reflect benchmark feedback.

## Learning when a repeating pattern ends early

The [thread pattern check](POSE_PERIOD.md) recovered two logical screw bags in each run. A neighboring part can make a short screw look longer. The new network learned from artificially shortened patterns in healthy photos. Only screw bags qualified. All 15 pooled targets passed in both runs. Pairs show seeds 42 and 7 in the standalone experiment.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical photos with overlap | Damaged photos with overlap |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.24 / 86.25 | 88.21 / 87.63 | 142 / 142 of 142 | 83 / 84 of 94 |
| Breakfast box | 88.90 / 88.98 | 87.56 / 87.60 | 88.58 / 88.65 | 81 / 81 of 83 | 59 / 60 of 90 |
| Screw bag | 92.83 / 91.66 | 85.19 / 85.52 | 92.68 / 91.54 | 137 / 136 of 137 | 78 / 77 of 82 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 91 / 91 of 91 | 81 / 81 of 81 |
| Splicing connectors | 95.55 / 95.64 | 88.10 / 87.93 | 95.16 / 95.24 | 107 / 106 of 108 | 68 / 68 of 85 |
| **All five** | **92.06 / 91.59** | **87.16 / 87.19** | **91.58 / 91.17** | **558 / 556 of 561** | **369 / 370 of 432** |

Neither run flagged any of the 575 healthy products. Even one correctly highlighted pixel counts as overlap. Giving every defective photo equal weight yields 86.19 / 85.69% logical, 66.98 / 67.25% structural and 77.83 / 77.67% combined Dice. Breakfast boxes had the most physical misses and averaged 47.37 / 47.35% structural Dice per damaged photo. The separate [shared inventory experiment](#latest-audited-shared-inventory-results) missed fewer damaged products with more healthy alarms. Both approaches use engineered checks and benchmark feedback.

## Earlier check for two short parts

The [pair experiment](POSE_PAIR.md) found two bags where a nearby object made a short screw look long. A third recovery at seed 42 overlapped only part of the damage. The network that identifies the starting end improved the outline on bag 036 from 47.39 / 42.00% Dice to 89.30 / 83.34%. Only screw bags met the discovery requirements.

| Five-product result after the pair check | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical bags with some overlap | 135/137 | 134/137 |
| Logical photos with some overlap | 556/561 | 554/561 |
| Mean logical Dice per photo | 85.65% | 85.24% |
| Pooled logical Dice | 91.73% | 91.27% |
| Pooled structural Dice | 87.16% | 87.19% |
| Pooled combined Dice | 91.29% | 90.88% |

Both models vote on the same alarms. All 15 pooled thresholds passed, with no change in structural predictions and no alarms on 575 healthy products. The check still relies on an engineered test for a continuous bright strip. The result uses previous saved counts and benchmark feedback. A new fit reproduced the pair archive exactly.

We then [replaced the bright-strip decision with a learned score](POSE_TRACE.md). The network learned from provisional short and long examples. When the sampled intensities were inverted and the network was retrained, it kept the same joint decisions. The full pipeline retained the pixel counts above. Used alone, this optional neural check located 33 logical bags compared with 37 for the brightness rule. Earlier stages already covered the four differences. The contrast experiment held the original component positions fixed.

## Missing-part experiment

The [new count check](POSE_SHORTFALL.md) learned how many separate elongated parts the pose networks can reliably find in healthy examples. Both models found only one in screw bag 085. The new stage used the area where those parts usually move to outline the missing part’s possible location. It also recovered 081 in the run that previously missed it. Both versions now locate 132 of 137 logical bags. Only screw bags qualified for this check.

| Five-product result after both optional surface checks and the count check | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 91.72% | 91.26% |
| Pooled structural Dice | 87.16% | 87.19% |
| Pooled combined Dice | 91.28% | 90.87% |
| Mean logical Dice per defective photo | 85.27% | 84.93% |
| Mean structural Dice per damaged photo | 66.98% | 67.25% |
| Logical photos with some correct overlap | 553/561 | 552/561 |
| Damaged photos with some correct overlap | 369/432 | 370/432 |
| Healthy alarms | 0/575 | 0/575 |

All 15 pooled thresholds passed. The two pose models share the alarm decision. A fresh fit reproduced the pose archive byte for byte. Earlier stages used saved pixel counts. The following tables retain the earlier baseline for comparison. Development used benchmark feedback and several geometric rules remain engineered.

## Standalone experiment with learned components and engineered checks

**Both training runs cleared all 15 pooled targets** in the [surface edge experiment](SHARED_COMPLETION.md#learning-how-edges-change-around-local-damage). Each product exceeded 80% logical Dice, 85% structural Dice and 80% combined Dice. Pairs show primary seeds 42 and 7, with partners 13 and 91 for earlier local color and surface checks. The evaluation uses saved pixel counts from earlier stages and new measurements for the latest changes.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean structural Dice per damaged photo (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 88.50 / 87.83 | 86.25 / 86.26 | 88.21 / 87.63 | 69.69 / 70.40 |
| Breakfast box | 88.90 / 88.98 | 87.38 / 87.44 | 88.54 / 88.61 | 45.56 / 45.64 |
| Screw bag | 90.95 / 88.95 | 85.19 / 85.52 | 90.84 / 88.88 | 75.80 / 76.27 |
| Pushpins | 94.16 / 94.23 | 85.16 / 85.36 | 94.02 / 94.09 | 80.65 / 80.89 |
| Splicing connectors | 95.55 / 95.64 | 88.10 / 87.93 | 95.16 / 95.24 | 62.54 / 62.54 |
| **All five** | **91.42 / 90.67** | **87.06 / 87.10** | **91.00 / 90.33** | **66.47 / 66.78** |

The breakfast box surface check learns which regions change together across normal photographs. It [ranks the resulting regions](SHARED_COMPLETION.md#learning-which-surface-to-inspect) by how well a classifier recognizes artificial damage in healthy examples. It found two regions in breakfast boxes, even when the photos were converted to grayscale. Only breakfast boxes offered competing regions. Replacing the earlier color and area rules in this check improved outlines slightly without locating additional damaged boxes. Earlier stages still use engineered rules.

A cut can have nearly the same color as the healthy surface. We taught two networks to recognize simulated damage from changes in the direction of edges and the colors around them. Applied only to empty predictions, these checks found three / five additional damaged boxes. Both runs recovered a tray defect, an unexpected piece beside the fruit and a cut on the fruit. The 5% safety margin on the broader check was chosen after seeing a false alarm on a healthy test box.

**Mean logical Dice now exceeds 80% for every product at both seeds.** Here each defective photo carries equal weight. A photo counts as located if the prediction overlaps even one defective pixel, so the last column measures coverage alone.

| Product | Mean logical Dice per photo (%) | Logical photos located |
|---|---:|---:|
| Juice bottle | 87.02 / 86.29 | 142 / 142 of 142 |
| Breakfast box | 82.77 / 83.56 | 81 / 81 of 83 |
| Screw bag | 83.68 / 81.44 | 131 / 130 of 137 |
| Pushpins | 87.06 / 87.41 | 91 / 91 of 91 |
| Splicing connectors | 84.53 / 84.85 | 107 / 106 of 108 |
| **All five** | **85.10 / 84.61** | **552 / 550 of 561** |

A pale object might look normal on the tray but unusual in the cereal. The [patch experiment](SHARED_COMPLETION.md#remembering-where-colors-occur) learned which colors appeared near each position in healthy photos. It found some of the damage in ten more breakfast boxes, two more juice bottles and three more connectors. The same check made an incorrect prediction on one defective screw bag.

The next network learned how much surface detail to expect given color and position. It highlighted part of the damage in two more breakfast boxes at seed 42 and one at seed 7. The stricter cutoff kept all healthy products clear but discarded some true detections.

A screw bag can have the correct number of screws but two of the same length. After learning which lengths normally appear together, the detector highlighted the extra or missing sections in 21 / 17 more bags. Mean logical Dice per defective bag rose from 43.28 / 43.50% to 54.06 / 52.36%.

When a screw was shorter than either normal length, the detector used the other screw to estimate the missing section. This recovered another 18 logical bags per seed and raised mean logical Dice per bag to 65.35 / 63.55%. The other four products had no qualifying pair of freely rotating lengths.

We then replaced the duplicate-size rule with a network trained to predict a hidden length from the remaining pieces. It increased mean logical Dice per bag to 67.87 / 66.72% and localized 117 / 118 of 137 logical bags. Keeping the old rule alongside the network reached 120 / 120. The table follows the replacement to track how far learned decisions can take us. The shortened-part check at that stage still assumed two sizes.

A second inventory network learns to predict how many pieces of each length are missing when several pieces are hidden. Using the usual locations of complete parts helped it ignore marks on the packaging. Both seeds recovered two more logical bags, raising mean logical Dice per bag to 69.65 / 68.50%. The new check still needs at least two recurring length classes. Only screw bags qualified.

We measured fine texture in the original photos before shrinking them. This located four more damaged breakfast boxes and one more box with a logical problem. Measuring the same detail after shrinking recovered three of those four damaged boxes. Preserving resolution helped on one additional case.

We taught two classifiers to tell whether a small patch fits its surroundings by changing the center color in copies of healthy examples. When both models were confident, the detector located parts of four more logical connector defects in each run. It also found physical damage in one / two more breakfast boxes and zero / one more connector.

A classifier learns which row a wire enters. From normal examples it learns which rows usually connect. On connector 084 the previous detector located only a small patch. Following both possible corrected connections raised coverage to 27,921 of 29,543 annotated pixels. Mean logical Dice per connector rose to 80.16 / 80.25%. A second network then learned how far wires usually bend in each direction depending on the occupied row. This raised the mean to 80.55 / 80.64% and improved the five two-row cases that had lost accuracy. Three still scored below the original detector.

The detector learned how much of a textured area is normally covered. Four breakfast boxes contained both expected ingredients but left unusually large parts of the tray exposed. Locating those gaps raised mean logical Dice per box from 71.76 / 71.82% to 75.91 / 75.96%.

Five more boxes looked full but contained too much of one ingredient. Learning how far the boundary between ingredients normally moves raised mean logical Dice per breakfast box to 81.19 / 81.24%. At that stage the detector overlapped 78 of 83 logical box defects.

A touching washer can make a short screw look longer. We trained a classifier on aligned pictures of normal parts to check the length estimated from the outline. It found seven / five previously missed bags. One earlier prediction became less precise in the second run. Mean logical Dice per bag rose to **73.23 / 71.48%**.

In three other bags a screw and a washer together looked as long as a normal screw. The first solution checked for a break in the bright strip where a long screw should continue. Both runs recovered all three. Mean logical Dice per bag rose to **75.03 / 73.28%**.

We replaced that brightness check by teaching a network to recognize a short part even when another object touches it. For practice, we pasted small shapes from good photos next to short parts. This recovered the same three bags at both seeds with no change in final pixel counts. Without those practice examples the classifier missed some of the three bags and raised two or three false alarms. Only screw bags qualified for this check.

Some predictions highlighted the wrong end of a screw. We aligned each part to normal examples and trained a classifier to compare its two ends. Mean logical Dice per bag rose to **79.23 / 77.22%**. The number of bags located stayed the same.

When a bag contains two long screws and one short one, either long screw could be the extra one. The detector now searches at different angles and learns which candidates look like complete parts. Highlighting both matching screws improved all 12 bags affected, including two earlier complete misses. We restricted the change to predictions roughly the size of one part after seeing two regressions in the second run.

We added artificial dents to healthy images by shading one edge and brightening the other. When two networks flagged the same photo, we kept the first outline. Otherwise we tried a model trained with ordinary color and material changes. This found damage in eight / six more breakfast boxes. On one box both networks raised an alarm but the chosen outline missed the damage.

We now average the two networks’ scores at each pixel before deciding where to draw the outline. In the second run that raised Dice on damaged box 044 from zero to 91.21%. The change also made the outline on logical box 045 less accurate in that run.

The detector found a patch of strong, recurring detail in healthy bottle photos. It lined up the printed text and learned what each part normally looks like. A network trained on artificial erasures checked for damage. This recovered 12 / 13 more damaged bottles, including all six examples with erased print.

On connectors, a straight line between the two ends of a wire can cross the background when the wire bends. We traced the visible curve, filled short gaps and trained a network on small artificial changes along healthy wires. This located damage in 22 / 18 more photos and found seven more logical cases in both runs.

We then used the old tracker to mark wire centers in healthy training photos. A network learned to predict the center even when part of the wire moved unexpectedly. At inspection time it replaces the previous centerline rules. Both runs now locate some damage in 67 of 85 connectors. Mean logical Dice per connector fell by 0.30 / 0.35 percentage points, including one lost logical case in the second run.

We replaced the old training labels too. Colors shared by most photos tend to belong to the background. A color that appears more often in one photo can reveal its wire. We used those estimates to train both networks again. They still located 67 damaged connectors in each run, while mean logical Dice per connector fell by 0.19 / 0.14 percentage points. At this stage, fixed color rules still found the two ends.

We trained a small network to recognize both ends from brightness and texture. It found the same boundaries after we removed color from all 60 healthy validation photos. The new surface check reached 68 of 85 damaged connectors in each run, up from 67. It recovered 54 of 228 annotated pixels in the additional case. Mean logical Dice per connector fell by 0.054 / 0.002 percentage points. Earlier checks still depend on engineered geometry.

The [experimental connection check](SHARED_COMPLETION.md#learning-which-openings-a-wire-connects) also used learned boundaries to decide which openings a wire connects. Allowing for tilt removed two disagreements in normal training photos. Checking for a second wire prevented one incorrect replacement. The new version located the same cases but reduced mean logical Dice per connector by 0.22 / 0.24 percentage points. The tables retain the earlier results.

The [follow-up experiment](SHARED_COMPLETION.md#learning-the-visible-span-and-usual-bend-of-a-connection) learned where the wire becomes visible and how it usually bends. That reduced the remaining gap to the baseline to 0.08 / 0.05 percentage points in mean logical Dice per connector. The corrections improved 16 / 17 outlines and made eight less accurate in each run.

Pooled Dice gives large defects more influence. Across the five products, predictions touched 366 / 367 of 432 physical defects and 552 / 550 of 561 logical cases. Neither run flagged a healthy photo with the selected cutoff. The runs missed 33 / 32 of 90 damaged breakfast boxes. For screw bags, 6 / 7 logical cases out of 137 had no overlap.

We also tested [one surface classifier shared across all five products](SHARED_SURFACE_TRANSFER.md). It recognized simulated edits more reliably than real defects. Requiring agreement from both training runs located part of 26 damaged products, all already covered by the baseline. Its search region excluded most pushpin damage. Learning from occasional changes increased the fraction of damaged pushpin pixels inside the same search area from 7.89% to 39.67%.

In the [follow-up localization test](SHARED_SURFACE_TRANSFER.md#do-different-search-regions-improve-localization), the same-area change helped the shared classifier locate damage on 12 / 8 pushpin trays, up from zero. The earlier detector had already located those defects. Expanding the search and adjusting for normal responses recovered one additional damaged bottle with no new healthy alarms. This optional check increased mean structural Dice across the five products to 66.60 / 66.90% and slightly lowered pooled structural Dice to 87.055 / 87.093%. The table retains the previous baseline.

The [shared network’s internal features](SHARED_SURFACE_TRANSFER.md#what-does-the-network-know-before-its-final-decision) helped find two more damaged breakfast boxes. The new check learns which combinations of features are usual in each part of a healthy image. Mean structural Dice on breakfast boxes rose from 45.56 / 45.64% to 47.37 / 47.35%. Combining this check with the optional bottle recovery located part of 369 / 370 of 432 damaged products. Across all five products mean structural Dice reached 66.98 / 67.25% and pooled structural Dice reached 87.16 / 87.19%. No healthy photos triggered alarms and all 15 pooled targets passed. The two networks share the alarm decision and draw separate outlines. We selected the margin and agreement rule after reviewing benchmark errors.

We also tested [setting the shared check’s limits from healthy photos](HEALTHY_SURFACE_LIMITS.md). Replacing its fixed 25% allowance with a broad response maximum and a measure of normal variation kept the two breakfast box recoveries. Used alone, this check located part of 94 defective products instead of 91. Earlier stages already located those three extra cases. The full sequence had identical per-photo pixel counts under both rules. This optional rule still uses engineered choices selected after reviewing benchmark results.

The narrowest pass was 85.1625% structural Dice on pushpins. The team used test errors to guide development. An independent evaluation is still needed. The standalone experiment includes hand-designed geometry and thresholds, and the longer-term goal of learning these decisions from normal images remains open.

## Latest completed hybrid evaluation

The [item context run](SITE_ITEM_CONTEXT.md#complete-five-product-verification) passed all 15 pooled targets at both seeds. Logical Dice was 91.609 / 91.535%, structural Dice was 87.539 / 86.706% and combined Dice was 91.203 / 91.049%. Both runs overlapped all logical cases with no healthy alarms. The detector missed 62 / 63 damaged products. Mean combined Dice per defective photo was 76.960 / 76.756%. These are retrospective hybrid results. The standalone neural experiments below remain separate.

## Latest audited shared inventory results

The [learned connector margins](SITE_LINK_EDIT.md#fresh-verification-in-the-shared-inventory-pipeline) and [selected breakfast box outlines](SITE_CUT_EXTENT.md) are optional. The table uses both. Pairs show seeds 42 and 7.

| Product | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice | Mean combined Dice per defective photo |
|---|---:|---:|---:|---:|
| Juice bottle | 86.91 / 87.06% | 85.84 / 86.09% | 86.79 / 86.96% | 81.28 / 80.99% |
| Breakfast box | 87.47 / 86.47% | 89.68 / 88.84% | 87.98 / 87.02% | 74.31 / 72.97% |
| Screw bag | 94.13 / 94.24% | 86.02 / 86.37% | 93.98 / 94.09% | 80.96 / 80.84% |
| Pushpins | 91.40 / 91.62% | 85.75 / 86.10% | 91.31 / 91.54% | 82.27 / 83.03% |
| Splicing connectors | 95.44 / 95.38% | 88.38 / 87.95% | 95.07 / 94.99% | 82.10 / 81.50% |
| **All five** | **91.66 / 91.54%** | **88.44 / 87.96%** | **91.35 / 91.20%** | **80.3255 / 80.0125%** |

All 15 pooled targets passed at both seeds. The detector overlapped all 561 logical cases and missed 16 of 432 damaged products in each run. It flagged 8 and 9 of 575 healthy products. Mean structural Dice remains 74.03% and 73.69%. The second mean combined score is barely above 80%. These are retrospective hybrid results on a familiar benchmark. The following experiments separately test what can be learned with fewer hand-designed rules.

## Latest experimental results with learned layouts

The [learned outline](#learning-the-edge-of-a-dark-mark) changed two breakfast box predictions. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 87.841 / 88.276 | 87.979 / 88.402 | 87.886 / 88.340 |
| Screw bag | 95.319 / 94.208 | 85.360 / 85.125 | 95.113 / 94.023 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.815 / 85.956 | 94.971 / 94.919 |
| **All five pooled** | **92.335 / 92.084** | **87.419 / 87.585** | **91.849 / 91.648** |

**15 of 15 pooled product targets passed at both seeds.** Screw bag structural Dice clears 85% by only 0.125 percentage points in the second run. Predictions overlapped 402 / 404 of 432 damaged products and all 561 logical cases in both runs. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 78.389 / 78.331%. These are retrospective results with engineering choices informed by test failures.

## Learning the edge of a dark mark

The brightness rule marked only 417 of 1,322 annotated pixels in two newly detected photos. The final column of `--item-rings` now uses a second [network](normal_parts/site_item_rings.py). Training darkens random healthy locations with a soft transition at a known radius. Along each of 24 directions the network predicts which samples lie inside the change. It compares each color with the center relative to average brightness along the ray. Interpolation returns a pixel mask.

Run `python -m normal_parts.site_ring_validation .artifacts/cross/breakfast_box` for the [controlled test](normal_parts/site_ring_validation.py). Each shape uses the same 186 healthy validation crops, separate from 351 training crops. The simulated candidate center is supplied with a random offset. These are outline scores conditional on a supplied candidate. The experiment does not measure detection.

| Mean Dice (%) | Brightness rule | Learned seed 42 | Learned seed 7 |
|---|---:|---:|---:|
| Synthetic round marks | 82.69 | 91.48 | 91.40 |
| Synthetic elongated marks, 2 to 1 axes | 79.43 | 88.10 | 87.92 |

On real photos, the first outline recovered 565 / 496 of 772 pixels, up from 310, with 10 / 1 extra pixels. The second fell from 107 to 96 / 93 of 550 and still missed a separate mark on the same item. Mean structural Dice across 90 damaged boxes rose from 54.226 / 53.619% to 54.489 / 53.811%. Repeating both fits on cached crops reproduced the counts. Detection and healthy alarms were unchanged. Only two real photos changed and development used benchmark feedback. The candidate search and radial sampling remain engineered.

## Small dark marks on repeated items

Breakfast boxes accounted for 20 of the 32 missed damaged products at seed 42. A natural stem can be as dark as damage. The [radial classifier](normal_parts/site_item_rings.py) compares color, variation and changes around concentric rings. A neural network learns from strong natural contrasts on healthy items and simulated dark spots at random sites. Only scores above the maximum on training and validation candidates can add a warning. A connected outline uses the contrast between the center and its surroundings.

Use `--item-rings` in place of `--material-boundary`. The latter now uses [learned material compatibility](SITE_MATERIAL_CUT.md). Only empty predictions are eligible. Pairs show seeds 42 / 7.

| Breakfast box | Previous | Contrast alone | Learned ring features |
|---|---:|---:|---:|
| Damaged photos with overlap out of 90 | 70 / 70 | 70 / 70 | 72 / 72 |
| Mean structural Dice (%) | 53.227 / 52.621 | 53.227 / 52.621 | 54.226 / 53.619 |
| Pooled structural Dice (%) | 87.953 / 88.379 | 87.953 / 88.379 | 87.969 / 88.395 |

Refitting on cached crops reproduced the counts. The two outlines covered 310 of 772 and 107 of 550 annotated pixels, with no pixels outside either defect. Mean structural Dice across five products rose from 69.128 / 69.364% to 69.336 / 69.572%.

Discovery also returned 18-pixel items on bottles. Upsampling them to 96 pixels produced 2 / 4 additional healthy alarms. The final review skips items smaller than the crop to avoid scoring interpolated texture. Three other products had no eligible layout. This restriction was introduced after observing the failures. The result is retrospective and the candidate scales and outline rules remain manually designed.

## How far did the material move?

Six partial replacements triggered whole-region warnings. The earlier boundary review protected these warnings because a material can disappear entirely. The [new review](normal_parts/site_material_cut.py) checks whether both materials still have enough area and classifier support. It estimates the best dividing line from neural patch probabilities along the axis separating the learned regions. It marks only the strip beyond the range of cuts seen in healthy training and validation photos.

Use `--material-boundary` in place of `--support-flow`. Results below use seeds 42 / 7.

| Breakfast box logical Dice (%) | Previous | Distance from median | Beyond healthy range |
|---|---:|---:|---:|
| Pooled | 85.854 / 86.263 | 87.427 / 87.858 | 87.841 / 88.276 |
| Mean per defective photo | 81.874 / 82.393 | 83.790 / 84.329 | 84.982 / 85.514 |

At seed 42 the six outlines reduced extra pixels from 248,166 to 15,822 but missed 10,602 true pixels instead of 146. No other predictions changed. Refitting on cached descriptors reproduced the counts across 275 photos at both seeds. Transposing the probability grids and regions preserved counts after reversal. This checks axis handling only. Three products lacked paired regions and screw bag regions lacked usable cores. The replay reused their earlier counts. Matching the prior by area can confuse equal-sized regions. The eligibility rules and straight boundary assumption remain engineered.

## Damage at the ends of an assembly

The span model looks between the supports. It missed broken or crushed material at the ends. The [support model](normal_parts/site_support_flow.py) aligns both ends in a common orientation and compares each patch with healthy examples of the same support size at the same location. One neural normalizing flow learns the distribution of these differences across sizes.

Use `--support-flow` in place of `--span-flow`. The first check scores unusual patches directly. The second asks whether the same neighborhood is also unusually bright and textured. Each must exceed its own maximum on healthy training and validation images. The combined policy prefers the second outline when available and otherwise uses the first. Only empty predictions are eligible.

| Splicing connectors | Previous | Neural score | With light and texture | Combined policy |
|---|---:|---:|---:|---:|
| Damaged photos with overlap out of 85 | 78 / 79 | 80 / 82 | 80 / 81 | 81 / 83 |
| Mean structural Dice (%) | 60.655 / 61.858 | 62.289 / 63.888 | 62.223 / 63.446 | 63.231 / 64.834 |
| Pooled structural Dice (%) | 85.235 / 85.455 | 85.442 / 85.578 | 85.603 / 85.826 | 85.815 / 85.956 |

Fresh fits reviewed all 312 connector cases at both seeds. No healthy connector was flagged. One recovery in the second run covered only 889 of 2,741 annotated pixels and marked another 1,619 outside the defect. Across five products mean structural Dice reached 69.128 / 69.364%. The earlier support discovery check qualified only connectors. Registration, patch measurements and outline selection remain engineered and the evaluation is retrospective.

## Small marks on a moving span

Seven missed defects lay on the narrow material joining two supports. Printing on healthy wires and background along their edges made simple color differences unreliable. The [span model](normal_parts/site_span_flow.py) follows the material as it bends. A neural normalizing flow learns typical color and texture relative to each strip from healthy training photos. It starts an outline in the middle third of the strip, then follows connected evidence toward the edges.

Use `--span-flow` in place of `--adaptive-extent`. The control uses the largest healthy response across all groups. The final threshold is the geometric mean of that limit and the maximum for the predicted support group. Both use healthy training and validation strips. Only empty predictions can change.

| Splicing connectors | Previous | Global limit | Group adjustment |
|---|---:|---:|---:|
| Damaged photos with overlap out of 85 | 72 / 72 | 77 / 78 | 78 / 79 |
| Mean structural Dice (%) | 55.633 / 56.212 | 59.787 / 61.253 | 60.655 / 61.858 |
| Pooled structural Dice (%) | 85.133 / 85.352 | 85.228 / 85.452 | 85.235 / 85.455 |

We checked support discovery on all five training and validation sets at both seeds. Only connectors qualified. Fresh fits on the 312 connector cases kept all 119 healthy photos clear and left logical results unchanged. Mean structural Dice across five products reached 68.621 / 68.779%. The strip sampling, center restriction and threshold combination are engineered. Broken spans that cannot be traced still need other checks.

## How far should a small warning spread?

Training a separate network on synthetic marks did not reliably transfer to real damage. In an exploratory seed 42 trial, a network trained on synthetic changes to score maps replaced a correct prediction on another item and reduced overlap from 70 to 69 damaged boxes. We did not adopt it.

Instead, `--adaptive-extent` compares the original outlines with [smoothing calibrated on healthy items](normal_parts/site_item_extent.py). We measure the largest connected warning around a healthy peak and smooth only outlines up to that size. The smoothing width is half the distance at which spatial autocorrelation falls to 1/e, as for a Gaussian. The measured limits were 28 / 40 grid cells and widths 1.40 / 1.49 cells. Peak detection and the rule favoring larger replacements remain unchanged.

Fresh fits reproduced all three earlier policies on 275 box photos per run. Mean structural Dice rose from 53.032 / 52.453% to 53.227 / 52.621%. Four / two outlines changed, adding a net 588 / 191 correct pixels and 572 / 149 false positives. Neither run recovered a missed box. Across five products mean structural Dice reached 67.633 / 67.668%. These small retrospective gains do not establish generalization.

## How much of an item is damaged?

One prediction covered only 780 of 10,239 damaged pixels. The [outline experiment](normal_parts/site_item_extent.py) uses the network that learns normal patch appearance given its position and the surrounding item's color. Compressing positive scores with a logarithm before averaging lets neighboring patches influence the outline even when one patch has an extreme score.

Use `--item-extent` in place of `--item-layers`. The control averages positive scores directly. Each method uses its own maximum on healthy validation images. Both reconsider nonempty predictions smaller than half the squared learned item radius. They replace the previous mask only if the new one is larger. The comparison uses area alone, so the two masks need not overlap.

| Breakfast box | Previous | Direct average | Log before average |
|---|---:|---:|---:|
| Mean structural Dice (%) | 50.054 / 50.184 | 51.019 / 50.555 | 53.032 / 52.453 |
| Pooled structural Dice (%) | 87.523 / 87.957 | 87.618 / 87.940 | 87.948 / 88.376 |

Fresh fits matched the prototype's pixel counts on all 275 photos for each run. The new outlines added a net 15,741 / 15,074 correct pixels and 6,274 / 5,462 false positives. One misplaced prediction grew from 963 to 1,415 pixels with zero overlap in the first run. Both runs still overlapped 70 of 90 damaged boxes. Logical results and healthy alarms were unchanged. Mean structural Dice across five products reached 67.593 / 67.633%. The area rule, pooling window and outline cutoff remain engineered and the benchmark is retrospective.

## When a thin layer changes an item

Two missed boxes contained faint bands crossing otherwise familiar surfaces. The [layer check](normal_parts/site_item_layers.py) uses the positions and size of automatically discovered items. The existing [neural classifier](normal_parts/film.py) learns to distinguish normal edge pairs from examples with a simulated translucent layer. Its strongest score must exceed the healthy maximum. We also require more than half of all candidate pairs to favor a layer on that same item. The pairs are different interpretations of one photograph.

Use `--item-layers` in place of `--region-spread`. We fitted the classifier on every third healthy training photo and calibrated on that subset plus healthy validation photos. Only empty predictions could change.

| Breakfast box | Previous | Strongest pair | Same-item majority |
|---|---:|---:|---:|
| Damaged boxes with overlap out of 90 | 68 / 68 | 70 / 72 | 70 / 70 |
| Healthy alarms out of 102 | 3 / 4 | 4 / 6 | 3 / 4 |
| Mean structural Dice (%) | 48.247 / 48.398 | 50.054 / 50.837 | 50.054 / 50.184 |
| Pooled structural Dice (%) | 87.184 / 87.629 | 87.296 / 87.297 | 87.523 / 87.957 |

The majority rule gave up two overlaps in the second run but avoided extra healthy alarms and improved pooled Dice in both. Four additional classifier seeds (43, 8, 44 and 9) selected the same two boxes on cached candidates. Across all five products mean structural Dice reached 66.972 / 67.160%. Edge geometry, layer simulation and voting remain engineered. These are retrospective results.

## When a region looks too uniform

An individual patch can look plausible while a whole area lacks the normal mix of colors. The [variation check](normal_parts/site_region_spread.py) uses the same automatically grouped regions as the neural texture model. For each group it learns how much brightness and color vary across neighboring patches in healthy photos. A neighborhood must be more uniform than every healthy example in its group. A less restrictive healthy percentile then determines how far the outline grows.

Use `--region-spread` in place of `--region-flow`. We tested both prior runs on all 275 breakfast box photos. Only predictions smaller than a three-by-three patch window could change.

| Breakfast box | Previous | 3 × 3 | 5 × 5 | Stronger response |
|---|---:|---:|---:|---:|
| Damaged boxes with overlap out of 90 | 65 / 65 | 67 / 67 | 67 / 67 | 68 / 68 |
| Mean structural Dice (%) | 45.530 / 45.681 | 47.026 / 47.177 | 47.386 / 47.537 | 48.247 / 48.398 |
| Pooled structural Dice (%) | 86.563 / 87.013 | 86.848 / 87.296 | 87.121 / 87.567 | 87.184 / 87.629 |

Both runs filled two empty predictions and corrected one misplaced outline. Healthy alarms and logical results were unchanged. Across five products, mean structural Dice reached 66.596 / 66.788%. The check is statistical. Window sizes, interior margins and the 0.01st percentile for outline growth remain manual choices informed by this benchmark.

## Learning which textures belong together

The tray model missed changes inside textured compartments. A first neural model conditioned on average patch measurements still highlighted the tray border. The [region model](normal_parts/site_region_flow.py) instead groups locations by their typical appearance and variation. It gives each patch its group identity so one network learns different texture distributions without material names or coordinates. Use `--region-flow` in place of `--edge-tensor`.

We fit on every fourth healthy training photo and calibrate each group on the remaining normals plus validation. We require an entire neighborhood inside a region. Two neural fits (42 and 43, or 7 and 8) must exceed their own healthy limits at the same location. This removed a healthy alarm where the fits disagreed about the location.

| Breakfast box | Previous | Single fit | Agreement |
|---|---:|---:|---:|
| Damaged boxes with overlap out of 90 | 64 / 60 | 65 / 65 | 65 / 65 |
| Healthy alarms out of 102 | 3 / 4 | 3 / 5 | 3 / 4 |
| Mean structural Dice (%) | 44.874 / 42.634 | 45.633 / 45.662 | 45.530 / 45.681 |
| Pooled structural Dice (%) | 86.509 / 86.935 | 86.576 / 86.962 | 86.563 / 87.013 |

Fresh fits reviewed all 275 prior box results, filling only empty predictions. All five products together reached 66.030 / 66.222% mean structural Dice. This is still a hybrid experiment. The eight clusters, patch measurements, neighborhood and outline cutoff are engineering choices. The two runs share a fixed clustering initialization and the same benchmark.

## Learning the direction of normal edges

A broken tray wall can be outside every discovered item. The optional [edge model](normal_parts/site_edge_tensor.py) learns which directions edges usually follow at each location in the full image. It runs only for layouts with exposed gaps and only fills empty predictions. Use `--edge-tensor` in place of `--surface-flow` in the same inventory evaluation.

A single threshold was sensitive to a normal opening. We split the healthy validation images into alternating halves. One half estimates how much each location varies and the other sets the whole-image threshold. We reverse their roles and require agreement. The direction model is statistical. The filter sizes, noise floor and connected outline cutoff remain engineered.

| Damaged breakfast boxes | Previous | Single threshold | Local calibration |
|---|---:|---:|---:|
| Cases with overlap out of 90 | 60 / 55 | 63 / 58 | 64 / 60 |
| Mean Dice per image (%) | 41.980 / 39.276 | 44.027 / 41.323 | 44.874 / 42.634 |
| Pooled Dice (%) | 86.484 / 86.854 | 86.468 / 86.837 | 86.509 / 86.935 |

We refitted the same deterministic check for both prior runs on all 275 box photos. Logical scores and healthy alarms were unchanged. Both runs also highlighted 176 pixels in the wrong place on one previously missed box. That case still counts as a miss. Across all five products mean structural Dice reached 65.893 / 65.588%. This remains a retrospective experiment.

## What lies between the items?

The item model searches within individual objects. It misses damage in the gaps. The [surface model](normal_parts/site_surface_flow.py) uses the positions of repeated items to learn which colors are typical of exposed surfaces. A normalizing flow learns the distribution of 18 patch measurements including color and texture from every third healthy training photo. We compress unusually high values with a logarithm before averaging neighboring scores. This reduces the effect of an isolated bright spot.

We calibrate the neural score and a separate reflection check against the maxima on 351 healthy training and 62 healthy validation boxes. The second check looks for narrow bright ridges over an area scaled to the discovered items. The neural outline takes priority. The reflection check supplies a fallback. Only empty or small prior warnings below one sixteenth of the squared item radius can change. This cutoff, the patch measurements and outline thresholds are engineered.

| Breakfast box structural result | Previous | Neural only | Reflection only | Both |
|---|---:|---:|---:|---:|
| Pooled Dice (%) | 85.942 / 85.923 | 86.484 / 86.580 | 86.183 / 86.351 | 86.484 / 86.854 |
| Mean per damaged photo (%) | 39.248 / 35.660 | 41.980 / 38.502 | 41.106 / 38.062 | 41.980 / 39.276 |
| Overlap out of 90 | 56 / 50 | 60 / 54 | 59 / 54 | 60 / 55 |

Fresh stage fits reproduced the prototype's counts for all 275 photos and all three comparisons. With the preceding predictions held fixed, seeds 43 and 44 recovered the same four cases as 42. Seeds 8 and 9 recovered the same five as 7. Healthy alarms and logical counts were unchanged. On damaged photo 019, both primary runs included all 1,466 annotated pixels but also marked 2,471 / 2,316 extra pixels. This remains a retrospective experiment.

To fit the entire chain in the vision environment, run `python -B -m normal_parts.site_inventory_route --surface-flow .artifacts/cross/breakfast_box`. The stage comparison reused the incoming predictions. The other four products have no qualifying repeated item region under the material layout check.

## What explains the last six misses?

The second run missed one missing part, three duplicate sizes and two shortened components. A single high score on a healthy validation bag had raised the duplicate threshold even though there was evidence of both expected sizes. The [new review](normal_parts/site_inventory_evidence.py) recalibrates the endpoint networks on normal images where one size has fewer than three supporting contours. The same condition applies at inference. The networks still train on normal images.

For a missing object we sum the learned foreground probabilities inside the normal inventory region. A sum below every training and validation sum triggers an enclosure warning on an otherwise blank photo. For shortened parts we require positive evidence at three brightness levels and measure contrast across the tip. To improve the projected outline, we search nearby angles for a bright central strip along the visible part.

| Logical screw bag measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous mean Dice per bag (%) | 82.111 | 77.784 |
| Follow the visible strip (%) | 84.370 | 79.307 |
| Add material check (%) | 84.370 | 79.998 |
| Add competing size check (%) | 84.370 | 81.130 |
| Add tip contrast (%) | 84.370 | 82.428 |
| Mean combined Dice per defective bag (%) | 81.608 | 80.435 |

The last three checks filled one, three and two empty predictions respectively at seed 7. On logical bag 105 the angle correction raised overlap from 277 to 2,013 of 2,176 pixels. The three duplicate cases remain less precise. On bag 036 only 1,189 of 2,743 annotated pixels overlapped. Case coverage alone does not establish reliable localization.

Across all five products the mean logical Dice per affected photo reached 84.858 / 84.584%. The physical damage results and healthy alarm counts stayed unchanged. We reused the preceding predictions and fitted inventory reviewer. We refitted the short component and evidence models on healthy examples and replayed all 341 test bags. The direction search, thresholds and combination rules were engineered using retrospective error analysis. Both seeds saw the same test collection.

To run the entire chain use `python -B -m normal_parts.site_inventory_route --inventory-evidence .artifacts/cross/screw_bag` in the vision environment.

## How much of the component is missing?

Both ends of a short part can look normal even when the middle is too short. The earlier length check considered only candidates close to one of the two normal lengths. We widened the search and [trained a network](normal_parts/site_short_pair.py) on pairs of end patches without showing it the middle. It learns to distinguish ordered ends of normal parts from reversed pairs and short fragments observed in healthy photos.

We pool scores when both endpoints agree across brightness levels. A proposed short part must exceed the strongest response in the sampled training and validation images. We keep the previous prediction when both normal sizes are already well supported. Otherwise the less visible size tells us how far to extend the warning. When two separate short parts are supported and neither normal size is clear, we mark both possible extensions to the longer size. The candidates, thresholds, two-size assumption and extension rules are engineered.

| Logical screw bag measurement | Before | Single extension | Check both parts |
|---|---:|---:|---:|
| Pooled Dice (%) | 94.894 / 91.968 | 95.161 / 93.074 | 95.193 / 93.142 |
| Mean Dice per affected photo (%) | 76.158 / 71.368 | 81.021 / 76.369 | 82.111 / 77.784 |
| Overlap out of 137 | 128 / 123 | 137 / 131 | 137 / 131 |

Refitting the new networks and replaying 341 bags reproduced all prototype counts. Healthy and physical damage counts stayed unchanged. Without the intact partner check, the two-part extension spread across damage 049 and structural Dice fell to 84.427 / 84.183%. This failure informed the check.

Mean logical Dice per affected photo across five products reached 84.307 / 83.450%. Any overlap can still be small. The first run covered only 515 of 2,192 pixels on logical bag 091. Seed 7 still missed bags 023, 036, 040, 073, 103 and 105. With the earlier predictions fixed, seeds 43 and 44 overlapped 134 and 133 logical bags and seeds 8 and 9 overlapped 130 and 133. None changed the healthy alarm counts or structural results. Perfect case coverage did not repeat.

Use `python -B -m normal_parts.site_inventory_route --short-pair .artifacts/cross/screw_bag` to fit the full chain. The comparison above reused incoming predictions and learned inventory sizes.

## When do two ends belong to one component?

A short reflection can resemble one end of a component. In some missed bags the detector selected a fragment even though two complete objects of the same length were visible. We taught a [small convolutional network](normal_parts/site_end_pair.py) to compare aligned patches from both ends of each candidate. The training signal comes from the two recurring lengths discovered in healthy photos. Lengths within 5% of either group supply provisional positives and those more than 10% away supply negatives. No real defect labels enter training.

We combine support for the same segment across brightness levels. Two distinct high-scoring components of the same size suggest an inventory conflict. The weaker one must exceed the strongest such conflict on sampled training and validation photos. A second network estimates which end to measure from. We highlight the length difference on both components because either could be wrong. The two-size assumption, matching tolerances and rectangular outlines are engineered.

| Logical screw bag measurement | Before | Brighter end | Learned direction |
|---|---:|---:|---:|
| Pooled Dice (%) | 94.846 / 91.916 | 94.847 / 91.934 | 94.894 / 91.968 |
| Mean Dice per affected photo (%) | 72.848 / 67.383 | 75.255 / 70.728 | 76.158 / 71.368 |
| Overlap out of 137 | 121 / 114 | 128 / 123 | 128 / 123 |

We refitted the two networks and replayed all 341 bags at seeds 42 and 7. Both runs reproduced the prototype's per-image counts. Healthy and physical damage counts were unchanged. On logical photo 008 the learned direction increased overlap from 1,076 to 2,248 of 2,764 pixels. On 031 the second run still recovered only 575 of 2,718 pixels.

Holding the incoming predictions fixed, seeds 43 and 44 recovered seven and four additional cases on the first baseline. Seeds 8 and 9 recovered twelve and nine on the second. None added healthy alarms. These are repeated fits on a familiar benchmark. All six fits share the same photos. The check only fills empty warnings and cannot correct misplaced ones.

Use `python -B -m normal_parts.site_inventory_route --end-pair .artifacts/cross/screw_bag` for the whole chain. This includes the item tone check and skips the unstable synthetic crop experiment below.

## Can synthetic changes teach the network to find small defects?

This optional experiment is excluded from the headline scores because it was sensitive to initialization. The [crop network](normal_parts/site_item_corruption.py) sees whole items, including edges outside the earlier patch search. During training it sees only healthy crops with soft, irregular inserts copied from other items or made by changing brightness and color. The network predicts which pixels changed. At evaluation we average its scores after undoing four rotations with and without reflection. We only check photos that had no prior warning.

| Breakfast box measurement | Item tone | Validation limit | Training and validation limit |
|---|---:|---:|---:|
| Pooled structural Dice (%) | 85.942 / 85.923 | 85.973 / 85.881 | 85.973 / 85.925 |
| Mean structural Dice per damaged photo (%) | 39.248 / 35.660 | 40.829 / 35.926 | 40.829 / 35.926 |
| Overlap out of 90 damaged boxes | 56 / 50 | 58 / 51 | 58 / 51 |
| Healthy alarms out of 102 | 3 / 4 | 3 / 9 | 3 / 4 |

For the first comparison we required a stronger signal than any healthy validation crop. The second also required exceeding every unmodified training crop. Fresh fits on 351 crops and replays of 275 prior predictions reproduced the changes. Seed 42 recovered 527 of 772 defective pixels on photo 054 and 392 of 678 on 055. Seed 7 recovered 112 of 746 on 065. Keeping prior results elsewhere gives mean combined Dice across all five products of 74.651 / 73.636%.

We held the incoming predictions fixed and varied only the new network. With the stricter calibration, seeds 43 and 44 added one and zero healthy alarms to the first baseline. Seeds 8 and 9 added three and one to the second. None of these four runs recovered a damaged box. Even the two primary runs found different defects. We need more stable evidence before relying on this method.

Use `python -B -m normal_parts.site_inventory_route --item-corruption .artifacts/cross/breakfast_box` for the whole chain at the two primary seeds. The stage comparison above reused previous counts, with normal item discovery and the crop network fitted afresh.

## Does the color of the whole item help?

A dark patch can be normal on one piece of fruit and unusual on another. The [new review](normal_parts/site_item_tone.py) learns how normal patches vary with the color of the surrounding item. A second network sees the patch position without the item color. We take the geometric mean of their calibrated scores at each location. A strong response from just one model can still raise a warning. The outline follows the connected area above one quarter of the color model's response at the selected point.

The two models use the same positions and textures. Each uses three fits, starting at seeds 42–44 or 7–9. Training used 351 crops from 117 healthy photos. Each fit used its largest response across 62 healthy validation photos for calibration. Only photos with no prior warning are eligible.

| Breakfast box measurement | Previous | With item color | Joint score |
|---|---:|---:|---:|
| Pooled structural Dice (%) | 85.880 / 85.866 | 86.002 / 85.899 | 85.942 / 85.923 |
| Mean structural Dice per damaged photo (%) | 35.628 / 31.953 | 39.406 / 35.271 | 39.248 / 35.660 |
| Overlap out of 90 damaged boxes | 49 / 43 | 57 / 51 | 56 / 50 |
| Healthy alarms out of 102 | 3 / 4 | 4 / 4 | 3 / 4 |

The joint score preserved the healthy alarm counts and recovered seven overlaps in both runs. On damage 057 it covered 895 / 1,068 correct pixels. On 056 it covered only 12 of 1,259, and on 074 the first run marked 963 incorrect pixels. These overlaps do not establish reliable detection of small defects.

We refitted the new stage on disk images and checked all 275 incoming per-photo counts from the previous replay. The final counts matched the prototype at both seeds. The material layout gate excluded bottles, connectors and pushpins. Bags had no qualifying repeated item region. This is a retrospective stage comparison with earlier counts retained elsewhere. The layout search, crop geometry and fusion are still engineered. To refit the complete chain in the vision environment, run `python -B -m normal_parts.site_inventory_route --item-tone .artifacts/cross/breakfast_box`.

## Which edges should we trust?

The learned color outlines sometimes missed a dim edge on a reflective object or included nearby metal. We kept the original warning when the image did not support a correction. For long bright regions we measured the median brightness along the main axis and followed it out to the background on both sides. For other regions we used GrabCut twice, giving it different amounts of room to change the outline. We accepted the wider search only when the two estimates shared more than two thirds of their combined area.

| Screw bag structural Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous periodic color check | 84.398 | 84.138 |
| Parallel sides and unconditional wide cut | 82.955 | 83.316 |
| Parallel sides and agreement check | 85.360 | 85.125 |
| Mean per damaged photo before | 76.653 | 76.712 |
| Mean per damaged photo after | 76.995 | 77.105 |

We replayed all 341 bags using the saved in-memory color outlines. A separate CLI run from scratch reproduced all reported bag metrics for both seeds, including both comparison policies. Only damaged images 062, 064 and 068 changed. On 062 the first run recovered 996 more correct pixels. On 068 the warning shrank by 1,684 pixels at a cost of eight correct pixels. The final structural totals including healthy false positives were 144,970 / 144,392 predicted pixels and 125,073 / 124,482 correct pixels against 148,078 annotated pixels.

This is an engineered boundary correction. The contrast, shape and agreement thresholds were chosen during retrospective development. The result does not establish transfer to new products. The check cannot recover missed defects. Across all five products mean structural Dice per damaged photo is only 65.290 / 64.888%.

To reproduce the bag comparison from scratch, run `python -B -m normal_parts.site_inventory_route --outline-agreement .artifacts/cross/screw_bag` in the vision environment. Other products retain their previous scores because they do not qualify for this inventory review.

## Measuring a stain along a repeating surface

A stain on a threaded surface can leave a repeating color signal. A previous warning on bag 045 extended well past the stained section. We measured how strongly color repeats in neighboring patches, using the least frequently dominant channel from healthy training images. We required a stronger response than on every normal training and validation photo, with spacing consistent with the normal thread pitch. We followed the color along that direction and compared the result with stopping at the median brightness of aligned healthy shafts.

| Screw bag metric | Incoming | Color alone | With brightness limit |
|---|---:|---:|---:|
| Structural Dice (%) | 83.939 / 83.719 | 84.147 / 83.888 | 84.398 / 84.138 |
| Mean per damaged photo (%) | 76.233 / 76.357 | 76.434 / 76.492 | 76.653 / 76.712 |
| Combined Dice (%) | 94.619 / 91.748 | 94.623 / 91.751 | 94.629 / 91.757 |

We refitted the normal references and replayed all 341 bags at seeds 42 and 7. Both runs changed only damaged bags 045 and 051. On 045 the first run reduced the warning from 2,744 to 1,641 pixels and increased correct overlap from 1,301 to 1,486 pixels. On 051 the final outline covered 555 of 601 annotated pixels but included 338 extra pixels. This check can only refine an existing warning. The frequency comparison, patch sizes and projection rules are engineered. Two examples on a familiar benchmark provide limited evidence of transfer.

To run all stages from scratch, follow the [inventory experiment instructions](SITE_INVENTORY_CONFLICTS.md) with `--periodic-tint` in place of `--opening-texture`.

## What does the newer inspector miss?

Four of 82 damaged bags still have no overlap in each run. Across all five products the detector misses some small defects, and the pooled scores give larger defects more influence. The earlier [per-product error analysis](FIVE_PRODUCT_PROGRESS_HISTORY.md#what-does-the-newer-inspector-miss) describes the standalone detector. See the [complete experiment history through the opening texture model](FIVE_PRODUCT_PROGRESS_HISTORY.md) for previous measurements and controls.

## Where do individual photos lose the most overlap?

We counted a complete miss when the warning and annotation shared no pixels. Each mean below weights every damaged photo equally. Both runs overlapped every logical case. The table shows the remaining physical damage misses.

| Product | Mean structural Dice (%) | Complete structural misses |
|---|---:|---:|
| Juice bottle | 74.40 / 73.82 | 1 / 1 of 94 |
| Breakfast box | 41.98 / 39.28 | 30 / 35 of 90 |
| Screw bag | 76.99 / 77.11 | 4 / 4 of 82 |
| Pushpins | 78.90 / 79.72 | 3 / 3 of 81 |
| Splicing connectors | 55.63 / 56.21 | 13 / 13 of 85 |

Breakfast boxes account for most complete physical misses. Before adding item color we tried filling empty predictions with cached [item context](SITE_ITEM_CONTEXT.md) votes from the earlier detector. This exploratory comparison is excluded from the headline scores. Mean structural Dice increased to 38.485 / 36.371% and misses fell to 35 / 39 without extra healthy alarms, but pooled structural Dice slipped to 85.781 / 85.747%. On damaged box 056 just 12 predicted pixels overlapped the annotation in each run. Further work needs to distinguish an actual cut from nearby irregular texture.

The [paired evaluation](MATERIAL_PAIR.md) tests both learned material reviews on the same scene predictions. Its results are excluded from the baseline tables.

## Completing an evaluation with unavailable landmark scores

The seed 42 connector run reached checkpoint serialization and stopped because ten candidate scores were negative infinity. The landmark detector uses that value when too few local maxima are available. The final collection has no later consumer for its transfer landmarks.

When all preceding product checkpoints exist, run `python -B -m final_collection CHECKPOINT_DIRECTORY SEED ROOT1 ROOT2 ... ROOT5` in the same root order used for the live evaluation. This checks the original input manifest, reads verified earlier counts and training landmarks, then fits and measures the final collection with its original candidate scores. It rejects nonfinite coordinates, NaNs and positive infinity. It checks the input manifest again before printing the final counts and full report as JSON. It leaves every earlier checkpoint untouched. This handles the last collection only.

A separate [partner outline study](PARTNER_OUTLINE.md) improved mean localization on 12 missing connector photographs with both neural and copy predictions. It remains outside the baseline.

The [learned attachment depth experiment](ATTACHMENT_DEPTH.md) estimates where the missing partner belongs from healthy attachment rows. Mean Dice on the same 12 missing partners reached 91.57% and 91.68%. A separate combined inspector evaluation is in progress.

An [inventory-based surface experiment](INVENTORY_SURFACE.md) placed its best candidate inside four of the seven missed breakfast-box defects. None cleared the healthy validation threshold. It remains a ranking experiment and leaves all baseline measurements unchanged.
