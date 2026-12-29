# Following damage past a visible opening

The [previous detector](SITE_TIP_RANK.md) found the dark background visible through a torn enclosure. It missed some of the torn material around that opening. Expanding every boundary by one pixel included healthy material as well.

## Learning from artificial tears

The optional `--ragged-edge` check trains on one random crop per healthy training photo. We draw an irregular line across the crop, shift the content on one side and change brightness and texture near the line. For each of 100 locations along the line, the network compares examples drawn from the original and the altered image. It uses brightness, local detail and changes in edge direction at three scales. No tear annotations enter training.

Only unchanged warnings from the existing silhouette check qualify. Within half its scoring window, follow connected pixels scoring above 3 on the network's raw output. The region must touch the warning and contain at least 65 pixels scoring above 5 here. The minimum count tracks the scoring window width. The synthesis procedure, thresholds and connection rule are engineered. We explored thresholds and sizes using retrospective benchmark feedback.

On 60 healthy validation photos we generated different artificial edges with seed 123. Among 6,000 sampled locations per condition, the lower cutoff accepted 4,948 and 4,906 altered locations at seeds 42 and 7. It also accepted 6 and 15 original locations. At the higher cutoff the counts were 3,850 and 3,606 altered and 1 and 2 original. These are synthetic diagnostics with correlated samples within each image.

## Screw bag replay

Refitting on the 360 normal photos reproduced the network weights. We reused upstream masks from all 341 photos per seed. Fifteen outline warnings qualified. The roughness control used the smaller gradient magnitude from the local structure tensor divided by local brightness plus 15, with a cutoff of 0.065 and a 12-pixel search radius.

| Method | Structural Dice, seed 42 / 7 | Mean per damaged photo, seed 42 / 7 |
|---|---:|---:|
| Incoming | 83.856 / 84.390% | 75.916 / 75.791% |
| Expand one pixel | 83.854 / 84.383% | 75.880 / 75.755% |
| Local roughness | 84.152 / 84.680% | 76.269 / 76.144% |
| Network without strong support requirement | 84.385 / 84.952% | 76.443 / 76.335% |
| Network with strong support | 84.471 / 85.017% | 76.443 / 76.320% |

Both runs improved 000, 002, 003, 005, 007 and 009. Seed 42 also improved 013. Photo 008 fell from 91.2% to 89.7% in both. The check added 2,070 and 2,071 correct pixels along with 732 and 673 false pixels. It did not recover either run's complete misses. The second run narrowly cleared the target. Independent evaluation is still needed.

See the [shared evaluation command and pixel accounting](SITE_INVENTORY_TOTALS.md).
