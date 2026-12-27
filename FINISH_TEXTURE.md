# Finding unusually smooth surfaces

A missed breakfast-box object had a familiar orange color but much less visible texture than nearby fruit. A color check could easily accept it. We tested whether a small network could learn how much fine detail usually accompanies a color.

We trained the same model separately for each product and seed. Every fourth good training photo supplied examples. Each example contains average color and two measures of local detail. For synthetic examples we kept the color and reduced both detail measurements to 30–85% of their original strength. No defect masks entered training.

We only inspected photos where the previous detector marked no pixels. A candidate had to beat the largest 13 × 13 average score on both good validation photos and the remaining good training photos. We followed connected positive responses around the peak and required a region at least as large as one averaging window, 169 grid cells before expansion. We expanded that outline by two cells and resized it to the photo.

Peak strength alone also flagged two healthy pushpin trays in A and one in B. We chose the area requirement after seeing these results. The experiment is retrospective and needs a blind evaluation. This check can miss small objects by design.

## Reproduction

Pass the five product directories as separate arguments to each of the first two commands. Each directory must contain the train, validation and test splits. The second command retrains both models and checks the test peak scores against the first archive. The last two commands replay saved pixel counts.

```bash
python -m normal_parts.finish_texture_check "${roots[@]}"
python -m normal_parts.finish_area_check "${roots[@]}"
python -m normal_parts.finish_area_results
python -m normal_parts.five_product_audit
```

## Results

Only run A changed. It recovered 6,984 of 8,149 annotated pixels on breakfast box 016 and marked 36 extra pixels. Run B already covered 5,663 pixels on this object. Its new candidate covered 7,260 pixels but was ineligible because the prior prediction was nonempty. The archived candidates include photos with an empty prediction in either run. Each run independently skips its own nonempty predictions.

Across all five products the final check added no false alarms. The two runs missed 45 and 47 physical defects respectively. Both still flagged two of 575 healthy products.
