# Antikythera calendar ring: is Section 3 one rigid arc?

A small re-analysis of the hole positions under the front-dial calendar ring of the Antikythera mechanism.

By Danila Kulakov and Alexandr Zavyalov.

- **Data:** Thoeni, Budiselic & Ramsey (2019), Harvard Dataverse, [doi:10.7910/DVN/VJGLVS](https://doi.org/10.7910/DVN/VJGLVS) (CC0). Copies are in `data/`.
- **Model:** Woan & Bayley (2024), *An improved calendar ring hole-count for the Antikythera mechanism*, [arXiv:2403.00040](https://arxiv.org/abs/2403.00040); Horological Journal, July 2024.

## Summary

1. **The published result reproduces.** With all data: N = 355.25 (68%: 353.9–356.4), r = 77.34 mm, σr = 0.026 mm, σt = 0.123 mm. Trimmed data: N = 354.0. (Paper: 355.24 +1.39/−1.36 and 354.08.)
2. **Section 3 (holes 33–69) does not behave as one rigid arc.** Letting holes 60–69 shift and rotate as a separate piece (three extra parameters) improves −2 ln L by 40.6. In 2000 simulated rings with a rigid Section 3, the best improvement over the same 14 trial split positions never exceeded 26.5 (99th percentile 20.1).
3. **The X-ray composite shows damage at the same place.** In Figure 1 of the Dataverse record there is a radial crack in the outer band directly above holes 59–60, and a crack running along the hole row from there to the S3/S4 break (`figures/crop_holes_52_70.png`). The split position was found from the numbers before the image was inspected. No crack is visible *through* the hole row at this resolution.
4. **Effect on the hole count.** With the split, N = 357.0 (68%: 354.9–358.9; 95%: 352.9–360.9).

| −2 ln L worse than the best N | N = 354 | N = 355 | N = 360 | N = 365 |
|---|---|---|---|---|
| Section 3 as one arc (as published) | 1.0 | 0.0 | 12.9 | 44.5 |
| Section 3 split before hole 60 | 2.3 | 1.0 | 2.2 | 14.4 |
| same, trimmed | 1.5 | 0.6 | 2.4 | 13.3 |
| holes 60–69 dropped | 1.7 | 0.7 | 2.8 | 15.4 |

So 354 and 355 remain fine, 365 remains strongly disfavoured, but **360 is no longer disfavoured** once the extra discontinuity is allowed. The paper itself notes (Section 3.4) that there may be discontinuities not listed in the section divisions; this looks like one.

![Radial residuals of Section 3 and the gain from splitting it](figures/section3_split.png)

The fitted offset of the second piece is about (+0.37, +0.13) mm in arc-centre position and −0.41° in rotation, comparable to the offsets between the sections that are already recognised.

## Caveats

- This is a **profile likelihood** (maximised over all nuisance parameters), not the full Bayesian marginalisation of the paper. Intervals come from exp(−Δ/2) weights on a grid in N.
- The crack is seen next to the hole row, not through it. A hidden break is one explanation of the residual pattern; a local distortion of the plate, or a measurement artefact, would be others.
- The alternative "random-walk" error model in `robust.py` is disfavoured by the data (lag-1 correlation of neighbouring inter-hole distances is −0.47; independent position errors predict −0.5), so the paper's error model is kept throughout.
- Not peer reviewed. The authors are not specialists in this field, and the analysis was written with the help of an AI coding assistant (Claude Code). Every number above is printed by the scripts here.

## Reproduce

Needs Python 3 and numpy only.

    python3 scripts/ring.py           # the published model: N for full and trimmed data
    python3 scripts/robust.py         # subsets, error-model test, random-walk alternative, curvature-only radius
    python3 scripts/split.py          # residuals of Section 3, the fitted offset, effect on N
    python3 scripts/simulate.py 2000 8   # look-elsewhere simulation (runs, worker processes); about a minute
    python3 scripts/figure.py         # figures/section3_split.svg (and .png if rsvg-convert is installed)

Saved outputs of these runs are in `results/`.

## Licence

Code: MIT. Data and images in `data/` and the X-ray images in `figures/` are from the Dataverse record above (CC0).
