# lighting-shift-operating-point

Code, derived tables and manuscript for the paper

> *Illumination shift breaks the threshold: false-alarm operating points of anomaly detectors on MVTec AD 2*

Manuscript prepared for submission to the Journal of Electronic Imaging (SPIE).

## What the paper measures

A frozen-feature patch-memory anomaly scorer (three backbones: wide ResNet-50-2, ResNet-18, DINOv2 ViT-S/14) is
calibrated on the regular-lighting good images of MVTec AD 2 and evaluated per lighting condition on the public
test split (8 scenarios, 47 scenario-condition pairs, 39 non-regular).  Threshold rules compared: fixed t95,
median-anchored threshold (MAT) t95 + delta, lambda / k shrinkage, an oracle q95 per condition, and a label-free
batch trigger (u25) that anchors only the batches whose unlabeled score lower quartile has shifted.

## Contents

- `code/`
  - `n4_v2_scores.py`, `n4_v2_rn18.py`, `n4_v2_dinov2.py` - per-image scores and 28x28 patch-distance maps (v2)
  - `n4_v2_thresholds.py` - the threshold family on the v2 scores (`n4_v2_thresholds.json`)
  - `n4_v3_maps.py`, `n4_v3_aupro.py` - test_public / test_private / test_private_mixed maps and AU-PRO
  - `n4_v4_selective.py` - label-free trigger (u25) and the trigger table
  - `n4_v1_bootstrap.py` - bootstrap 95% CIs (B = 1,000 over the 39 conditions)
  - `make_figs_n5.py` - Fig. 1, Fig. 2, Fig. 3 + `tables_paper5.json`;  `make_n5_jei.py` - builds the SPIE
    (spieman) package from `manuscript_v1.md`
- `data/` - derived tables: `n4_v2_thresholds.json` (per-condition threshold family, source for Tables 1-3 and
  Fig. 1-3), `tables_paper5.json` (Tables 1-3), `tables_paper5_ci.json` (Table 5),
  `v3_aupro_{wrn50,rn18,dinov2}.json` (AU-PRO on test_public), `n4_v4_selective.json` (Table 4 and Fig. 3b)
- `figures/` - `Fig1_operating_points.pdf`, `Fig2_shape_shift.pdf`, `Fig3_lambda_trigger.pdf`
- `manuscript/` - `manuscript_v1.md` (source), `paper.tex` / `paper.pdf` (spieman), `cover_letter.*`,
  `abstract_plain.txt`, `keywords_plain.txt`

## Regenerating

```bash
python code/make_figs_n5.py      # Fig. 1-3 + tables_paper5.json (copy data/*.json next to the script first)
python code/make_n5_jei.py       # rebuild submission_JEI/ from manuscript_v1.md (needs spieman.cls)
```

The per-image score arrays (`v2_*_scores_*.npz`, 3 x 8 scene files) and the 72 v3 `.npz` files are not in this
repository; they are available from the corresponding author and will be released with the supplementary material
upon acceptance.  MVTec AD 2 itself is public: https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 .
