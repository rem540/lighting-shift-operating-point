> **Draft v1, rev4 (2026-12-28)** — target venue: *Journal of Electronic Imaging* (SPIE; SCIE, 中科院 4 区, IF ~1.0, subscription/free). Status: draft, not submitted.

# Illumination shift breaks the threshold: false-alarm operating points of anomaly detectors on MVTec AD 2

**Jianfei Zhao**  
School of Integrated Circuits and Information Engineering, Guangdong Polytechnic Normal University, Guangzhou 510450, China  
zhaojianfei@stu.gpnu.edu.cn · ORCID 0009-0001-2077-5984

## Abstract

Unsupervised anomaly detectors are deployed with a decision threshold calibrated on defect-free images captured under one lighting condition. This paper asks what happens to that operating point when illumination changes, on the public test split of MVTec AD 2 (eight scenarios, 47 scenario–condition pairs, 39 of them non-regular), using a frozen-feature patch-memory scorer with three backbones (wide ResNet-50-2, ResNet-18, DINOv2 ViT-S/14). At a threshold fixed to the 95th percentile of regular-lighting good scores, the false-positive rate (FPR) on good images reaches 0.26–0.43 across the 39 conditions while recall (TPR) stays at 0.57–0.61: illumination shift fails as false alarms, not as missed defects. A median-anchored threshold (MAT), which adds the shift of the condition's good-score median, lowers FPR to 0.09–0.16 at a recall cost of 0.12–0.22. The damage concentrates in across-capture lighting changes (shift_*); over- and under-exposure mostly translate the score distribution and are nearly free to repair. An oracle recalibration using each condition's own good images adds at most 0.02 recall over MAT (0.41–0.45), so the remainder is a ranking loss, and threshold-free AU-PRO moves by only 0.04 across lighting types for the best backbone. A label-free statistic of the batch lower quartile tracks the needed correction and can trigger anchoring only on the batches that need it. Reporting AU-PRO without the operating point hides the failure.

**Keywords:** industrial anomaly detection; illumination shift; threshold calibration; operating point; false-positive rate; MVTec AD 2

---

## 1 Introduction

Visual anomaly detection (AD) is used for inline inspection, where a defect-free training set defines what a normal part looks like and a scalar score decides pass or reject. Benchmarks such as MVTec AD [1,2] made this setting standard, and the methods compared on them (memory-bank nearest-neighbour detectors [3,4], student–teacher distillation [5] and, more recently, frozen foundation features) are usually measured by a threshold-free quantity such as AUROC or AU-PRO, computed on test images captured under the same conditions as the training images. A deployment differs in one respect that the benchmark averages away: the decision threshold is fixed once, from clean images, and the camera then lives with it.

Under a lighting change, that threshold is no longer at the intended quantile. The question is not whether the score distribution moves (it does), but which way the operating point fails, how large the failure is relative to the effects the literature reports, whether a simple recalibration repairs it, and where the repair stops working.

Recent work has begun to notice the problem. The MVTec AD 2 benchmark [6] introduced lighting shifts into anomaly detection evaluation and reported an instructive disconnect: methods with comparable AU-PRO can differ by a large margin in thresholded F1, and PatchCore's F1 is low because its threshold is estimated from validation images alone. A concurrent preprint [7] frames the same issue as "rank images accurately while producing excessive false rejects" and proposes a photometric score correction learned from paired synthetic relightings. Both point at the same phenomenon from the method side. What is missing is a per-condition diagnosis: for a fixed scorer, how the operating point moves for each lighting condition, which conditions do the damage, how far threshold-only repairs go, and whether the remaining error is a threshold problem at all.

This paper provides that diagnosis on the public test split of MVTec AD 2. The scorer is held fixed (three frozen backbones with a patch-memory readout) and only the threshold rule varies: a fixed threshold at the 95th percentile of regular-lighting defect-free scores (t95); a median-anchored threshold (MAT) that adds the shift of the condition's good-score median; three shrinkage strengths between them; k-shrinkage variants; and an oracle threshold that uses each condition's own good images. FPR and recall (TPR) are measured per condition on the scenario's defect images, together with the threshold-free AUROC and the official AU-PRO.

The contribution is threefold. (i) A per-condition account of direction: on 39 non-regular conditions across eight scenarios and three backbones, illumination shift raises FPR to 0.256–0.433 at the fixed threshold while TPR stays at 0.573–0.614: the failure is false alarms, not missed defects. (ii) A boundary on threshold-only repair: MAT reduces mean FPR to 0.093–0.161 and removes every FPR > 0.30 condition for wide ResNet-50-2, but costs 0.12–0.22 TPR; the damage is concentrated in the 23 shift_* conditions, while over- and under-exposure are nearly free to fix. (iii) A ceiling: the oracle threshold reaches only TPR 0.409–0.450, about the same as MAT, while AU-PRO moves by only 0.04 across lighting types for the best backbone; the failure is mostly in ranking at the operating point, not in the threshold, and it is invisible to threshold-free summaries. The paper is a benchmark analysis rather than a new detector or calibration algorithm: its deliverable is a per-condition measurement and a small set of reporting rules (Section 5).

## 2 Background and related work

**Anomaly detection methods.** MVTec AD [1,2] established the now-standard protocol: train on defect-free images, evaluate image-level and pixel-level anomalies on a held-out test set. Memory-bank methods store patch descriptors from the training set and score a test image by the distance of its patches to the nearest stored patch [3,4]; student–teacher methods distil a target network's responses on normal data [5]. The scorer is deliberately simple: frozen features, a random subsample of training patches, top-5% patch distance average. The paper is about the threshold, so the scorer is not tuned.

**Benchmarks with distribution shift.** MVTec AD 2 [6] adds eight scenarios, six lighting conditions per scenario in the public split, and public/private/mixed test splits; lit and illuminated objects, transparent parts and small defects make the benchmark much harder (published AU-PRO values are below 60). Its evaluation server separates a public split with pixel-precise masks from a private split whose ground truth is not released. The paper's own analysis reports that AU-PRO does not predict thresholded F1. The public split is used for all per-condition metrics; the private splits are left to the official server.

**Threshold calibration and conformal prediction.** Distribution-free calibration methods set a threshold so that the false-alarm rate is controlled under exchangeability [8,9]; online variants adapt the threshold as data arrive [9]. MVTec AD 2's anomalies under changed lighting violate the exchangeability between calibration and deployment images: a threshold calibrated on regular-lighting good images is not a valid 95th percentile for shifted good images. This paper does not propose a new calibration method; it measures the size and the structure of the violation for a fixed threshold family.

**Illumination robustness.** Corruption benchmarks [10] measure robustness of classifiers by a global metric averaged over corruptions. For anomaly detection, averaging over lighting conditions would produce one number that hides which conditions fail; the analysis therefore reports per condition and by lighting group, and treats the global metrics only as a contrast.

## 3 Data and protocol

**Data.** MVTec AD 2 public test split: eight scenarios (can, fabric, fruit_jelly, rice, sheet_metal, vial, wallplugs, walnuts), each with a training set, a validation set, and a test set whose images are tagged by lighting condition (regular, overexposed, underexposed, shift_1, shift_2, shift_3, shift_4). Across scenarios there are 47 scenario-condition pairs; 39 are non-regular (23 shift_*, 8 overexposed, 8 underexposed) and 8 are regular controls. Each condition has a handful of good images (4–12 per scenario) and, in most scenarios, 15 defect images. Masks are available for the public split and are used only for AU-PRO.

**Scorer.** Three frozen backbones: wide ResNet-50-2 [11] (layer2 + layer3, 1536 channels), ResNet-18 [12] (layer2 + layer3, 384 channels) and DINOv2 ViT-S/14 [13]. Images are resized to 448×448; layer features are concatenated after nearest-neighbour alignment (CNN backbones) or pooled from the token grid (ViT), adaptively pooled to a 28×28 grid, and L2-normalised per patch. A memory bank of at most 30,000 patches is sampled uniformly from the scenario's training and validation good images. The image score is the mean distance of the 5% farthest patches (39 of 784). All three backbones share this pipeline; no backbone is fine-tuned.

**Thresholds.** For each scenario, let t95 be the 95th percentile of the scores of regular-lighting good images. For a condition c with n good images, let delta(c) be the difference between the median score of c's good images and the median of the regular good images. The threshold rules are:

- fixed: t95 (same threshold for every condition);
- MAT: t95 + delta(c);
- shrinkage: t95 + λ·delta(c) for λ ∈ {0.25, 0.5, 0.75};
- k-shrinkage: t95 + (n/(n+k))·delta(c) for k ∈ {10, 20, 40};
- oracle: the 95th percentile of c's own good images.

For each condition, FPR is the fraction of good images of that condition above the threshold and TPR the fraction of its defect images above it. Means are over the 39 non-regular conditions unless stated.

**Metrics.** Detection evaluation has long summarised precision–recall behaviour after IoU-based matching [14]; the analysis follows this convention for the score ranking and adds the region-level measure specific to MVTec AD 2. Besides FPR/TPR, the analysis computes, per condition, the image-level AUROC over good and bad images of that condition, and the official AU-PRO@FPR0.05 and @FPR0.30 from the 28×28 patch-distance maps (bilinearly upsampled to the 112×112 working resolution of the masks). AU-PRO is an approximation of the official evaluation, whose reference implementation works at full resolution; these values are therefore not comparable to the official MVTec AD 2 leaderboard and are used only for the relative comparison across lighting types.

## 4 Results

### 4.1 The fixed threshold fails as false alarms

Table 1 lists the operating point of the fixed t95 threshold and of MAT over the 39 non-regular conditions. With t95, the mean FPR is 0.300 (wide ResNet-50-2), 0.256 (ResNet-18) and 0.433 (DINOv2); 61.5–71.8% of conditions exceed FPR 0.15 and 28.2–43.6% exceed FPR 0.30. Over the same conditions the mean TPR is 0.573, 0.573 and 0.614. The direction is clear: illumination shift makes the detector flag normal parts, it does not make it miss defective ones. Figure 1 shows each condition as an arrow from its fixed-threshold point to its MAT point in the FPR–TPR plane; nearly every arrow points left (lower FPR), and the arrows from conditions that start at FPR > 0.3 are long.

MAT reduces the mean FPR to 0.093 / 0.129 / 0.161 (wide ResNet-50-2 / ResNet-18 / DINOv2) and the share of conditions above FPR 0.30 to 0.0% / 5.1% / 12.8%. The price is recall: mean TPR drops to 0.419 / 0.448 / 0.390. For wide ResNet-50-2 the repair removes all FPR > 0.30 conditions; for DINOv2 it leaves 12.8%. Bootstrap 95% confidence intervals over the 39 conditions (B = 1,000; Table 5) are [0.235, 0.371] for the fixed FPR and [0.472, 0.675] for the fixed TPR of wide ResNet-50-2, and [0.064, 0.123] / [0.321, 0.503] for MAT; the intervals are wide because there are 39 conditions and few good images each, but the 95% CIs of the fixed and the MAT FPR do not overlap for any of the three backbones.

### 4.2 Threshold families and the λ knob

Table 2 and Figure 3(a) place MAT between the fixed threshold and the oracle. Partial anchoring λ = 0.5 on wide ResNet-50-2 gives FPR 0.155 at TPR 0.496 (less repair than MAT, but 0.077 more recall), so λ is an explicit knob between false alarms and missed defects: Figure 3(a) plots the mean FPR and TPR as λ moves from 0 (fixed) to 1 (MAT), and both fall smoothly for all three backbones. The k-shrinkage variants (k = 10, 20, 40) behave as weaker anchoring, with FPR 0.178–0.257 on wide ResNet-50-2; they help most when the good-image count n is small, which it is here (n = 4–12). MAT (k = 0, full anchoring) is the endpoint.

### 4.3 The damage is concentrated in shift_*, not in exposure

Table 3 splits the 39 conditions by lighting group. For wide ResNet-50-2 the fixed threshold gives FPR 0.372 on the 23 shift_* conditions, 0.230 on overexposed and 0.166 on underexposed conditions; MAT brings them to 0.090 / 0.097 / 0.098. For DINOv2 the shift_* group reaches FPR 0.552 at the fixed threshold (TPR 0.725) and 0.193 after MAT (TPR 0.426), a large repair at a large price, whereas over- and under-exposed conditions sit at FPR 0.249 / 0.277 and are repaired to 0.100 / 0.131. Over- and under-exposure mostly shift the score distribution without changing its shape (median normalised shift delta/median(regular) 0.02–0.10; inter-quartile ratio 0.95–1.03), so anchoring is close to free there. Across-capture lighting changes (shift_1–shift_4, 23 conditions) are where both the false alarms and the cost of repairing them live. Reporting the mean over all 39 conditions mixes these two regimes and understates both.

### 4.4 Shape, oracle and the ranking ceiling

Condition-level good-score distributions change shape as well as position: the inter-quartile-range ratio relative to regular good images has median 0.953 / 0.973 / 0.977 (wide ResNet-50-2 / ResNet-18 / DINOv2), and only 59.0% / 64.1% / 43.6% of conditions stay within ±25% (Figure 2). The change is concentrated in shift_* conditions (median inter-quartile ratio 0.81 / 0.97 / 1.60 for the three backbones), whereas over- and under-exposed conditions keep the shape (0.95–1.03). Anchoring a location parameter is therefore an approximation, and it is a weaker one for the ViT backbone.

The oracle row of Table 2 bounds what threshold-only methods can achieve: setting each condition's threshold at the 95th percentile of its own good images gives FPR 0.144 for all three backbones and TPR 0.434 / 0.450 / 0.409, only 0.002–0.020 above MAT's 0.419 / 0.448 / 0.390. If the loss were purely a location shift, a per-condition quantile estimate would recover clean regular-level performance; it does not. The reason is visible in the ranking metrics: the per-condition image-level AUROC over good and bad images has median 0.813 / 0.750 / 0.653 on the 39 conditions, and several scenarios sit near chance for at least one backbone (can and wallplugs for wide ResNet-50-2, rice for ResNet-18, fabric and wallplugs for DINOv2). Under shift_* conditions bad images move down and spread out, so they overlap the good distribution and no threshold can separate them.

The threshold-free official metric points the other way. AU-PRO@FPR0.05 / @FPR0.30 over the 39 non-regular conditions is 0.341 / 0.623 for wide ResNet-50-2, 0.287 / 0.586 for ResNet-18 and 0.411 / 0.642 for DINOv2; the regular controls are 0.352 / 0.634, 0.293 / 0.593 and 0.481 / 0.677. Across lighting types the AU-PRO@0.05 of wide ResNet-50-2 moves from 0.352 (regular) to 0.311–0.333 (shift_1–shift_3), a range of ~0.04, while the fixed-threshold FPR of the same backbone rises to 0.283–0.397 on the shift_1–shift_3 conditions (against 0.256 over all 39 conditions including the exposure-only ones). DINOv2 has the highest AU-PRO and the lowest image-level AUROC and the highest fixed-threshold FPR. AU-PRO and the operating point rank the three backbones differently, and AU-PRO alone would have shown a modest, seemingly harmless degradation.

### 4.5 A label-free trigger: anchor only when the batch says so

In deployment neither the lighting label nor the good/bad split of an incoming batch is known. Can an unlabeled statistic of the batch decide when to anchor? The test compares the 25th percentile of all scores in the condition with the same statistic on regular-lighting calibration scores, u25 = q25(condition batch) − q25(regular calibration). On the 39 conditions, u25 tracks the good-median shift delta with Spearman correlation 0.963 / 0.906 / 0.907 (wide ResNet-50-2 / ResNet-18 / DINOv2); the plain median difference u50 is slightly weaker (0.795 / 0.864 / 0.909). A binary policy that anchors (MAT) when u25 > tau and otherwise keeps the fixed threshold trades FPR against TPR along a curve (Table 4, Figure 3(b)): on wide ResNet-50-2, anchoring the top quartile of batches (10 of 39) gives FPR 0.194 at TPR 0.504, and anchoring the top half gives 0.106 / 0.415, approaching MAT (0.093 / 0.419) with three quarters of the batches left on the fixed threshold. The trigger thus separates "quiet" from "shifted" conditions without labels, so anchoring cost is paid mostly where it is needed.

### 4.6 Scene-level variation

Averaging hides where the failure is trivially cheap and where it is hopeless. For wide ResNet-50-2, median AUROC over non-regular conditions is 0.813 overall, but can and wallplugs sit at 0.46 and 0.51: for these two scenarios the scorer is close to random and MAT has little to repair. DINOv2 is near chance on fabric (0.473), can (0.461) and wallplugs (0.400), and its good-score shape is the least stable. The best-behaved scenarios (vial for all three backbones, median AUROC 0.913–0.973; sheet_metal for wide ResNet-50-2, 0.900; rice for DINOv2, 0.867) show the clean pattern of Section 4.1 with TPR largely preserved. A per-scenario breakdown is thus necessary for a deployment decision; a single benchmark average is not.

## 5 Discussion

**What fails and why.** A frozen feature extractor produces patch descriptors whose distance to the normal memory bank depends on image statistics that lighting changes alter globally. When a shifted good image's scores rise above the regular-lighting 95th percentile, the threshold, not the detector's ranking, produces the false alarms; that is why MAT and the oracle both remove most of them. What remains after recalibration is different in kind: a shifted defect image's score also drops toward the good distribution, so the two classes overlap more and the ranking degrades. The oracle's TPR of 0.41–0.45 is the size of that remainder, and it is the number a method paper should be judged against under lighting shift.

**What to report.** Three practical recommendations follow. (1) Report the operating point (FPR and TPR at a stated threshold) together with a threshold-free metric; AU-PRO alone is nearly flat across lighting types while the thresholded FPR triples. (2) State the lighting condition, and do not average shift_* with over/under-exposure: the first is where both the false alarms and their repair cost live, the second is close to free. (3) If only a location correction is available, λ = 0.5 is a defensible compromise (FPR 0.155, TPR 0.496 on wide ResNet-50-2); full anchoring (MAT) nearly minimises FPR but costs 5–9 points more recall.

**Relation to concurrent work.** Shang et al. [7] propose a photometric score correction learned from paired synthetic relightings and report large reductions in worst-condition FPR on MVTec AD and a PCB set. The present result is complementary and, in one respect, a caution: their evaluation uses a different benchmark and a different correction; on MVTec AD 2, where lighting changes are part of the public protocol, an oracle threshold shows that at least part of the residual is a ranking problem, not a calibration problem. A calibration method that changes the score itself (as theirs does) attacks both parts; a threshold-only rule cannot.

**Limitations.** The scorer is a lightweight patch-memory variant (448 input, 28×28 grid, ≤30k bank), not the full PatchCore; only the public split has public masks, so per-condition metrics are reported there, and AU-PRO is computed at a 112×112 working resolution. Good images per condition number 4–12, so per-condition FPR estimates are coarse (steps of 1/n ≈ 0.08–0.25) and delta estimates are noisy; k-shrinkage partially addresses the latter, and all means over conditions carry wide bootstrap 95% CIs (Table 5). One seed, one resolution, one scorer family. The private and mixed splits are left to the official server.

## 6 Conclusion

On the public split of MVTec AD 2, illumination shift breaks the operating point of anomaly detectors mostly by raising false alarms: fixed-threshold FPR reaches 0.256–0.433 on good images while recall stays at 0.573–0.614. A median-anchored threshold removes most of that inflation (FPR 0.093–0.161) at a recall cost of 0.12–0.22; the damage is concentrated in across-capture lighting shifts, while over- and under-exposure are nearly free. The oracle ceiling shows that the remainder is a ranking loss, not a threshold one, and AU-PRO, flat across lighting types, does not see it. As a benchmark analysis, the paper's concrete output is two reporting rules for evaluations under lighting shift (state the lighting condition, and report the operating point beside AU-PRO), together with the measured boundary of what threshold anchoring can repair.

## Figures

**Figure 1.** Operating points of the 39 non-regular conditions, from the fixed t95 threshold (open circles) to MAT (filled diamonds), for wide ResNet-50-2, ResNet-18 and DINOv2 ViT-S/14. Colour: lighting group. Source: `figures_paper5/Fig1_operating_points.pdf`.

**Figure 2.** Shape and location of the condition-level good-score distribution: inter-quartile-range ratio (condition / regular) against normalised median shift delta / median(regular), per backbone. Horizontal axis symmetric-log and vertical axis log, so all 39 conditions per backbone are shown. Shaded band: ±25% shape change. Source: `figures_paper5/Fig2_shape_shift.pdf`.

**Figure 3.** Threshold-only repair families over the 39 non-regular conditions. (a) Shrinkage knob: mean FPR (solid) and TPR (dashed) as λ moves from 0 (fixed t95) to 1 (MAT) in t95 + λ·delta(c), per backbone. (b) Label-free trigger: mean FPR (solid) and TPR (dashed) as the batches with the largest u25 are anchored, from 0/39 (fixed) to 39/39 (MAT); dots mark the 0/39, 10/39, 20/39 and 39/39 policies of Table 4 (filled = FPR, open = TPR). Source: `figures_paper5/Fig3_lambda_trigger.pdf`.

## Tables

**Table 1.** Fixed t95 vs MAT over the 39 non-regular conditions (mean FPR / mean TPR; % of conditions with FPR > 0.15 and > 0.30).

| Backbone | fixed FPR / TPR | fixed FPR>0.15 / >0.30 | MAT FPR / TPR | MAT FPR>0.15 / >0.30 |
|---|---|---|---|---|
| wide ResNet-50-2 | 0.300 / 0.573 | 69.2% / 38.5% | 0.093 / 0.419 | 28.2% / 0.0% |
| ResNet-18 | 0.256 / 0.573 | 61.5% / 28.2% | 0.129 / 0.448 | 41.0% / 5.1% |
| DINOv2 ViT-S/14 | 0.433 / 0.614 | 71.8% / 43.6% | 0.161 / 0.390 | 51.3% / 12.8% |

**Table 2.** Threshold family, mean FPR / TPR over the 39 non-regular conditions.

| Rule | wide ResNet-50-2 | ResNet-18 | DINOv2 ViT-S/14 |
|---|---|---|---|
| fixed t95 | 0.300 / 0.573 | 0.256 / 0.573 | 0.433 / 0.614 |
| λ = 0.25 | 0.237 / 0.530 | 0.227 / 0.530 | 0.380 / 0.559 |
| λ = 0.5 | 0.155 / 0.496 | 0.203 / 0.494 | 0.299 / 0.491 |
| λ = 0.75 | 0.113 / 0.453 | 0.156 / 0.475 | 0.248 / 0.438 |
| MAT (λ = 1) | 0.093 / 0.419 | 0.129 / 0.448 | 0.161 / 0.390 |
| k-shrinkage, k = 10 | 0.178 / 0.506 | 0.206 / 0.503 | 0.322 / 0.511 |
| k-shrinkage, k = 20 | 0.218 / 0.525 | 0.220 / 0.518 | 0.368 / 0.547 |
| k-shrinkage, k = 40 | 0.257 / 0.540 | 0.222 / 0.542 | 0.407 / 0.573 |
| oracle q95 | 0.144 / 0.434 | 0.144 / 0.450 | 0.144 / 0.409 |

**Table 3.** By lighting group, fixed t95 → MAT (mean FPR / TPR; n conditions).

| Group | n | wide ResNet-50-2 | ResNet-18 | DINOv2 ViT-S/14 |
|---|---|---|---|---|
| shift_* | 23 | 0.372/0.655 → 0.090/0.435 | 0.322/0.658 → 0.107/0.467 | 0.552/0.725 → 0.193/0.426 |
| overexposed | 8 | 0.230/0.500 → 0.097/0.383 | 0.224/0.450 → 0.164/0.425 | 0.249/0.425 → 0.100/0.317 |
| underexposed | 8 | 0.166/0.408 → 0.098/0.408 | 0.097/0.450 → 0.157/0.417 | 0.277/0.483 → 0.131/0.358 |


**Table 4.** Label-free trigger: anchor (MAT) only when u25 exceeds the stated quantile of the 39 conditions (u25 = q25 of the condition's unlabeled scores minus q25 of regular calibration scores). Mean FPR / TPR.

| Policy (fraction anchored) | wide ResNet-50-2 | ResNet-18 | DINOv2 ViT-S/14 |
|---|---|---|---|
| fixed (0/39) | 0.300 / 0.573 | 0.256 / 0.573 | 0.433 / 0.614 |
| trigger, top 10/39 | 0.194 / 0.504 | 0.143 / 0.479 | 0.278 / 0.485 |
| trigger, top 20/39 | 0.106 / 0.415 | 0.104 / 0.438 | 0.188 / 0.403 |
| MAT (39/39) | 0.093 / 0.419 | 0.129 / 0.448 | 0.161 / 0.390 |


**Table 5.** Bootstrap 95% confidence intervals (B = 1,000, resampling the 39 non-regular conditions) for mean FPR / TPR of the main policies.

| Policy | wide ResNet-50-2 | ResNet-18 | DINOv2 ViT-S/14 |
|---|---|---|---|
| fixed (0/39 anchored) | FPR [0.235, 0.371]; TPR [0.472, 0.675] | FPR [0.191, 0.325]; TPR [0.467, 0.674] | FPR [0.319, 0.550]; TPR [0.504, 0.713] |
| trigger, top 10/39 | FPR [0.133, 0.259]; TPR [0.398, 0.622] | FPR [0.100, 0.188]; TPR [0.367, 0.593] | FPR [0.204, 0.356]; TPR [0.388, 0.585] |
| trigger, top 20/39 | FPR [0.072, 0.147]; TPR [0.316, 0.508] | FPR [0.075, 0.145]; TPR [0.328, 0.540] | FPR [0.137, 0.249]; TPR [0.311, 0.492] |
| MAT (39/39 anchored) | FPR [0.064, 0.123]; TPR [0.321, 0.503] | FPR [0.091, 0.165]; TPR [0.347, 0.550] | FPR [0.121, 0.199]; TPR [0.311, 0.474] |

## Data and code availability

MVTec AD 2 is public (https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2). The processed tables and the scripts that generate every table and figure are in the project repository (https://github.com/rem540/lighting-shift-operating-point). The per-image scores and the 28×28 distance maps for the three backbones and three splits are available from the corresponding author and will be released upon acceptance, as are the trained memory banks.

## Disclosures

The author declares that there are no financial interests, commercial affiliations, or other potential conflicts of interest that could have influenced the objectivity of this research or the writing of this paper. AI tools were used to assist with writing and debugging the analysis code, with checking statistics, and with language editing. The author designed the research, verified all data and results, and takes full responsibility for the content.

## Funding

This research received no external funding.

## References

[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD — a comprehensive real-world dataset for unsupervised anomaly detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 9584–9592 (2019).

[2] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, "The MVTec anomaly detection dataset: a comprehensive real-world dataset for unsupervised anomaly detection," *International Journal of Computer Vision* 129(4), 1038–1059 (2021).

[3] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards total recall in industrial anomaly detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 14318–14328 (2022).

[4] T. Defard, A. Setkov, A. Loesch, and R. Audigier, "PaDiM: a patch distribution modeling framework for anomaly detection and localization," in *Proc. Int. Conf. Pattern Recognition (ICPR)*, 475–489 (2021).

[5] K. Batzner, L. Heckler, and R. König, "EfficientAD: accurate visual anomaly detection at millisecond-level latencies," in *Proc. IEEE/CVF Winter Conf. Applications of Computer Vision (WACV)* (2024).

[6] L. Heckler-Kram, J.-H. Neudeck, U. Scheler, R. König, and C. Steger, "The MVTec AD 2 dataset: advanced scenarios for unsupervised anomaly detection," *International Journal of Computer Vision* 134(4) (2026). https://doi.org/10.1007/s11263-026-02743-0

[7] S. Shang et al., "Paired photometric calibration for industrial visual anomaly detection," Research Square preprint (2026). https://doi.org/10.21203/rs.3.rs-11823478/v1

[8] A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," arXiv:2107.07511 (2021).

[9] I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," in *Advances in Neural Information Processing Systems (NeurIPS)* (2021).

[10] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learning Representations (ICLR)* (2019).

[11] S. Zagoruyko and N. Komodakis, "Wide residual networks," in *Proc. British Machine Vision Conf. (BMVC)* (2016).

[12] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 770–778 (2016).

[13] M. Oquab et al., "DINOv2: learning robust visual features without supervision," *Transactions on Machine Learning Research* (2024).

[14] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL Visual Object Classes (VOC) challenge," *International Journal of Computer Vision* 88(2), 303–338 (2010).
