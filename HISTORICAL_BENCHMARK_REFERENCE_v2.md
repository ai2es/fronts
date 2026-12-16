# FrontFinder Global — Historical Benchmark Reference (v2)

**Document ID:** `HISTORICAL_BENCHMARK_REFERENCE_v2.md`  
**Step:** Scientific Audit Step 2B — Targeted Scientific Errata and Historical Benchmark Corrections  
**Operational Reference Baseline:** `FFG-ORB-20261208`  
**Companion Audit Documents:** `SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md` (Step 2A), `SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md` (Step 2B)  

> **Scope & Status Notice:** All local model metrics compiled in this document are **transcribed historical results** traced directly to their original serialized artifacts. They are **not** new or corrected scientific verification results, nor are cross-model rows directly comparable where evaluation domains, periods, neighborhood kernels, contingency formulations, or calibration protocols differ. All local 2022 evaluations reused the validation months also used for checkpointing, early stopping, threshold tuning, and/or calibration fitting; independent test-year reevaluation under a unified verification protocol remains future work. Published 2023 and 2025 literature values are included strictly as **literature context**, not controlled comparisons with local GFS-trained models.

---

## 1. Model Inventory & Verified Parameter Counts

### 1.1 Local FrontFinder Global Models (`FFG-ORB-20261208`)

| Model Version | Architecture & Principal Ops | Input Tensor Shape | Output Classes | Trainable Params | Non-Trainable Params | Total Model Params | Excluded Optimizer State | Verification Provenance |
|---|---|---|---|---:|---:|---:|---|---|
| **`model_7`** | 4-level 3D U-Net 3+ (`filter_num=[16,32,64,128]`, `skip=16`, `agg=64`, `modules=2`, `3×3×3` Conv3D, LeakyReLU `α=0.3`, `L2=1e-4`, `deep_supervision=False`, `first_encoder_connections=True`, 93 layers: 26 Conv3D + 25 BN) | `(None, None, None, 5, 12)` (`128×128×5×12` crops; 12 GFS vars × 5 lvls) | 5 (`BG, CF, WF, SF, OF`) | **1,848,629** | **2,080** *(BN `moving_mean` + `moving_variance`)* | **1,850,709** *(replaces hardcoded `1,852,341`)* | Adam `optimizer_weights` group present in `model_7.h5` (excluded) | Read-only inspection of `model_config` embedded in `trained_model/model_7/model_7.h5` + cross-check of 102 float32 initializers (`1,848,629` BN-folded inference elements) in `trained_model/model_7/onnx/model_7_fp32.onnx`. |
| **`model_8`** | 4-level 3D U-Net 3+ (identical 93-layer graph to `model_7` except `En1_Conv3D_1` `in=18` [`+2,592`] and `sup1_Conv3D` `out=8` [`+5,187`]) | `(128, 128, 5, 18)` (18 GFS vars incl. 4 kinematic/baric + 2 6h tendencies × 5 lvls) | 8 (`BG, CF, WF, SF, OF, TROF, TT, DL`) | **1,856,408** | **2,080** *(BN `moving_mean` + `moving_variance`)* | **1,858,488** | Adam `optimizer_weights` group present in `model_8.h5` (excluded) | Read-only `model_config` inspection of `model_8.h5` + `1,856,408` float32 initializers in `model_8_fp32.onnx` + exact match to Keras `teacher.count_params() = 1,858,488` serialized in `trained_model/model_8_lite/eval_summary.json`. |
| **`model_9_trop`** | 4-level pure-2D U-Net 3+ (`filter_num=[16,32,64,128]`, `skip=16`, `agg=64`, `modules=2`, `3×3` Conv2D, LeakyReLU, `deep_supervision=False`) | `(144, 144, 16)` (`0.5°` continuous tropical belt `36.0°N–35.5°S`) | 4 (`BG, ITCZ, MT, TT`) | *Not split here* | *Not split here* | **620,372** | Excluded (`count_params()`) | Serialized Keras `model.count_params()` in `trained_model/model_9_trop/eval_summary.json`. |
| **`model_8_lite`** | Distilled 4-level pure-2D U-Net 3+ (`filter_num=[16,32,64,128]`, `skip=16`, `agg=64`, `modules=2`, `3×3` Conv2D, LeakyReLU, `deep_supervision=False`) | `(128, 128, 80)` (16 single-time GFS vars × 5 lvls flattened) | 8 (`BG, CF, WF, SF, OF, TROF, TT, DL`) | *Not split here* | *Not split here* | **631,896** | Excluded (`count_params()`) | Serialized Keras `student.count_params()` in `trained_model/model_8_lite/eval_summary.json`. |

**Resolution Note on `model_7` Parameter Count:** Every layer of `model_7.h5` and `model_8.h5` is identical across 91 of 93 layers. The exact difference is `2,592` (`En1_Conv3D_1`: `12` vs `18` input channels × `27 × 16`) + `5,187` (`sup1_Conv3D`: `5` vs `8` output classes × `[64 × 27 + 1]`) = `7,779` parameters (`1,858,488 − 7,779 = 1,850,709`). The previously reported `1,852,341` in `evaluation/generate_milestone_report.py` (L64) and `evaluation/master_benchmark_summary.json` (L20) was hardcoded and exceeded the true total parameter count by `+1,632`.

---

## 2. Published Literature Context (Not Controlled Comparisons)

Published benchmarks below were trained and evaluated on **multi-year ERA5 reanalysis** with different input variables, architectures, losses, and independent test years. They serve solely as published literature context and must not be interpreted as controlled comparisons against local single-year GFS-trained models.

### 2.1 Justin, Willingham, McGovern, & Allen (2023)
- **Citation:** Justin, A. D., C. Willingham, A. McGovern, and J. T. Allen (2023). *Toward Operational Real-Time Identification of Frontal Boundaries Using Machine Learning.* Artificial Intelligence for the Earth Systems. DOI: `10.1175/AIES-D-22-0052.1`.
- **Architecture & Data:** Uses **U-Net 3+ architectures** (not conventional U-Net) trained on ERA5 reanalysis and NOAA operational surface frontal analyses.
- **Important Attribution Distinction:** The scores below are the **best individual model CONUS CSI values reported in the 2023 abstract** at a nominal 250-km neighborhood, distinct from the three-model operational system results discussed in Justin et al. (2025). These 2023 values were previously misattributed to Justin et al. (2025) across local tables and reports.

| Boundary Class | Domain | Nominal Neighborhood | Published CSI (2023 Abstract, Best Individual Model) |
|---|---|---:|---:|
| Cold Front (CF) | CONUS | 250 km | **0.600** |
| Warm Front (WF) | CONUS | 250 km | **0.430** |
| Stationary Front (SF) | CONUS | 250 km | **0.480** |
| Occluded Front (OF) | CONUS | 250 km | **0.450** |
| Binary Front Identification (Front vs. No Front) | CONUS | 250 km | **0.710** |

### 2.2 Justin, McGovern, & Allen (2025) — *FrontFinder AI*
- **Citation:** Justin, A. D., A. McGovern, and J. T. Allen (2025). *FrontFinder AI: Efficient Identification of Frontal Boundaries over the Continental United States and NOAA's Unified Surface Analysis Domain Using the UNET3+ Model Architecture.* Artificial Intelligence for the Earth Systems, 4(1), e240043. DOI: `10.1175/AIES-D-24-0043.1`. Full publication: https://repository.library.noaa.gov/view/noaa/70211/noaa_70211_DS1.pdf.
- **Architecture & Methodology (Verified from Primary Publication):**
  - **Model:** 3D U-Net 3+ with **principal `5×5×5` convolutions**, **GELU** activation, **deep supervision**, and **Fractions Skill Score-based loss**.
  - **Parameter Count:** **Unverified** *(exact trainable/total parameter count is not verified from the primary publication; do not use the previously assumed `1,850,000` placeholder)*.
  - **Inputs & Dimensions:** **10 predictor channels across 5 vertical levels** from **ERA5 at `0.25°` resolution**; training crop dimensions **`128 × 128 × 5 × 10`** (Figure 1 illustrates a `288 × 128 × 5 × 10` input example; horizontal dimensions can vary subject to architecture constraints).
  - **Output Classes:** **6 classes** including background (`BG, CF, WF, SF, OF, DL`).
  - **Data Split:** Training years **`2008–2017` and `2020`**; validation year **`2018`**; independent test year **`2019`**.
  - **Neighborhood Verification Note:** The publication approximates `0.25°` grid spacing as `25 km` for its neighborhood verification radii (`50, 100, 250 km`); it should **not** be described as necessarily using exact geodesic distances.

#### Published CSI Scores — Justin et al. (2025), Table 4 (p. 4, Independent Test Year 2019)

| Boundary Class | CONUS 50 km | CONUS 100 km | CONUS 250 km | USAD 50 km | USAD 100 km | USAD 250 km |
|---|---:|---:|---:|---:|---:|---:|
| **CF** | 0.507 | 0.627 | **0.682** | 0.466 | 0.586 | **0.645** |
| **WF** | 0.311 | 0.426 | **0.505** | 0.313 | 0.417 | **0.480** |
| **SF** | 0.361 | 0.458 | **0.510** | 0.263 | 0.339 | **0.385** |
| **OF** | 0.386 | 0.491 | **0.541** | 0.353 | 0.469 | **0.540** |
| **DL** | 0.487 | 0.624 | **0.662** | N/A *(not reported)* | N/A *(not reported)* | N/A *(not reported)* |

---

## 3. Historical Local Evaluation Protocols (Why Cross-Model Metrics Are Non-Standardized)

The table below documents exact methodological differences across the four historical local evaluation scripts. Because domains, periods, neighborhood kernels, dilation symmetry, frequency-bias definitions, threshold grids, and ECE protocols all vary, rows across Sections 4–7 are **not standardized apples-to-apples scientific comparisons**.

| Protocol Element | `model_7` (`evaluation/evaluate_gfs_model.py`, `fit_isotonic_calibrator.py`) | `model_8` (`phase2/evaluate_model_v2.py`) | `model_9_trop` (`phase3/train_tropical_model.py`) | `model_8_lite` (`phase4/distill_model8_lite.py`) |
|---|---|---|---|---|
| **Training Period & Cadence** | 2021 GFS (see `model_7_properties.txt`) | 6 months 2021 (`04,05,07,08,10,12`), **6-hourly (`00/06/12/18Z`)**, 740 snapshots | 6 months 2021 (`01,04,07,08,10,12`), **12-hourly (`00/12Z`)**, ~368–370 snapshots | Same 740 6-hourly 2021 snapshots as `model_8` |
| **Validation / Eval Period** | `202207`, `202212` (`00Z` daily; 62 days total; reused for validation/calibration) | `202205` (31d), `202207` (30d, 1 day missing in `phase2_data`), `202212` (31d); `00/12Z` (184 files) for training val; **`00Z` only (92 days)** for eval/calibration | `202201` (31d) + `202207` (31d) = 62 `00Z` snapshots (reused for `ModelCheckpoint`, `EarlyStopping`, threshold tuning, calibration) | Same 92 `00Z` 2022 days (`202205/07/12`) reused for `val_macro_csi` checkpointing, thresholding, calibration |
| **Reference Labels** | Human NOAA XMLs (`MERGED-F`: CF, WF, SF, OF; XML iteration order) | Human NOAA XMLs (3-tier rasterization; 7-level 3×3 training dilation; undilated for eval) | **Hybrid:** `ITCZ` & `MT` = 100% synthetic GFS physical rules; `TT` = NOAA XML (`±0.5°` pre-dilated) inside NOAA domain + synthetic rules outside; separate human-only NOAA `TT` eval in `202207` | Same NOAA XML `Y_*.npy` as `model_8` |
| **Geographic Domain Bounds** | `Full`: `130.0°–359.75°E, 0.25°–80.0°N`<br>`CONUS`: `228.0°–299.75°E, 25.0°–56.75°N` | `Full`: `130.0°–359.75°E, 0.25°–80.0°N`<br>`CONUS`: `228.0°–299.75°E, 25.0°–56.75°N` | `Tropical`: `0.0°–359.5°E, 36.0°N–35.5°S` (`0.5°`)<br>`NOAA Trop`: `130.0°–360.0°E, 0.0°–36.0°N` | `Full`: `130.0°–359.75°E, 0.25°–80.0°N`<br>**`CONUS` (shifted):** `230.0°–299.75°E, 20.25°–55.0°N` (`slice(400,680), slice(100,240)`) |
| **Neighborhood Kernel Geometry** | Square box `max_pool2d` in pixel space (`k=5,9,13,17,21` for nominal `50..250 km`; `250 km` = `±10 px = ±2.5° ≈ ±278 km` N-S, ignoring `cos(lat)` & diagonals) | Same square box `max_pool2d` (`k=5,9,13,17,21`; `250 km` = `±10 px = ±2.5°`) | Circular-lon square box `maximum_filter` at `0.5°` (`r=2,3,4` → `k=5,7,9` for nominal `110,165,220 km`; `±4 px = ±2.0° ≈ ±222 km` N-S, on top of `±0.5°` label dilation) | Square box `maximum_filter` (`r=4` [`k=9`] for `100 km`, **`r=9` [`k=19`, `±2.25°`] for `250 km`** — differs from `model_7/8` `k=21`!) |
| **Contingency & FB Formula** | **Asymmetric single-sided dilation:** `TP = pred & dil(gt)`, `FP = pred & ~dil(gt)`, `FN = ~pred & gt_undil`; `FB = POD / SR = (TP+FP)/(TP+FN)` | Identical asymmetric single-sided dilation & `FB = POD / SR` | **Symmetric bidirectional dilation:** `hp = pred & dil(gt)`, `ht = gt & dil(pred)`, `CSI = 1/(1/POD + 1/SR - 1)`; **`FB = total_pred / total_gt_undil`** | Identical symmetric bidirectional dilation & **`FB = total_pred / total_gt_undil`** |
| **Threshold Search Grid** | `0.02–0.98`, step `0.02` (49 thresholds, maximized on eval set) | `0.02–0.98`, step `0.02` (49 thresholds, maximized on eval set) | `0.10–0.90`, step `0.05` (17 thresholds, maximized on eval set) | **`0.15–0.85`, step `0.05`** (15 thresholds; all active classes hit the `0.15` floor!) |
| **Calibration / ECE Protocol** | Isotonic LUT fit on 100% of 2022 val; ECE checked on **odd→even consecutive days** over **active bins `>= 0.02`** only | Isotonic LUT fit on 100% of 2022 val; ECE checked on **odd→even consecutive days** over **active bins `>= 0.02`** only | Isotonic LUT fit on 100% of 2022 val; 15-bin ECE over **all pixels `[0, 1]`**, evaluated **100% in-sample** | Isotonic LUT fit on 100% of 2022 val; 15-bin ECE over **all pixels `[0, 1]`**, evaluated **100% in-sample** |

---

## 4. Historical Local Benchmark Results — `model_7` (Phase 0 / Phase 1)

**Source Artifacts:** `trained_model/model_7/statistics/model_7_summary_metrics_{202207,202212}{,_conus}.csv`, `trained_model/model_7/calibration_summary.json`.  
**Evaluation Period:** July + December 2022 (`202207`, `202212`, `00Z` daily, 62 days total). No May 2022 evaluation exists for `model_7`.

### 4.1 `model_7` CONUS Domain (`228.0°–299.75°E, 25.0°–56.75°N`, Nominal 250 km = `k=21`)

*Pooled contingency-table metrics and unweighted monthly averages are kept strictly separate below.*

| Class | Jul 2022 CSI (`best_thr`) | Dec 2022 CSI (`best_thr`) | Unweighted Mean `(Jul+Dec)/2` CSI *(reported in Table 1)* | **Pooled Jul+Dec CSI** (`calibration_summary.json`) | Pooled POD / FAR / FB | Pooled `best_raw_thr` | Odd→Even Active-Bin (`>=0.02`) ECE (`Raw -> Cal`) |
|---|---:|---:|---:|---:|---|---:|---|
| **CF** | 0.5944 (`0.02`) | 0.6984 (`0.02`) | **0.6464** (`0.646`) | **0.6519** | 0.8169 / 0.2367 / 1.0702 | 0.02 | `0.2340 -> 0.0233` |
| **WF** | 0.2381 (`0.02`) | 0.4679 (`0.02`) | **0.3530** (`0.353`) | **0.3993** | 0.6197 / 0.4712 / 1.1718 | 0.02 | `0.4037 -> 0.0966` |
| **SF** | 0.4367 (`0.14`) | 0.5380 (`0.18`) | **0.4874** *(note: rounds to `0.487`, previously reported `0.488`)* | **0.4964** | 0.7209 / 0.3853 / 1.1728 | 0.18 | `0.3352 -> 0.0188` |
| **OF** | 0.5621 (`0.04`) | 0.7120 (`0.36`) | **0.6370** (`0.637`) | **0.6709** | 0.7885 / 0.1820 / 0.9639 | 0.22 | `0.2065 -> 0.0876` |
| **4-Class Mean ECE** | — | — | — | — | — | — | **`0.2949 -> 0.0566`** |

### 4.2 `model_7` Full NOAA Domain (`130.0°–359.75°E, 0.25°–80.0°N`, Nominal 250 km = `k=21`)

| Class | Jul 2022 CSI (`best_thr`) | Dec 2022 CSI (`best_thr`) | Unweighted Mean `(Jul+Dec)/2` CSI | **Pooled Jul+Dec CSI** (`calibration_summary.json`) | Pooled POD / FAR / FB | Pooled `best_raw_thr` | Odd→Even Active-Bin (`>=0.02`) ECE (`Raw -> Cal`) |
|---|---:|---:|---:|---:|---|---:|---|
| **CF** | 0.6355 (`0.04`) | 0.6864 (`0.46`) | **0.6610** | **0.6606** | 0.8058 / 0.2143 / 1.0255 | 0.18 | `0.2286 -> 0.0229` |
| **WF** | 0.5642 (`0.70`) | 0.5337 (`0.14`) | **0.5489** | **0.5499** | 0.7224 / 0.3029 / 1.0363 | 0.14 | `0.2922 -> 0.0390` |
| **SF** | 0.4201 (`0.90`) | 0.4384 (`0.12`) | **0.4293** | **0.4239** | 0.6666 / 0.4622 / 1.2395 | 0.40 | `0.3598 -> 0.0122` |
| **OF** | 0.6334 (`0.06`) | 0.6382 (`0.90`) | **0.6358** | **0.6290** | 0.7850 / 0.2400 / 1.0329 | 0.84 | `0.2771 -> 0.0205` |
| **4-Class Mean ECE** | — | — | — | — | — | — | **`0.2894 -> 0.0237`** *(reported `0.2895 -> 0.0238` in Fig 1d)* |

---

## 5. Historical Local Benchmark Results — `model_8` (Phase 2)

**Source Artifacts:** `trained_model/model_8/statistics/model_8_summary_metrics_{202205,202207,202212,all_seasons}{,_conus}.csv`, `trained_model/model_8/calibration_summary.json`.  
**Evaluation Periods:** Kept strictly separate below — **2-Season (`202207 + 202212`, 61 `00Z` days)** vs **3-Season Pooled (`202205 + 202207 + 202212`, 92 `00Z` days)**. Note `202207` contains 30 days (60 files) in `phase2_data`.

### 5.1 `model_8` CONUS Domain (`228.0°–299.75°E, 25.0°–56.75°N`, Nominal 250 km = `k=21`)

#### A. Per-Month & 2-Season (`Jul+Dec`) Unweighted Averages (CONUS 250 km)

| Class | May 2022 CSI (`gt_px`) | Jul 2022 CSI (`gt_px`) | Dec 2022 CSI (`gt_px`) | **Unweighted 2-Season `(Jul+Dec)/2` CSI** | Notes on Historical Corrections |
|---|---:|---:|---:|---:|---|
| **CF** | 0.8180 (`7,507`) | 0.7014 (`6,030`) | 0.8337 (`8,802`) | **0.7676** (`0.768`) | Matches `m8_conus_jd` `CF`. |
| **WF** | 0.5315 (`2,533`) | 0.5361 (`1,982`) | 0.5673 (`2,128`) | **0.5517** (`0.552`) | Matches `m8_conus_jd` `WF`. |
| **SF** | 0.6746 (`8,229`) | 0.6021 (`7,501`) | 0.6880 (`9,923`) | **0.6451** (`0.645`) | Matches `m8_conus_jd` `SF`. |
| **OF** | 0.7294 (`1,040`) | 0.7982 (`964`) | 0.7879 (`1,144`) | **0.7931** (`0.793`) | Matches `m8_conus_jd` `OF`. |
| **TROF** | 0.6400 (`13,701`) | 0.7225 (`15,610`) | 0.6485 (`12,872`) | **0.6855** (`0.686`) | **Correction:** `m8_conus_jd` previously listed 3-season `0.666` here. |
| **TT** | **N/A** (`0`) | **N/A** (`0`) | **N/A** (`0`) | **N/A** (`0` GT px) | **Correction:** Previously misattributed Full-domain Jul 2022 `0.314` to CONUS. |
| **DL** | 0.9493 (`905`) | **N/A** (`0`) | 0.0000 (`45`) | **0.0000** *(Dec only; Jul has `0` GT px)* | **Correction:** Previously listed 3-season `0.883` under Jul+Dec; Dec had `45` GT px with zero detection at evaluated operating points (`thr=0.02`), which does not imply drylines cannot be detected in winter generally. |

#### B. 3-Season Pooled (`May+Jul+Dec`, 92 Days) — CONUS (`50, 150, 250 km`)

| Class | Total `gt_pixels` | 50 km CSI | 150 km CSI | **250 km CSI** | 250 km POD / FAR / FB | 250 km `best_raw_thr` | 250 km Odd→Even Active-Bin (`>=0.02`) ECE (`Raw -> Cal`) |
|---|---:|---:|---:|---:|---|---:|---|
| **CF** | 22,339 | 0.4966 | 0.7258 | **0.7864** | 0.9086 / 0.1460 / 1.0639 | 0.34 | `0.3614 -> 0.0269` |
| **WF** | 6,643 | 0.2820 | 0.4665 | **0.5400** | 0.8176 / 0.3860 / 1.3316 | 0.36 | `0.2469 -> 0.0253` |
| **SF** | 25,653 | 0.3431 | 0.5660 | **0.6533** | 0.8832 / 0.2849 / 1.2351 | 0.32 | `0.3036 -> 0.0180` |
| **OF** | 3,148 | 0.5046 | 0.7113 | **0.7650** | 0.9043 / 0.1677 / 1.0865 | 0.10 | `0.4371 -> 0.0417` |
| **TROF** | 42,183 | 0.2983 | 0.5441 | **0.6660** | 0.8907 / 0.2748 / 1.2281 | 0.46 | `0.1974 -> 0.0122` |
| **TT** | 0 | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** | **N/A** |
| **DL** | 950 | 0.6321 | 0.8562 | **0.8832** | 0.9536 / 0.0772 / 1.0334 | 0.26 | `0.3592 -> 0.1567` |
| **6-Class Mean ECE (incl. DL)** | — | — | — | — | — | — | **`0.3176 -> 0.0468`** *(5-class excl. DL: `0.3093 -> 0.0248`)* |

*(Note: `model_8/calibration_summary.json` rounds per-class CONUS 250 km ECE to 4 decimals: `CF 0.3614->0.0269, WF 0.2469->0.0253, SF 0.3036->0.0180, OF 0.4371->0.0417, TROF 0.1974->0.0122, DL 0.3592->0.1567`; mean = `0.3176 -> 0.0468`.)*

### 5.2 `model_8` Full NOAA Domain (`130.0°–359.75°E, 0.25°–80.0°N`, Nominal 250 km = `k=21`)

| Class | May 2022 CSI (`gt_px`) | Jul 2022 CSI (`gt_px`) | Dec 2022 CSI (`gt_px`) | Unweighted `(Jul+Dec)/2` CSI | **3-Season Pooled CSI (`gt_px`)** | 3-Season POD / FAR / FB | 3-Season `best_raw_thr` | 3-Season Odd→Even Active-Bin (`>=0.02`) ECE (`Raw -> Cal`) |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **CF** | 0.7589 (`32,115`) | 0.7320 (`26,509`) | 0.7588 (`39,018`) | 0.7454 | **0.7512** (`97,642`) | 0.8777 / 0.1610 / 1.0461 | 0.46 | `0.3023 -> 0.0155` |
| **WF** | 0.6081 (`11,629`) | 0.6253 (`12,330`) | 0.6175 (`13,209`) | 0.6214 | **0.6147** (`37,168`) | 0.7972 / 0.2714 / 1.0940 | 0.60 | `0.2064 -> 0.0157` |
| **SF** | 0.5659 (`27,908`) | 0.5434 (`26,938`) | 0.6105 (`35,295`) | 0.5769 | **0.5720** (`90,141`) | 0.8214 / 0.3468 / 1.2574 | 0.38 | `0.1865 -> 0.0097` |
| **OF** | 0.6804 (`10,843`) | 0.7375 (`8,730`) | 0.7441 (`14,024`) | 0.7408 | **0.7202** (`33,597`) | 0.8712 / 0.1939 / 1.0808 | 0.42 | `0.3282 -> 0.0171` |
| **TROF** | 0.5257 (`46,889`) | 0.5900 (`50,008`) | 0.4962 (`49,606`) | 0.5431 | **0.5361** (`146,503`) | 0.8160 / 0.3902 / 1.3381 | 0.44 | `0.1095 -> 0.0038` |
| **TT** | 0.1380 (`1,948`) | **0.3141** (`8,323`) | **N/A** (`0`) | **0.3141** *(Jul only)* | **0.2695** (`10,271`) | 0.6334 / 0.6807 / 1.9839 | 0.52 | `0.1200 -> 0.0030` |
| **DL** | 0.9492 (`905`) | **N/A** (`0`) | 0.0000 (`45`) | 0.0000 *(Dec only)* | **0.8834** (`950`) | 0.9537 / 0.0771 / 1.0333 | 0.26 | `0.3557 -> 0.1473` |
| **7-Class Mean ECE** | — | — | — | — | — | — | — | **`0.2298 -> 0.0303`** *(replaces unsupported `0.089 -> 0.008` in Fig 1d)* |

*(Note: `model_8` 7-class Full mean ECE at tighter radii is `50 km: 0.1183 -> 0.0154`, `100 km: 0.1171 -> 0.0185`, `150 km: 0.1683 -> 0.0230`, `200 km: 0.2028 -> 0.0277`. None corresponds to the hardcoded `0.089 -> 0.008` in Figure 1 Panel D.)*

---

## 6. Historical Local Benchmark Results — `model_9_trop` (Phase 3)

**Source Artifacts:** `trained_model/model_9_trop/eval_summary.json`, `trained_model/model_9_trop/onnx/model_9_trop_runtime_meta.json`.  
**Evaluation Period:** `202201` (Austral Summer, 31 `00Z` days) + `202207` (Boreal Summer, 31 `00Z` days) = 62 snapshots (`0.5°` tropical belt `36.0°N–35.5°S`, `0.0°–359.5°E`; symmetric bidirectional square-box dilation `r=4` [`k=9`, `±2.0°`] for nominal `220 km`; `FB = total_pred / total_gt`).

> **Critical Label & Calibration Distinction:** `ITCZ`, `MT`, and non-NOAA `TT` targets are **synthetic physical-rule pseudo-labels** computed deterministically from the same GFS input predictors fed to `model_9_trop`. Only the bottom row (**Human NOAA `TROPICAL_TROF` in `202207`**) evaluates against human-analyzed boundaries. All `model_9_trop` ECE values below are **in-sample 15-bin all-pixel (`[0, 1]`) fit diagnostics**, not out-of-sample calibration metrics.

| Class & Target Type | Domain & Period | 110 km (`r=2`) CSI | 165 km (`r=3`) CSI | **220 km (`r=4`) CSI** | 220 km POD / FAR / `FB (pred/gt)` | `best_thr` | In-Sample All-Pixel ECE (`Raw -> Cal`) |
|---|---|---:|---:|---:|---|---:|---|
| **ITCZ / NETWC** *(synthetic GFS rule)* | Global Trop (`Jan+Jul 2022`) | 0.8716 | 0.8855 | **0.8950** | 0.9640 / 0.0749 / 0.916 | 0.90 | `0.04860 -> 0.00540` |
| — Austral Summer subset | Global Trop (`202201`) | — | — | 0.8520 | 0.9551 / 0.1112 / 0.869 | 0.90 | — |
| — Boreal Summer subset | Global Trop (`202207`) | — | — | 0.9242 | 0.9746 / 0.0531 / 0.961 | 0.90 | — |
| **Monsoonal Trough (MT)** *(synthetic GFS rule)* | Global Trop (`Jan+Jul 2022`) | 0.9153 | 0.9271 | **0.9344** | 0.9765 / 0.0445 / 0.928 | 0.90 | `0.02153 -> 0.00119` |
| — Austral Summer subset | Global Trop (`202201`) | — | — | 0.9261 | 0.9710 / 0.0475 / 0.929 | 0.90 | — |
| — Boreal Summer subset | Global Trop (`202207`) | — | — | 0.9437 | 0.9825 / 0.0407 / 0.927 | 0.90 | — |
| **Global Tropical Wave (TT)** *(hybrid: NOAA XML + synthetic rules outside NOAA)* | Global Trop (`Jan+Jul 2022`) | 0.3198 | 0.3820 | **0.4322** | 0.6641 / 0.4470 / 1.681 | 0.15 | `0.01135 -> 0.00232` |
| — Austral Summer subset *(synthetic outside NOAA)* | Global Trop (`202201`) | — | — | 0.5718 | 0.7204 / 0.2647 / 1.076 | 0.40 | — |
| — Boreal Summer subset *(hybrid)* | Global Trop (`202207`) | — | — | 0.4189 | 0.6641 / 0.4685 / 1.770 | 0.15 | — |
| **Human NOAA `TROPICAL_TROF` (TT)** *(human XML, `±0.5°` pre-dilated)* | NOAA Trop (`130°–360°E, 0°–36°N`, **`202207` only**) | — | — | **0.4159** | 0.6359 / 0.4549 / 1.733 | 0.15 | *(not separately computed)* |
| **3-Class Mean ECE (In-Sample All-Pixel)** | Global Trop (`Jan+Jul 2022`) | — | — | — | — | — | **`0.02716 -> 0.00297`** |

---

## 7. Historical Local Benchmark Results — `model_8_lite` (Phase 4 Distilled 2D Browser Model)

**Source Artifacts:** `trained_model/model_8_lite/eval_summary.json`, `trained_model/model_8_lite/onnx/model_8_lite_runtime_meta.json`.  
**Protocol Caveats:** Uses **shifted CONUS box** (`230.0°–299.75°E, 20.25°–55.0°N`), **`r=9` (`k=19`, `±2.25°`)** square box for nominal `250 km`, **symmetric bidirectional dilation**, **`FB = total_pred / total_gt`**, threshold search floor **`0.15`** (every active class hit `0.15`!), and **100% in-sample all-pixel (`[0, 1]`) 15-bin ECE**.

### 7.1 `model_8_lite` Historical CSI / POD / FAR / FB (Nominal 250 km = `k=19`)

| Class | CONUS 2-Season `Jul+Dec` CSI (`thr`) | CONUS `May` CSI (`thr`) | **CONUS 3-Season Pooled CSI (`thr`)** | CONUS 3-Season POD / FAR / `FB (pred/gt)` | **Full 3-Season Pooled CSI (`thr`)** | Full `Jul` CSI | Full 3-Season POD / FAR / `FB (pred/gt)` |
|---|---:|---:|---:|---|---:|---:|---|
| **CF** | 0.6532 (`0.15`) | 0.6803 (`0.15`) | **0.6624** (`0.15`) | 0.7289 / 0.1213 / 7.638 | **0.6174** (`0.15`) | 0.6061 | 0.6746 / 0.1208 / 7.571 |
| **WF** | 0.3855 (`0.15`) | 0.3788 (`0.15`) | **0.3828** (`0.15`) | 0.4534 / 0.2896 / 6.500 | **0.4767** (`0.15`) | 0.4892 | 0.5469 / 0.2123 / 6.271 |
| **SF** | 0.5373 (`0.15`) | 0.5467 (`0.15`) | **0.5373** (`0.15`) | 0.6579 / 0.2545 / 11.306 | **0.4547** (`0.15`) | 0.4404 | 0.5831 / 0.3264 / 10.677 |
| **OF** | 0.5550 (`0.15`) | 0.4097 (`0.15`) | **0.5073** (`0.15`) | 0.5256 / 0.0642 / 3.071 | **0.6080** (`0.15`) | 0.6305 | 0.6578 / 0.1105 / 4.217 |
| **TROF** | 0.5622 (`0.15`) | 0.5446 (`0.15`) | **0.5565** (`0.15`) | 0.7429 / 0.3106 / 13.204 | **0.3951** (`0.15`) | 0.4272 | 0.6254 / 0.4824 / 15.658 |
| **TT** | 0.0751 *(shifted box reaches `20.25°N`)* | 0.0235 | 0.0641 (`0.15`) | 0.2640 / 0.9219 / 24.968 | **0.0956** (`0.15`) | 0.1180 | 0.3712 / 0.8859 / 81.855 |
| **DL** | 0.0000 (`0.40`, `0` detections) | 0.0000 (`0.40`) | **0.0000** (`0.40`) | 0.0000 / 1.0000 / 0.000 | **0.0000** (`0.40`) | **N/A** *(0 GT px)* | 0.0000 / 1.0000 / 0.000 |

**Note on Historical Zero Dryline Detection (`DL CSI = 0.000`):** Across all evaluated 2022 subsets and the `[0.15, 0.85]` threshold search grid, `model_8_lite` produced zero positive dryline detections (`POD = 0.0, FAR = 1.0, FB = 0.0`). This reflects a historical training/distillation failure mode at the evaluated operating points—not proof that a 2D or single-file neural network cannot detect drylines under appropriate training, sampling, or loss design.

**Note on Teacher Skill Retention:** Comparing historical `model_8_lite` CONUS 3-season CSI (`0.6624, 0.3828, 0.5373, 0.5073, 0.5565, 0.0000`) against `model_8` CONUS 3-season CSI (`0.7864, 0.5400, 0.6533, 0.7650, 0.6660, 0.8832`) corresponds to raw ratios of `84.2% (CF), 70.9% (WF), 82.2% (SF), 66.3% (OF), 83.6% (TROF), 0.0% (DL)` (and even these ratios are non-standardized due to differing CONUS domains, radii, and CSI formulas). Claims of `~99%` teacher skill retention are unsupported by these artifacts.

### 7.2 `model_8_lite` In-Sample All-Pixel 15-Bin ECE (Nominal 250 km = `k=19`)

| Class | Full 250 km In-Sample ECE (`Raw -> Cal`) | CONUS (Shifted) 250 km In-Sample ECE (`Raw -> Cal`) | Included in Fig 1d "6-Class Avg" (`0.0499 -> 0.0050`)? |
|---|---|---|---|
| **CF** | `0.06841 -> 0.00660` | `0.07577 -> 0.00580` | Yes |
| **WF** | `0.03349 -> 0.00622` | `0.03448 -> 0.00297` | Yes |
| **SF** | `0.04356 -> 0.00099` | `0.07645 -> 0.00215` | Yes |
| **OF** | `0.02867 -> 0.01122` | `0.01480 -> 0.00334` | Yes |
| **TROF** | `0.07509 -> 0.00009` | `0.09777 -> 0.00018` | Yes |
| **TT** | `0.13183 -> 0.00003` | `0.12352 -> 0.00002` | **No** *(excluded despite "6-Class" label!)* |
| **DL** | `0.00098 -> 0.00000` | `0.00507 -> 0.00001` | **No** |
| **5-Class Mean (`CF–TROF`)** | **`0.04984 -> 0.00502`** | `0.05985 -> 0.00289` | *(This 5-class Full mean is what Fig 1d mislabeled "6-Class Avg")* |
| **6-Class Mean (`CF–TT`)** | `0.06351 -> 0.00419` | `0.07047 -> 0.00241` | — |
| **7-Class Mean (`CF–DL`)** | `0.05458 -> 0.00359` | `0.06112 -> 0.00207` | — |

---

## 8. Hardware, ONNX Precision Parity & Runtime Reference

**Source Artifacts:** `trained_model/model_7/onnx/onnx_benchmark.json`, `trained_model/model_8/onnx/onnx_benchmark.json`, `trained_model/model_9_trop/eval_summary.json`, `trained_model/model_8_lite/eval_summary.json`, `Phase 1 Global Onnx Report.pdf`, `Phase 4 Offline Browser Report.pdf`, `Phase 4 Offline Browser Report - Updated.pdf`, `FrontFinder AI - Meteorologist User Guide.pdf`.

### 8.1 ONNX Export Numerical Parity (Tile-Level Only; Full-Dataset INT8 CSI Unverified)

| Model & Variant | File Size | Active Provider in Benchmark | Sample Size | Tile Latency | Prob MAE vs TF/Keras | 99th-Pct Diff | **Max Abs Diff** |
|---|---:|---|---:|---:|---:|---:|---:|
| `model_7` Keras `.h5` (w/ Adam) | 22.59 MB | TensorFlow GPU | 4 tiles | 77.5 ms | 0.000000 | 0.00000 | 0.00000 |
| `model_7` ONNX FP32 | 7.46 MB | CPU *(note: `ORT_FP32_CUDA` also fell back to CPU, 738.4 ms)* | 4 tiles | 734.5 ms | 0.000000 | 0.00000 | 0.00003 |
| `model_7` ONNX FP16 | 3.79 MB | CPU *(`ORT_FP16_CUDA` fell back to CPU, 819.1 ms)* | 4 tiles | 820.1 ms | 0.000091 | 0.00047 | 0.08796 |
| `model_7` ONNX INT8 (QDQ) | 2.03 MB | CPU | 4 tiles | 176.9 ms | **0.000766** *(Table 4 erroneously listed `~0.0016`)* | 0.00708 | **0.67582** |
| `model_8` Keras `.h5` (w/ Adam) | 22.69 MB | TensorFlow GPU | 4 tiles | 83.4 ms | 0.000000 | 0.00000 | 0.00000 |
| `model_8` ONNX FP32 | 7.49 MB | CPU *(`ORT_FP32_CUDA` fell back to CPU, 706.5 ms)* | 4 tiles | 707.5 ms | 0.000000 | 0.00000 | 0.00002 |
| `model_8` ONNX FP16 | 3.81 MB | CPU *(`ORT_FP16_CUDA` fell back to CPU, 799.2 ms)* | 4 tiles | 797.5 ms | 0.000177 | 0.00297 | 0.02351 |
| `model_8` ONNX INT8 (QDQ) | 2.04 MB | CPU | 4 tiles | 207.9 ms | **0.001586** | 0.03048 | **0.18937** |
| `model_9_trop` ONNX FP32 | 2.41 MiB (2.53 MB) | CPU | 8 tiles | 33.44 ms | 0.000000 | — | 0.00003 |
| `model_9_trop` ONNX FP16 | 1.25 MiB (1.31 MB) | CPU | 8 tiles | 61.42 ms | 0.000040 | — | 0.06618 |
| `model_9_trop` ONNX INT8 (QDQ) | 0.76 MiB (0.80 MB) | CPU | 8 tiles | 18.54 ms | **0.001597** | — | **0.87245** |
| `model_8_lite` ONNX FP32 | 2.46 MiB (2.58 MB) | CPU | 8 tiles | 20.0 ms | **0.000000** | — | 0.000002 |
| `model_8_lite` ONNX FP16 | 1.28 MiB (1.34 MB) | CPU | 8 tiles | 36.3 ms | **0.000133** | — | 0.009961 |
| `model_8_lite` ONNX INT8 (QDQ) | 0.77 MiB (0.81 MB) | CPU | 8 tiles | 13.3 ms | **0.003682** | — | **0.118886** |

### 8.2 Browser Deployment Modes & Runtimes (Reconciled)

| Deployment Mode | Launch Mechanism | Active ONNX Models & Precision | Measured End-to-End Global Runtime (27 MB GFS GRIB2, `stride=96`) | GRIB2 Decoder Templates Supported (`web_app/js/grib2_decoder.js`) |
|---|---|---|---|---|
| **Offline Browser PWA (localhost/HTTPS w/ COOP+COEP)** | `python phase4/setup_webapp.py --serve 8765` | WebGPU: `model_8_lite_fp16` + `model_9_trop_fp16` (`2.53 MiB` / `2.65 MB`, `MAE = 0.000133 / 0.000040`) | **12.98 s** (`~13.0 s`) | WMO Templates `5.0` (Simple), `5.2` (Complex), `5.3` (Complex + 1st/2nd-order Spatial Differencing) only. **No IEEE (`5.4`) and no JPEG-2000 (`5.40`).** |
| **Offline Browser PWA (WASM multi-threaded CPU)** | Localhost/HTTPS w/ COOP+COEP (WASM backend) | Multi-threaded SIMD WASM: `model_8_lite_fp32` + `model_9_trop_fp32` (`4.87 MiB` / `5.11 MB`, `MAE = 0.000000`) | **13.38 s** (`~13.4 s`) | Same (`5.0, 5.2, 5.3` only) |
| **Standalone Double-Click HTML (`file://`)** | Double-click `FrontFinder_Standalone.html` | Single-threaded SIMD WASM FP32 (`4.87 MiB`, `MAE = 0.000000`; WebGPU/SharedArrayBuffer unavailable over `file://`) | **30.7 s** *(User Guide: `~25–35 s`; `~14 s` NH+Tropics only)* | Same (`5.0, 5.2, 5.3` only) |

---

## 9. Operational Classification Thresholds vs. Historical Evaluation Thresholds

Historical evaluation metrics in Sections 4–7 were computed at pixel-level thresholds maximizing validation-set CSI. Operational vectorization/skeletonization pipelines use distinct hardcoded thresholds tuned visually for synoptic map clarity; end-to-end verification at operational thresholds has not yet been performed.

| Boundary Class | `model_8` Full 250 km Peak-CSI `raw_thr` | `model_8` CONUS 250 km Peak-CSI `raw_thr` | `model_9_trop` 220 km Peak-CSI `thr` | `model_8_lite` 250 km Peak-CSI `thr` | **Desktop Operational `v2/v3/v4` (`DEFAULT_RAW_THRESHOLDS`)** | **Browser Operational `v5` (`DEFAULT_THRESHOLDS`)** |
|---|---:|---:|---:|---:|---:|---:|
| **CF** | 0.46 | 0.34 | — | 0.15 *(floor)* | **0.42** | **0.24** |
| **WF** | 0.60 | 0.36 | — | 0.15 *(floor)* | **0.36** | **0.24** |
| **SF** | 0.38 | 0.32 | — | 0.15 *(floor)* | **0.34** | **0.38** |
| **OF** | 0.42 | 0.10 | — | 0.15 *(floor)* | **0.38** | **0.24** |
| **TROF** | 0.44 | 0.46 | — | 0.15 *(floor)* | **0.36** | **0.65** |
| **DL** | 0.26 | 0.26 | — | *(0 detections)* | **0.38** | **0.22** *(inactive in `model_8_lite`)* |
| **TT** | 0.52 | N/A | 0.15 | 0.15 *(floor)* | **0.35** *(blended `m8+m9` in `0°–30°N`)* | **0.34** *(`m9` only)* |
| **ITCZ** | — | — | 0.90 | — | **0.62** | **0.62** |
| **MT** | — | — | 0.90 | — | **0.62** | **0.62** |
