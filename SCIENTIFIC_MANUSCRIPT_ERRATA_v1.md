# FrontFinder Global — Targeted Scientific Manuscript & Documentation Errata (v1)

**Document ID:** `SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md`  
**Step:** Scientific Audit Step 2B — Targeted Scientific Errata and Historical Benchmark Corrections  
**Operational Reference Baseline:** `FFG-ORB-20261208`  
**Companion Audit Documents:** `SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md` (Step 2A), `HISTORICAL_BENCHMARK_REFERENCE_v2.md` (Step 2B)

> **Framing & Scientific Integrity Principles:**
> 1. **Operational Utility Preserved:** FrontFinder Global (`FFG-ORB-20261208`) produces meteorologically reasonable, synoptically coherent, operationally useful boundary guidance as assessed qualitatively by a trained meteorologist. Incomplete verification design or documentation inconsistencies do **not** imply that the operational model is meteorologically defective.
> 2. **Strict Distinction of Evidence Tiers:** This errata record explicitly separates (a) *operational utility and qualitative expert assessment*, (b) *historical benchmark artifacts* (validating on reused 2022 splits under non-uniform scripts), and (c) *independent scientific validation* (reserved for future controlled evaluation on an unseen test year under a unified protocol).
> 3. **Neutral Reporting:** All numerical or textual discrepancies below are documented strictly as reporting inconsistencies, misattributions, or unsupported statements relative to serialized artifacts—without inferring intent.
> 4. **Non-Modification:** Existing manuscripts, READMEs, reports, figures, scripts, and Category C implementation items remain untouched in Step 2B. Complete manuscript revision is deferred until improved verification results are available.

---

## Errata Register (17 Prioritized Areas)

### E-01 — Literature Attribution and Architecture Descriptions (Justin et al. 2023 vs. 2025)
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract p. 2, Table 1 p. 10, §5.1 p. 10); `evaluation/master_benchmark_summary.json` (`paper_2025`); `evaluation/generate_milestone_report.py` (L46, L55); `Phase 2 Model 8 Report.pdf`; `Phase 4 Offline Browser Report.pdf`; `Phase 5 Master Benchmark Report.pdf`; `FrontFinder AI - Meteorologist User Guide.pdf` (p. 1).
- **Existing Incorrect / Unsupported Statement:** Attributes CONUS 250-km CSI values `CF 0.600, WF 0.430, SF 0.480, OF 0.450` (and assumed parameter count `1,850,000`) to Justin, McGovern, & Allen (2025) (`AIES-D-24-0043`), claims local `model_7` (`CF 0.646`) outperformed the 2025 *FrontFinder AI* baseline on cold fronts, and cites *"Justin et al. (2024)"* in the User Guide.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - Attribute **`CF 0.600, WF 0.430, SF 0.480, OF 0.450`** (and **Binary `0.710`**) strictly to **Justin, Willingham, McGovern, & Allen (2023)** (*Artificial Intelligence for the Earth Systems*, DOI `10.1175/AIES-D-22-0052.1`), noting that these are the **best individual model CONUS scores reported in the 2023 abstract** at a nominal 250-km neighborhood using **U-Net 3+ architectures** (distinct from the three-model system results discussed in 2025).
  - Attribute the **2025 *FrontFinder AI*** literature benchmarks to **Justin, McGovern, & Allen (2025)** (*Artificial Intelligence for the Earth Systems*, 4(1), e240043, DOI `10.1175/AIES-D-24-0043.1`, Table 4, p. 4, independent test year 2019, ERA5 `0.25°`, 25-km grid approximation):
    - **CONUS (50 / 100 / 250 km):** CF `0.507 / 0.627 / 0.682`, WF `0.311 / 0.426 / 0.505`, SF `0.361 / 0.458 / 0.510`, OF `0.386 / 0.491 / 0.541`, DL `0.487 / 0.624 / 0.662`.
    - **USAD (50 / 100 / 250 km):** CF `0.466 / 0.586 / 0.645`, WF `0.313 / 0.417 / 0.480`, SF `0.263 / 0.339 / 0.385`, OF `0.353 / 0.469 / 0.540` (DL not reported for USAD).
  - Describe the 2025 architecture accurately: 3D U-Net 3+ with **10 predictor channels across 5 vertical levels** (`128×128×5×10` training crops; Fig. 1 illustrates `288×128×5×10`; variable horizontal dimensions), **6 output classes including background**, **GELU** activation, **principal `5×5×5` convolutions**, **deep supervision**, **Fractions Skill Score-based loss**, trained on ERA5 `2008–2017 & 2020`, validated on `2018`, tested independently on `2019`. Mark the exact published 2025 parameter count as **Unverified** (omit `1,850,000`).
  - Frame published 2023 and 2025 values as **literature context** rather than controlled comparisons with local single-year GFS models, remove the claim that `model_7` outperformed 2025 on CF (`0.646/0.652` vs. `0.682`), and correct the User Guide citation year from `2024` to `2025`.
- **Supporting Source:** Justin et al. (2023) Abstract (`10.1175/AIES-D-22-0052.1`); Justin et al. (2025) Table 4, p. 4 & Fig. 1 (`10.1175/AIES-D-24-0043.1`, https://repository.library.noaa.gov/view/noaa/70211/noaa_70211_DS1.pdf); `HISTORICAL_BENCHMARK_REFERENCE_v2.md` §2.
- **Correction Status:** **Definitive** *(for literature attribution and published values; published 2025 parameter count remains unverified).*

---

### E-02 — Incorrect or Inconsistent Local Benchmark Numbers, Parameter Counts, and Teacher Retention
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract p. 2, Table 1 p. 10, Table 4 p. 15); `evaluation/master_benchmark_summary.json`; `evaluation/generate_milestone_report.py` (L47, L64); `Phase 2/4/5` Reports; remote `dave8506/frontfinder-global` README.
- **Existing Incorrect / Unsupported Statement:**
  1. Reports `model_7` parameter count as `1,852,341`.
  2. Reports `model_7` CONUS 250 km CSI as `CF 0.646, WF 0.353, SF 0.488, OF 0.637` without distinguishing unweighted monthly averages from pooled contingency metrics (and rounds SF `0.48735` to `0.488`).
  3. Manuscript Table 4 (p. 15) reports `model_7` INT8 Prob MAE as `~0.0016` and Browser FP32 Prob MAE as `0.00013`.
  4. Remote `frontfinder-global` README claims `model_8_lite` achieves approximately **99% teacher skill retention**.
- **Recommended Replacement Wording / Corrected Historical Value:**
  1. Report exact `model_7` model parameter count as **`1,850,709` total** (`1,848,629` trainable + `2,080` non-trainable BatchNormalization moving statistics; Adam optimizer state excluded), alongside verified `model_8` = **`1,858,488` total** (`1,856,408` trainable + `2,080` non-trainable), `model_9_trop` = **`620,372`**, and `model_8_lite` = **`631,896`**.
  2. Report `model_7` Jul+Dec CONUS 250 km unweighted monthly means as **`CF 0.646, WF 0.353, SF 0.487, OF 0.637`** separately from pooled Jul+Dec CONUS values (**`CF 0.652, WF 0.399, SF 0.496, OF 0.671`**).
  3. Correct Table 4 `model_7` INT8 tile Prob MAE to **`0.00077`** (`0.000766`, `max_diff = 0.676`; `0.00159` is `model_8` INT8) and Browser FP32 Prob MAE to **`0.000000`** (`0.000133` is `model_8_lite` **FP16**).
  4. Remove the "~99% teacher skill retention" claim from the remote README; state that historical `model_8_lite` CONUS 3-season CSI values (`0.662, 0.383, 0.537, 0.507, 0.557, 0.000`) correspond to `66–84%` of `model_8`'s historical CSI on `CF–TROF` and `0%` on `DL` (and are evaluated under different protocols—see E-03).
- **Supporting Source:** Read-only `model_7.h5`/`model_8.h5` `model_config` & `model_{7,8}_fp32.onnx` initializer inspection (`HISTORICAL_BENCHMARK_REFERENCE_v2.md` §1); `trained_model/model_7/statistics/*.csv`; `model_7/calibration_summary.json`; `model_7/onnx/onnx_benchmark.json`; `model_8_lite/eval_summary.json`.
- **Correction Status:** **Definitive** *(as historical artifact transcription; cross-model skill ratios remain **Provisional pending improved verification**).*

---

### E-03 — Mixed Verification Periods, Shifted Domains, and CONUS Misattribution of Tropical Waves
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Table 1 p. 10, Fig. 1a p. 11, Fig. 2a p. 12, Table 3 & §5.4 & Fig. 4a p. 14); `evaluation/master_benchmark_summary.json`; `evaluation/generate_milestone_report.py` (L48–49, L148–162); `Phase 2 Model 8 Report.pdf` (p. 2); `Phase 4 Offline Browser Report.pdf` (p. 2).
- **Existing Incorrect / Unsupported Statement:**
  1. Places `model_8` Tropical Wave `TT = 0.314` under CONUS (`Jul+Dec` and `3-season`).
  2. Lists `TROF = 0.666` and `DL = 0.883` inside the `model_8` CONUS `Jul+Dec` row.
  3. Figure 2a plots 3-season `model_8` bars (`0.786, 0.540, 0.653, 0.765`) beside 2-season `model_7` bars (`0.65, 0.35, 0.49, 0.64`) with **2-season** delta annotations (`+0.12, +0.20, +0.16, +0.16`).
  4. Manuscript p. 14 compares `model_9_trop` Jul 2022 human `TT` (`0.416`) to `model_8` 3-season Full `TT` (`0.270`, `+54%`) in Table 3/text, but to `model_8` Jul 2022 Full `TT` (`0.314`, `+32.5%`) in Fig. 4a on the same page.
  5. Compares `model_7`/`model_8` CONUS (`228°–299.75°E, 25°–56.75°N`, `k=21`, asymmetric dilation, `FB = POD/SR`, thresholds `0.02–0.98`) directly with `model_8_lite` CONUS (`230°–299.75°E, 20.25°–55°N`, `k=19`, symmetric dilation, `FB = total_pred/total_gt`, thresholds `0.15–0.85`).
- **Recommended Replacement Wording / Corrected Historical Value:**
  1. Mark `TT` as **`N/A (0 reference pixels)`** in all CONUS tables; report `model_8` Full-domain `TT` explicitly by period (**`0.314`** in July 2022; **`0.270`** pooled 3-season; `N/A` in December 2022 with `0` GT pixels).
  2. Separate 2-season (`Jul+Dec`) and 3-season (`May+Jul+Dec`) results: in `model_8` CONUS `Jul+Dec`, unweighted `TROF` is **`0.686`** (`0.666` is 3-season pooled) and `DL` is **`0.000`** (`45` GT pixels in Dec, `0` in Jul; `0.883` is 3-season pooled driven by May `0.949`).
  3. Update Figure 2a so bars and delta annotations match the exact same period (e.g., Jul+Dec vs. Jul+Dec) and note pooling vs. monthly-mean differences.
  4. Align Manuscript p. 14 Table 3, §5.4 text, and Fig. 4a to compare July 2022 vs. July 2022 (`0.314` vs. `0.416`, `+32.5%` relative) while explicitly disclosing grid resolution (`0.25°` vs. `0.5°`), neighborhood kernel (`k=21` vs. `k=9` + `±0.5°` pre-dilation), and dilation-symmetry differences.
  5. Explicitly qualify all cross-model tables/figures as **non-standardized historical results** because of the shifted `model_8_lite` CONUS domain, differing square-box radii, differing CSI/FB formulas, and `model_8_lite`'s `0.15` threshold floor.
- **Supporting Source:** `trained_model/model_8/statistics/*.csv`; `phase2/evaluate_model_v2.py`; `phase4/distill_model8_lite.py` (L296–330, L667); `phase3/train_tropical_model.py` (L211–263); `HISTORICAL_BENCHMARK_REFERENCE_v2.md` §§3–7.
- **Correction Status:** **Definitive** *(for historical table/caption corrections; standardized cross-model deltas are **Provisional pending improved verification**).*

---

### E-04 — Unsupported Cross-Model Calibration Comparisons (Figure 1 Panel D & Abstract ECE Range)
- **Affected Location(s):** `evaluation/generate_milestone_report.py` (L218–220); `FrontFinder Global - Research Paper.pdf` (Abstract p. 2, Fig. 1d p. 11); `Phase 5 Master Benchmark Report.pdf` (p. 2).
- **Existing Incorrect / Unsupported Statement:** Figure 1 Panel D plots hardcoded `model_8` ("7-Class Avg") ECE `0.089 -> 0.008`, `model_7` `0.2895 -> 0.0238` (domain unspecified), `model_8_lite` ("6-Class Avg") `0.0499 -> 0.0050`, and `model_9_trop` `0.0272 -> 0.0030` on a single comparative bar chart. Abstract p. 2 reports calibrated ECE range `0.001–0.042`.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - Replace the unreconciled hardcoded `model_8` ECE (`0.089 -> 0.008`, which matches no domain or radius in `model_8/calibration_summary.json`) with the actual serialized 7-class Full 250 km mean **`0.230 -> 0.030`** (`0.2298 -> 0.0303`; CONUS 6-class mean **`0.318 -> 0.047`**; active bins `>= 0.02`).
  - Include `model_8` Dryline calibrated ECE (**`0.147`** Full / **`0.157`** CONUS) in the Abstract range rather than capping it at `0.042` (or explicitly note the range excludes `DL`).
  - Specify that `model_7` `0.289 -> 0.024` is **Full domain** 250 km (CONUS 4-class mean is **`0.295 -> 0.057`**).
  - Relabel `model_8_lite` `0.050 -> 0.005` (`0.0498 -> 0.0050`) as the **5-class (`CF–TROF`) Full-domain** mean (excluding both `TT` and `DL`; 6-class `CF–TT` mean is `0.0635 -> 0.0042`).
  - **Retract the combined cross-model ECE comparison chart** in Fig. 1d because `model_7`/`model_8` compute active-bin (`>= 0.02`) alternating-day ECE whereas `model_8_lite`/`model_9_trop` compute **all-pixel (`[0, 1]`) in-sample** 15-bin ECE (where ~90–98% zero-probability background pixels mechanically dilute raw ECE by ~5×).
- **Supporting Source:** `trained_model/model_7/calibration_summary.json`; `trained_model/model_8/calibration_summary.json`; `trained_model/model_8_lite/eval_summary.json`; `trained_model/model_9_trop/eval_summary.json`; `HISTORICAL_BENCHMARK_REFERENCE_v2.md` §§4–7.
- **Correction Status:** **Definitive** *(for correcting transcribed historical numbers and removing the invalid cross-protocol comparison; uniform cross-model ECE is **Provisional pending improved verification**).*

---

### E-05 — Claims of Independent Held-Out Testing and Statistical Significance
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract, §3.4, §5.1–5.4); `Phase 2/3/4/5` Reports; `FrontFinder AI - Meteorologist User Guide.pdf` (p. 2).
- **Existing Incorrect / Unsupported Statement:** Describes 2022 evaluation months (`202201, 202205, 202207, 202212`) as an *"independent held-out test set"* and characterizes inter-model gains as statistically significant / rigorously verified.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Evaluation metrics were computed on temporally separated 2022 validation months (`202207/12` for `model_7`; `202205/07/12` for `model_8` and `model_8_lite`; `202201/07` for `model_9_trop`). Because these same 2022 months were used for training early stopping, best-checkpoint selection (`ModelCheckpoint`), peak-CSI threshold tuning, and isotonic calibration fitting, they constitute a **validation set** rather than an independent untouched test set. Substantial empirical CSI differences were observed across model versions on these validation months; formal paired block-bootstrap significance tests on an independent test year under a unified verification protocol remain future work."*
- **Supporting Source:** `phase2/train_model_v2.py` (L229, L350–364); `phase3/train_tropical_model.py` (L481, L566–581); `phase4/distill_model8_lite.py` (L509, L621–633); `trained_model/model_7/model_7_properties.txt` (L35); `evaluation/evaluate_gfs_model.py` (L233–247).
- **Correction Status:** **Provisional pending improved verification** *(wording correction is immediate; independent test-year evaluation and significance testing require future verification work).*

---

### E-06 — Claims of Out-of-Sample (OOS) Probability Calibration
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract, §4.4, §5.5, Table 2); `Phase 2/3/4/5` Reports; `FrontFinder AI - Meteorologist User Guide.pdf` (p. 2).
- **Existing Incorrect / Unsupported Statement:** Reports *"Out-of-Sample (OOS) ECE"* reductions across all four models (including `model_8_lite` `577×` TROF and `model_9_trop` `18.1×` MT reductions).
- **Recommended Replacement Wording / Corrected Historical Value:**
  - For **`model_8_lite` and `model_9_trop`**: Retract "Out-of-Sample (OOS)" and describe ECE values strictly as **"in-sample calibration fit diagnostics on the 2022 validation set"** (the isotonic mapping was fit and evaluated on the identical pixels).
  - For **`model_7` and `model_8`**: Replace "independent out-of-sample ECE" with **"alternating-day (odd-to-even day) reliability cross-checks within the 2022 validation set (subject to 24-hour synoptic autocorrelation)"**, and note that the deployed operational LUTs were fit on 100% of the validation days.
- **Supporting Source:** `phase3/train_tropical_model.py` (L316–324); `phase4/distill_model8_lite.py` (L380–386); `evaluation/fit_isotonic_calibrator.py` (L250–265); `phase2/evaluate_model_v2.py` (L215–232).
- **Correction Status:** **Provisional pending improved verification** *(immediate retraction of inaccurate "OOS" labels; true blocked OOS calibration requires unseen test data).*

---

### E-07 — ITCZ and Monsoon Trough (`MT`) Pseudo-Label Emulation vs. Independent Observational Validation
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract, §5.4, Table 3); `Phase 3 Milestone Report` (p. 1, 3); `Phase 5 Master Benchmark Report.pdf` (p. 1).
- **Existing Incorrect / Unsupported Statement:** Presents `ITCZ CSI = 0.895` and `MT CSI = 0.934` (plus Austral Summer `TT = 0.572`) as independently verified meteorological detection skill comparable to human-analyzed front benchmarks.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Because NOAA Unified Surface Analysis XMLs do not label the ITCZ/NETWC or global monsoonal troughs, `model_9_trop` targets for `ITCZ`, `MT`, and non-NOAA-domain `TT` were generated deterministically from physical threshold rules applied to the same GFS input fields. Accordingly, `ITCZ` (`CSI = 0.895`) and `MT` (`CSI = 0.934`) scores measure the neural network's high fidelity in **emulating those objective physical-rule pseudo-labels** across Austral and Boreal Summer validation months, rather than independent observational verification. Within the tropical model, only the July 2022 NOAA-domain `TROPICAL_TROF` evaluation (`CSI = 0.416`) compares against human-analyzed boundaries. Operational ITCZ/MT charts appear synoptically reasonable upon expert inspection, while independent verification against external human tropical analyses or satellite observations remains future work."*
- **Supporting Source:** `phase3/tropical_physics.py` (L331–530); `phase3/train_tropical_model.py` (L600–658).
- **Correction Status:** **Provisional pending improved verification** *(qualification immediate; observational/human ITCZ & MT validation requires future external reference datasets).*

---

### E-08 — Unsupported Causal Attribution of Browser Model (`model_8_lite`) Dryline Collapse
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§5.3 p. 13) vs. `Phase 4 Offline Browser Report.pdf` (p. 2) and `FrontFinder AI - Meteorologist User Guide.pdf` (p. 3).
- **Existing Incorrect / Unsupported Statement:** Manuscript §5.3 attributes `model_8_lite`'s dryline collapse (`DL CSI = 0.000`) directly to omitting the 6-hour tendency channels (`dT_6h, dZ_6h`), contradicting Phase 4 Report and User Guide explanations attributing it to `<0.04%` pixel rarity under soft distillation.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"In the historical `model_8_lite` evaluation, dryline detection yielded zero positive detections (`CSI = 0.000, POD = 0.000, FAR = 1.000, FB = 0.000`) across the evaluated `[0.15, 0.85]` threshold grid. Because `model_8_lite` simultaneously omitted 6-hour tendencies (`dT_6h, dZ_6h`), switched from 3D to 2D convolutions with `2.94×` fewer parameters, lowered the dryline focal weight (`1.8 -> 1.4`), used fewer training steps per epoch, and added soft teacher distillation (`0.45` weight) on an ultra-rare class (`<0.04%` pixels), the specific root cause cannot be isolated without controlled ablation experiments. This historical zero-detection outcome at evaluated operating points does not imply that drylines cannot be detected by a 2D or single-timestamp network under revised training."*
- **Supporting Source:** `phase4/distill_model8_lite.py` (L178–244, L296–330); `trained_model/model_8_lite/eval_summary.json`.
- **Correction Status:** **Provisional pending improved verification** *(removal of unsupported causal claim is immediate; causal attribution requires controlled ablation).*

---

### E-09 — Quantization Parity and Execution-Provider Benchmark Limitations
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract p. 2, §5.6, Table 4 p. 15); `Phase 1/2/3/4/5` Reports; `trained_model/{model_7,model_8}/onnx/onnx_benchmark.json`.
- **Existing Incorrect / Unsupported Statement:** Claims *"negligible quantization-related degradation"* for INT8 ONNX exports based solely on low mean probability MAE (`0.0008–0.0037`) and retains `ORT_FP32_CUDA` / `ORT_FP16_CUDA` entries in `onnx_benchmark.json` despite silent CPU fallback.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Static QDQ INT8 quantization achieves small domain-averaged probability MAE (`0.00077` for `model_7`, `0.00159` for `model_8`, `0.00160` for `model_9_trop`, `0.00368` for `model_8_lite`) across 4–8 sample tiles, where ~95% of grid points are near-zero background. However, maximum per-pixel absolute probability deviations reach `0.676` (`model_7`), `0.189` (`model_8`), `0.872` (`model_9_trop`), and `0.119` (`model_8_lite`). Full-dataset CSI, POD, FAR, ECE, and polyline-level verification of INT8 exports has not yet been performed; note also that the primary operational `v3`/`v4` pipeline runs `model_8` in TensorFlow FP32 and `model_9_trop` in ONNX FP32 (`max_diff = 3.1×10⁻⁵`). In historical `model_7`/`model_8` ONNX benchmarks, `ORT_*_CUDA` runs fell back to `CPUExecutionProvider` due to a CUDA 13/12.9 library mismatch."*
- **Supporting Source:** `export_onnx.py` (L178–196, L247, L337–340); `trained_model/{model_7,model_8}/onnx/onnx_benchmark.json`; `model_9_trop/eval_summary.json`; `model_8_lite/eval_summary.json`; `Phase 1 Global Onnx Report.pdf` (p. 4 Note #2).
- **Correction Status:** **Provisional pending improved verification** *(reporting max errors & CUDA fallback caveat is immediate; INT8 skill parity requires full-dataset verification).*

---

### E-10 — Browser Inference Runtimes, Active Boundary Count, and GRIB2 Decoder Capabilities
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract p. 2, Table 4 p. 15, §6.3 p. 18); `Phase 4 Offline Browser Report.pdf` vs. `Phase 4 Offline Browser Report - Updated.pdf`; `FrontFinder AI - Meteorologist User Guide.pdf`.
- **Existing Incorrect / Unsupported Statement:**
  1. Manuscript §6.3 states standalone `FrontFinder_Standalone.html` (`41.1 MB` zip) executes global inference in **`12.1 s` on WebGPU** (contradicting Phase 4 Updated Report p. 4 and User Guide p. 4).
  2. Manuscript §6.3 states `grib2_decoder.js` implements *"IEEE/JPEG-2000/simple-packing unpacking"*.
  3. Several summary statements present the offline browser app as equivalent 9-boundary skill to the desktop pipeline.
- **Recommended Replacement Wording / Corrected Historical Value:**
  1. *"End-to-end global browser analysis of a 27 MB GFS GRIB2 file (`stride=96`) completes in **`~13.0 s`** (`12.98 s`, WebGPU FP16) or **`~13.4 s`** (`13.38 s`, multi-threaded WASM FP32) when served over localhost/HTTPS with COOP/COEP headers, and in **`30.7 s`** (typically `25–35 s`, single-threaded WASM FP32) when double-clicked directly over `file://` (`FrontFinder_Standalone.html`), where WebGPU/SharedArrayBuffer acceleration is unavailable."*
  2. *"The pure-JavaScript streaming GRIB2 decoder (`grib2_decoder.js`) implements WMO Data Representation Templates **5.0** (simple packing), **5.2** (complex packing), and **5.3** (complex packing with 1st/2nd-order spatial differencing), covering 100% of the 29 target operational GFS `0.25°` records; IEEE (`5.4`) and JPEG-2000 (`5.40`) templates are not implemented."*
  3. *"The offline browser application currently provides **8 active boundary classes** (drylines collapsed in `model_8_lite` [`CSI = 0.000`] and remain desktop-only via `model_8`), synthesizing outputs onto a `0.5°` grid with moderate mid-latitude CSI tradeoff relative to the 3D desktop model in exchange for zero-server offline portability."*
- **Supporting Source:** `web_app/js/grib2_decoder.js` (L8–13, L223–317); `web_app/js/inference_worker.js` (L365–458); `Phase 4 Offline Browser Report - Updated.pdf` (p. 1, 4); `FrontFinder AI - Meteorologist User Guide.pdf` (p. 3–4); `HISTORICAL_BENCHMARK_REFERENCE_v2.md` §8.2.
- **Correction Status:** **Definitive** *(for runtime modes, GRIB2 templates, and 8 active classes; end-to-end desktop-vs-browser skill comparison is **Provisional pending improved verification**).*

---

### E-11 — Southern Hemisphere and Global Validation Limitations
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract, §1, §5, §6); `Phase 1/2/3/4/5` Reports.
- **Existing Incorrect / Unsupported Statement:** Claims verified global and Southern Hemisphere frontal detection skill without distinguishing qualitative meteorological assessment from quantitative ground-truth verification.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Coriolis-equivariant latitude mirroring (`lat[::-1]` and `v -> -v` prior to spatial differentiation and normalization) and circular longitude wrapping enable seamless global inference across both hemispheres and the Prime Meridian. Qualitative meteorological inspection of operational charts indicates synoptically coherent fronts across the Southern Ocean, Australia/New Zealand, South America, and Europe. However, all quantitative human-analysis verification to date has been confined to NOAA's Northern Hemisphere Unified Surface Analysis domain (`130.0°–359.75°E, 0.25°–80.0°N`); quantitative Southern Hemisphere and global extratropical verification against independent regional operational analyses (e.g., BoM, MetService, UKMO/DWD) remains future work."*
- **Supporting Source:** `run_global_forecast_v1.py`–`v4.py`; `phase2/evaluate_model_v2.py` (L285–393); `phase3/train_tropical_model.py` (L640–658).
- **Correction Status:** **Provisional pending improved verification** *(qualification immediate; SH/global quantitative verification requires external regional analyses).*

---

### E-12 — Day-14 Forecast Verification Limitations
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (Abstract, §6.2); operational `v3`/`v4` summary narratives.
- **Existing Incorrect / Unsupported Statement:** Pairs 14-day (`F000–F336`) operational global forecast generation with `F000` CSI verification metrics without clearly stating that forecast lead times beyond `F000` are unverified.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"All quantitative verification metrics reported in this study evaluate zero-hour analysis diagnosis (`F000`). Operational `F006–F336` (14-day) boundary guidance applies the trained boundary-diagnosis networks to deterministic GFS forecast fields and therefore inherits GFS synoptic forecast error growth with lead time; quantitative lead-time verification (`F006–F336`) against verifying future analyses has not yet been conducted."*
- **Supporting Source:** `evaluation/evaluate_gfs_model.py`; `phase2/evaluate_model_v2.py`; `phase3/train_tropical_model.py`; `phase4/distill_model8_lite.py` (all strictly `f000`).
- **Correction Status:** **Provisional pending improved verification** *(qualification immediate; lead-time verification requires future multi-lead evaluation).*

---

### E-13 — Deterministic Probability-Shading Semantics
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§6.2); operational `v3`/`v4` product descriptions.
- **Existing Incorrect / Unsupported Statement:** Interprets deterministic calibrated probability shading halos on forecast maps as *"future positional uncertainty"*.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Calibrated probability shading reflects the neural network's local boundary-detection confidence within the single deterministic GFS solution, mapped via `F000` 250-km neighborhood isotonic lookup tables. It communicates structural boundary-placement confidence in the deterministic NWP field rather than flow-dependent multi-member NWP forecast positional uncertainty (which would require ensemble inputs such as GEFS)."*
- **Supporting Source:** `run_global_forecast_v3.py` (L26–28, L648–682); `phase2/evaluate_model_v2.py` (L197–244).
- **Correction Status:** **Definitive** *(for semantic definition; ensemble-based positional uncertainty would require future GEFS experiments).*

---

### E-14 — Training Timestamps, Sample Counts, and Label Priority Rules
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§3.4 p. 6); `phase2_data/dataset_v2_meta.json` (L71–74); `trained_model/model_8/model_8_config.json` (L581).
- **Existing Incorrect / Unsupported Statement:**
  1. Manuscript §3.4 states `model_8` and `model_8_lite` trained on `00Z and 12Z` synoptic snapshots (inconsistent with Phase 2/4 Reports' "740 6-hourly snapshots").
  2. Manuscript §3.4 states NOAA XML rasterization uses a strict 7-level priority order `TROF < SF < TT < OF < WF < CF < DL`.
- **Recommended Replacement Wording / Corrected Historical Value:**
  1. *"The Phase 2 archive used to train `model_8` and `model_8_lite` consists of **740 6-hourly (`00, 06, 12, 18Z`) 2021 training snapshots** across six months (`202104, 05, 07, 08, 10, 12`), **184 12-hourly (`00, 12Z`) 2022 training-validation snapshots** across `202205` (62), `202207` (60; one day absent), and `202212` (62), and **92 daily `00Z` 2022 snapshots** for final metric evaluation (`dataset_v2_meta.json` and `model_8_config.json` recorded `hours_utc: [0, 12]` only because the metadata file was overwritten by the final 2022 build invocation)."*
  2. *"Initial NOAA XML rasterization in `build_phase2_dataset.py` applies a **3-tier** overlap priority (`TROF` < `SF, TT` < `CF, WF, OF, DL`, with intra-tier overlaps resolved in XML order), whereas the **7-level** hierarchy (`TROF < SF < TT < OF < WF < CF < DL`) is applied during subsequent 3×3 label dilation in training (`train_model_v2.py`, `distill_model8_lite.py`). For `model_7`, `convert_front_xml_to_netcdf.py` rasterizes in XML iteration order."*
- **Supporting Source:** `phase2_data/` file inventory; `phase2/build_phase2_dataset.py` (L255–262, L487–500); `phase2/train_model_v2.py` (L31–45); `convert_front_xml_to_netcdf.py` (L91–165).
- **Correction Status:** **Definitive**.

---

### E-15 — Desktop vs. Browser Tropical-Wave (`TT`) Synthesis and Post-Processing Differences
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§4.3, §5.4, §6.3); `FrontFinder AI - Meteorologist User Guide.pdf` (p. 3 table listing `ITCZ`, `MT`, `TT` browser skill as *"identical"* to desktop); `web_app/js/front_vectorizer.js` (L16).
- **Existing Incorrect / Unsupported Statement:** Claims or implies that desktop (`v2/v3/v4`) and offline browser (`v5`) produce identical tropical (`ITCZ`, `MT`, `TT`) boundary outputs because both invoke `model_9_trop`, and labels `front_vectorizer.js` `TT` source as `"model_8_lite+model_9_trop"`.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Although both desktop (`v2/v3/v4`) and offline browser (`v5`) pipelines run `model_9_trop`, their tropical synthesis and post-processing are **not identical**: (1) for Tropical Waves (`TT`), desktop `v2/v3/v4` blends `model_8` and `model_9_trop` inside `0°–30°N` via `max(p_m9, 0.55·p_m8 + 0.45·p_m9)` on both raw and calibrated probabilities, whereas browser `inference_worker.js` delegates `TT` exclusively to `model_9_trop` (note: `front_vectorizer.js` L16 metadata still reads `model_8_lite+model_9_trop`); (2) desktop upsamples tropical probabilities to `0.25°` (`721×1440`) and vectorizes with Python `skimage.morphology.skeletonize` (`TT thr = 0.35`), whereas browser synthesizes on a `0.5°` grid (`361×720`), optionally uses FP16 weights under WebGPU, and vectorizes in JavaScript (`TT thr = 0.34`). Therefore, desktop and browser tropical outputs should be described as sharing the same `model_9_trop` backbone rather than having identical operational skill."*
- **Supporting Source:** `run_global_forecast_v2.py` (L676–682); `run_global_forecast_v3.py` (L695–727, inherited by `v4.py`); `web_app/js/inference_worker.js` (L365–458); `web_app/js/front_vectorizer.js` (L16, L21–24).
- **Correction Status:** **Definitive** *(for architectural/synthesis differences; comparative end-to-end skill is **Provisional pending improved verification**).*

---

### E-16 — Operational Classification Thresholds vs. Historical Evaluation Thresholds
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§4.4, §5, §6); `Phase 3/4/5` Reports; `FrontFinder AI - Meteorologist User Guide.pdf`.
- **Existing Incorrect / Unsupported Statement:** Presents pixel-level peak-CSI evaluation metrics without disclosing that operational vectorized forecast maps use different hardcoded thresholds.
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"Historical CSI scores were evaluated at pixel-probability thresholds maximizing 2022 validation CSI (`model_8` Full 250 km: `CF 0.46, WF 0.60, SF 0.38, OF 0.42, TROF 0.44, TT 0.52, DL 0.26`; `model_9_trop`: `ITCZ 0.90, MT 0.90, TT 0.15`; `model_8_lite`: `0.15` grid floor). Operational skeletonization pipelines instead apply visually tuned hardcoded thresholds (`v2–v4`: `CF 0.42, WF 0.36, SF 0.34, OF 0.38, TROF 0.36, DL 0.38, TT 0.35, ITCZ 0.62, MT 0.62`; browser `v5`: `CF 0.24, WF 0.24, SF 0.38, OF 0.24, TROF 0.65, DL 0.22, TT 0.34, ITCZ 0.62, MT 0.62`) optimized for cartographic continuity. Quantitative end-to-end verification of the vectorized operational polylines at these operating thresholds has not yet been performed."*
- **Supporting Source:** `run_global_forecast_v3.py` (L112–122); `web_app/js/front_vectorizer.js` (L21–24); `trained_model/{model_8,model_9_trop}/onnx/*_runtime_meta.json`; `trained_model/model_8_lite/eval_summary.json`; `HISTORICAL_BENCHMARK_REFERENCE_v2.md` §9.
- **Correction Status:** **Definitive** *(for threshold disclosure; vectorized operational-threshold verification is **Provisional pending improved verification**).*

---

### E-17 — AI-Assisted Research Verification and Integrity Disclosure (§9.3)
- **Affected Location(s):** `FrontFinder Global - Research Paper.pdf` (§9.3, p. 21).
- **Existing Incorrect / Unsupported Statement:** *"Every numerical metric, model parameter count, calibration ECE value, AWS S3 timestamp, and bibliographic DOI reported in this manuscript was verified directly against live script execution logs, serialized JSON benchmark artifacts, and published journal records."*
- **Recommended Replacement Wording / Corrected Historical Value:**
  - *"An independent post-drafting scientific audit (`SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md`, `HISTORICAL_BENCHMARK_REFERENCE_v2.md`, `SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md`) identified numerical transcription inconsistencies, literature misattributions (Justin et al. 2023 vs. 2025), non-standardized evaluation protocols across phases, and overstated statistical/validation claims in earlier manuscript and report drafts. All historical metrics have since been reconciled against their originating serialized artifacts and primary journal records, with remaining methodological limitations explicitly disclosed pending independent unified reevaluation."*
- **Supporting Source:** `SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md` (Issue `A-12`); Errata `E-01` through `E-16` above.
- **Correction Status:** **Definitive**.

---

## Retained Category C Implementation Issues (Deferred — Not Modified in Step 2B)

Per Step 2B constraints, the following local implementation items cataloged in `SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md` remain **untouched** and are retained strictly for future controlled investigation after independent verification infrastructure is established:
- **`C-01`:** Train-vs-inference `lap_z` finite-difference stencil mismatch (5-point nested `np.gradient` in `phase2/build_phase2_dataset.py` vs. 3-point zonal difference in desktop `v2–v4` and 3-point zonal+meridional difference in browser `meteo_physics.js`).
- **`C-02`:** Non-uniform neighborhood verification geometry, shifted CONUS bounding box, asymmetric vs. symmetric dilation, and inconsistent FB/threshold grids across Phase 0–4 evaluation scripts.
- **`C-03`:** Uncalibrated `max`-blending of `model_8` + `model_9_trop` `TT` in desktop `v2–v4` (`0°–30°N` step boundary) vs. `model_9_trop`-only `TT` in browser `inference_worker.js`.
- **`C-04`:** Divergence between visually tuned operational skeletonization thresholds and pixel-level peak-CSI evaluation thresholds.
- **`C-05`:** Silent `CUDAExecutionProvider` → `CPUExecutionProvider` fallback under `ORT_*_CUDA` labels in `export_onnx.py` / `onnx_benchmark.json`.
- **`C-06`:** Dataset pipeline metadata hygiene (`hours_utc` overwrite in `dataset_v2_meta.json`, `2m/10m` vs. `0.995 sigma` label mismatch in `utils/settings.py`, 1 missing day in `202207`, and 3-tier XML rasterization ties prior to dilation).
