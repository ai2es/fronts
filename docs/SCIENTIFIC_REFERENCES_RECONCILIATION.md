# FrontFinder Global — Scientific References Reconciliation

**Document ID:** `docs/SCIENTIFIC_REFERENCES_RECONCILIATION.md`  
**Date:** 2026-12-15  
**Operational Reference Baseline:** `FFG-ORB-20261208`  
**Supporting Audit Documents:** [SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md](../SCIENTIFIC_DOCUMENTATION_RECONCILIATION.md), [SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md](../SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md), [HISTORICAL_BENCHMARK_REFERENCE_v2.md](../HISTORICAL_BENCHMARK_REFERENCE_v2.md)

---

## 1. Data-Source Epistemic Distinctions

To maintain scientific precision across the Cloudflare web portal, GitHub documentation, and research records, all references distinguish four distinct data categories:

1. **Human-Analyzed Reference Products (Training & Verification Targets):**
   - **NOAA/WPC/OPC/NHC Unified Surface Analysis (`pres_pmsl_YYYYMMDDHHf000.xml`)**: Operational human-analyzed frontal and surface-trough polylines used as training/validation targets for `model_7`, `model_8`, and `model_8_lite`, and for `model_9_trop` tropical-wave (`TT`) evaluation in NOAA's domain.
   - **NOAA/WPC Coded Surface Bulletins (`ASUS02` / `CODSUS`, `0.1°` 7-digit)**: Archived human-analyzed surface frontal bulletins (via Iowa Environmental Mesonet) used in the Step 4E expanded 2023 retrospective evaluation over CONUS (`25°–50°N, 125°–67°W`).
   - *Note:* These are **human-analyzed operational products**, not model-independent observational ground truth.
2. **NWP Predictor Inputs (Local Operational & Evaluation Models):**
   - **NOAA/NCEP Global Forecast System (GFS `0.25°` GRIB2)**: Deterministic numerical weather prediction analysis (`F000`) and forecast (`F006–F336`) fields used as inputs to `model_7`, `model_8`, `model_8_lite`, and `model_9_trop`.
   - **Synthetic Physical-Rule Targets (`model_9_trop`)**: `ITCZ` and `MT` training/evaluation targets in `phase3/tropical_physics.py` are derived deterministically from GFS fields; they represent physical-rule emulation rather than independent human or observational ground truth.
3. **Reanalysis Inputs (Published Upstream Literature Only):**
   - **ECMWF ERA5 (`0.25°` global reanalysis; Hersbach et al., 2020, *QJRMS*, DOI `10.1002/qj.3803`)**: Used in **Justin et al. (2023)** and **Justin et al. (2025)** (*FrontFinder AI*). Not used to train local GFS-based `model_7`, `model_8`, `model_8_lite`, or `model_9_trop`.
4. **Independent Observational Ground Truth:**
   - Direct in-situ surface observations, radiosondes, scatterometers, or satellite proxies (e.g., IMERG/OLR for ITCZ/MT). **Not yet used** in quantitative FrontFinder Global verification; remains future work.

---

## 2. Reference Reconciliation Table

| # | Original Citation / Link | Location(s) | Corrected Authoritative Citation | DOI / Authoritative URL | Reason for Correction | Verification Status |
|---|---|---|---|---|---|---|
| **R-01** | `Justin et al. (2024)` | `FrontFinder AI - Meteorologist User Guide.pdf` (p. 1) | **Justin, A. D., A. McGovern, and J. T. Allen (2025).** *FrontFinder AI: Efficient Identification of Frontal Boundaries over the Continental United States and NOAA's Unified Surface Analysis Domain Using the UNET3+ Model Architecture.* *Artificial Intelligence for the Earth Systems*, 4(1), e240043. | DOI: [10.1175/AIES-D-24-0043.1](https://doi.org/10.1175/AIES-D-24-0043.1)<br>NOAA Repository: [noaa_70211_DS1.pdf](https://repository.library.noaa.gov/view/noaa/70211/noaa_70211_DS1.pdf) | Publication year was 2025 (e240043), not 2024. | **Verified** |
| **R-02** | CONUS 250-km CSI `CF 0.600, WF 0.430, SF 0.480, OF 0.450` attributed to Justin et al. (2025) | `FrontFinder Global - Research Paper.pdf` (Abstract, Table 1, §5.1); `Phase 2/4/5` Reports; `master_benchmark_summary.json` | **Justin, A. D., C. Willingham, A. McGovern, and J. T. Allen (2023).** *Toward Operational Real-Time Identification of Frontal Boundaries Using Machine Learning.* *Artificial Intelligence for the Earth Systems*, 2(3). *(2025 paper reported CONUS 250-km: CF `0.682`, WF `0.505`, SF `0.510`, OF `0.541`, DL `0.662` on 2019 ERA5.)* | DOI: [10.1175/AIES-D-22-0052.1](https://doi.org/10.1175/AIES-D-22-0052.1) | Misattributed 2023 abstract best-individual-model scores to the 2025 *FrontFinder AI* paper, and falsely claimed local `model_7` outperformed 2025 on CF. | **Verified** |
| **R-03** | `https://github.com/dave8506/frontfinder-global` | `cloudflare_portal/src/portal_html.js` (L624) | `https://github.com/dave8506/fronts` (forked from `https://github.com/ai2es/fronts`) | [github.com/dave8506/fronts](https://github.com/dave8506/fronts) | Broken/non-matching repository URL in portal footer; actual remote is `dave8506/fronts`. | **Verified** |
| **R-04** | `https://arxiv.org/ftp/arxiv/papers/2004/2004.08790` (UNet 3+) | `README.md` (§6e, L431) | **Huang, H., et al. (2020).** *UNet 3+: A Full-Scale Connected UNet for Medical Image Segmentation.* *ICASSP 2020*. | [arxiv.org/abs/2004.08790](https://arxiv.org/abs/2004.08790) | Use canonical `arxiv.org/abs/` landing page rather than legacy `ftp` PDF path. | **Verified** |
| **R-05** | `https://arxiv.org/pdf/1505.04597`, `1804.03999`, `1912.05074` | `README.md` (§6e, L426–430) | **Ronneberger et al. (2015)** U-Net; **Oktay et al. (2018)** Attention U-Net; **Zhou et al. (2019/2020)** UNet++. | [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597)<br>[arxiv.org/abs/1804.03999](https://arxiv.org/abs/1804.03999)<br>[arxiv.org/abs/1912.05074](https://arxiv.org/abs/1912.05074) | Standardize to canonical `arxiv.org/abs/` URLs with author/year attribution. | **Verified** |
| **R-06** | `https://medium.com/@danqing/a-practical-guide-to-relu-b83ca804f1f7` (ReLU) | `README.md` (§6f, L455) | **Nair, V., and G. E. Hinton (2010).** *Rectified Linear Units Improve Restricted Boltzmann Machines.* *ICML 2010*. | [ICML 2010 (Nair & Hinton, 2010)](https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf) | Replaced secondary Medium blog post with authoritative primary publication. | **Verified** |
| **R-07** | `stanh` citing `https://arxiv.org/abs/2003.00547` (duplicate of `srs`) | `README.md` (§6f, L465–466) | `srs` (Soft-Root-Sign) is `arXiv:2003.00547`; `stanh` (Scaled Hyperbolic Tangent) has no verified primary arXiv:2003.00547 link. | `srs`: [arxiv.org/abs/2003.00547](https://arxiv.org/abs/2003.00547)<br>`stanh`: *Unverified* | `arXiv:2003.00547` is the Soft-Root-Sign (SRS) paper; its duplicate assignment to `stanh` was erroneous. | **Flagged (Unverified for `stanh`)** |
| **R-08** | `paperswithcode.com/method/softplus`, `softsign-activation` | `README.md` (§6f, L462–463) | **Dugas et al. (2001)** (*NeurIPS*, Softplus); **Bergstra et al. (2009)** (Softsign). | Secondary aggregator links removed in favor of primary/standard references where applicable. | Replaced secondary aggregator links. | **Verified** |
| **R-09** | `1,850,000` assumed parameter count for Justin et al. (2025) | `evaluation/generate_milestone_report.py` (L55); `master_benchmark_summary.json` | **Unverified** *(exact parameter count is not verified from the primary 2025 publication)*. | DOI: [10.1175/AIES-D-24-0043.1](https://doi.org/10.1175/AIES-D-24-0043.1) | Placeholder value without primary-source verification; omitted from updated docs. | **Flagged (Unverified)** |
| **R-10** | ERA5 Reanalysis (implicit/unattributed in upstream docs) | `README.md` (§1b) | **Hersbach, H., et al. (2020).** *The ERA5 global reanalysis.* *Q. J. R. Meteorol. Soc.*, 146(730), 1999–2049. | DOI: [10.1002/qj.3803](https://doi.org/10.1002/qj.3803) | Added authoritative primary citation for ERA5 used in upstream 2023/2025 studies. | **Verified** |
