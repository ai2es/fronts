# FrontFinder Global

**Operational Reference Baseline:** `FFG-ORB-20261208`  
**Repository:** [dave8506/fronts](https://github.com/dave8506/fronts) (forked from NSF AI2ES [ai2es/fronts](https://github.com/ai2es/fronts), CC0 1.0)  
**Foundational Literature:** Justin, McGovern, & Allen (2025, *AMS AIES*, DOI [`10.1175/AIES-D-24-0043.1`](https://doi.org/10.1175/AIES-D-24-0043.1)); Justin, Willingham, McGovern, & Allen (2023, *AMS AIES*, DOI [`10.1175/AIES-D-22-0052.1`](https://doi.org/10.1175/AIES-D-22-0052.1))

FrontFinder Global extends the NSF AI2ES *FrontFinder AI* U-Net 3+ frontal-boundary framework to a **global 0.25° 14-day, 9-boundary operational GFS guidance system** (`run_global_forecast_v4.py`), paired with a password-protected **Cloudflare Workers web portal** (`cloudflare_portal/`) and an **offline browser PWA** (`web_app/`).

---

## 1. Operational Map Domains (11 Total)

The operational `v4` pipeline renders **11 map domains** (43 forecast steps per cycle: 6-hourly `F000–F168` + 12-hourly `F180–F336`):

| Group | Domain Key | Portal Label | Coverage / Projection | Delivery Channel |
|---|---|---|---|---|
| **Global** | `global` | Global | Global (`90°S–90°N`, Robinson) | Web Portal + Email GIF |
| **Regional (Original 6)** | `conus` | CONUS | Continental United States | Web Portal + Email GIF |
| | `americas` | C/S America | Central & South America | Web Portal + Email GIF |
| | `europe` | Europe (0°) | Europe & North Atlantic (Prime Meridian) | Web Portal (referenced in email summary) |
| | `mideast` | Middle East | Middle East & North Africa | Web Portal (referenced in email summary) |
| | `tropical` | Tropical Belt | Global Tropical Belt | Web Portal + Email GIF |
| | `sh_aus` | Australia / SH | Australia & Southern Hemisphere | Web Portal (referenced in email summary) |
| **Regional (Added 2)** | `rus_nw_asia` | RUS/N.W. Asia | Russia & Northwest Asia | **Web Portal only** *(referenced in email summary; excluded from email attachments)* |
| | `china_se_asia` | China/S.E. Asia | China, Mongolia, SE Asia, South China Sea & NW Pacific (Robinson) | **Web Portal only** *(referenced in email summary; excluded from email attachments)* |
| **Polar (Added 2)** | `north_pole` | N. Pole | North Polar Stereographic (`50°N–90°N`) | **Web Portal only** *(referenced in email summary; excluded from email attachments)* |
| | `south_pole` | S. Pole | South Polar Stereographic (`90°S–50°S`) | **Web Portal only** *(referenced in email summary; excluded from email attachments)* |

---

## 2. Operational Model Architecture & Boundary Classes

### 2.1 Desktop Operational System (`run_global_forecast_v4.py`)
- **`model_8` (Extratropical & Synoptic, TensorFlow FP32):** 4-level 3D U-Net 3+ (`1,858,488` total parameters: `1,856,408` trainable + `2,080` non-trainable BN statistics), `18` GFS `0.25°` predictor channels across `5` vertical levels (including 6-hour temperature and geopotential height tendencies), predicting `8` classes: Background (`BG`), Cold Front (`CF`), Warm Front (`WF`), Stationary Front (`SF`), Occluded Front (`OF`), Surface Trough (`TROF`), Tropical Wave (`TT`), and Dryline (`DL`).
- **`model_9_trop` (Tropical, ONNX FP32):** 4-level pure-2D U-Net 3+ (`620,372` parameters), `16` channels on a `0.5°` tropical belt (`36°S–36°N`), predicting `4` classes: `BG`, `ITCZ` (ITCZ/NETWC), `MT` (Monsoonal Trough), and `TT`.
- **Global Inference & Blending:** Circular-longitude wrapping (`0°/360°`) and Coriolis-equivariant Southern Hemisphere mirroring (`lat[::-1]`, `v -> -v` prior to spatial differentiation and normalization). Inside `0°–30°N`, desktop `v2–v4` blends `TT` via `max(p_m9, 0.55·p_m8 + 0.45·p_m9)`.

### 2.2 Desktop vs. Offline Browser (`web_app/`) Implementation
- **Browser Model (`model_8_lite` + `model_9_trop`):** `model_8_lite` is a distilled 4-level pure-2D U-Net 3+ (`631,896` parameters, `16` single-time GFS variables × `5` levels flattened; no 6-hour tendencies).
- **Active Classes:** The offline browser delivers **8 active boundary classes**—Dryline (`DL`) detection collapsed in `model_8_lite` (`CSI = 0.000` across evaluated thresholds) and remains **desktop-only** via `model_8`.
- **Tropical & Grid Differences:** The browser delegates `TT` exclusively to `model_9_trop` (no `model_8` blend), synthesizes outputs on a `0.5°` grid (`361×720`) rather than desktop `0.25°` (`721×1440`), and uses JavaScript vectorization.
- **Browser Runtimes & GRIB2 Support:** End-to-end 27 MB GFS GRIB2 inference completes in `~13.0 s` (WebGPU FP16) or `~13.4 s` (multi-threaded WASM FP32) over localhost/HTTPS with COOP/COEP headers, and `~30.7 s` (single-threaded WASM FP32) when opened directly via `file://` (`FrontFinder_Standalone.html`). `grib2_decoder.js` supports WMO Data Representation Templates **5.0** (simple), **5.2** (complex), and **5.3** (complex + spatial differencing); IEEE (`5.4`) and JPEG-2000 (`5.40`) are not implemented.

---

## 3. Chart, Animation, and Automation Workflow

- **Products (`forecasts_global_v4/gfs_<YYYYMMDDHH>/`):**
  - NOAA OPC/WPC/NHC-style frontal/tropical symbology PNGs (`maps/<domain>/<domain>_v4_F<FFF>.png`), synoptic `L`/`H` and tropical `C`/`A` centers, 4 hPa MSLP isobars, and `F000`-calibrated probability shading.
  - 43-frame animated GIF loops (`loops/<domain>_v4_loop.gif`).
  - RFC 7946 GeoJSON polylines (`geojson/fronts_global_v4_F<FFF>.geojson`).
- **Probability Shading Semantics:** Calibrated probability shading reflects the neural network's local boundary-detection confidence (calibrated to 250 km human-analysis agreement at `F000`) within the single deterministic GFS solution—it does **not** represent multi-member NWP ensemble positional uncertainty.
- **Cloudflare Portal Publishing (`publish_to_cloudflare.py`):** Packs each cycle into compact `FFPK` binary WebP bundles (11 domains), 11 animated GIF loops, a gzipped GeoJSON bundle, `manifest.json`, and `index/cycles.json` (25 KV writes per cycle), uploading them to Cloudflare KV (`frontfinder-portal`, keeping the latest 4 cycles). The Cloudflare Worker (`cloudflare_portal/wrangler.jsonc`) is deployed manually via Wrangler (pushing to GitHub does not trigger automatic deployment).
- **Automated Email (`send_forecast_email.py`):** Sends an HTML operational summary referencing all 11 portal domains with the 4 core animated GIF loops (`global`, `conus`, `americas`, `tropical`) attached.

---

## 4. Scientific Methodology, References, and Evaluation Status

See [docs/SCIENTIFIC_REFERENCES_RECONCILIATION.md](docs/SCIENTIFIC_REFERENCES_RECONCILIATION.md) for the complete reference reconciliation table. All documentation distinguishes:
- **Human-analyzed reference products:** NOAA/WPC/OPC/NHC Unified Surface Analysis XMLs (`pres_pmsl`) and `0.1°` WPC `ASUS02/CODSUS` coded bulletins (used as training/verification targets).
- **NWP inputs:** Operational GFS `0.25°` GRIB2 fields (used by local models `model_7`, `model_8`, `model_8_lite`, `model_9_trop`).
- **Reanalysis inputs:** ECMWF ERA5 (`Hersbach et al., 2020`, DOI `10.1002/qj.3803`), used in upstream Justin et al. (2023, 2025) studies—**not** in local GFS models.
- **Independent observational ground truth:** Not yet used in quantitative FrontFinder Global verification.

### Explicit Evidence-Tier Distinctions
1. **Historical Model-Development Metrics (2022):** Reused 2022 validation months (`202201/05/07/12`) for early stopping, checkpointing, threshold tuning, and isotonic calibration fitting under non-standardized scripts; not an independent test set.
2. **Retrospective 2022 Pilot (Audit Steps 3C–3D):** Unified geodesic verification pilot on 2022 cases.
3. **Expanded 2023 Retrospective Evaluation (Audit Step 4E):** Evaluated unmodified `FFG-ORB-20261208` (`v4` `F000`) on `N = 48` predetermined 2023 synoptic times against `0.1°` WPC `ASUS02` over CONUS (`25°–50°N, 125°–67°W`). **2023 is a locally unused retrospective out-of-year evaluation—it is NOT a prospective or untouched independent holdout.** At 100 km geodesic radius (5 km sampling, 47-block bootstrap): `CF CSI = 0.4108` `[0.3623, 0.4616]`, `SF = 0.2768` `[0.2332, 0.3199]`, `OF = 0.2607` `[0.1136, 0.4237]`, `WF = 0.2159` `[0.1427, 0.2918]`, with universal physical length underproduction (`L_P / L_T < 1.0` across all four classes).
4. **Operational Calibration vs. Independent Calibration Evaluation:** Operational LUTs were fit on 2022 validation data. **Step 6C completed 48-case 2023 probability capture only; Step 6D calibration evaluation has NOT yet been performed, and no new calibration candidates have been deployed.**
5. **Analysis-Time (`F000`) vs. Forecast Lead Time (`F006–F336`):** All quantitative verification to date evaluates `F000` analysis agreement; `F006–F336` forecast skill is unverified and inherits GFS forecast error growth.
6. **CONUS Verification vs. Global Capability:** Quantitative human-analysis verification is confined to CONUS / NOAA's Northern Hemisphere domain; Southern Hemisphere and global extratropical skill is assessed qualitatively only.
7. **Research-Only Geometry Correction vs. Deployed Behavior:** A minimal antimeridian serialization guard (Config C) was validated in Steps 5E–5F as a research patch, but **has NOT been deployed** to the operational `FFG-ORB-20261208` pipeline.

---

## 5. Known Limitations & Documentation Archive

- **Reserved 2024 Holdout:** Calendar year `2024` remains strictly locked with zero access.
- **Deferred Implementation Items:** Documented as `C-01` through `C-06` in [SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md](SCIENTIFIC_MANUSCRIPT_ERRATA_v1.md) (including `lap_z` stencil differences, non-uniform historical evaluation protocols, `TT` blending, and threshold differences).
- **Archive:** Superseded documentation is preserved verbatim in [docs/archive/2026-12-15/INDEX.md](docs/archive/2026-12-15/INDEX.md).
