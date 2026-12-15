"""
Operational 14-Day Global 9-Boundary Front, Trough, Dryline & Tropical Forecast Runner (v4).
============================================================================================
Extends FrontFinder Global v3 (keeping `run_global_forecast_v3.py` and `forecasts_global_v3/`
100% untouched for instant rollback) with full NOAA OPC / WPC / NHC standard meteorological
symbology and synoptic/tropical pressure center analysis:

  - Official NOAA Frontal & Tropical Symbology (pure-Matplotlib screen-space PathEffects):
      * CF (Cold Front):        Blue line + solid blue triangles pointing toward warmer air / advance
      * WF (Warm Front):        Red line + solid red semicircles pointing toward colder air / advance
      * SF (Stationary Front):  Alternating red/blue line + blue triangles (warm side) & red semicircles
                                (cold side) over soft purple-violet probability shading
      * OF (Occluded Front):    Purple line + alternating purple triangles & semicircles (cyclonic advance)
      * DL (Dryline):           Burnt-orange line + open (unfilled) scallops pointing toward moister air
      * ITCZ / NETWC:           NOAA dual parallel red lines with diagonal cross-hatches + sky-blue halo
      * MT (Monsoonal Trough):  NOAA dual parallel red lines (open center) + rose-red halo
      * TROF (Surface Trough):  Brown dashed line
      * TT (Tropical Wave):     Orange dashed line
  - Physically Verified Polyline Orientation (Both Hemispheres):
      * CF / WF:  Dry T_850 + cross-front 850 hPa & surface normal winds (immune to shallow surface
                  winter cold pools and subtropical moisture spikes).
      * SF:       Dry sensible temperature (0.75 * T_850 + 0.25 * T_sfc across 65/130/200 km).
      * DL:       Surface dewpoint gradient (Td_sfc across 55/110 km).
      * OF:       Cyclonic rotation around nearest synoptic Low + cross-front 850 hPa normal wind.
  - Synoptic & Tropical Pressure / Circulation Centers:
      * Extratropics (|lat| > 23.5°): Bold Red 'L' and Blue 'H' with central MSLP (hPa) beneath.
        Multi-scale 5° + 10° prominence captures both sharp cyclones and broad oceanic subtropical highs,
        while preserving major polar domes (Greenland & East Antarctic plateau highs) and masking
        mid/low-latitude terrain reduction artifacts (Tibet, Andes, Rockies, New Guinea, East Africa).
      * Tropics (|lat| <= 23.5°): Bold Red 'C' (Cyclone) and Blue 'A' (Anticyclone).
        Per traditional tropical analysis and documented tropical cyclone genesis criteria
        (Knaff & Zehr 2007, Wea. Forecasting; Dvorak 1984; Ullrich & Zarzycki 2017 TempestExtremes),
        central pressure is NOT stamped beneath 'A' or weak tropical lows/continental heat lows;
        it is stamped beneath 'C' ONLY when the system meets oceanic potential Tropical Cyclone
        strength (oceanic/coastal sp >= 950 hPa, MSLP <= 1004 hPa, and either core 0.995-sigma wind
        >= 15.0 m/s [~29 kt at 0.25° GFS resolution] or deep core MSLP <= 999 hPa).

Writes atomically under `forecasts_global_v4/gfs_<YYYYMMDDHH>/`.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
from matplotlib.colors import to_rgb
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.transforms import IdentityTransform
import numpy as np
import psutil
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

warnings.filterwarnings("ignore")

# Reuse the untouched v3 dual-model inference, GFS subset downloader, and skeleton tracer read-only
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import run_global_forecast_v3 as v3


# =============================================================================
# 1. NOAA OPC / WPC / NHC STANDARD COLORS & SYMBOLOGY
# =============================================================================
ALL_BOUNDARIES = v3.ALL_BOUNDARIES
ALL_DOMAINS = list(v3.ALL_DOMAINS) + [
    "rus_nw_asia",
    "china_se_asia",
    "north_pole",
    "south_pole",
]
DEFAULT_14DAY_FHRS = v3.DEFAULT_14DAY_FHRS

NOAA_STYLE = {
    "CF":   {"name": "Cold Front",         "color": "#0050C8", "ls": "-",  "lw": 1.85, "pip": "cold",       "source": "model_8"},
    "WF":   {"name": "Warm Front",         "color": "#D62728", "ls": "-",  "lw": 1.85, "pip": "warm",       "source": "model_8"},
    "SF":   {"name": "Stationary Front",   "color": "#0050C8", "ls": "-",  "lw": 1.85, "pip": "stationary", "source": "model_8"},
    "OF":   {"name": "Occluded Front",     "color": "#7B2CBF", "ls": "-",  "lw": 1.85, "pip": "occluded",   "source": "model_8"},
    "TROF": {"name": "Surface Trough",     "color": "#8B5A2B", "ls": "--", "lw": 1.55, "pip": None,         "source": "model_8"},
    "DL":   {"name": "Dryline",            "color": "#C2620A", "ls": "-",  "lw": 1.65, "pip": "dryline",    "source": "model_8"},
    "TT":   {"name": "Tropical Wave / TT", "color": "#F97316", "ls": "--", "lw": 1.85, "pip": None,         "source": "model_8+model_9_trop"},
    "ITCZ": {"name": "ITCZ / NETWC",       "color": "#D62728", "ls": "-",  "lw": 1.25, "pip": "itcz",       "source": "model_9_trop"},
    "MT":   {"name": "Monsoonal Trough",   "color": "#D62728", "ls": "-",  "lw": 1.25, "pip": "mt",         "source": "model_9_trop"},
}

COLOR_COLD = "#0050C8"
COLOR_WARM = "#D62728"
COLOR_OCCL = "#7B2CBF"
COLOR_DRYL = "#C2620A"
COLOR_TROP_RED = "#D62728"
COLOR_LOW  = "#D91E18"
COLOR_HIGH = "#0044CC"


# =============================================================================
# 2. THERMODYNAMIC FIELDS & PHYSICAL POLYLINE ORIENTATION (NH + SH)
# =============================================================================
def compute_thermo_grids(raw_m8: dict, idx850: int) -> dict:
    """Compute smoothed 850/sfc temperatures, theta_e_850, Td_sfc, winds, wind speed, and surface pressure."""
    T_sfc = raw_m8["T"][0].astype(np.float64)
    RH_sfc = np.clip(raw_m8["RH"][0].astype(np.float64), 0.01, 1.0)
    T_850 = raw_m8["T"][idx850].astype(np.float64)
    RH_850 = np.clip(raw_m8["RH"][idx850].astype(np.float64), 0.01, 1.0)

    def _dewpoint_k(T_k: np.ndarray, rh: np.ndarray) -> np.ndarray:
        T_c = T_k - 273.15
        es = 6.112 * np.exp((17.67 * T_c) / (T_c + 243.5))
        e = np.clip(rh * es, 1e-4, None)
        ln_r = np.log(e / 6.112)
        return (243.5 * ln_r) / (17.67 - ln_r) + 273.15

    def _theta_e_k(T_k: np.ndarray, rh: np.ndarray, p_hpa: float) -> np.ndarray:
        T_c = T_k - 273.15
        es = 6.112 * np.exp((17.67 * T_c) / (T_c + 243.5))
        e = np.clip(rh * es, 1e-4, p_hpa * 0.5)
        r = 0.622 * e / max(p_hpa - e, 10.0) if np.isscalar(e) else 0.622 * e / np.maximum(p_hpa - e, 10.0)
        theta = T_k * ((1000.0 / p_hpa) ** 0.2854)
        return theta * np.exp((2.501e6 * r) / (1005.7 * T_k))

    u_sfc_raw = raw_m8["u"][0].astype(np.float64)
    v_sfc_raw = raw_m8["v"][0].astype(np.float64)
    wspd_sfc_raw = np.hypot(u_sfc_raw, v_sfc_raw)

    return {
        "theta_e_850": gaussian_filter(_theta_e_k(T_850, RH_850, 850.0), sigma=1.5, mode=("nearest", "wrap")),
        "T_850": gaussian_filter(T_850, sigma=1.5, mode=("nearest", "wrap")),
        "T_sfc": gaussian_filter(T_sfc, sigma=1.5, mode=("nearest", "wrap")),
        "Td_sfc": gaussian_filter(_dewpoint_k(T_sfc, RH_sfc), sigma=1.2, mode=("nearest", "wrap")),
        "u_850": gaussian_filter(raw_m8["u"][idx850].astype(np.float64), sigma=1.5, mode=("nearest", "wrap")),
        "v_850": gaussian_filter(raw_m8["v"][idx850].astype(np.float64), sigma=1.5, mode=("nearest", "wrap")),
        "u_sfc": gaussian_filter(u_sfc_raw, sigma=1.5, mode=("nearest", "wrap")),
        "v_sfc": gaussian_filter(v_sfc_raw, sigma=1.5, mode=("nearest", "wrap")),
        "wspd_sfc": wspd_sfc_raw,
        "sp_hpa": raw_m8["sp_z"][0].astype(np.float64),
    }


def _sample_grid_bilinear(field: np.ndarray, lon360: float, lat: float) -> float:
    n_lat, n_lon = field.shape
    lat_c = max(-89.75, min(89.75, lat))
    lon_c = lon360 % 360.0
    r = (90.0 - lat_c) * 4.0
    c = lon_c * 4.0
    r0 = int(math.floor(r))
    c0 = int(math.floor(c)) % n_lon
    r1 = min(r0 + 1, n_lat - 1)
    c1 = (c0 + 1) % n_lon
    dr = r - r0
    dc = c - math.floor(c)
    return float(
        (1.0 - dr) * ((1.0 - dc) * field[r0, c0] + dc * field[r0, c1])
        + dr * ((1.0 - dc) * field[r1, c0] + dc * field[r1, c1])
    )


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(((lon2 - lon1 + 180.0) % 360.0) - 180.0)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _offset_lonlat(lon360: float, lat: float, dx_km: float, dy_km: float) -> tuple[float, float]:
    new_lat = max(-89.5, min(89.5, lat + dy_km / 111.32))
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    new_lon = (lon360 + dx_km / (111.32 * cos_lat)) % 360.0
    return new_lon, new_lat


def orient_polylines_physically(
    polylines_by_type: dict,
    thermo: dict,
    low_centers: list[dict],
) -> dict:
    """
    Orient each polyline globally so its geographic LEFT-hand normal (+n_L) points in the
    physically accurate NOAA pip direction in BOTH Northern and Southern Hemispheres.
    """
    oriented = {}
    for code, lines in polylines_by_type.items():
        if code not in ("CF", "WF", "SF", "OF", "DL"):
            oriented[code] = lines
            continue

        out_lines = []
        for pts in lines:
            if len(pts) < 2:
                out_lines.append(pts)
                continue

            vote_t850 = vote_tsfc = vote_te850 = vote_td = 0.0
            vote_wind850 = vote_windsfc = vote_cyc = 0.0
            total_len = 0.0

            step = max(1, len(pts) // 24)
            idxs = list(range(0, len(pts) - 1, step))
            if idxs[-1] != len(pts) - 2:
                idxs.append(len(pts) - 2)

            for i in idxs:
                lon0, lat0 = pts[i]
                lon1, lat1 = pts[min(i + step, len(pts) - 1)]
                dlon = ((lon1 - lon0 + 180.0) % 360.0) - 180.0
                dlat = lat1 - lat0
                mid_lat = 0.5 * (lat0 + lat1)
                mid_lon = (lon0 + 0.5 * dlon) % 360.0
                cos_lat = max(0.15, math.cos(math.radians(mid_lat)))
                dx = dlon * 111.32 * cos_lat
                dy = dlat * 111.32
                seg_len = math.hypot(dx, dy)
                if seg_len < 1.0:
                    continue

                tx, ty = dx / seg_len, dy / seg_len
                nl_x, nl_y = -ty, tx
                total_len += seg_len

                u8 = _sample_grid_bilinear(thermo["u_850"], mid_lon, mid_lat)
                v8 = _sample_grid_bilinear(thermo["v_850"], mid_lon, mid_lat)
                us = _sample_grid_bilinear(thermo["u_sfc"], mid_lon, mid_lat)
                vs = _sample_grid_bilinear(thermo["v_sfc"], mid_lon, mid_lat)
                vote_wind850 += seg_len * (u8 * nl_x + v8 * nl_y)
                vote_windsfc += seg_len * (us * nl_x + vs * nl_y)

                if code in ("CF", "WF", "SF"):
                    d_t8 = d_ts = d_te8 = 0.0
                    for dist_km, w_d in ((65.0, 0.35), (130.0, 0.40), (200.0, 0.25)):
                        lon_L, lat_L = _offset_lonlat(mid_lon, mid_lat, nl_x * dist_km, nl_y * dist_km)
                        lon_R, lat_R = _offset_lonlat(mid_lon, mid_lat, -nl_x * dist_km, -nl_y * dist_km)
                        d_t8 += w_d * (_sample_grid_bilinear(thermo["T_850"], lon_L, lat_L) - _sample_grid_bilinear(thermo["T_850"], lon_R, lat_R))
                        d_ts += w_d * (_sample_grid_bilinear(thermo["T_sfc"], lon_L, lat_L) - _sample_grid_bilinear(thermo["T_sfc"], lon_R, lat_R))
                        d_te8 += w_d * (_sample_grid_bilinear(thermo["theta_e_850"], lon_L, lat_L) - _sample_grid_bilinear(thermo["theta_e_850"], lon_R, lat_R))
                    vote_t850 += seg_len * d_t8
                    vote_tsfc += seg_len * d_ts
                    vote_te850 += seg_len * d_te8

                elif code == "DL":
                    d_td = 0.0
                    for dist_km, w_d in ((55.0, 0.65), (110.0, 0.35)):
                        lon_L, lat_L = _offset_lonlat(mid_lon, mid_lat, nl_x * dist_km, nl_y * dist_km)
                        lon_R, lat_R = _offset_lonlat(mid_lon, mid_lat, -nl_x * dist_km, -nl_y * dist_km)
                        d_td += w_d * (_sample_grid_bilinear(thermo["Td_sfc"], lon_L, lat_L) - _sample_grid_bilinear(thermo["Td_sfc"], lon_R, lat_R))
                    vote_td += seg_len * d_td

                elif code == "OF":
                    best_d = 1600.0
                    best_low = None
                    for lc in low_centers:
                        d_km = _haversine_km(mid_lon, mid_lat, lc["lon360"], lc["lat"])
                        if d_km < best_d:
                            best_d = d_km
                            best_low = lc
                    if best_low is not None and best_d > 30.0:
                        rlon = ((mid_lon - best_low["lon360"] + 180.0) % 360.0) - 180.0
                        rlat = mid_lat - best_low["lat"]
                        rx = rlon * 111.32 * cos_lat
                        ry = rlat * 111.32
                        rmag = math.hypot(rx, ry)
                        if rmag > 1.0:
                            cx, cy = (-ry / rmag, rx / rmag) if mid_lat >= 0.0 else (ry / rmag, -rx / rmag)
                            vote_cyc += seg_len * (cx * nl_x + cy * nl_y)

            inv_l = 1.0 / max(total_len, 1.0)
            avg_t850 = vote_t850 * inv_l
            avg_tsfc = vote_tsfc * inv_l
            avg_te850 = vote_te850 * inv_l
            avg_td = vote_td * inv_l
            avg_w850 = vote_wind850 * inv_l
            avg_wsfc = vote_windsfc * inv_l
            avg_cyc = vote_cyc * inv_l

            need_flip = False
            if code == "CF":
                score = (
                    0.70 * np.clip(avg_t850 / 2.0, -2.5, 2.5)
                    + 0.25 * np.clip(avg_te850 / 5.0, -2.0, 2.0)
                    + 0.85 * np.clip(avg_w850 / 6.0, -2.5, 2.5)
                    + 0.30 * np.clip(avg_wsfc / 5.0, -2.0, 2.0)
                )
                need_flip = score < 0.0
            elif code == "WF":
                score = (
                    -0.80 * np.clip(avg_t850 / 2.0, -2.5, 2.5)
                    - 0.25 * np.clip(avg_te850 / 5.0, -2.0, 2.0)
                    + 0.50 * np.clip(avg_w850 / 6.0, -2.0, 2.0)
                )
                need_flip = score < 0.0
            elif code == "SF":
                need_flip = (0.75 * avg_t850 + 0.25 * avg_tsfc) < 0.0
            elif code == "DL":
                need_flip = avg_td < 0.0
            elif code == "OF":
                need_flip = (1.6 * avg_cyc + 0.15 * np.clip(avg_w850, -15.0, 15.0)) < 0.0

            out_lines.append(list(reversed(pts)) if need_flip else pts)
        oriented[code] = out_lines
    return oriented


# =============================================================================
# 3. SYNOPTIC, POLAR (GREENLAND & ANTARCTIC), AND TROPICAL C/A CENTER DETECTOR
# =============================================================================
def detect_hl_centers(
    mslp_hpa: np.ndarray,
    sp_hpa: np.ndarray,
    wspd_sfc: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """
    Detect synoptic Low/High centers globally + tropical Cyclone/Anticyclone (C/A) centers.
      - Masks mid/low-latitude high terrain (Tibet, Andes, Rockies, New Guinea, East Africa).
      - Preserves strong, prominent polar anticyclones over Greenland (lat > 62°) and the
        Antarctic plateau (lat < -65°), plus Antarctic coastal/interior synoptic lows.
      - Computes `stamp_pressure` for tropical C/A centers using documented TC intensity research
        (Knaff & Zehr 2007; Dvorak 1984; Ullrich & Zarzycki 2017 TempestExtremes):
          * Tropical 'A': NEVER stamp pressure.
          * Tropical 'C': Stamp pressure ONLY if oceanic/coastal (sp >= 950 hPa), MSLP <= 1004 hPa,
            AND (core max 0.995-sigma wind within 3° >= 15.0 m/s OR deep core MSLP <= 999 hPa).
    """
    mslp_sm = gaussian_filter(mslp_hpa.astype(np.float64), sigma=6.0, mode=("nearest", "wrap"))
    sp_sm = gaussian_filter(sp_hpa.astype(np.float64), sigma=2.5, mode=("nearest", "wrap"))
    mslp_read = gaussian_filter(mslp_hpa.astype(np.float64), sigma=1.2, mode=("nearest", "wrap"))

    pad = 28
    mslp_pad = np.concatenate([mslp_sm[:, -pad:], mslp_sm, mslp_sm[:, :pad]], axis=1)
    sp_pad = np.concatenate([sp_hpa[:, -pad:], sp_hpa, sp_hpa[:, :pad]], axis=1)
    n_lat, n_lon = mslp_sm.shape

    loc_min = minimum_filter(mslp_pad, size=25, mode="nearest")[:, pad:-pad]
    loc_max = maximum_filter(mslp_pad, size=25, mode="nearest")[:, pad:-pad]
    sp_min_local = minimum_filter(sp_pad, size=7, mode="nearest")[:, pad:-pad]

    terrain_std = (sp_sm >= 865.0) & (sp_min_local >= 840.0)
    is_greenland_hi = (lats[:, None] > 62.0) & (sp_sm >= 680.0)
    is_antarctic_hi = (lats[:, None] < -65.0) & (lats[:, None] >= -83.5) & (sp_sm >= 540.0)
    is_antarctic_lo = (lats[:, None] < -65.0) & (lats[:, None] >= -82.0) & (sp_sm >= 640.0)
    is_open_ocean = sp_min_local >= 980.0
    is_coastal_or_ocean = sp_min_local >= 950.0

    is_min = (mslp_sm == loc_min) & (terrain_std | is_antarctic_lo)
    is_max = (mslp_sm == loc_max) & (terrain_std | is_greenland_hi | is_antarctic_hi)

    lat_mask = (lats <= 79.5) & (lats >= -83.5)
    is_min &= lat_mask[:, None]
    is_max &= lat_mask[:, None]

    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    dr5 = np.round(20 * np.sin(angles)).astype(int)
    dc5 = np.round(20 * np.cos(angles)).astype(int)
    dr10 = np.round(40 * np.sin(angles)).astype(int)
    dc10 = np.round(40 * np.cos(angles)).astype(int)

    def _ring_prom(r: int, c: int, dr_off, dc_off, is_low: bool) -> float:
        rr = np.clip(r + dr_off, 0, n_lat - 1)
        cc = (c + dc_off) % n_lon
        vals = mslp_sm[rr, cc]
        return float(np.median(vals) - mslp_sm[r, c]) if is_low else float(mslp_sm[r, c] - np.median(vals))

    def _max_core_wind_3deg(r: int, c: int) -> float:
        r0, r1 = max(0, r - 12), min(n_lat, r + 13)
        c_idx = (np.arange(c - 12, c + 13)) % n_lon
        return float(np.max(wspd_sfc[r0:r1, c_idx]))

    raw_lows = []
    for r, c in zip(*np.where(is_min)):
        r_lo, r_hi = max(0, r - 2), min(n_lat, r + 3)
        c_idx = (np.arange(c - 2, c + 3)) % n_lon
        val_true = float(np.min(mslp_read[r_lo:r_hi, c_idx]))
        prom5 = _ring_prom(int(r), int(c), dr5, dc5, is_low=True)
        prom10 = _ring_prom(int(r), int(c), dr10, dc10, is_low=True)
        lat_v = float(lats[r])

        if not terrain_std[r, c]:
            # Antarctic synoptic low must be deep and unmistakably prominent
            if not (val_true <= 985.0 and prom5 >= 4.0 and prom10 >= 7.0):
                continue
        elif not (val_true <= 1013.5 and (prom5 >= 2.0 or prom10 >= 3.5)):
            continue

        in_tropics = abs(lat_v) <= 23.5
        core_wind = _max_core_wind_3deg(int(r), int(c)) if in_tropics else 0.0
        # Research-based TC pressure-stamping threshold (Knaff & Zehr 2007; Dvorak 1984; Ullrich & Zarzycki 2017):
        # Stamp pressure on tropical 'C' ONLY if oceanic/coastal AND strong enough to be a potential TC!
        is_potential_tc = (
            in_tropics
            and bool(is_coastal_or_ocean[r, c])
            and (val_true <= 1004.0)
            and ((core_wind >= 15.0) or (val_true <= 999.0))
        )
        stamp_p = (not in_tropics) or is_potential_tc

        raw_lows.append({
            "kind": "C" if in_tropics else "L",
            "lon360": float(lons[c]),
            "lon180": float(lons[c] - 360.0 if lons[c] > 180.0 else lons[c]),
            "lat": lat_v,
            "p_hpa": int(round(val_true)),
            "stamp_pressure": stamp_p,
            "is_potential_tc": is_potential_tc,
            "core_wind_ms": round(core_wind, 1),
            "prom": round(prom5, 2),
            "prom10": round(prom10, 2),
            "score": prom5 + 0.40 * prom10 + max(0.0, 1015.0 - val_true) * 0.20,
        })

    raw_highs = []
    for r, c in zip(*np.where(is_max)):
        r_lo, r_hi = max(0, r - 2), min(n_lat, r + 3)
        c_idx = (np.arange(c - 2, c + 3)) % n_lon
        val_true = float(np.max(mslp_read[r_lo:r_hi, c_idx]))
        prom5 = _ring_prom(int(r), int(c), dr5, dc5, is_low=False)
        prom10 = _ring_prom(int(r), int(c), dr10, dc10, is_low=False)
        lat_v = float(lats[r])
        in_tropics = abs(lat_v) <= 23.5

        if abs(lat_v) < 14.0 and val_true < 1020.0:
            continue

        is_polar_ant = lat_v < -65.0
        if not terrain_std[r, c]:
            if is_polar_ant:
                # Antarctic plateau: keep only the strongest, clearest closed continental Highs
                if not (val_true >= 1020.0 and prom5 >= 2.2 and prom10 >= 6.0):
                    continue
            else:
                # Greenland high dome
                if not (val_true >= 1018.0 and prom5 >= 2.0 and prom10 >= 5.0):
                    continue
        else:
            if is_open_ocean[r, c]:
                ok = (val_true >= 1018.0) and (prom5 >= 1.3 or (prom5 >= 0.65 and prom10 >= 1.6))
            else:
                ok = (val_true >= 1017.0) and (prom5 >= 1.8 or (prom5 >= 1.2 and prom10 >= 2.8))
            if not ok:
                continue

        raw_highs.append({
            "kind": "A" if in_tropics else "H",
            "lon360": float(lons[c]),
            "lon180": float(lons[c] - 360.0 if lons[c] > 180.0 else lons[c]),
            "lat": lat_v,
            "p_hpa": int(round(val_true)),
            "stamp_pressure": (not in_tropics),  # NEVER stamp pressure on tropical 'A'
            "is_antarctic": is_polar_ant,
            "prom": round(prom5, 2),
            "prom10": round(prom10, 2),
            "score": prom5 + 0.55 * prom10 + max(0.0, val_true - 1014.0) * 0.25,
        })

    raw_lows.sort(key=lambda d: d["score"], reverse=True)
    raw_highs.sort(key=lambda d: d["score"], reverse=True)
    return raw_lows, raw_highs


def filter_hl_for_domain(
    raw_lows: list[dict],
    raw_highs: list[dict],
    min_same_km: float = 800.0,
    min_cross_km: float = 550.0,
    max_lows: int = 30,
    max_highs: int = 30,
    extent_lonlat: list[float] | None = None,
    clon: float = 0.0,
    margin_frac: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    def _in_extent(pt: dict) -> bool:
        if extent_lonlat is None:
            return True
        lon_min, lon_max, lat_min, lat_max = extent_lonlat
        mlon = 0.0 if (lon_max - lon_min) >= 359.0 else (lon_max - lon_min) * margin_frac
        mlat = (lat_max - lat_min) * margin_frac
        if clon == 180:
            lon_val = pt["lon360"]
            if lon_val < lon_min - 10:
                lon_val += 360.0
        elif clon == 0:
            lon_val = pt["lon180"]
        else:
            lon_val = ((pt["lon360"] - clon + 180.0) % 360.0) - 180.0 + clon
        return (lon_min + mlon) <= lon_val <= (lon_max - mlon) and (lat_min + mlat) <= pt["lat"] <= (lat_max - mlat)

    kept_lows = []
    for cand in raw_lows:
        if not _in_extent(cand):
            continue
        if any(_haversine_km(cand["lon360"], cand["lat"], k["lon360"], k["lat"]) < min_same_km for k in kept_lows):
            continue
        kept_lows.append(cand)
        if len(kept_lows) >= max_lows:
            break

    kept_highs = []
    for cand in raw_highs:
        if not _in_extent(cand):
            continue
        if any(_haversine_km(cand["lon360"], cand["lat"], k["lon360"], k["lat"]) < min_same_km for k in kept_highs):
            continue
        if any(_haversine_km(cand["lon360"], cand["lat"], k["lon360"], k["lat"]) < min_cross_km for k in kept_lows):
            continue
        kept_highs.append(cand)
        if len(kept_highs) >= max_highs:
            break

    return kept_lows, kept_highs


# =============================================================================
# 4. PURE-MATPLOTLIB SCREEN-SPACE NOAA FRONTAL & TROPICAL PATHEFFECTS
# =============================================================================
def _split_path_into_polylines(path: MplPath) -> list[np.ndarray]:
    verts = path.vertices
    codes = path.codes
    if len(verts) < 2:
        return []
    if codes is None:
        return [verts]
    polylines, cur = [], []
    for v, code in zip(verts, codes):
        if code == MplPath.MOVETO:
            if len(cur) >= 2:
                polylines.append(np.asarray(cur, dtype=np.float64))
            cur = [v]
        elif code in (MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE4):
            cur.append(v)
        elif code == MplPath.CLOSEPOLY:
            if len(cur) >= 2:
                cur.append(cur[0])
                polylines.append(np.asarray(cur, dtype=np.float64))
            cur = []
    if len(cur) >= 2:
        polylines.append(np.asarray(cur, dtype=np.float64))
    return polylines


def _interp_along_polyline(pts: np.ndarray, cum_s: np.ndarray, s_query: float) -> np.ndarray:
    s_q = max(0.0, min(float(cum_s[-1]), s_query))
    idx = max(0, min(len(pts) - 2, int(np.searchsorted(cum_s, s_q, side="right")) - 1))
    ds = cum_s[idx + 1] - cum_s[idx]
    if ds <= 1e-9:
        return pts[idx].copy()
    return pts[idx] + ((s_q - cum_s[idx]) / ds) * (pts[idx + 1] - pts[idx])


def _slice_polyline_by_s(pts: np.ndarray, cum_s: np.ndarray, s0: float, s1: float) -> np.ndarray:
    p0 = _interp_along_polyline(pts, cum_s, s0)
    p1 = _interp_along_polyline(pts, cum_s, s1)
    inner = (cum_s > s0) & (cum_s < s1)
    return np.vstack([p0, pts[inner], p1]) if np.any(inner) else np.vstack([p0, p1])


def _vertex_normals(pts: np.ndarray) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    lens = np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-6)
    seg_n = np.column_stack([-diffs[:, 1] / lens, diffs[:, 0] / lens])
    vn = np.zeros((len(pts), 2), dtype=np.float64)
    vn[0] = seg_n[0]
    vn[-1] = seg_n[-1]
    if len(pts) > 2:
        avg = seg_n[:-1] + seg_n[1:]
        mag = np.hypot(avg[:, 0], avg[:, 1])
        vn[1:-1] = np.where((mag > 1e-6)[:, None], avg / np.maximum(mag[:, None], 1e-6), seg_n[:-1])
    return vn


def _make_triangle_path(p0: np.ndarray, p1: np.ndarray, height_px: float, side: float = 1.0) -> MplPath:
    v = p1 - p0
    L = float(np.hypot(v[0], v[1]))
    if L < 1e-6:
        return MplPath(np.zeros((0, 2)))
    apex = 0.5 * (p0 + p1) + np.array([-v[1] / L, v[0] / L]) * (height_px * side)
    return MplPath(np.array([p0, apex, p1, p0], dtype=np.float64),
                   [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY])


def _make_semicircle_path(
    p0: np.ndarray, p1: np.ndarray, height_px: float, side: float = 1.0, closed: bool = True, n_arc: int = 12
) -> MplPath:
    v = p1 - p0
    L = float(np.hypot(v[0], v[1]))
    if L < 1e-6:
        return MplPath(np.zeros((0, 2)))
    tx, ty = v[0] / L, v[1] / L
    nx, ny = -ty, tx
    mid = 0.5 * (p0 + p1)
    half_b = 0.5 * L
    thetas = np.linspace(math.pi, 0.0, n_arc)
    arc_pts = [
        mid + half_b * math.cos(th) * np.array([tx, ty]) + (height_px * side) * math.sin(th) * np.array([nx, ny])
        for th in thetas
    ]
    if closed:
        verts = np.vstack([arc_pts, [arc_pts[0]]])
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(arc_pts) - 1) + [MplPath.CLOSEPOLY]
    else:
        verts = np.vstack(arc_pts)
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(arc_pts) - 1)
    return MplPath(verts, codes)


class NOAAFrontPathEffect(pe.AbstractPathEffect):
    """Projection-agnostic screen-space NOAA OPC/WPC/NHC frontal & tropical symbology PathEffect."""

    def __init__(
        self,
        kind: str,
        size_pt: float = 4.8,
        spacing_pt: float = 22.0,
        lw_pt: float = 1.8,
        halo_pt: float = 1.6,
        min_sub_pt: float = 14.0,
        is_legend: bool = False,
    ):
        super().__init__()
        self.kind = kind
        self.size_pt = size_pt
        self.spacing_pt = spacing_pt
        self.lw_pt = lw_pt
        self.halo_pt = halo_pt
        self.min_sub_pt = min_sub_pt
        self.is_legend = is_legend

    def _draw_poly_or_stroke(self, renderer, gc_base, path_px: MplPath, color_rgb, fill: bool, lw_pt: float):
        if len(path_px.vertices) < 2:
            return
        gc = renderer.new_gc()
        gc.copy_properties(gc_base)
        gc.set_dashes(0, None)
        gc.set_capstyle("round")
        gc.set_joinstyle("round")
        gc.set_foreground(color_rgb, isRGBA=False)
        gc.set_linewidth(lw_pt)
        renderer.draw_path(gc, path_px, IdentityTransform(), color_rgb if fill else None)
        gc.restore()

    def draw_path(self, renderer, gc, tpath, affine, rgbFace=None):
        polylines = _split_path_into_polylines(affine.transform_path(tpath))
        if not polylines:
            return

        px_per_pt = renderer.points_to_pixels(1.0)
        size_px = self.size_pt * px_per_pt
        spacing_px = self.spacing_pt * px_per_pt
        min_sub_px = self.min_sub_pt * px_per_pt

        c_cold = to_rgb(COLOR_COLD)
        c_warm = to_rgb(COLOR_WARM)
        c_occl = to_rgb(COLOR_OCCL)
        c_dryl = to_rgb(COLOR_DRYL)
        c_white = (1.0, 1.0, 1.0)

        for pts in polylines:
            diffs = np.diff(pts, axis=0)
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
            pts = pts[np.concatenate([[True], seg_lens > 1e-4])]
            if len(pts) < 2:
                continue
            diffs = np.diff(pts, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
            total_s = float(cum_s[-1])
            if total_s < 1.0:
                continue

            line_path = MplPath(pts)

            # NOAA Tropical Dual-Rail Symbology: ITCZ (dual red + diagonals) & MT (parallel red)
            if self.kind in ("itcz", "mt"):
                c_red = to_rgb(COLOR_TROP_RED)
                gap_pt = 3.5 if self.is_legend else (self.size_pt * 0.72)
                rail_lw = 1.15 if self.is_legend else max(0.85, self.lw_pt * 0.92)
                half_gap_px = 0.5 * gap_pt * px_per_pt
                vn = _vertex_normals(pts)
                if self.halo_pt > 0:
                    self._draw_poly_or_stroke(renderer, gc, line_path, c_white, False, gap_pt + rail_lw + self.halo_pt)
                self._draw_poly_or_stroke(renderer, gc, MplPath(pts + half_gap_px * vn), c_red, False, rail_lw)
                self._draw_poly_or_stroke(renderer, gc, MplPath(pts - half_gap_px * vn), c_red, False, rail_lw)
                if self.kind == "itcz":
                    hatch_step = (4.8 if self.is_legend else max(3.8, gap_pt * 1.45)) * px_per_pt
                    n_h = max(2, int(total_s / hatch_step))
                    margin = 0.5 * (total_s - (n_h - 1) * hatch_step)
                    half_dx = 0.46 * (gap_pt * px_per_pt)
                    for k in range(n_h):
                        sc = margin + k * hatch_step
                        p_a = _interp_along_polyline(pts, cum_s, max(0.0, sc - half_dx))
                        p_b = _interp_along_polyline(pts, cum_s, min(total_s, sc + half_dx))
                        v = p_b - p_a
                        L = float(np.hypot(v[0], v[1]))
                        if L < 1e-4:
                            continue
                        nvec = np.array([-v[1] / L, v[0] / L])
                        self._draw_poly_or_stroke(
                            renderer, gc,
                            MplPath(np.vstack([p_a - half_gap_px * nvec, p_b + half_gap_px * nvec])),
                            c_red, False, rail_lw * 0.85,
                        )
                continue

            pips = []

            if self.kind == "stationary":
                seg_step = spacing_px * 0.88 if not self.is_legend else total_s * 0.5
                n_segs = max(2, int(round(total_s / seg_step))) if not self.is_legend else 2
                actual_seg = total_s / n_segs
                sub_segments = []
                for k in range(n_segs):
                    s0, s1 = k * actual_seg, (k + 1) * actual_seg
                    is_blue = (k % 2 == 0)
                    sub_segments.append((MplPath(_slice_polyline_by_s(pts, cum_s, s0, s1)), c_cold if is_blue else c_warm))
                    if total_s >= min_sub_px or self.is_legend:
                        sc = 0.5 * (s0 + s1)
                        hb = (0.56 if is_blue else 0.58) * size_px
                        if sc - hb >= s0 - 1.0 and sc + hb <= s1 + 1.0:
                            p0 = _interp_along_polyline(pts, cum_s, max(0.0, sc - hb))
                            p1 = _interp_along_polyline(pts, cum_s, min(total_s, sc + hb))
                            if is_blue:
                                pips.append((_make_triangle_path(p0, p1, 1.02 * size_px, side=1.0), c_cold, True, 0.3))
                            else:
                                pips.append((_make_semicircle_path(p0, p1, 0.66 * size_px, side=-1.0, closed=True), c_warm, True, 0.3))
                if self.halo_pt > 0:
                    self._draw_poly_or_stroke(renderer, gc, line_path, c_white, False, self.lw_pt + self.halo_pt)
                    for p_path, _, _, _ in pips:
                        self._draw_poly_or_stroke(renderer, gc, p_path, c_white, True, self.halo_pt * 0.9)
                for seg_p, seg_col in sub_segments:
                    self._draw_poly_or_stroke(renderer, gc, seg_p, seg_col, False, self.lw_pt)
                for p_path, p_col, p_fill, p_lw in pips:
                    self._draw_poly_or_stroke(renderer, gc, p_path, p_col, p_fill, p_lw)
                continue

            if total_s >= min_sub_px or self.is_legend:
                if self.is_legend:
                    stations = [total_s * 0.30, total_s * 0.70] if self.kind in ("occluded", "dryline") else [total_s * 0.50]
                else:
                    eff_spacing = spacing_px * (0.58 if self.kind == "dryline" else 1.0)
                    n_pips = max(1, int(total_s / eff_spacing))
                    margin = 0.5 * (total_s - (n_pips - 1) * eff_spacing)
                    stations = [0.5 * total_s] if n_pips == 1 else [margin + k * eff_spacing for k in range(n_pips)]

                for k, sc in enumerate(stations):
                    if self.kind == "cold":
                        hb = 0.58 * size_px
                        p0 = _interp_along_polyline(pts, cum_s, sc - hb)
                        p1 = _interp_along_polyline(pts, cum_s, sc + hb)
                        pips.append((_make_triangle_path(p0, p1, 1.05 * size_px, side=1.0), c_cold, True, 0.3))
                    elif self.kind == "warm":
                        hb = 0.60 * size_px
                        p0 = _interp_along_polyline(pts, cum_s, sc - hb)
                        p1 = _interp_along_polyline(pts, cum_s, sc + hb)
                        pips.append((_make_semicircle_path(p0, p1, 0.68 * size_px, side=1.0, closed=True), c_warm, True, 0.3))
                    elif self.kind == "occluded":
                        hb = (0.56 if k % 2 == 0 else 0.58) * size_px
                        p0 = _interp_along_polyline(pts, cum_s, sc - hb)
                        p1 = _interp_along_polyline(pts, cum_s, sc + hb)
                        if k % 2 == 0:
                            pips.append((_make_triangle_path(p0, p1, 1.02 * size_px, side=1.0), c_occl, True, 0.3))
                        else:
                            pips.append((_make_semicircle_path(p0, p1, 0.66 * size_px, side=1.0, closed=True), c_occl, True, 0.3))
                    elif self.kind == "dryline":
                        hb = 0.58 * size_px
                        p0 = _interp_along_polyline(pts, cum_s, sc - hb)
                        p1 = _interp_along_polyline(pts, cum_s, sc + hb)
                        pips.append((_make_semicircle_path(p0, p1, 0.65 * size_px, side=1.0, closed=False), c_dryl, False, self.lw_pt * 0.9))

            base_col = {"cold": c_cold, "warm": c_warm, "occluded": c_occl, "dryline": c_dryl}[self.kind]
            if self.halo_pt > 0:
                self._draw_poly_or_stroke(renderer, gc, line_path, c_white, False, self.lw_pt + self.halo_pt)
                for p_path, _, p_fill, p_lw in pips:
                    self._draw_poly_or_stroke(
                        renderer, gc, p_path, c_white, p_fill,
                        (self.halo_pt * 0.9) if p_fill else (p_lw + self.halo_pt * 0.9),
                    )
            self._draw_poly_or_stroke(renderer, gc, line_path, base_col, False, self.lw_pt)
            for p_path, p_col, p_fill, p_lw in pips:
                self._draw_poly_or_stroke(renderer, gc, p_path, p_col, p_fill, p_lw)


# =============================================================================
# 5. DOMAIN-ADAPTIVE PLOTTING (POLYLINES, H/L/C/A, SHADING, LEGEND, 7 DOMAINS)
# =============================================================================
def _split_for_projection(pts_360: list, clon: float = 0.0) -> list[list[tuple[float, float]]]:
    if clon == 180:
        pts_proj = [(lon % 360.0, lat) for lon, lat in pts_360]
    elif clon == 0:
        pts_proj = [(lon - 360.0 if lon > 180.0 else lon, lat) for lon, lat in pts_360]
    else:
        pts_proj = [(((lon - clon + 180.0) % 360.0) - 180.0 + clon, lat) for lon, lat in pts_360]
    segs, cur = [], [pts_proj[0]]
    for p in pts_proj[1:]:
        if abs(p[0] - cur[-1][0]) > 180.0:
            if len(cur) >= 2:
                segs.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if len(cur) >= 2:
        segs.append(cur)
    return segs


def plot_probability_shading_v4(
    ax, cal_cyc_0p5: dict, lons_0p5_cyc: np.ndarray, lats_0p5: np.ndarray,
    codes: list[str], alpha_scale: float = 0.82,
):
    for code in v3.SHADE_DRAW_ORDER:
        if code not in codes:
            continue
        arr = cal_cyc_0p5.get(code)
        if arr is None or float(np.max(arr)) < v3.BOUNDARY_STYLE[code]["shade_levels"][0]:
            continue
        st = v3.BOUNDARY_STYLE[code]
        # Soft purple-violet halo for Stationary Fronts so green isn't mistaken for precipitation
        shade_hex = "#7E22CE" if code == "SF" else st["color"]
        r, g, b = to_rgb(shade_hex)
        rgba_list = [(r, g, b, a * alpha_scale) for a in st["shade_alphas"]]
        ax.contourf(
            lons_0p5_cyc, lats_0p5, arr,
            levels=st["shade_levels"],
            colors=rgba_list,
            transform=ccrs.PlateCarree(),
            zorder=3.0,
        )


def _split_polar_polyline(pts_360: list, proj, lat_bound: float, is_north: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Filter a global polyline to the target polar hemisphere and transform to projected (x, y) coords."""
    segs, cur = [], []
    for lon360, lat in pts_360:
        in_hemi = (lat >= lat_bound) if is_north else (lat <= lat_bound)
        if in_hemi:
            cur.append((lon360 - 360.0 if lon360 > 180.0 else lon360, lat))
        else:
            if len(cur) >= 2:
                segs.append(cur)
            cur = []
    if len(cur) >= 2:
        segs.append(cur)

    out = []
    pc = ccrs.PlateCarree()
    for seg in segs:
        arr = np.asarray(seg, dtype=np.float64)
        xyz = proj.transform_points(pc, arr[:, 0], arr[:, 1])
        valid = np.isfinite(xyz[:, 0]) & np.isfinite(xyz[:, 1])
        if np.sum(valid) >= 2:
            out.append((xyz[valid, 0], xyz[valid, 1]))
    return out


def plot_noaa_polylines(
    ax, polylines_by_type: dict, codes: list[str], clon: float = 0.0, is_global: bool = False,
    proj=None, is_polar: bool = False, polar_lat_bound: float = 42.0, is_north_pole: bool = True,
    use_projected: bool = False, min_lat: float | None = None,
):
    size_pt = 3.7 if is_global else 5.0
    spacing_pt = 23.0 if is_global else 22.0
    lw_scale = 0.88 if is_global else 1.05
    halo_pt = 1.15 if is_global else 1.55
    min_sub_pt = 12.0 if is_global else 14.0

    for code in ("TROF", "TT", "ITCZ", "MT", "DL", "SF", "WF", "CF", "OF"):
        if code not in codes:
            continue
        st = NOAA_STYLE[code]
        lw = st["lw"] * lw_scale
        z = 5.5 if st["pip"] is not None else 4.6
        for pts_360 in polylines_by_type.get(code, []):
            if is_polar and proj is not None:
                for xs, ys in _split_polar_polyline(pts_360, proj, polar_lat_bound, is_north_pole):
                    if st["pip"] is not None:
                        eff = NOAAFrontPathEffect(
                            kind=st["pip"], size_pt=size_pt, spacing_pt=spacing_pt,
                            lw_pt=lw, halo_pt=halo_pt, min_sub_pt=min_sub_pt,
                        )
                        ax.plot(xs, ys, color=st["color"], linewidth=lw,
                                path_effects=[eff], clip_on=True, zorder=z)
                    else:
                        ax.plot(xs, ys, color=st["color"], linestyle=st["ls"], linewidth=lw,
                                path_effects=[pe.Stroke(linewidth=lw + halo_pt, foreground="white", alpha=0.88), pe.Normal()],
                                clip_on=True, zorder=z)
                continue

            if use_projected and proj is not None:
                pc = ccrs.PlateCarree()
                for seg in _split_for_projection(pts_360, clon=clon):
                    sub_segs, cur = [], []
                    for lon_w, lat_w in seg:
                        if min_lat is None or lat_w >= min_lat:
                            lon180 = ((lon_w + 180.0) % 360.0) - 180.0
                            cur.append((lon180, lat_w))
                        else:
                            if len(cur) >= 2:
                                sub_segs.append(cur)
                            cur = []
                    if len(cur) >= 2:
                        sub_segs.append(cur)
                    for s_pts in sub_segs:
                        arr = np.asarray(s_pts, dtype=np.float64)
                        xyz = proj.transform_points(pc, arr[:, 0], arr[:, 1])
                        valid = np.isfinite(xyz[:, 0]) & np.isfinite(xyz[:, 1])
                        if np.sum(valid) < 2:
                            continue
                        xs, ys = xyz[valid, 0], xyz[valid, 1]
                        if st["pip"] is not None:
                            eff = NOAAFrontPathEffect(
                                kind=st["pip"], size_pt=size_pt, spacing_pt=spacing_pt,
                                lw_pt=lw, halo_pt=halo_pt, min_sub_pt=min_sub_pt,
                            )
                            ax.plot(xs, ys, color=st["color"], linewidth=lw,
                                    path_effects=[eff], clip_on=True, zorder=z)
                        else:
                            ax.plot(xs, ys, color=st["color"], linestyle=st["ls"], linewidth=lw,
                                    path_effects=[pe.Stroke(linewidth=lw + halo_pt, foreground="white", alpha=0.88), pe.Normal()],
                                    clip_on=True, zorder=z)
                continue

            for seg in _split_for_projection(pts_360, clon=clon):
                if proj is not None and clon not in (0, 180):
                    xs = [p[0] - clon for p in seg]
                    plot_crs = proj
                else:
                    xs = [p[0] for p in seg]
                    plot_crs = ccrs.PlateCarree()
                ys = [p[1] for p in seg]
                if st["pip"] is not None:
                    eff = NOAAFrontPathEffect(
                        kind=st["pip"], size_pt=size_pt, spacing_pt=spacing_pt,
                        lw_pt=lw, halo_pt=halo_pt, min_sub_pt=min_sub_pt,
                    )
                    ax.plot(xs, ys, color=st["color"], linewidth=lw,
                            transform=plot_crs, path_effects=[eff], zorder=z)
                else:
                    ax.plot(xs, ys, color=st["color"], linestyle=st["ls"], linewidth=lw,
                            transform=plot_crs,
                            path_effects=[pe.Stroke(linewidth=lw + halo_pt, foreground="white", alpha=0.88), pe.Normal()],
                            zorder=z)


def plot_hl_centers(
    ax, lows: list[dict], highs: list[dict], is_global: bool = False, extent_lonlat: list[float] | None = None,
    proj=None, clon: float = 0.0, is_polar: bool = False, use_projected: bool = False,
):
    sym_size = 11.5 if is_global else 15.5
    num_size = 6.2 if is_global else 8.0
    y_off_pt = -7.5 if is_global else -10.5
    halo_w = 2.8 if is_global else 3.6

    lon_min = extent_lonlat[0] if extent_lonlat is not None else -180.0
    lon_max = extent_lonlat[1] if extent_lonlat is not None else 180.0
    lon_span = max(1.0, lon_max - lon_min)
    lat_min = extent_lonlat[2] if extent_lonlat is not None else -90.0
    lat_max = extent_lonlat[3] if extent_lonlat is not None else 90.0
    lat_span = max(1.0, lat_max - lat_min)

    for center, is_low in ([(c, True) for c in lows] + [(c, False) for c in highs]):
        lon_val = center["lon180"]
        lat_val = center["lat"]
        sym = center["kind"]
        col = COLOR_LOW if is_low else COLOR_HIGH
        num_col = "#991B1B" if is_low else "#1E3A8A"

        if (is_polar or use_projected) and proj is not None:
            px, py = proj.transform_point(lon_val, lat_val, ccrs.PlateCarree())
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            ax.text(
                px, py, sym,
                color=col, fontsize=sym_size, fontweight="bold", fontfamily="DejaVu Sans",
                ha="center", va="center",
                path_effects=[pe.withStroke(linewidth=halo_w, foreground="white")],
                clip_on=True, zorder=8.5,
            )
            if center.get("stamp_pressure", True):
                ax.annotate(
                    f"{center['p_hpa']}",
                    xy=(px, py),
                    xycoords="data",
                    xytext=(0, y_off_pt),
                    textcoords="offset points",
                    color=num_col, fontsize=num_size, fontweight="bold", fontfamily="DejaVu Sans",
                    ha="center", va="top",
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                    annotation_clip=True, zorder=8.4,
                )
            continue

        near_bottom = (extent_lonlat is not None) and ((lat_val - lat_min) / lat_span < 0.08)
        near_top = (extent_lonlat is not None) and ((lat_max - lat_val) / lat_span < 0.05)
        if proj is not None and clon not in (0, 180):
            lon_cmp = ((center["lon360"] - clon + 180.0) % 360.0) - 180.0 + clon
            plot_x = lon_cmp - clon
            plot_crs = proj
        else:
            lon_cmp = center["lon360"] if lon_max > 180.0 else lon_val
            plot_x = lon_val
            plot_crs = ccrs.PlateCarree()
        near_left = (extent_lonlat is not None) and (lon_span < 359.0) and ((lon_cmp - lon_min) / lon_span < 0.03)
        near_right = (extent_lonlat is not None) and (lon_span < 359.0) and ((lon_max - lon_cmp) / lon_span < 0.03)

        sym_va = "top" if near_top else ("bottom" if near_bottom else "center")
        sym_ha = "left" if near_left else ("right" if near_right else "center")
        num_yoff = (abs(y_off_pt) + 4.0) if near_bottom else (y_off_pt - (5.0 if near_top else 0.0))
        num_va = "bottom" if near_bottom else "top"

        ax.text(
            plot_x, lat_val, sym,
            color=col, fontsize=sym_size, fontweight="bold", fontfamily="DejaVu Sans",
            ha=sym_ha, va=sym_va, transform=plot_crs,
            path_effects=[pe.withStroke(linewidth=halo_w, foreground="white")],
            clip_on=True, zorder=8.5,
        )
        if center.get("stamp_pressure", True):
            ax.annotate(
                f"{center['p_hpa']}",
                xy=(plot_x, lat_val),
                xycoords=plot_crs._as_mpl_transform(ax),
                xytext=(0, num_yoff),
                textcoords="offset points",
                color=num_col, fontsize=num_size, fontweight="bold", fontfamily="DejaVu Sans",
                ha=sym_ha, va=num_va,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
                annotation_clip=True, zorder=8.4,
            )


def build_noaa_legend_handles(codes: list[str]):
    handles = []
    for c in codes:
        st = NOAA_STYLE[c]
        if st["pip"] is not None:
            eff = NOAAFrontPathEffect(
                kind=st["pip"], size_pt=4.0, spacing_pt=12.0,
                lw_pt=1.7 if c not in ("ITCZ", "MT") else 1.15, halo_pt=0.0, is_legend=True,
            )
            h = mlines.Line2D([], [], color=st["color"], linewidth=1.7, path_effects=[eff], label=f"{c}: {st['name']}")
        else:
            h = mlines.Line2D([], [], color=st["color"], linestyle=st["ls"], linewidth=st["lw"] + 0.3, label=f"{c}: {st['name']}")
        handles.append(h)

    handles.append(
        mlines.Line2D([], [], linestyle="none", marker=r"$\mathbf{L/C}$", markersize=12.5,
                      color=COLOR_LOW, markeredgewidth=0.35, label="L / C: Low / Trop. Cyclone")
    )
    handles.append(
        mlines.Line2D([], [], linestyle="none", marker=r"$\mathbf{H/A}$", markersize=12.5,
                      color=COLOR_HIGH, markeredgewidth=0.35, label="H / A: High / Trop. Anticyclone")
    )
    handles.append(
        mpatches.Patch(facecolor="#64748B", alpha=0.26, edgecolor="none",
                       label="Shading: Calibrated Prob (18%–90%+)")
    )
    return handles


def _save_fig_atomic(fig, out_path: Path, dpi: int = 135):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    v3._write_bytes_atomic(out_path, buf.getvalue())


def render_all_7_domains_v4(
    polylines_oriented: dict,
    raw_lows: list[dict],
    raw_highs: list[dict],
    cal_dict: dict,
    mslp_hpa: np.ndarray,
    pwat_mm: np.ndarray,
    trop_feats: dict,
    lons: np.ndarray,
    lats: np.ndarray,
    cycle_dt: datetime.datetime,
    fhr: int,
    out_dir: Path,
):
    valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
    days, rem_h = divmod(fhr, 24)
    lead_tag = f"+{days}d {rem_h:02d}h" if days > 0 else f"+{rem_h:02d}h"
    title_stamp = f"GFS Init {cycle_dt:%Y-%m-%d %HZ} | F{fhr:03d} ({lead_tag}) | Valid {valid_dt:%Y-%m-%d %HZ}"

    lats_05 = lats[::2]
    lons_05 = lons[::2]
    mslp_sm = gaussian_filter(mslp_hpa[::2, ::2], sigma=1.6, mode=("nearest", "wrap"))
    mslp_cyc, lons_05_cyc = add_cyclic_point(mslp_sm, coord=lons_05)
    pwat_sm = gaussian_filter(pwat_mm[::2, ::2], sigma=1.4, mode=("nearest", "wrap"))
    pwat_cyc, _ = add_cyclic_point(pwat_sm, coord=lons_05)

    cal_cyc_05 = {}
    for code in ALL_BOUNDARIES:
        sm = gaussian_filter(cal_dict[code][::2, ::2], sigma=0.8, mode=("nearest", "wrap"))
        cyc, _ = add_cyclic_point(sm, coord=lons_05)
        cal_cyc_05[code] = cyc

    maps_root = out_dir / "maps"

    # 1. GLOBAL ROBINSON (All 9 Boundaries + NOAA Symbology + L/H/C/A incl. Greenland & Antarctic Highs)
    trop_lows_raw = [c for c in raw_lows if abs(c["lat"]) <= 23.5]
    extra_lows_raw = [c for c in raw_lows if abs(c["lat"]) > 23.5]
    trop_highs_raw = [c for c in raw_highs if abs(c["lat"]) <= 23.5]
    antarctic_highs_raw = [c for c in raw_highs if c.get("is_antarctic")]
    mid_highs_raw = [c for c in raw_highs if abs(c["lat"]) > 23.5 and not c.get("is_antarctic")]

    lows_g_e, highs_g_e = filter_hl_for_domain(
        extra_lows_raw, mid_highs_raw, min_same_km=1250.0, min_cross_km=850.0, max_lows=20, max_highs=18
    )
    lows_g_t, highs_g_t = filter_hl_for_domain(
        trop_lows_raw, trop_highs_raw, min_same_km=1400.0, min_cross_km=950.0, max_lows=4, max_highs=3
    )
    _, highs_g_ant = filter_hl_for_domain(
        [], antarctic_highs_raw, min_same_km=1800.0, min_cross_km=1000.0, max_lows=0, max_highs=2
    )
    lows_g = lows_g_e + lows_g_t
    highs_g = highs_g_e + highs_g_t + highs_g_ant

    fig = plt.figure(figsize=(15.5, 8.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson(central_longitude=0))
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.55, edgecolor="#4B5563", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#9CA3AF", zorder=2)
    ax.gridlines(linewidth=0.3, color="#9CA3AF", alpha=0.45, linestyle=":")
    plot_probability_shading_v4(ax, cal_cyc_05, lons_05_cyc, lats_05, ALL_BOUNDARIES, alpha_scale=0.80)
    cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(956, 1052, 4),
                    colors="#475569", linewidths=0.45, alpha=0.50, transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, levels=np.arange(960, 1048, 8), inline=True, fontsize=5.8, fmt="%d")
    plot_noaa_polylines(ax, polylines_oriented, ALL_BOUNDARIES, clon=0, is_global=True)
    plot_hl_centers(ax, lows_g, highs_g, is_global=True)
    ax.legend(handles=build_noaa_legend_handles(ALL_BOUNDARIES), loc="lower center",
              bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=8.0, handlelength=2.8, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v4 — NOAA Symbology 9-Boundary Forecast\n{title_stamp}",
                 fontsize=12.4, fontweight="bold", pad=10)
    _save_fig_atomic(fig, maps_root / "global" / f"global_v4_F{fhr:03d}.png", dpi=135)

    # 2. TROPICAL & MONSOON BELT (35°S-35°N Pacific-Centered + NOAA ITCZ/MT + C/A + PWAT)
    trop_codes = ["ITCZ", "MT", "TT", "CF", "WF", "SF", "TROF"]
    lows_t, highs_t = filter_hl_for_domain(
        raw_lows, raw_highs,
        min_same_km=1050.0, min_cross_km=750.0, max_lows=12, max_highs=12,
        extent_lonlat=[0, 360, -35.0, 35.0], clon=180, margin_frac=0.015,
    )
    fig = plt.figure(figsize=(17.0, 6.6))
    proj_t = ccrs.PlateCarree(central_longitude=180)
    ax = fig.add_subplot(1, 1, 1, projection=proj_t)
    ax.set_extent([-180, 180, -35.0, 35.0], crs=proj_t)
    ax.add_feature(cfeature.LAND, facecolor="#F5F5F4", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#F0F7FC", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#374151", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#6B7280", zorder=2)
    ax.axhline(0, color="#111827", linewidth=0.75, linestyle="--", alpha=0.55, zorder=2.5)
    ax.contourf(lons_05_cyc, lats_05, pwat_cyc, levels=[42, 52, 62, 85],
                colors=["#BAE6FD", "#7DD3FC", "#38BDF8"], alpha=0.22, transform=ccrs.PlateCarree(), zorder=1)
    plot_probability_shading_v4(ax, cal_cyc_05, lons_05_cyc, lats_05, trop_codes, alpha_scale=0.80)
    skip = (slice(None, None, 6), slice(None, None, 10))
    ax.quiver(v3.LONS_TROP[skip[1]], v3.LATS_TROP[skip[0]],
              gaussian_filter(trop_feats["u_850"], 2.0, mode=("nearest", "wrap"))[skip],
              gaussian_filter(trop_feats["v_850"], 2.0, mode=("nearest", "wrap"))[skip],
              color="#334155", alpha=0.32, scale=430, width=0.0013, transform=ccrs.PlateCarree(), zorder=3.8)
    cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(992, 1032, 4),
                    colors="#475569", linewidths=0.55, alpha=0.60, transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, inline=True, fontsize=6.4, fmt="%d")
    plot_noaa_polylines(ax, polylines_oriented, trop_codes, clon=180, is_global=False)
    plot_hl_centers(ax, lows_t, highs_t, is_global=False, extent_lonlat=[0, 360, -35.0, 35.0])
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#6B7280", alpha=0.45)
    gl.top_labels = False
    gl.right_labels = False
    ax.legend(handles=build_noaa_legend_handles(trop_codes), loc="lower center",
              bbox_to_anchor=(0.5, -0.25), ncol=5, fontsize=8.0, handlelength=2.8, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v4 — Tropical Belt (NOAA ITCZ, MT, C/A & PWAT >42mm)\n{title_stamp}",
                 fontsize=12.0, fontweight="bold")
    _save_fig_atomic(fig, maps_root / "tropical" / f"tropical_v4_F{fhr:03d}.png", dpi=135)

    # 3-7. REGIONAL DOMAINS (CONUS, C/S America, Europe 0°, Middle East, Australia/SH)
    zooms = [
        ("conus",    "CONUS & Western Atlantic (NOAA Fronts, Troughs, Drylines & Waves)", [-132, -55, 14, 56],  0,   (11.8, 7.5)),
        ("americas", "Central & South America (ITCZ, SACZ, Andes & SH Fronts)",           [-120, -30, -58, 32], 0,   (11.0, 8.8)),
        ("europe",   "Europe & North Atlantic (0° Prime Meridian Continuity)",            [-45, 45, 25, 72],    0,   (11.8, 7.5)),
        ("mideast",  "Middle East, North Africa & Arabian Sea",                           [15, 78, 5, 48],      0,   (11.6, 7.6)),
        ("sh_aus",   "Australia, Coral Sea, NZ & Southern Ocean (MT + SH Fronts)",        [95, 185, -55, 5],    180, (11.8, 7.5)),
    ]
    for tag, subtitle, extent, clon, fsize in zooms:
        lows_r, highs_r = filter_hl_for_domain(
            raw_lows, raw_highs,
            min_same_km=750.0, min_cross_km=520.0, max_lows=12, max_highs=12,
            extent_lonlat=extent, clon=clon, margin_frac=0.0,
        )
        fig = plt.figure(figsize=fsize)
        proj = ccrs.PlateCarree(central_longitude=clon)
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        if clon == 180:
            ax.set_extent([extent[0] - 180, extent[1] - 180, extent[2], extent[3]], crs=proj)
        else:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#374151", zorder=2)
        ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#6B7280", zorder=2)
        if tag == "conus":
            ax.add_feature(cfeature.STATES, linewidth=0.35, edgecolor="#9CA3AF", zorder=2)
        if tag == "europe":
            ax.axvline(0, color="#6B7280", linewidth=0.7, linestyle=":", alpha=0.6)
        plot_probability_shading_v4(ax, cal_cyc_05, lons_05_cyc, lats_05, ALL_BOUNDARIES, alpha_scale=0.82)
        cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(956, 1052, 4),
                        colors="#475569", linewidths=0.60, alpha=0.62, transform=ccrs.PlateCarree(), zorder=4)
        ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")
        plot_noaa_polylines(ax, polylines_oriented, ALL_BOUNDARIES, clon=clon, is_global=False)
        plot_hl_centers(ax, lows_r, highs_r, is_global=False, extent_lonlat=extent)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#9CA3AF", alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        ax.legend(handles=build_noaa_legend_handles(ALL_BOUNDARIES), loc="lower center",
                  bbox_to_anchor=(0.5, -0.19), ncol=4, fontsize=7.6, handlelength=2.8, frameon=True, facecolor="white")
        ax.set_title(f"FrontFinder Global v4 — {subtitle}\n{title_stamp}", fontsize=11.3, fontweight="bold")
        _save_fig_atomic(fig, maps_root / tag / f"{tag}_v4_F{fhr:03d}.png", dpi=135)

    # 8. RUS/N.W. ASIA (20°E–130°E, 35°N–82°N: Lambert Conformal — Western Russia, Central Asia & Siberia)
    rus_extent = [20, 130, 35, 82]
    rus_clon = 75
    lows_rus, highs_rus = filter_hl_for_domain(
        raw_lows, raw_highs,
        min_same_km=750.0, min_cross_km=520.0, max_lows=14, max_highs=14,
        extent_lonlat=rus_extent, clon=rus_clon, margin_frac=0.0,
    )
    lat_mask_rus = lats_05 >= 15.0
    lats_rus = lats_05[lat_mask_rus]
    cal_rus = {k: v[lat_mask_rus, :] for k, v in cal_cyc_05.items()}
    mslp_rus = mslp_cyc[lat_mask_rus, :]

    fig = plt.figure(figsize=(12.2, 7.6))
    proj_rus = ccrs.LambertConformal(central_longitude=rus_clon, central_latitude=58, standard_parallels=(45, 70))
    ax = fig.add_subplot(1, 1, 1, projection=proj_rus)
    ax.set_extent(rus_extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#374151", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#6B7280", zorder=2)
    plot_probability_shading_v4(ax, cal_rus, lons_05_cyc, lats_rus, ALL_BOUNDARIES, alpha_scale=0.82)
    cs = ax.contour(lons_05_cyc, lats_rus, mslp_rus, levels=np.arange(940, 1060, 4),
                    colors="#475569", linewidths=0.60, alpha=0.62, transform=ccrs.PlateCarree(), zorder=4)
    clbls = ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")
    for txt in clbls:
        txt.set_clip_on(True)
        txt.set_clip_path(ax.patch)
    plot_noaa_polylines(ax, polylines_oriented, ALL_BOUNDARIES, clon=rus_clon, is_global=False, proj=proj_rus, use_projected=True, min_lat=15.0)
    plot_hl_centers(ax, lows_rus, highs_rus, is_global=False, extent_lonlat=rus_extent, proj=proj_rus, clon=rus_clon, use_projected=True)
    gl = ax.gridlines(draw_labels=True, xlocs=[20, 40, 60, 80, 100, 120, 140], ylocs=[40, 50, 60, 70, 80],
                      linewidth=0.35, color="#9CA3AF", alpha=0.5, x_inline=False, y_inline=False)
    gl.top_labels = False
    gl.right_labels = False
    gl.rotate_labels = False
    ax.legend(handles=build_noaa_legend_handles(ALL_BOUNDARIES), loc="lower center",
              bbox_to_anchor=(0.5, -0.20), ncol=4, fontsize=7.6, handlelength=2.8, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v4 — RUS/N.W. Asia (Lambert Conformal — Western Russia, Central Asia & Siberia)\n{title_stamp}",
                 fontsize=11.3, fontweight="bold")
    _save_fig_atomic(fig, maps_root / "rus_nw_asia" / f"rus_nw_asia_v4_F{fhr:03d}.png", dpi=135)

    # 9. CHINA/S.E. ASIA (70°E–185°E, 5°N–78°N: Robinson — China, SE Asia, Russian Far East & NW Pacific)
    csa_extent = [70, 185, 5, 78]
    csa_clon = 128
    lows_csa, highs_csa = filter_hl_for_domain(
        raw_lows, raw_highs,
        min_same_km=750.0, min_cross_km=520.0, max_lows=16, max_highs=16,
        extent_lonlat=csa_extent, clon=csa_clon, margin_frac=0.0,
    )
    fig = plt.figure(figsize=(12.2, 8.2))
    proj_csa = ccrs.Robinson(central_longitude=csa_clon)
    ax = fig.add_subplot(1, 1, 1, projection=proj_csa)
    ax.set_extent([csa_extent[0] - csa_clon, csa_extent[1] - csa_clon, csa_extent[2], csa_extent[3]],
                  crs=ccrs.PlateCarree(central_longitude=csa_clon))
    ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#374151", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#6B7280", zorder=2)
    plot_probability_shading_v4(ax, cal_cyc_05, lons_05_cyc, lats_05, ALL_BOUNDARIES, alpha_scale=0.82)
    cs = ax.contour(lons_05_cyc, lats_05, mslp_cyc, levels=np.arange(940, 1060, 4),
                    colors="#475569", linewidths=0.60, alpha=0.62, transform=ccrs.PlateCarree(), zorder=4)
    clbls = ax.clabel(cs, inline=True, fontsize=6.8, fmt="%d")
    for txt in clbls:
        txt.set_clip_on(True)
        txt.set_clip_path(ax.patch)
    plot_noaa_polylines(ax, polylines_oriented, ALL_BOUNDARIES, clon=csa_clon, is_global=False, proj=proj_csa, use_projected=True)
    plot_hl_centers(ax, lows_csa, highs_csa, is_global=False, extent_lonlat=csa_extent, proj=proj_csa, clon=csa_clon, use_projected=True)
    gl = ax.gridlines(draw_labels=True, xlocs=[80, 100, 120, 140, 160, 180], ylocs=[10, 20, 30, 40, 50, 60, 70],
                      linewidth=0.35, color="#9CA3AF", alpha=0.5, x_inline=False, y_inline=False)
    gl.top_labels = False
    gl.right_labels = False
    gl.rotate_labels = False
    ax.legend(handles=build_noaa_legend_handles(ALL_BOUNDARIES), loc="lower center",
              bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=7.6, handlelength=2.8, frameon=True, facecolor="white")
    ax.set_title(f"FrontFinder Global v4 — China/S.E. Asia (Robinson — China, SE Asia, Russian Far East & NW Pacific)\n{title_stamp}",
                 fontsize=11.3, fontweight="bold")
    _save_fig_atomic(fig, maps_root / "china_se_asia" / f"china_se_asia_v4_F{fhr:03d}.png", dpi=135)

    # 10-11. POLAR STEREOGRAPHIC VIEWS (N. Pole 50°N–90°N & S. Pole 90°S–50°S)
    theta_circle = np.linspace(0, 2 * np.pi, 180)
    circle_verts = np.vstack([np.sin(theta_circle), np.cos(theta_circle)]).T
    circle_path = MplPath(circle_verts * 0.5 + 0.5)

    polar_specs = [
        ("north_pole", "N. Pole (North Polar Stereographic, 50°N–90°N)",
         ccrs.NorthPolarStereo(central_longitude=0), [-180, 180, 50, 90], True, 45.0, 51.0, [60, 70, 80]),
        ("south_pole", "S. Pole (South Polar Stereographic, 90°S–50°S)",
         ccrs.SouthPolarStereo(central_longitude=0), [-180, 180, -90, -50], False, -45.0, -51.0, [-80, -70, -60]),
    ]
    for ptag, psub, pproj, pext, is_np, lat_slice_lim, hl_lat_lim, ylocs_p in polar_specs:
        if is_np:
            lat_mask_05 = lats_05 >= lat_slice_lim
            p_lows_in = [c for c in raw_lows if c["lat"] >= hl_lat_lim]
            p_highs_in = [c for c in raw_highs if c["lat"] >= hl_lat_lim]
        else:
            lat_mask_05 = lats_05 <= lat_slice_lim
            p_lows_in = [c for c in raw_lows if c["lat"] <= hl_lat_lim]
            p_highs_in = [c for c in raw_highs if c["lat"] <= hl_lat_lim]

        lows_p, highs_p = filter_hl_for_domain(
            p_lows_in, p_highs_in, min_same_km=750.0, min_cross_km=520.0, max_lows=14, max_highs=14
        )
        lats_p = lats_05[lat_mask_05]
        cal_p = {k: v[lat_mask_05, :] for k, v in cal_cyc_05.items()}
        mslp_p = mslp_cyc[lat_mask_05, :]

        fig = plt.figure(figsize=(10.5, 10.2))
        ax = fig.add_subplot(1, 1, 1, projection=pproj)
        ax.set_extent(pext, crs=ccrs.PlateCarree())
        ax.set_boundary(circle_path, transform=ax.transAxes)
        ax.add_feature(cfeature.LAND, facecolor="#F3F4F6", zorder=0)
        ax.add_feature(cfeature.OCEAN, facecolor="#EDF4FA", zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.65, edgecolor="#374151", zorder=2)
        ax.add_feature(cfeature.BORDERS, linewidth=0.40, edgecolor="#6B7280", zorder=2)
        plot_probability_shading_v4(ax, cal_p, lons_05_cyc, lats_p, ALL_BOUNDARIES, alpha_scale=0.82)
        cs = ax.contour(lons_05_cyc, lats_p, mslp_p, levels=np.arange(920, 1060, 4),
                        colors="#475569", linewidths=0.58, alpha=0.62, transform=ccrs.PlateCarree(), zorder=4)
        clbls = ax.clabel(cs, inline=True, fontsize=6.5, fmt="%d")
        for txt in clbls:
            txt.set_clip_on(True)
            txt.set_clip_path(ax.patch)
        plot_noaa_polylines(
            ax, polylines_oriented, ALL_BOUNDARIES, clon=0, is_global=False,
            proj=pproj, is_polar=True, polar_lat_bound=42.0 if is_np else -42.0, is_north_pole=is_np,
        )
        plot_hl_centers(ax, lows_p, highs_p, is_global=False, proj=pproj, is_polar=True)
        gl = ax.gridlines(draw_labels=True, xlocs=np.arange(-180, 180, 30), ylocs=ylocs_p,
                          linewidth=0.35, color="#9CA3AF", alpha=0.55, x_inline=False, y_inline=False)
        gl.rotate_labels = False
        ax.legend(handles=build_noaa_legend_handles(ALL_BOUNDARIES), loc="lower center",
                  bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=7.6, handlelength=2.8, frameon=True, facecolor="white")
        ax.set_title(f"FrontFinder Global v4 — {psub}\n{title_stamp}", fontsize=11.3, fontweight="bold", pad=14)
        _save_fig_atomic(fig, maps_root / ptag / f"{ptag}_v4_F{fhr:03d}.png", dpi=135)


def build_all_7_gifs_v4(out_dir: Path, fhrs: list[int], duration_ms: int = 480) -> dict:
    if len(fhrs) < 2:
        return {}
    from PIL import Image

    loops_dir = out_dir / "loops"
    loops_dir.mkdir(parents=True, exist_ok=True)
    maps_root = out_dir / "maps"
    summary = {}
    for dom in ALL_DOMAINS:
        paths = [maps_root / dom / f"{dom}_v4_F{fhr:03d}.png" for fhr in fhrs]
        paths = [p for p in paths if p.is_file()]
        if len(paths) < 2:
            continue
        frames = []
        base_size = None
        for p in paths:
            im = Image.open(p).convert("RGB")
            if base_size is None:
                base_size = im.size
            elif im.size != base_size:
                im = im.resize(base_size, Image.Resampling.LANCZOS)
            frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=192))
        gif_path = loops_dir / f"{dom}_v4_loop.gif"
        buf = io.BytesIO()
        frames[0].save(
            buf, format="GIF", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, optimize=True,
        )
        v3._write_bytes_atomic(gif_path, buf.getvalue())
        summary[dom] = {"path": str(gif_path), "frames": len(frames), "size_mb": round(gif_path.stat().st_size / 1e6, 2)}
    return summary


def build_v4_geojson(
    polylines_oriented: dict,
    raw_lows: list[dict],
    raw_highs: list[dict],
    raw_dict: dict,
    cal_dict: dict,
    cycle_dt: datetime.datetime,
    fhr: int,
) -> dict:
    """Emit RFC 7946 GeoJSON with physically oriented front LineStrings + synoptic/tropical H/L/C/A points."""
    valid_dt = cycle_dt + datetime.timedelta(hours=fhr)
    init_iso = cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    valid_iso = valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_label = f"Run: {cycle_dt:%Y-%m-%d %HZ} | F{fhr:03d} | Valid: {valid_dt:%Y-%m-%d %HZ}"

    features = []
    for code in ALL_BOUNDARIES:
        st = NOAA_STYLE[code]
        for pts_360 in polylines_oriented.get(code, []):
            length_km = v3._polyline_length_km(pts_360)
            for seg in v3._split_antimeridian_rfc7946(pts_360):
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": seg},
                    "properties": {
                        "feature_category": "boundary",
                        "boundary_code": code,
                        "boundary_name": st["name"],
                        "source_model": st["source"],
                        "stroke": st["color"],
                        "symbology_pip": st["pip"],
                        "line_style": st["ls"],
                        "length_km": round(length_km, 1),
                        "pip_side": "left" if st["pip"] in ("cold", "warm", "occluded", "dryline") else ("cold_left_warm_right" if st["pip"] == "stationary" else "none"),
                        "run_time_utc": init_iso,
                        "valid_time_utc": valid_iso,
                        "forecast_hour": fhr,
                        "timestamp_label": ts_label,
                    },
                })

    # Add synoptic/tropical pressure centers as Point features
    for c in raw_lows + raw_highs:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(c["lon180"], 2), round(c["lat"], 2)]},
            "properties": {
                "feature_category": "pressure_center",
                "symbol": c["kind"],
                "pressure_hpa": c["p_hpa"],
                "stamp_pressure": bool(c.get("stamp_pressure", True)),
                "prominence_5deg_hpa": c.get("prom"),
                "prominence_10deg_hpa": c.get("prom10"),
                "run_time_utc": init_iso,
                "valid_time_utc": valid_iso,
                "forecast_hour": fhr,
            },
        })

    legend_meta = [
        {
            "code": c,
            "name": NOAA_STYLE[c]["name"],
            "color": NOAA_STYLE[c]["color"],
            "symbology_pip": NOAA_STYLE[c]["pip"],
            "line_style": NOAA_STYLE[c]["ls"],
            "source_model": NOAA_STYLE[c]["source"],
            "count": len(polylines_oriented[c]),
        }
        for c in ALL_BOUNDARIES
    ]
    return {
        "type": "FeatureCollection",
        "metadata": {
            "generator": "FrontFinder Global v4 (NOAA OPC/WPC/NHC Symbology + 14-Day 9-Boundary Operational)",
            "version": "v4",
            "run_time_utc": init_iso,
            "valid_time_utc": valid_iso,
            "forecast_hour": fhr,
            "timestamp_label": ts_label,
            "boundary_classes": ALL_BOUNDARIES,
            "pressure_center_counts": {"lows_and_cyclones": len(raw_lows), "highs_and_anticyclones": len(raw_highs)},
            "legend": legend_meta,
        },
        "features": features,
    }


def main():
    parser = argparse.ArgumentParser(description="FrontFinder Global v4 — NOAA Symbology 14-Day 9-Boundary Forecast Runner")
    parser.add_argument("--cycle", type=str, default="auto", help="YYYYMMDDHH or 'auto' (latest complete cycle)")
    parser.add_argument("--forecast_hours", nargs="+", type=int, default=None,
                        help="Custom forecast hours (default: 0..168 step 6 + 180..336 step 12 = 43 steps)")
    parser.add_argument("--backend", type=str, default="tf", choices=["tf", "onnx"])
    parser.add_argument("--onnx_precision", type=str, default="int8", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--min_front_km", type=float, default=250.0)
    parser.add_argument("--out_root", type=str, default="forecasts_global_v4")
    parser.add_argument("--keep_cycles", type=int, default=4, help="Retain last N cycles on disk (0=unlimited)")
    parser.add_argument("--wait_minutes", type=int, default=20)
    parser.add_argument("--gif_duration_ms", type=int, default=480)
    args = parser.parse_args()

    t_run_start = time.time()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    fhrs = sorted(set(args.forecast_hours)) if args.forecast_hours else list(DEFAULT_14DAY_FHRS)
    repo_root = Path(__file__).resolve().parent

    m8_meta = json.loads((repo_root / "trained_model/model_8/onnx/model_8_runtime_meta.json").read_text(encoding="utf-8"))
    m9_meta = json.loads((repo_root / "trained_model/model_9_trop/onnx/model_9_trop_runtime_meta.json").read_text(encoding="utf-8"))
    pl_numeric = [int(lvl) for lvl in m8_meta["pressure_levels"] if lvl != "surface"]
    idx850 = pl_numeric.index(850) + 1

    m8_engine = v3.Model8Engine(args.backend, repo_root, precision=args.onnx_precision, batch_size=args.batch_size)
    m9_engine = v3.Model9TropEngine(repo_root / "trained_model/model_9_trop/onnx/model_9_trop_fp32.onnx")

    session = v3.make_http_session()
    if args.cycle.lower() == "auto":
        cycle_dt = v3.detect_latest_complete_gfs_cycle(session, check_fhr=max(fhrs), wait_minutes=args.wait_minutes)
    else:
        cycle_dt = datetime.datetime.strptime(args.cycle, "%Y%m%d%H")

    out_root = repo_root / args.out_root
    out_dir = out_root / f"gfs_{cycle_dt:%Y%m%d%H}"
    (out_dir / "geojson").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(f"/dev/shm/ff_v4_grib_{cycle_dt:%Y%m%d%H}_{os.getpid()}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== FrontFinder Global v4 (NOAA Symbology) | Cycle {cycle_dt:%Y-%m-%d %HZ} | "
        f"{len(fhrs)} steps (F{fhrs[0]:03d}..F{fhrs[-1]:03d}) | {len(ALL_DOMAINS)} domains + shading + loops ===",
        flush=True,
    )

    prev_dt = cycle_dt - datetime.timedelta(hours=6)
    prev_raw_m8 = None
    prev_fhr_val = -6
    try:
        prev_grib, p_mb, p_s = v3.download_gfs_subset_v3(
            session, prev_dt, 0, cache_dir, tag=f"gfs_{prev_dt:%Y%m%d%H}_f000_prev6h.grib2"
        )
        prev_raw_m8_full, _, _, _ = v3.load_raw_gfs_fields_v3(prev_grib, m8_meta["pressure_levels"])
        prev_raw_m8 = {"T": prev_raw_m8_full["T"], "sp_z": prev_raw_m8_full["sp_z"]}
        prev_grib.unlink(missing_ok=True)
        print(f"  Loaded t-6h analysis ({prev_dt:%Y-%m-%d %HZ}, {p_mb:.1f} MB in {p_s:.1f}s) for live F000 tendencies.", flush=True)
    except Exception as exc:
        print(f"  WARN: Could not fetch t-6h analysis ({exc}); F000 will use zero tendency.", flush=True)

    step_records = []
    completed_fhrs = []

    try:
        for idx_step, fhr in enumerate(fhrs, 1):
            t_step = time.time()
            try:
                grib_path, dl_mb, dl_sec = v3.download_gfs_subset_v3(session, cycle_dt, fhr, cache_dir)
                raw_m8, raw_trop, lons, lats = v3.load_raw_gfs_fields_v3(grib_path, m8_meta["pressure_levels"])
                grib_path.unlink(missing_ok=True)
            except Exception as exc:
                print(f"  [F{fhr:03d}] SKIPPED (download/parse error: {exc})", flush=True)
                continue

            dt_prev = float(fhr - prev_fhr_val)
            raw_m8_probs, m8_prep_s, m8_inf_s = v3.infer_model8_global(
                m8_engine, raw_m8, prev_raw_m8, dt_prev, lats, m8_meta, stride=args.stride
            )
            cal_m8_probs = v3.apply_m8_calibration(raw_m8_probs, m8_meta, cal_km=250)

            raw_trop_probs, trop_feats, m9_prep_s, m9_inf_s = v3.infer_model9_tropical(m9_engine, raw_trop)
            cal_trop_probs = v3.apply_trop_calibration(raw_trop_probs, m9_meta)

            raw_dict, cal_dict = v3.synthesize_9_boundaries_0p25(
                raw_m8_probs, cal_m8_probs, raw_trop_probs, cal_trop_probs, lats, m8_meta["front_keys"]
            )
            _, polylines_raw = v3.extract_all_9_boundaries(
                raw_dict, cal_dict, lons, lats, v3.DEFAULT_RAW_THRESHOLDS, args.min_front_km, cycle_dt, fhr
            )

            # NOAA Symbology Physics: Thermodynamic orientation + H/L/C/A pressure center detection
            t_sym = time.time()
            thermo = compute_thermo_grids(raw_m8, idx850)
            raw_lows, raw_highs = detect_hl_centers(raw_m8["mslp_hpa"], thermo["sp_hpa"], thermo["wspd_sfc"], lons, lats)
            polylines_oriented = orient_polylines_physically(polylines_raw, thermo, raw_lows)
            sym_s = time.time() - t_sym

            t_io = time.time()
            geojson = build_v4_geojson(polylines_oriented, raw_lows, raw_highs, raw_dict, cal_dict, cycle_dt, fhr)
            v3._write_bytes_atomic(
                out_dir / "geojson" / f"fronts_global_v4_F{fhr:03d}.geojson",
                json.dumps(geojson, separators=(",", ":")).encode("utf-8"),
            )
            render_all_7_domains_v4(
                polylines_oriented, raw_lows, raw_highs, cal_dict,
                raw_m8["mslp_hpa"], raw_m8["pwat_mm"], trop_feats,
                lons, lats, cycle_dt, fhr, out_dir,
            )
            io_s = time.time() - t_io

            prev_raw_m8 = {"T": raw_m8["T"], "sp_z": raw_m8["sp_z"]}
            prev_fhr_val = fhr

            rss_now = proc.memory_info().rss / (1024 * 1024)
            peak_rss_mb = max(peak_rss_mb, rss_now)
            counts = {k: len(polylines_oriented[k]) for k in ALL_BOUNDARIES}
            step_total = time.time() - t_step
            completed_fhrs.append(fhr)

            step_records.append({
                "fhr": fhr,
                "valid_time_utc": (cycle_dt + datetime.timedelta(hours=fhr)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "download_mb": round(dl_mb, 2),
                "download_sec": round(dl_sec, 2),
                "m8_prep_sec": round(m8_prep_s, 2),
                "m8_infer_sec": round(m8_inf_s, 2),
                "m9_infer_sec": round(m9_inf_s, 2),
                "symbology_sec": round(sym_s, 2),
                "render_io_sec": round(io_s, 2),
                "step_total_sec": round(step_total, 2),
                "rss_mb": round(rss_now, 1),
                "boundary_counts": counts,
                "pressure_centers": {"L_C": len(raw_lows), "H_A": len(raw_highs)},
            })
            cnt_str = " ".join(f"{k}:{counts[k]}" for k in ALL_BOUNDARIES)
            print(
                f"  [{idx_step:02d}/{len(fhrs):02d} F{fhr:03d}] dl={dl_sec:4.1f}s m8={m8_inf_s:4.1f}s "
                f"sym={sym_s:3.2f}s io={io_s:4.1f}s tot={step_total:4.1f}s | {cnt_str} | "
                f"H/L={len(raw_highs)}/{len(raw_lows)} | RSS={rss_now:.0f}MB",
                flush=True,
            )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    t_gif = time.time()
    gif_summary = build_all_7_gifs_v4(out_dir, completed_fhrs, duration_ms=args.gif_duration_ms)
    gif_sec = time.time() - t_gif

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    total_runtime = time.time() - t_run_start

    manifest = {
        "pipeline": "FrontFinder Global v4 (NOAA OPC/WPC/NHC Symbology 14-Day 9-Boundary Operational)",
        "version": "v4",
        "symbology": "NOAA OPC/WPC/NHC frontal pips, dual-red ITCZ/MT, synoptic L/H & tropical C/A",
        "cycle_utc": cycle_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cycle_tag": f"{cycle_dt:%Y%m%d%H}",
        "models": {
            "model_8": {"file": m8_engine.file_name, "backend": args.backend, "provider": m8_engine.active_provider},
            "model_9_trop": {"file": m9_engine.file_name, "provider": m9_engine.active_provider},
        },
        "schedule": "6-hourly F000-F168 (7 days) + 12-hourly F180-F336 (14 days)",
        "forecast_hours_requested": fhrs,
        "forecast_hours_completed": completed_fhrs,
        "num_steps": len(completed_fhrs),
        "domains": ALL_DOMAINS,
        "boundary_classes": ALL_BOUNDARIES,
        "probability_shading": True,
        "loops": gif_summary,
        "gif_build_sec": round(gif_sec, 2),
        "total_runtime_sec": round(total_runtime, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "total_output_mb": round(total_bytes / 1e6, 2),
        "steps": step_records,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    v3._write_bytes_atomic(out_dir / f"manifest_{cycle_dt:%Y%m%d%H}.json", manifest_bytes)
    v3._write_bytes_atomic(out_root / "latest_manifest.json", manifest_bytes)

    v3.prune_old_cycles(out_root, keep_cycles=args.keep_cycles)

    print(
        f"\n=== FrontFinder Global v4 Complete | Cycle {cycle_dt:%Y-%m-%d %HZ} | "
        f"{len(completed_fhrs)}/{len(fhrs)} steps | {len(gif_summary)}/{len(ALL_DOMAINS)} GIF loops | "
        f"Runtime: {total_runtime:.1f}s | Peak RAM: {peak_rss_mb:.1f} MB | Output: {total_bytes / 1e6:.2f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
