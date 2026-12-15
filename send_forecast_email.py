#!/usr/bin/env python3
"""
FrontFinder AI — Automated Gmail SMTP Operational Forecast Emailer
==================================================================
Reads a completed 14-day 9-boundary GFS cycle manifest from `forecasts_global_v4/`
(or `forecasts_global_v3/` when explicitly specified), renders a styled UTF-8 HTML +
plain-text operational forecast summary (including the Cloudflare web portal link
and 9-class boundary count table at F000, F048, F120, F168, F240, and F336),
attaches the Global, CONUS, Central & South America (`americas`), and Tropical
animated GIF loops (automatically optimizing GIF palette/delta compression when
needed so all attachments fit safely below Gmail's 25 MiB MIME limit without
visible quality loss), and sends via Gmail SMTP (SSL/465 or STARTTLS/587).

Configuration is loaded from `.gmail_smtp.env` (gitignored) and/or environment
variables:
    GMAIL_SMTP_USER=you@gmail.com
    GMAIL_SMTP_APP_PASSWORD=xxxx xxxx xxxx xxxx
    GMAIL_SMTP_TO=dave8506@gmail.com,david.drainer@us.af.mil,progged@gmail.com
    GMAIL_SMTP_FROM_NAME=FrontFinder Forecast Bot
    GMAIL_SMTP_HOST=smtp.gmail.com
    GMAIL_SMTP_PORT=465
    FF_PORTAL_URL=https://frontfinder-portal.frontfinder-wx.workers.dev
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import re
import shutil
import smtplib
import ssl
import subprocess
import tempfile
import time
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

SUMMARY_FHRS = [0, 48, 120, 168, 240, 336]
BOUNDARY_CLASSES = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"]
DEFAULT_RECIPIENTS = "dave8506@gmail.com,david.drainer@us.af.mil,progged@gmail.com"
DEFAULT_ATTACHMENTS = "global,conus,americas,tropical"
DEFAULT_OUT_ROOT = "forecasts_global_v4"
DEFAULT_PORTAL_URL = "https://frontfinder-portal.frontfinder-wx.workers.dev"
MAX_TOTAL_ATTACHMENT_MB = 17.2  # ~23.0 MiB after base64 + HTML; safely below Gmail's 25 MiB MIME limit
HARD_MIME_LIMIT_BYTES = int(24.5 * 1024 * 1024)

DOMAIN_DISPLAY_NAMES = {
    "global": "Global",
    "conus": "CONUS",
    "americas": "Central & South America",
    "tropical": "Tropical",
    "europe": "Europe",
    "mideast": "Middle East",
    "sh_aus": "Southern Hemisphere / Australia",
    "rus_nw_asia": "RUS/N.W. Asia",
    "china_se_asia": "China/S.E. Asia",
    "north_pole": "N. Pole",
    "south_pole": "S. Pole",
}

# Quality-first adaptive GIF optimization ladder:
# (scale_global, scale_regional, scale_tropical, max_colors)
GIF_COMPRESSION_LADDER: list[tuple[float, float, float, int]] = [
    (1.00, 1.00, 1.00, 128),  # Native resolution, shared global palette + delta frames
    (0.80, 0.85, 0.95, 112),
    (0.70, 0.75, 0.90, 96),
    (0.62, 0.68, 0.85, 96),
    (0.56, 0.62, 0.78, 96),
    (0.54, 0.60, 0.75, 80),
    (0.50, 0.56, 0.70, 64),
    (0.44, 0.50, 0.64, 64),
    (0.40, 0.46, 0.58, 48),
]


@dataclass
class ResolvedAttachment:
    domain: str | None
    path: Path


@dataclass
class PreparedAttachment:
    domain: str | None
    filename: str
    data: bytes
    orig_bytes: int
    optimized: bool
    note: str = ""

    @property
    def label(self) -> str:
        if self.domain and self.domain in DOMAIN_DISPLAY_NAMES:
            return DOMAIN_DISPLAY_NAMES[self.domain]
        return self.filename

    @property
    def size_mb(self) -> float:
        return len(self.data) / (1024 * 1024)


def load_env_file(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.is_file():
        return vals
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def get_config(key: str, env_vals: dict[str, str], default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val.strip():
        return val.strip()
    return env_vals.get(key, default).strip()


def parse_recipients(raw: str) -> list[str]:
    return [addr.strip() for addr in raw.replace(";", ",").split(",") if addr.strip()]


def load_manifest(out_root: Path, cycle: str) -> tuple[dict, Path]:
    if cycle == "latest":
        manifest_path = out_root / "latest_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cycle_tag = manifest["cycle_tag"]
        cycle_dir = out_root / f"gfs_{cycle_tag}"
        return manifest, cycle_dir

    cycle_tag = cycle
    cycle_dir = out_root / f"gfs_{cycle_tag}"
    manifest_path = cycle_dir / f"manifest_{cycle_tag}.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest, cycle_dir


def get_version_meta(manifest: dict) -> dict[str, str]:
    raw_ver = str(manifest.get("version") or "").strip().lower()
    pipeline = str(manifest.get("pipeline") or "")
    is_v4 = raw_ver == "v4" or "v4" in pipeline.lower()
    if is_v4:
        return {
            "version": "v4",
            "short_title": "FrontFinder Global v4",
            "full_title": "FrontFinder Global v4 (NOAA Symbology)",
            "symbology": str(
                manifest.get("symbology")
                or "NOAA OPC/WPC/NHC frontal pips, dual-red ITCZ/MT, synoptic L/H & tropical C/A"
            ),
            "intro_plain": (
                "The latest 6-hourly 14-day global 9-boundary GFS forecast from FrontFinder Global v4 "
                "(official NOAA OPC/WPC/NHC frontal pips, dual-red ITCZ/Monsoon Trough, synoptic L/H & "
                "tropical C/A pressure centers, calibrated probability shading, and 11-domain animated GIF "
                "loops) has completed and been published to the remote Cloudflare portal."
            ),
            "intro_html": (
                "The latest 6-hourly 14-day global 9-boundary GFS forecast from "
                "<strong>FrontFinder Global v4</strong> (official NOAA OPC/WPC/NHC frontal pips, "
                "dual-red ITCZ/Monsoon Trough symbology, synoptic L/H &amp; tropical C/A pressure "
                "centers, calibrated probability shading, and 11-domain animated GIF loops) has "
                "completed and been published to the remote Cloudflare portal."
            ),
        }
    return {
        "version": "v3",
        "short_title": "FrontFinder Global v3",
        "full_title": "FrontFinder Global v3",
        "symbology": str(manifest.get("symbology") or ""),
        "intro_plain": (
            "The latest 6-hourly 14-day global 9-boundary GFS forecast (with calibrated boundary "
            "probability shading and 7-domain animated GIF loops) has completed and been published "
            "to the remote Cloudflare portal."
        ),
        "intro_html": (
            "The latest 6-hourly 14-day global 9-boundary GFS forecast (with calibrated boundary "
            "probability shading and 7-domain animated GIF loops) has completed and been published "
            "to the remote Cloudflare portal."
        ),
    }


def resolve_attachments(cycle_dir: Path, attach_arg: str) -> list[ResolvedAttachment]:
    cleaned = (attach_arg or "").strip()
    if not cleaned or cleaned.lower() == "none":
        return []

    tokens = [tok.strip() for tok in cleaned.replace(";", ",").split(",") if tok.strip()]
    resolved: list[ResolvedAttachment] = []
    seen_paths: set[Path] = set()

    for tok in tokens:
        if tok.lower() == "none":
            continue
        candidate = Path(tok)
        if candidate.is_file():
            norm = candidate.resolve()
            if norm not in seen_paths:
                seen_paths.add(norm)
                resolved.append(ResolvedAttachment(domain=None, path=candidate))
            continue

        dom_key = tok.lower()
        found: Path | None = None
        for suffix in ("_v4_loop.gif", "_v3_loop.gif"):
            loop_path = cycle_dir / "loops" / f"{dom_key}{suffix}"
            if loop_path.is_file():
                found = loop_path
                break
        if found is None:
            raise SystemExit(
                f"Attachment not found: {tok} (checked v4/v3 loops in {cycle_dir / 'loops'})"
            )
        norm = found.resolve()
        if norm not in seen_paths:
            seen_paths.add(norm)
            resolved.append(ResolvedAttachment(domain=dom_key, path=found))

    return resolved


def _find_source_pngs(cycle_dir: Path, domain: str | None, gif_path: Path, manifest: dict) -> list[Path]:
    if not domain:
        return []
    maps_dir = cycle_dir / "maps" / domain
    if not maps_dir.is_dir():
        return []

    ver = "v4" if "_v4_" in gif_path.name else "v3"
    fhrs = manifest.get("forecast_hours_completed") or []
    if fhrs:
        ordered = [maps_dir / f"{domain}_{ver}_F{int(f):03d}.png" for f in fhrs]
        ordered = [p for p in ordered if p.is_file()]
        if len(ordered) >= 2:
            return ordered

    def _fhr_key(p: Path) -> int:
        m = re.search(r"_F(\d+)\.png$", p.name)
        return int(m.group(1)) if m else 999999

    pngs = sorted(maps_dir.glob(f"{domain}_{ver}_F*.png"), key=_fhr_key)
    return pngs if len(pngs) >= 2 else []


def _get_gif_duration_ms(gif_path: Path, default_ms: int = 480) -> int:
    try:
        from PIL import Image

        with Image.open(gif_path) as im:
            dur = im.info.get("duration")
            if isinstance(dur, (int, float)) and dur > 0:
                return int(dur)
    except Exception:
        pass
    return default_ms


def _domain_scale(domain: str | None, tier: tuple[float, float, float, int]) -> float:
    scale_global, scale_regional, scale_tropical, _ = tier
    if domain == "global":
        return scale_global
    if domain == "tropical":
        return scale_tropical
    return scale_regional


def _compress_gif_ffmpeg(
    cycle_dir: Path,
    item: ResolvedAttachment,
    scale: float,
    max_colors: int,
    manifest: dict,
    ffmpeg_bin: str,
) -> bytes:
    from PIL import Image

    pngs = _find_source_pngs(cycle_dir, item.domain, item.path, manifest)
    duration_ms = _get_gif_duration_ms(item.path, default_ms=480)
    duration_s = duration_ms / 1000.0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        out_gif = td_path / "out.gif"

        if pngs:
            with Image.open(pngs[0]) as im0:
                w0, h0 = im0.size
            tw = max(320, int(round(w0 * scale)))
            th = max(200, int(round(h0 * scale)))
            # Keep dimensions even for clean resampling
            tw += tw % 2
            th += th % 2

            concat_file = td_path / "frames.txt"
            lines: list[str] = []
            for p in pngs:
                escaped = p.as_posix().replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
                lines.append(f"duration {duration_s:.4f}")
            # ffmpeg concat demuxer requires repeating the final frame
            last_esc = pngs[-1].as_posix().replace("'", "'\\''")
            lines.append(f"file '{last_esc}'")
            concat_file.write_text("\n".join(lines), encoding="utf-8")

            input_args = ["-f", "concat", "-safe", "0", "-i", str(concat_file)]
            scale_vf = f"scale={tw}:{th}:flags=lanczos,"
        else:
            with Image.open(item.path) as im0:
                w0, h0 = im0.size
            tw = max(320, int(round(w0 * scale)))
            th = max(200, int(round(h0 * scale)))
            tw += tw % 2
            th += th % 2
            input_args = ["-i", str(item.path)]
            scale_vf = f"scale={tw}:{th}:flags=lanczos," if scale < 0.999 else ""

        filter_complex = (
            f"[0:v]{scale_vf}split[s0][s1];"
            f"[s0]palettegen=max_colors={max_colors}:stats_mode=full:reserve_transparent=1[p];"
            f"[s1][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            *input_args,
            "-filter_complex",
            filter_complex,
            "-gifflags",
            "+transdiff",
            "-loop",
            "0",
            str(out_gif),
        ]
        subprocess.run(cmd, check=True)
        return out_gif.read_bytes()


def _compress_gif_pillow(
    cycle_dir: Path,
    item: ResolvedAttachment,
    scale: float,
    max_colors: int,
    manifest: dict,
) -> bytes:
    from PIL import Image, ImageSequence

    pngs = _find_source_pngs(cycle_dir, item.domain, item.path, manifest)
    duration_ms = _get_gif_duration_ms(item.path, default_ms=480)

    rgb_frames: list[Image.Image] = []
    target_size: tuple[int, int] | None = None

    if pngs:
        for p in pngs:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if target_size is None:
                    w0, h0 = rgb.size
                    target_size = (
                        max(320, int(round(w0 * scale))),
                        max(200, int(round(h0 * scale))),
                    )
                if rgb.size != target_size:
                    rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
                rgb_frames.append(rgb)
    else:
        with Image.open(item.path) as im:
            for fr in ImageSequence.Iterator(im):
                rgb = fr.convert("RGB")
                if target_size is None:
                    w0, h0 = rgb.size
                    target_size = (
                        max(320, int(round(w0 * scale))),
                        max(200, int(round(h0 * scale))),
                    )
                if rgb.size != target_size:
                    rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
                rgb_frames.append(rgb)

    # Build a shared global palette from evenly spaced sample frames so delta optimization works
    sample_idxs = sorted(set(int(i * (len(rgb_frames) - 1) / min(7, len(rgb_frames) - 1)) for i in range(min(8, len(rgb_frames)))))
    tw, th = rgb_frames[0].size
    mosaic = Image.new("RGB", (tw, th * len(sample_idxs)))
    for row_i, f_i in enumerate(sample_idxs):
        mosaic.paste(rgb_frames[f_i], (0, row_i * th))
    palette_img = mosaic.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    p_frames = [
        fr.quantize(palette=palette_img, dither=Image.Dither.NONE)
        for fr in rgb_frames
    ]
    buf = io.BytesIO()
    p_frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=p_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()


def _encode_tier(
    cycle_dir: Path,
    resolved: list[ResolvedAttachment],
    tier: tuple[float, float, float, int],
    manifest: dict,
    ffmpeg_bin: str | None,
) -> list[PreparedAttachment]:
    prepared: list[PreparedAttachment] = []
    max_colors = tier[3]
    for item in resolved:
        orig_bytes = item.path.stat().st_size
        if item.path.suffix.lower() != ".gif":
            raw = item.path.read_bytes()
            prepared.append(
                PreparedAttachment(
                    domain=item.domain,
                    filename=item.path.name,
                    data=raw,
                    orig_bytes=orig_bytes,
                    optimized=False,
                )
            )
            continue

        sc = _domain_scale(item.domain, tier)
        if ffmpeg_bin:
            data = _compress_gif_ffmpeg(cycle_dir, item, sc, max_colors, manifest, ffmpeg_bin)
        else:
            data = _compress_gif_pillow(cycle_dir, item, sc, max_colors, manifest)

        # Never keep a compressed copy that is somehow larger than the original file
        if len(data) >= orig_bytes:
            raw = item.path.read_bytes()
            prepared.append(
                PreparedAttachment(
                    domain=item.domain,
                    filename=item.path.name,
                    data=raw,
                    orig_bytes=orig_bytes,
                    optimized=False,
                )
            )
        else:
            pct = int(round(sc * 100))
            prepared.append(
                PreparedAttachment(
                    domain=item.domain,
                    filename=item.path.name,
                    data=data,
                    orig_bytes=orig_bytes,
                    optimized=True,
                    note=f"{pct}% scale, {max_colors}-color shared palette",
                )
            )
    return prepared


def prepare_attachments(
    cycle_dir: Path,
    resolved: list[ResolvedAttachment],
    max_total_bytes: int,
    manifest: dict,
) -> list[PreparedAttachment]:
    if not resolved:
        return []

    orig_total = sum(item.path.stat().st_size for item in resolved)
    if orig_total <= max_total_bytes:
        return [
            PreparedAttachment(
                domain=item.domain,
                filename=item.path.name,
                data=item.path.read_bytes(),
                orig_bytes=item.path.stat().st_size,
                optimized=False,
            )
            for item in resolved
        ]

    has_gifs = any(item.path.suffix.lower() == ".gif" for item in resolved)
    if not has_gifs:
        raise SystemExit(
            f"Attachments total {orig_total / (1024 * 1024):.2f} MB, exceeding the "
            f"{max_total_bytes / (1024 * 1024):.2f} MB safe cap for Gmail's 25 MB MIME limit."
        )

    ffmpeg_bin = shutil.which("ffmpeg")
    ratio = orig_total / max(1, max_total_bytes)
    if ratio >= 2.8:
        start_idx = 4
    elif ratio >= 2.1:
        start_idx = 3
    elif ratio >= 1.6:
        start_idx = 1
    else:
        start_idx = 0

    print(
        f"  [compress] Raw attachments total {orig_total / (1024 * 1024):.2f} MB "
        f"(limit {max_total_bytes / (1024 * 1024):.2f} MB); optimizing GIFs via "
        f"{'ffmpeg' if ffmpeg_bin else 'Pillow'}...",
        flush=True,
    )

    best: list[PreparedAttachment] | None = None
    best_idx = start_idx

    # Try smart starting tier first
    cand = _encode_tier(cycle_dir, resolved, GIF_COMPRESSION_LADDER[start_idx], manifest, ffmpeg_bin)
    cand_total = sum(len(a.data) for a in cand)
    print(
        f"    tier {start_idx} {GIF_COMPRESSION_LADDER[start_idx]} -> "
        f"{cand_total / (1024 * 1024):.2f} MB raw",
        flush=True,
    )

    if cand_total <= max_total_bytes:
        best = cand
        # If we have generous headroom (>2.2 MB spare) and skipped higher-res tiers, try stepping UP once
        while best_idx > 0 and sum(len(a.data) for a in best) <= max_total_bytes - int(2.2 * 1024 * 1024):
            up_idx = best_idx - 1
            up_cand = _encode_tier(cycle_dir, resolved, GIF_COMPRESSION_LADDER[up_idx], manifest, ffmpeg_bin)
            up_total = sum(len(a.data) for a in up_cand)
            print(
                f"    tier {up_idx} {GIF_COMPRESSION_LADDER[up_idx]} -> "
                f"{up_total / (1024 * 1024):.2f} MB raw",
                flush=True,
            )
            if up_total <= max_total_bytes:
                best = up_cand
                best_idx = up_idx
            else:
                break
        return best

    # Otherwise step down until we fit under max_total_bytes
    for idx in range(start_idx + 1, len(GIF_COMPRESSION_LADDER)):
        cand = _encode_tier(cycle_dir, resolved, GIF_COMPRESSION_LADDER[idx], manifest, ffmpeg_bin)
        cand_total = sum(len(a.data) for a in cand)
        print(
            f"    tier {idx} {GIF_COMPRESSION_LADDER[idx]} -> "
            f"{cand_total / (1024 * 1024):.2f} MB raw",
            flush=True,
        )
        if cand_total <= max_total_bytes:
            return cand

    raise SystemExit(
        f"Attachments still total {cand_total / (1024 * 1024):.2f} MB after maximum GIF compression, "
        f"exceeding the {max_total_bytes / (1024 * 1024):.2f} MB safe cap for Gmail's 25 MB MIME limit."
    )


def format_short_valid(valid_utc: str) -> str:
    # "2026-12-03T18:00:00Z" -> "12-03 18Z"
    if len(valid_utc) >= 13 and valid_utc[4] == "-" and valid_utc[10] == "T":
        return f"{valid_utc[5:10]} {valid_utc[11:13]}Z"
    return valid_utc


def format_models_summary(manifest: dict) -> str:
    models = manifest.get("models") or {}
    parts: list[str] = []
    m8 = models.get("model_8")
    if isinstance(m8, dict):
        m8_file = m8.get("file", "model_8")
        m8_backend = m8.get("backend", "tf").upper()
        parts.append(f"{m8_file} ({m8_backend})")
    m9 = models.get("model_9_trop")
    if isinstance(m9, dict):
        m9_file = m9.get("file", "model_9_trop")
        m9_prov = m9.get("provider", "ONNX")
        parts.append(f"{m9_file} ({m9_prov})")
    return " + ".join(parts) if parts else "model_8 + model_9_trop"


def build_summary_rows(manifest: dict) -> list[dict]:
    step_by_fhr = {
        int(step["fhr"]): step
        for step in manifest.get("steps") or []
        if "fhr" in step
    }
    rows: list[dict] = []
    for fhr in SUMMARY_FHRS:
        step = step_by_fhr.get(fhr)
        counts = (step or {}).get("boundary_counts") or {}
        valid_utc = (step or {}).get("valid_time_utc", "")
        rows.append({
            "fhr": fhr,
            "valid_utc": valid_utc,
            "counts": {cls: counts.get(cls) for cls in BOUNDARY_CLASSES},
        })
    return rows


def render_plain_text(
    manifest: dict,
    portal_url: str,
    rows: list[dict],
    attachments: list[PreparedAttachment],
) -> str:
    vmeta = get_version_meta(manifest)
    cycle_utc = manifest.get("cycle_utc", "unknown")
    cycle_tag = manifest.get("cycle_tag", "unknown")
    num_steps = manifest.get("num_steps", len(manifest.get("forecast_hours_completed") or []))
    runtime_sec = manifest.get("total_runtime_sec")
    peak_ram = manifest.get("peak_rss_mb")
    output_mb = manifest.get("total_output_mb")

    lines = [
        f"{vmeta['full_title']} — 9-Boundary GFS Forecast Summary ({cycle_utc})",
        "=" * 74,
        vmeta["intro_plain"],
        "",
        f"Pipeline Version:    {vmeta['full_title']}",
        f"GFS Cycle (UTC):     {cycle_utc} (gfs_{cycle_tag})",
        f"Forecast Coverage:   {num_steps} steps (F000-F168 6-hourly + F180-F336 12-hourly)",
        f"Models:              {format_models_summary(manifest)}",
    ]
    if vmeta["symbology"]:
        lines.append(f"Symbology:           {vmeta['symbology']}")
    lines.extend([
        f"Runtime / Peak RAM:  {runtime_sec:.1f}s | {peak_ram:.1f} MB RSS | {output_mb:.2f} MB local output"
        if isinstance(runtime_sec, (int, float))
        and isinstance(peak_ram, (int, float))
        and isinstance(output_mb, (int, float))
        else "Runtime / Peak RAM:  N/A",
        f"Cloudflare Portal:   {portal_url}",
        "",
        "9-Class Global Boundary Counts:",
        "Lead (Valid UTC)    |  CF |  WF |  SF |  OF | TROF | DL | TT | ITCZ | MT",
        "-" * 74,
    ])
    for row in rows:
        label = f"F{row['fhr']:03d} ({format_short_valid(row['valid_utc'])})" if row["valid_utc"] else f"F{row['fhr']:03d}"
        c = row["counts"]
        vals = [
            f"{c['CF']:>3}" if c["CF"] is not None else "  -",
            f"{c['WF']:>3}" if c["WF"] is not None else "  -",
            f"{c['SF']:>3}" if c["SF"] is not None else "  -",
            f"{c['OF']:>3}" if c["OF"] is not None else "  -",
            f"{c['TROF']:>4}" if c["TROF"] is not None else "   -",
            f"{c['DL']:>2}" if c["DL"] is not None else " -",
            f"{c['TT']:>2}" if c["TT"] is not None else " -",
            f"{c['ITCZ']:>4}" if c["ITCZ"] is not None else "   -",
            f"{c['MT']:>2}" if c["MT"] is not None else " -",
        ]
        lines.append(f"{label:<19} | " + " | ".join(vals))

    lines.append("")
    if attachments:
        total_mb = sum(len(a.data) for a in attachments) / (1024 * 1024)
        any_opt = any(a.optimized for a in attachments)
        opt_tag = " (palette-optimized for email delivery)" if any_opt else ""
        lines.append(f"Attached Animated GIF Loops ({len(attachments)} files, {total_mb:.2f} MB total{opt_tag}):")
        for att in attachments:
            lines.append(f"  - {att.label}: {att.filename} ({att.size_mb:.2f} MB)")
        lines.append("")
    lines.append(
        "Full 11-domain animated loops (Global, CONUS, Central & South America, Europe, Middle East, "
        "Tropical, SH/Australia, RUS/N.W. Asia, China/S.E. Asia, N. Pole, S. Pole) "
        f"and GeoJSON overlays are available at {portal_url}."
    )
    return "\n".join(lines) + "\n"


def render_html(
    manifest: dict,
    portal_url: str,
    rows: list[dict],
    attachments: list[PreparedAttachment],
) -> str:
    vmeta = get_version_meta(manifest)
    cycle_utc = html.escape(str(manifest.get("cycle_utc", "unknown")))
    cycle_tag = html.escape(str(manifest.get("cycle_tag", "unknown")))
    num_steps = manifest.get("num_steps", len(manifest.get("forecast_hours_completed") or []))
    runtime_sec = manifest.get("total_runtime_sec")
    peak_ram = manifest.get("peak_rss_mb")
    output_mb = manifest.get("total_output_mb")
    portal_esc = html.escape(portal_url)
    models_esc = html.escape(format_models_summary(manifest))
    short_title_esc = html.escape(vmeta["short_title"])
    full_title_esc = html.escape(vmeta["full_title"])

    if (
        isinstance(runtime_sec, (int, float))
        and isinstance(peak_ram, (int, float))
        and isinstance(output_mb, (int, float))
    ):
        perf_text = f"{runtime_sec:.1f}s | Peak RSS: {peak_ram:.1f} MB | Local Output: {output_mb:.2f} MB"
    else:
        perf_text = "N/A"

    symbology_row = ""
    if vmeta["symbology"]:
        symbology_row = f"""        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Symbology</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{html.escape(vmeta['symbology'])}</td>
        </tr>
"""

    row_html_parts: list[str] = []
    for idx, row in enumerate(rows):
        bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        valid_short = format_short_valid(row["valid_utc"])
        lead_label = f"F{row['fhr']:03d} ({valid_short})" if valid_short else f"F{row['fhr']:03d}"
        cells = [
            f'<td style="padding: 7px 10px; border: 1px solid #cbd5e1; text-align: left; font-weight: bold;">'
            f"{html.escape(lead_label)}</td>"
        ]
        for cls in BOUNDARY_CLASSES:
            val = row["counts"][cls]
            cell_txt = str(val) if val is not None else "&mdash;"
            cells.append(f'<td style="padding: 7px 6px; border: 1px solid #cbd5e1;">{cell_txt}</td>')
        row_html_parts.append(
            f'        <tr style="background-color: {bg};">\n          '
            + "\n          ".join(cells)
            + "\n        </tr>"
        )

    attach_block = ""
    if attachments:
        total_mb = sum(len(a.data) for a in attachments) / (1024 * 1024)
        any_opt = any(a.optimized for a in attachments)
        opt_note = " &mdash; optimized for crisp email delivery" if any_opt else ""
        items_html = "\n".join(
            f'        <li><strong>{html.escape(att.label)}</strong>: '
            f'<code>{html.escape(att.filename)}</code> ({num_steps} frames, {att.size_mb:.2f} MB)</li>'
            for att in attachments
        )
        attach_block = f"""    <div style="margin: 18px 0 12px 0; padding: 12px 14px; background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; font-size: 13px; color: #334155;">
      <div style="font-weight: bold; color: #0f172a; margin-bottom: 6px;">
        Attached Animated GIF Loops ({len(attachments)} files, {total_mb:.2f} MB total{opt_note})
      </div>
      <ul style="margin: 0; padding-left: 18px;">
{items_html}
      </ul>
    </div>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{short_title_esc} — 9-Boundary GFS Forecast - {cycle_utc}</title>
</head>
<body style="font-family: Arial, Helvetica, sans-serif; color: #1f2937; line-height: 1.5; margin: 0; padding: 20px; background-color: #f8fafc;">
  <div style="max-width: 780px; margin: 0 auto; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 24px;">
    <h2 style="margin-top: 0; color: #0f172a; border-bottom: 2px solid #2563eb; padding-bottom: 8px;">
      {short_title_esc} &mdash; 9-Boundary GFS Forecast Summary
    </h2>

    <p style="margin: 12px 0;">
      {vmeta['intro_html']}
    </p>

    <table style="width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px;">
      <tbody>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold; width: 32%;">Pipeline Version</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;"><strong>{full_title_esc}</strong></td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">GFS Cycle (UTC)</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{cycle_utc} (<code>gfs_{cycle_tag}</code>)</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Forecast Coverage</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{num_steps} steps: F000&ndash;F168 (6-hourly) + F180&ndash;F336 (12-hourly)</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Models</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{models_esc}</td>
        </tr>
{symbology_row}        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Runtime / Peak RAM / Size</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{html.escape(perf_text)}</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Cloudflare Web Portal</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">
            <a href="{portal_esc}" style="color: #2563eb; text-decoration: none; font-weight: bold;">{portal_esc}</a>
          </td>
        </tr>
      </tbody>
    </table>

    <h3 style="color: #0f172a; margin: 20px 0 10px 0;">9-Class Global Boundary Counts</h3>
    <p style="font-size: 13px; color: #475569; margin: 0 0 10px 0;">
      Classes: Cold Front (CF), Warm Front (WF), Stationary Front (SF), Occluded Front (OF), Trough (TROF), Dryline (DL), Tropical Wave/Trough (TT), ITCZ, Monsoon Trough (MT).
    </p>

    <table style="width: 100%; border-collapse: collapse; font-size: 13px; text-align: center;">
      <thead>
        <tr style="background-color: #1e293b; color: #ffffff;">
          <th style="padding: 8px 10px; border: 1px solid #334155; text-align: left;">Lead / Valid UTC</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">CF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">WF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">SF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">OF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">TROF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">DL</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">TT</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">ITCZ</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">MT</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(row_html_parts)}
      </tbody>
    </table>

{attach_block}    <p style="font-size: 13px; color: #475569; margin: 12px 0 0 0;">
      Full-resolution 11-domain animated loops (Global, CONUS, Central &amp; South America, Europe, Middle East, Tropical, SH/Australia, RUS/N.W. Asia, China/S.E. Asia, N. Pole, S. Pole) and interactive GeoJSON overlays are available on the Cloudflare portal.
    </p>
  </div>
</body>
</html>
"""


def build_message(
    sender_email: str,
    sender_name: str,
    recipients: list[str],
    subject: str,
    plain_body: str,
    html_body: str,
    attachments: list[PreparedAttachment],
) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = formataddr((sender_name, sender_email)) if sender_name else sender_email
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.set_content(plain_body, charset="utf-8")
    msg.add_alternative(html_body, subtype="html", charset="utf-8")

    for att in attachments:
        suffix = Path(att.filename).suffix.lower()
        if suffix == ".gif":
            maintype, subtype = "image", "gif"
        elif suffix == ".png":
            maintype, subtype = "image", "png"
        else:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(
            att.data,
            maintype=maintype,
            subtype=subtype,
            filename=att.filename,
        )

    mime_bytes = len(msg.as_bytes())
    if mime_bytes > HARD_MIME_LIMIT_BYTES:
        raise SystemExit(
            f"Encoded MIME message is {mime_bytes / (1024 * 1024):.2f} MB, "
            "which exceeds the safe 24.5 MB limit for Gmail's 25 MB cap."
        )
    return msg


def send_via_smtp(
    msg: EmailMessage,
    host: str,
    port: int,
    username: str,
    app_password: str,
    timeout: int = 120,
    max_attempts: int = 3,
) -> None:
    context = ssl.create_default_context()
    last_err: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            if port == 465:
                with smtplib.SMTP_SSL(host, port, timeout=timeout, context=context) as server:
                    server.login(username, app_password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(host, port, timeout=timeout) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.ehlo()
                    server.login(username, app_password)
                    server.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError as exc:
            raise SystemExit(
                f"Gmail SMTP authentication failed for {username}: {exc}. "
                "Verify GMAIL_SMTP_USER and GMAIL_SMTP_APP_PASSWORD (16-char Google App Password) "
                "in .gmail_smtp.env."
            ) from exc
        except (smtplib.SMTPException, OSError) as exc:
            last_err = exc
            if attempt < max_attempts:
                wait_s = 2 ** attempt
                print(
                    f"  [retry {attempt}/{max_attempts}] Transient SMTP error ({exc}); retrying in {wait_s}s...",
                    flush=True,
                )
                time.sleep(wait_s)

    raise SystemExit(f"Failed to send email after {max_attempts} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send FrontFinder Global v4 operational forecast email via Gmail SMTP"
    )
    parser.add_argument("--cycle", type=str, default="latest", help="YYYYMMDDHH or 'latest'")
    parser.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--to", type=str, default="", help="Comma-separated recipient list (overrides GMAIL_SMTP_TO)")
    parser.add_argument(
        "--attach",
        type=str,
        default=DEFAULT_ATTACHMENTS,
        help="Comma-separated loop domain names (default: 'global,conus,americas,tropical'), explicit file paths, or 'none'",
    )
    parser.add_argument(
        "--max_attach_mb",
        type=float,
        default=MAX_TOTAL_ATTACHMENT_MB,
        help="Max combined raw attachment size in MiB before base64 encoding (default: 17.2 MiB -> ~23 MiB MIME)",
    )
    parser.add_argument("--portal_url", type=str, default="", help="Override Cloudflare portal URL")
    parser.add_argument("--timeout", type=int, default=120, help="SMTP socket timeout in seconds")
    parser.add_argument("--save_html", type=str, default="", help="Optional path to save the rendered HTML email body")
    parser.add_argument(
        "--save_attachments_dir",
        type=str,
        default="",
        help="Optional directory to save the final (possibly compressed) attachments for inspection",
    )
    parser.add_argument("--dry_run", action="store_true", help="Build message and print summary without sending")
    args = parser.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parent
    smtp_env = load_env_file(repo_root / ".gmail_smtp.env")
    cf_env = load_env_file(repo_root / ".cloudflare_portal.env")

    portal_url = (
        args.portal_url.strip()
        or get_config("FF_PORTAL_URL", smtp_env)
        or get_config("FF_PORTAL_URL", cf_env)
        or DEFAULT_PORTAL_URL
    )
    smtp_host = get_config("GMAIL_SMTP_HOST", smtp_env, "smtp.gmail.com")
    smtp_port = int(get_config("GMAIL_SMTP_PORT", smtp_env, "465"))
    smtp_user = get_config("GMAIL_SMTP_USER", smtp_env)
    smtp_pass = get_config("GMAIL_SMTP_APP_PASSWORD", smtp_env).replace(" ", "")
    sender_name = get_config("GMAIL_SMTP_FROM_NAME", smtp_env, "FrontFinder Forecast Bot")
    raw_to = args.to.strip() or get_config("GMAIL_SMTP_TO", smtp_env, DEFAULT_RECIPIENTS)
    recipients = parse_recipients(raw_to)

    if not recipients:
        raise SystemExit("No recipients specified via --to or GMAIL_SMTP_TO.")

    out_root = repo_root / args.out_root
    manifest, cycle_dir = load_manifest(out_root, args.cycle)
    vmeta = get_version_meta(manifest)
    cycle_utc = manifest.get("cycle_utc", "unknown")
    cycle_tag = manifest.get("cycle_tag", args.cycle)

    resolved = resolve_attachments(cycle_dir, args.attach)
    max_total_bytes = int(args.max_attach_mb * 1024 * 1024)
    attachments = prepare_attachments(cycle_dir, resolved, max_total_bytes=max_total_bytes, manifest=manifest)

    if args.save_attachments_dir and attachments:
        save_dir = Path(args.save_attachments_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for att in attachments:
            (save_dir / att.filename).write_bytes(att.data)

    subject = f"{vmeta['short_title']} — 9-Boundary GFS Forecast ({cycle_utc})"
    rows = build_summary_rows(manifest)
    plain_body = render_plain_text(manifest, portal_url, rows, attachments)
    html_body = render_html(manifest, portal_url, rows, attachments)

    if args.save_html:
        out_html = Path(args.save_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(html_body, encoding="utf-8")

    sender_display = smtp_user or "dry-run@gmail.com"
    msg = build_message(
        sender_email=sender_display,
        sender_name=sender_name,
        recipients=recipients,
        subject=subject,
        plain_body=plain_body,
        html_body=html_body,
        attachments=attachments,
    )
    mime_mb = len(msg.as_bytes()) / (1024 * 1024)
    raw_attach_mb = sum(len(a.data) for a in attachments) / (1024 * 1024)
    if attachments:
        attach_desc = ", ".join(
            f"{a.filename} ({a.size_mb:.2f} MB{' [opt]' if a.optimized else ''})"
            for a in attachments
        ) + f" [total {raw_attach_mb:.2f} MB]"
    else:
        attach_desc = "none"

    if args.dry_run:
        print(
            f"=== DRY RUN | {vmeta['full_title']} | Cycle {cycle_tag} ({cycle_utc}) ===\n"
            f"  SMTP:        {smtp_host}:{smtp_port} (user={'configured' if smtp_user else 'MISSING'})\n"
            f"  To:          {', '.join(recipients)}\n"
            f"  Subject:     {subject}\n"
            f"  Portal:      {portal_url}\n"
            f"  Attachments: {attach_desc}\n"
            f"  MIME Size:   {mime_mb:.2f} MB\n"
            f"  Elapsed:     {time.time() - t0:.1f}s",
            flush=True,
        )
        return

    if not smtp_user or not smtp_pass:
        raise SystemExit(
            "Missing GMAIL_SMTP_USER or GMAIL_SMTP_APP_PASSWORD in environment or "
            f"{repo_root / '.gmail_smtp.env'}. Copy .gmail_smtp.env.example to .gmail_smtp.env "
            "and set your 16-character Google App Password."
        )

    print(
        f"=== Sending {vmeta['short_title']} Email | Cycle {cycle_tag} ({cycle_utc}) -> {', '.join(recipients)} ===",
        flush=True,
    )
    send_via_smtp(
        msg=msg,
        host=smtp_host,
        port=smtp_port,
        username=smtp_user,
        app_password=smtp_pass,
        timeout=args.timeout,
    )
    print(
        f"=== Email Sent! {vmeta['short_title']} | Cycle {cycle_tag} | {len(recipients)} recipient(s) | "
        f"Attachments: {attach_desc} | MIME: {mime_mb:.2f} MB | {time.time() - t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
