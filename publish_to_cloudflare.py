#!/usr/bin/env python3
"""
FrontFinder AI — Cloudflare Remote Forecast Portal Publisher
============================================================
Packs a completed 14-day 9-boundary GFS cycle from `forecasts_global_v4/`
into compact binary `FFPK` bundles (11 WebP domain frame packs + 11 animated
GIF loops + 1 gzipped GeoJSON pack + manifest + cycle index = 25 KV writes
total) and uploads them to the password-protected Cloudflare Worker portal.

Automatically prunes older cycles in Cloudflare KV to keep storage well
within the free 1 GB tier (default: keep last 4 cycles).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import struct
import time
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ALL_DOMAINS = [
    "global", "conus", "americas", "europe", "mideast", "tropical", "sh_aus",
    "rus_nw_asia", "china_se_asia", "north_pole", "south_pole",
]
MAX_KV_BYTES = int(24.5 * 1024 * 1024)  # Stay safely below Cloudflare KV's 25 MiB cap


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


def make_session(upload_token: str) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "PUT", "DELETE"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"Authorization": f"Bearer {upload_token}"})
    return s


def build_ffpk(entries_bytes: list[tuple[str, bytes]], meta: dict) -> bytes:
    """Pack named blobs into the FFPK binary format read by the browser portal."""
    index = {}
    offset = 0
    payload_parts = []
    for key, data in entries_bytes:
        index[key] = [offset, len(data)]
        payload_parts.append(data)
        offset += len(data)
    header_obj = dict(meta)
    header_obj["entries"] = index
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return b"FFPK" + struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(payload_parts)


def _resolve_version_file(base_dir: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = base_dir / name
        if p.is_file():
            return p
    return None


def pack_domain_webp(cycle_dir: Path, domain: str, fhrs: list[int], quality: int = 88) -> bytes:
    """Convert all forecast-hour PNGs for one domain into a single WebP FFPK pack (supports v4 and v3)."""
    for q in (quality, 80, 72):
        items: list[tuple[str, bytes]] = []
        for fhr in fhrs:
            png_path = _resolve_version_file(
                cycle_dir / "maps" / domain,
                [f"{domain}_v4_F{fhr:03d}.png", f"{domain}_v3_F{fhr:03d}.png"],
            )
            if png_path is None:
                continue
            with Image.open(png_path) as im:
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="WEBP", quality=q, method=4)
                items.append((str(fhr), buf.getvalue()))
        pack = build_ffpk(items, {"mime": "image/webp", "domain": domain, "quality": q})
        if len(pack) <= MAX_KV_BYTES:
            return pack
    raise RuntimeError(f"Domain pack {domain} still exceeds 24.5 MiB after compression ({len(pack)} bytes)")


def pack_geojsons_gzip(cycle_dir: Path, fhrs: list[int]) -> bytes:
    """Gzip each step's GeoJSON and pack into one FFPK bundle (supports v4 and v3)."""
    items: list[tuple[str, bytes]] = []
    for fhr in fhrs:
        gj_path = _resolve_version_file(
            cycle_dir / "geojson",
            [f"fronts_global_v4_F{fhr:03d}.geojson", f"fronts_global_v3_F{fhr:03d}.geojson"],
        )
        if gj_path is None:
            continue
        gz_bytes = gzip.compress(gj_path.read_bytes(), compresslevel=6)
        items.append((str(fhr), gz_bytes))
    pack = build_ffpk(items, {"encoding": "gzip", "mime": "application/geo+json"})
    if len(pack) > MAX_KV_BYTES:
        raise RuntimeError(f"GeoJSON pack exceeds 24.5 MiB ({len(pack)} bytes)")
    return pack


def upload_kv(session: requests.Session, portal_url: str, key: str, data: bytes, content_type: str = "application/octet-stream"):
    url = f"{portal_url.rstrip('/')}/api/upload/{quote(key, safe='/')}"
    r = session.put(
        url,
        data=data,
        headers={"Content-Type": content_type, "Content-Length": str(len(data))},
        timeout=120,
    )
    if not r.ok:
        raise RuntimeError(f"Upload failed for {key}: HTTP {r.status_code} {r.text[:300]}")


def list_kv_keys(session: requests.Session, portal_url: str, prefix: str = "") -> list[str]:
    url = f"{portal_url.rstrip('/')}/api/upload/list"
    r = session.get(url, params={"prefix": prefix}, timeout=30)
    r.raise_for_status()
    return r.json().get("keys", [])


def delete_kv(session: requests.Session, portal_url: str, key: str):
    url = f"{portal_url.rstrip('/')}/api/upload/{quote(key, safe='/')}"
    r = session.delete(url, timeout=30)
    if not r.ok:
        raise RuntimeError(f"Delete failed for {key}: HTTP {r.status_code} {r.text[:200]}")


def main():
    parser = argparse.ArgumentParser(description="Publish FrontFinder Global v3 cycle to Cloudflare Portal")
    parser.add_argument("--cycle", type=str, default="latest", help="YYYYMMDDHH or 'latest'")
    parser.add_argument("--out_root", type=str, default="forecasts_global_v3")
    parser.add_argument("--keep_cycles", type=int, default=4, help="Keep last N cycles in Cloudflare KV")
    parser.add_argument("--webp_quality", type=int, default=88)
    args = parser.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parent
    env_vals = load_env_file(repo_root / ".cloudflare_portal.env")
    portal_url = os.environ.get("FF_PORTAL_URL") or env_vals.get("FF_PORTAL_URL", "")
    upload_token = os.environ.get("FF_UPLOAD_TOKEN") or env_vals.get("FF_UPLOAD_TOKEN", "")
    if not portal_url or not upload_token:
        raise SystemExit("Missing FF_PORTAL_URL or FF_UPLOAD_TOKEN in environment or .cloudflare_portal.env")

    out_root = repo_root / args.out_root
    if args.cycle == "latest":
        latest_manifest = out_root / "latest_manifest.json"
        if not latest_manifest.is_file():
            raise SystemExit(f"Not found: {latest_manifest}")
        manifest = json.loads(latest_manifest.read_text(encoding="utf-8"))
        cycle_tag = manifest["cycle_tag"]
        cycle_dir = out_root / f"gfs_{cycle_tag}"
    else:
        cycle_tag = args.cycle
        cycle_dir = out_root / f"gfs_{cycle_tag}"
        manifest_path = cycle_dir / f"manifest_{cycle_tag}.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    fhrs = manifest.get("forecast_hours_completed", [])
    if not fhrs:
        raise SystemExit(f"Cycle {cycle_tag} has no completed forecast hours.")

    session = make_session(upload_token)
    total_bytes = 0
    domains = manifest.get("domains") or ALL_DOMAINS
    kv_writes = 0
    print(f"=== Publishing FrontFinder Cycle {cycle_tag} ({len(fhrs)} steps, {len(domains)} domains) -> {portal_url} ===", flush=True)

    # 1. Pack & upload WebP domain frame packs
    for domain in domains:
        tp = time.time()
        pack = pack_domain_webp(cycle_dir, domain, fhrs, quality=args.webp_quality)
        upload_kv(session, portal_url, f"cycle/{cycle_tag}/pack/{domain}", pack)
        kv_writes += 1
        mb = len(pack) / (1024 * 1024)
        total_bytes += len(pack)
        print(f"  [pack] {domain:13s}: {mb:5.2f} MB ({len(fhrs)} WebP frames) in {time.time() - tp:.1f}s", flush=True)

    # 2. Upload animated GIF loops (auto-detects v4 or v3)
    for domain in domains:
        gif_path = _resolve_version_file(
            cycle_dir / "loops",
            [f"{domain}_v4_loop.gif", f"{domain}_v3_loop.gif"],
        )
        if gif_path is None:
            print(f"  [gif ] {domain:13s}: missing, skipping", flush=True)
            continue
        gif_bytes = gif_path.read_bytes()
        if len(gif_bytes) > MAX_KV_BYTES:
            raise RuntimeError(f"GIF {gif_path.name} exceeds 24.5 MiB ({len(gif_bytes)} bytes)")
        tp = time.time()
        upload_kv(session, portal_url, f"cycle/{cycle_tag}/gif/{domain}", gif_bytes, content_type="image/gif")
        kv_writes += 1
        mb = len(gif_bytes) / (1024 * 1024)
        total_bytes += len(gif_bytes)
        print(f"  [gif ] {domain:13s}: {mb:5.2f} MB in {time.time() - tp:.1f}s", flush=True)

    # 3. Pack & upload gzipped GeoJSON bundle
    tp = time.time()
    gj_pack = pack_geojsons_gzip(cycle_dir, fhrs)
    upload_kv(session, portal_url, f"cycle/{cycle_tag}/geojson-pack", gj_pack)
    kv_writes += 1
    total_bytes += len(gj_pack)
    print(f"  [geo ] geojson-pack: {len(gj_pack) / (1024 * 1024):5.2f} MB ({len(fhrs)} steps gzipped) in {time.time() - tp:.1f}s", flush=True)

    # 4. Upload cycle manifest (stripped of local /mnt/d filesystem paths)
    clean_manifest = dict(manifest)
    clean_loops = {}
    for dom, info in (manifest.get("loops") or {}).items():
        clean_loops[dom] = {"frames": info.get("frames"), "size_mb": info.get("size_mb")}
    clean_manifest["loops"] = clean_loops
    manifest_bytes = json.dumps(clean_manifest, separators=(",", ":")).encode("utf-8")
    upload_kv(session, portal_url, f"cycle/{cycle_tag}/manifest.json", manifest_bytes, content_type="application/json")
    kv_writes += 1
    total_bytes += len(manifest_bytes)

    # 5. Discover all published cycles, prune beyond --keep_cycles, and update index/cycles.json
    all_keys = list_kv_keys(session, portal_url, prefix="cycle/")
    cycle_tags = sorted({k.split("/")[1] for k in all_keys if len(k.split("/")) >= 3 and k.split("/")[1].isdigit()}, reverse=True)
    if cycle_tag not in cycle_tags:
        cycle_tags.insert(0, cycle_tag)
        cycle_tags = sorted(set(cycle_tags), reverse=True)

    keep_tags = cycle_tags[: args.keep_cycles] if args.keep_cycles > 0 else cycle_tags
    prune_tags = [t for t in cycle_tags if t not in keep_tags]
    for old_tag in prune_tags:
        old_keys = [k for k in all_keys if k.startswith(f"cycle/{old_tag}/")]
        for ok in old_keys:
            delete_kv(session, portal_url, ok)
        print(f"  [prune] Removed old cycle {old_tag} ({len(old_keys)} keys)", flush=True)

    # Build clean cycles index (read existing metadata for kept cycles or format from tag)
    index_entries = []
    for tag in keep_tags:
        if tag == cycle_tag:
            index_entries.append({
                "cycle_tag": tag,
                "cycle_utc": manifest["cycle_utc"],
                "num_steps": len(fhrs),
                "max_fhr": max(fhrs),
                "domains": manifest.get("domains", ALL_DOMAINS),
            })
        else:
            # Format UTC ISO from YYYYMMDDHH and preserve the cycle's actual published domains
            iso = f"{tag[0:4]}-{tag[4:6]}-{tag[6:8]}T{tag[8:10]}:00:00Z"
            tag_pack_doms = {
                k.split("/")[3]
                for k in all_keys
                if k.startswith(f"cycle/{tag}/pack/") and len(k.split("/")) == 4
            }
            tag_domains = [d for d in ALL_DOMAINS if d in tag_pack_doms] or ALL_DOMAINS[:7]
            index_entries.append({
                "cycle_tag": tag,
                "cycle_utc": iso,
                "num_steps": 43,
                "max_fhr": 336,
                "domains": tag_domains,
            })

    index_payload = json.dumps({
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "latest_cycle": keep_tags[0] if keep_tags else None,
        "cycles": index_entries,
    }, indent=2).encode("utf-8")
    upload_kv(session, portal_url, "index/cycles.json", index_payload, content_type="application/json")
    kv_writes += 1
    total_bytes += len(index_payload)

    print(
        f"\n=== Published Cycle {cycle_tag} | {total_bytes / (1024 * 1024):.2f} MB uploaded "
        f"| {kv_writes} KV writes | {len(keep_tags)} active cycle(s) | {time.time() - t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
