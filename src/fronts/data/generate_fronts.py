"""Convert MPC/OPC surface-analysis front XML files to netCDF and register the new files.

The new files are registered as virtual chunks in an icechunk store, without copying array
data. The output grid is built from the ERA5 icechunk store's own coordinate machinery
(``utils.select_spatial_domain``/``utils.unwrap_longitude``) rather than a standalone domain
table, so front rasters are pixel-aligned with the ERA5 inputs store used during training.
"""

import argparse
import dataclasses
import datetime
import logging
import os
import re
import sys
from xml.etree.ElementTree import Element

import icechunk as ic
import numpy as np
import pandas as pd
import xarray as xr
import zarr.errors
from defusedxml import ElementTree
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from shapely.geometry import LineString
from virtualizarr import open_virtual_mfdataset
from virtualizarr.parsers import HDFParser

from fronts import utils

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


_NATIVE_GRID_RESOLUTION_DEG = 0.25
_EARTH_CIRCUMFERENCE_KM = 40041  # average circumference of Earth in kilometers

PGEN_TYPE_IDENTIFIERS = {
    "COLD_FRONT": 1,
    "WARM_FRONT": 2,
    "STATIONARY_FRONT": 3,
    "OCCLUDED_FRONT": 4,
    "COLD_FRONT_FORM": 5,
    "WARM_FRONT_FORM": 6,
    "STATIONARY_FRONT_FORM": 7,
    "OCCLUDED_FRONT_FORM": 8,
    "COLD_FRONT_DISS": 9,
    "WARM_FRONT_DISS": 10,
    "STATIONARY_FRONT_DISS": 11,
    "OCCLUDED_FRONT_DISS": 12,
    "INSTABILITY": 13,
    "TROF": 14,
    "TROPICAL_TROF": 15,
    "DRY_LINE": 16,
}

_XML_FILENAME_PATTERN = re.compile(
    r"^(?P<date>\d{8})_(?P<issued_time>\d{4})_(?P<cycle_hour>\d{2})_MPC_final-anal_OPC_SFC_ANAL\.xml$"
)
# Andrew Justin's 2006-2022 archive: pres_pmsl_YYYYMMDDHHf000.xml, where f000 marks the analysis.
_ARCHIVE_FILENAME_PATTERN = re.compile(r"^pres_pmsl_(?P<valid_time>\d{10})f000\.xml$")
_XML_DECLARATION_PATTERN = re.compile(r"(?=<\?xml\b)")


def _iter_line_elements(xml_path: str) -> list[Element]:
    """Return every ``Line`` element in an XML file, across all concatenated documents.

    Some MPC/OPC front XML files concatenate multiple XML documents (each with its own
    ``<?xml ...?>`` declaration and ``Products`` root) into a single file instead of merging
    them into one document, which a standard XML parser rejects as malformed ("XML or text
    declaration not at start of entity"). Splits the raw text on each XML declaration and
    parses the resulting documents independently; a normal single-document file yields exactly
    one chunk and behaves as before.

    Some of those concatenated chunks are themselves incomplete fragments (observed: a repeated
    header ending mid-element, with no closing tags — likely left behind by an interrupted
    rewrite) rather than a genuine additional document. Such fragments fail to parse and are
    skipped with a warning rather than treated as a fatal error, since the file's actual front
    data is expected to live in whichever chunk(s) do parse successfully.

    A few archive files hold bytes that are not UTF-8 (seen in 2014, 2017 and 2018). Those bytes
    become U+FFFD, so the file still parses. If one falls inside front data, that document fails
    to parse and is skipped like a fragment.

    Args:
        xml_path: Path to a front XML file, possibly containing more than one document.

    Returns:
        All ``Line`` elements found across every successfully-parsed document in the file, in
        file order.
    """
    with open(xml_path, encoding="utf-8", errors="replace") as f:
        content = f.read()
    lines: list[Element] = []
    for raw_document in _XML_DECLARATION_PATTERN.split(content):
        document = raw_document.strip()
        if not document:
            continue
        try:
            lines.extend(ElementTree.fromstring(document).iter("Line"))
        except ElementTree.ParseError as error:
            logger.warning(f"Skipping unparseable XML document in {xml_path}: {error}")
    return lines


@dataclasses.dataclass
class FrontConversionConfig:
    """Configuration for converting MPC/OPC surface-analysis front XML files to netCDF.

    Attributes:
        xml_indir: Directory containing raw front XML files, named
            ``<YYYYMMDD>_<HHMM>_<cycle_hour>_MPC_final-anal_OPC_SFC_ANAL.xml``.
        netcdf_outdir: Directory to write converted front netCDF files into. Must equal the
            paired ``IcechunkStorageConfig.virtual_chunk_local_path`` so the icechunk store's
            virtual chunk references resolve to these files.
        date_start: Inclusive start of the XML valid-time range to convert.
        date_end: Inclusive end of the XML valid-time range to convert.
        coordinates: Spatial bounding box for the output grid, in the same convention as
            ``ERA5DataLoaderConfig.coordinates`` (so front and ERA5 data share coordinates).
        distance: Interpolation distance, in kilometers, used to redistribute front-line
            vertices before bucketing them onto the grid.
    """

    xml_indir: str
    netcdf_outdir: str
    date_start: datetime.datetime
    date_end: datetime.datetime
    coordinates: utils.BoundingBox
    distance: float


def _native_grid_template() -> xr.Dataset:
    """Coordinate-only Dataset spanning the full 0.25-degree global ERA5-aligned grid."""
    longitude = np.round(np.arange(0.0, 360.0, _NATIVE_GRID_RESOLUTION_DEG), 2).astype("float32")
    latitude = np.round(np.arange(90.0, -90.0 - _NATIVE_GRID_RESOLUTION_DEG, -_NATIVE_GRID_RESOLUTION_DEG), 2).astype(
        "float32"
    )
    return xr.Dataset(coords={"latitude": latitude, "longitude": longitude})


def grid_coordinates(coordinates: utils.BoundingBox) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the front-raster grid, aligned to the ERA5 icechunk store's coordinates.

    Args:
        coordinates: Spatial bounding box, same convention as ``ERA5DataLoaderConfig.coordinates``.

    Returns:
        ``(latitude, longitude, longitude_unwrapped)``: the output ``latitude``/``longitude``
        coordinate arrays (produced by ``utils.select_spatial_domain`` on the native grid, so
        they match the ERA5 store exactly, including any dateline-wrapping layout), plus
        ``longitude_unwrapped`` — the same coordinate made monotonically increasing via
        ``utils.unwrap_longitude`` (index-aligned with ``longitude``), for placing points with
        ``nearest_grid_index``.
    """
    cropped = utils.select_spatial_domain(_native_grid_template(), coordinates)
    unwrapped = utils.unwrap_longitude(cropped)
    return cropped["latitude"].values, cropped["longitude"].values, unwrapped["longitude"].values


def _haversine(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform lon/lat points (degrees) to an x/y Cartesian plane (kilometers)."""
    x = lon * _EARTH_CIRCUMFERENCE_KM * np.cos(lat * np.pi / 360) / 360
    y = lat * _EARTH_CIRCUMFERENCE_KM / 360
    return x, y


def _reverse_haversine(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``_haversine``: transform x/y kilometers back to lon/lat degrees."""
    lon = x * 360 / np.cos(y * np.pi / _EARTH_CIRCUMFERENCE_KM) / _EARTH_CIRCUMFERENCE_KM
    lat = y * 360 / _EARTH_CIRCUMFERENCE_KM
    return lon, lat


def _redistribute_vertices(linestring: LineString, distance: float) -> LineString:
    """Interpolate points along ``linestring`` at even ``distance``-km spacing.

    Args:
        linestring: Front line in x/y kilometers (see ``_haversine``).
        distance: Target spacing between interpolated vertices, in kilometers.

    Returns:
        A new LineString with vertices evenly spaced at (approximately) ``distance``.
    """
    num_vertices = max(round(linestring.length / distance), 1)
    return LineString(
        [linestring.interpolate(fraction, normalized=True) for fraction in np.linspace(0, 1, num_vertices + 1)]
    )


def parse_xml_valid_time(filename: str) -> pd.Timestamp | None:
    """Parse the analysis valid time from an MPC/OPC front XML filename.

    The valid time is the file's date combined with its synoptic cycle hour (``00``/``06``/
    ``12``/``18`` UTC) — always a whole hour, matching the front dataset's 6-hourly resolution
    (see ``configs/schooner_train.yaml``'s ``time_resolution``). The filename's middle ``HHMM``
    field is when the file was *issued*, not the analysis valid time, and is intentionally
    ignored here.

    Files from the 2006-2022 archive (``pres_pmsl_2019031512f000.xml``) carry the valid time
    directly. Only their ``f000`` analyses match; forecast charts (``f006`` and so on) return None.

    Args:
        filename: Basename of the XML file, e.g.
            ``"20251111_1545_12_MPC_final-anal_OPC_SFC_ANAL.xml"`` — issued at 15:45 UTC on
            2025-11-11, valid for the 12Z cycle, i.e. valid time 2025-11-11T12:00.

    Returns:
        The valid time as a ``pandas.Timestamp``, or None if ``filename`` does not match the
        expected naming pattern.
    """
    match = _XML_FILENAME_PATTERN.match(filename)
    if match is not None:
        return pd.Timestamp(datetime.datetime.strptime(match["date"] + match["cycle_hour"], "%Y%m%d%H"))
    match = _ARCHIVE_FILENAME_PATTERN.match(filename)
    if match is not None:
        return pd.Timestamp(datetime.datetime.strptime(match["valid_time"], "%Y%m%d%H"))
    return None


def discover_xml_files(
    xml_indir: str, date_start: datetime.datetime, date_end: datetime.datetime
) -> dict[pd.Timestamp, str]:
    """List front XML files in ``xml_indir`` whose valid time falls within [date_start, date_end].

    Args:
        xml_indir: Directory containing raw front XML files.
        date_start: Inclusive start of the valid-time range.
        date_end: Inclusive end of the valid-time range.

    Returns:
        Mapping from valid time to the full path of its XML file, one entry per matching file
        found directly inside ``xml_indir``.
    """
    start, end = pd.Timestamp(date_start), pd.Timestamp(date_end)
    files: dict[pd.Timestamp, str] = {}
    for name in sorted(os.listdir(xml_indir)):
        valid_time = parse_xml_valid_time(name)
        if valid_time is not None and start <= valid_time <= end:
            files[valid_time] = os.path.join(xml_indir, name)
    return files


def nearest_grid_index(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Returns the index of the nearest point on a regular grid, or -1 for values beyond its ends.

    Replaces ``np.digitize``, which returns the next grid edge rather than the nearest point. On
    this grid that shifted every front about half a cell east and south, and it gave points past
    the first edge index 0 (drawing fronts north of 80N along the 80N row).

    Args:
        values: Coordinates to place, in the same units and convention as ``grid``.
        grid: Evenly spaced grid coordinates, increasing or decreasing.

    Returns:
        Integer indices into ``grid``; -1 where a value is more than half a cell past either end.
    """
    index = np.rint((values - grid[0]) / (grid[1] - grid[0])).astype(int)
    return np.where((index >= 0) & (index < len(grid)), index, -1)


def convert_xml_to_dataset(
    xml_path: str, valid_time: pd.Timestamp, coordinates: utils.BoundingBox, distance_km: float
) -> xr.Dataset:
    """Rasterize one front-analysis XML file onto the ERA5-aligned grid.

    Args:
        xml_path: Path to a single MPC/OPC front XML file.
        valid_time: Analysis valid time to assign to the output's ``time`` coordinate.
        coordinates: Spatial bounding box the output grid is cropped to.
        distance_km: Spacing, in kilometers, used to interpolate front-line vertices before
            bucketing them onto the grid.

    Returns:
        Single-timestep Dataset with a float32 ``identifier`` variable on dims
        ``(time, latitude, longitude)``, one code per pixel from ``PGEN_TYPE_IDENTIFIERS``
        (0 where no front is present).

    Note:
        The MPC/OPC "final-anal" product's XML encodes the full surface analysis — fronts,
        pressure centers, contours, text labels — and non-front features (e.g.
        ``LINE_SOLID``, ``DOUBLE_LINE``, ``ZZZ_LINE``) share the same ``<Line pgenType="...">``
        element as real fronts. ``Line`` elements whose ``pgenType`` is not a recognized front
        type are silently skipped rather than treated as an error. Some files also concatenate
        multiple complete XML documents into one; see ``_iter_line_elements``.
    """
    latitude, longitude, longitude_unwrapped = grid_coordinates(coordinates)
    identifier = np.zeros((len(latitude), len(longitude)), dtype=np.float32)

    for line in _iter_line_elements(xml_path):
        front_type = line.get("pgenType")
        if front_type not in PGEN_TYPE_IDENTIFIERS:
            continue

        points = [(float(point.attrib["Lon"]), float(point.attrib["Lat"])) for point in line.iter("Point")]
        if len(points) < 2:
            logger.warning(f"Skipping {front_type} line with {len(points)} point(s) in {xml_path}")
            continue
        lons = np.array([p[0] for p in points])
        lats = np.array([p[1] for p in points])

        crosses_dateline = np.max(np.abs(np.diff(lons))) > 180
        if crosses_dateline:
            lons = np.where(lons < 0, lons + 360, lons)

        x_km, y_km = _haversine(lons, lats)
        vertices = _redistribute_vertices(LineString(list(zip(x_km, y_km, strict=True))), distance_km)
        x_new, y_new = np.array(vertices.xy)
        lon_new, lat_new = _reverse_haversine(x_new, y_new)

        # Shift into [west edge, west edge + 360) so 0-10E maps to 360-370, past 359.75. The west
        # edge sits half a cell west of lon_min, so points just west of lon_min still round onto it.
        west_edge = coordinates.lon_min - abs(float(longitude_unwrapped[1] - longitude_unwrapped[0])) / 2
        lon_shifted = np.mod(lon_new - west_edge, 360) + west_edge
        grid_idx = np.stack(
            [nearest_grid_index(lat_new, latitude), nearest_grid_index(lon_shifted, longitude_unwrapped)]
        )
        grid_idx = np.unique(grid_idx[:, (grid_idx >= 0).all(axis=0)].T, axis=0)
        identifier[grid_idx[:, 0], grid_idx[:, 1]] = PGEN_TYPE_IDENTIFIERS[front_type]

    return xr.Dataset(
        {"identifier": (("time", "latitude", "longitude"), identifier[np.newaxis])},
        coords={"time": [valid_time], "latitude": latitude, "longitude": longitude},
    )


def inspect_fronts_store_times(icechunk_config: utils.IcechunkStorageConfig) -> pd.DatetimeIndex | None:
    """Return the time steps currently present in the fronts icechunk store.

    Args:
        icechunk_config: Configuration for the target icechunk store.

    Returns:
        DatetimeIndex of stored times, or None if the store (or its group) doesn't exist yet.
    """
    storage = ic.local_filesystem_storage(icechunk_config.store_path)
    if not ic.Repository.exists(storage):
        return None
    try:
        ds = utils.open_readonly_icechunk_store(
            icechunk_config.store_path,
            icechunk_config.branch_name,
            group=icechunk_config.group_name,
            zarr_format=icechunk_config.zarr_format,
            virtual_chunk_local_path=icechunk_config.virtual_chunk_local_path,
            chunks=None,
        )
    except (FileNotFoundError, KeyError, zarr.errors.GroupNotFoundError):
        return None
    if "time" not in ds.coords:
        return None
    return pd.DatetimeIndex(ds["time"].values)


def _existing_time_encoding(icechunk_config: utils.IcechunkStorageConfig) -> dict[str, str] | None:
    """Return the target store's existing ``time`` array's stored CF ``units``/``calendar``.

    Reads the raw (undecoded) time array so a value outside pandas' representable range can't
    raise or emit a decoding warning; only the array's CF attrs are needed.

    Args:
        icechunk_config: Configuration for the target icechunk store.

    Returns:
        A dict with ``"units"`` and ``"calendar"``, or None if the store, its configured group,
        or a ``time`` coordinate with CF attrs doesn't exist yet.
    """
    storage = ic.local_filesystem_storage(icechunk_config.store_path)
    if not ic.Repository.exists(storage):
        return None
    try:
        ds = utils.open_readonly_icechunk_store(
            icechunk_config.store_path,
            icechunk_config.branch_name,
            group=icechunk_config.group_name,
            zarr_format=icechunk_config.zarr_format,
            virtual_chunk_local_path=icechunk_config.virtual_chunk_local_path,
            chunks=None,
            decode_times=False,
        )
    except (FileNotFoundError, KeyError, zarr.errors.GroupNotFoundError):
        return None
    if "time" not in ds.coords or "units" not in ds["time"].attrs:
        return None
    return {
        "units": ds["time"].attrs["units"],
        "calendar": ds["time"].attrs.get("calendar", "proleptic_gregorian"),
    }


def write_netcdfs_to_icechunk_store(
    icechunk_config: utils.IcechunkStorageConfig, netcdf_paths: list[str], append: bool
) -> None:
    """Register netCDF files as virtual chunks in the icechunk store, in a single commit.

    Args:
        icechunk_config: Configuration for the target icechunk store. Its
            ``virtual_chunk_local_path`` must be set and must be the directory ``netcdf_paths``
            live in.
        netcdf_paths: Paths of the new front netCDF files to register, one time step each;
            concatenated along ``time`` in sorted order.
        append: True to append to an existing ``time`` dimension; False to create it (the store
            or group has no data yet).

    Raises:
        ValueError: If ``netcdf_paths`` is empty or ``icechunk_config.virtual_chunk_local_path``
            is not set.
    """
    if not netcdf_paths:
        raise ValueError("netcdf_paths must not be empty")
    if icechunk_config.virtual_chunk_local_path is None:
        raise ValueError("icechunk_config.virtual_chunk_local_path must be set")

    url_prefix = f"file://{icechunk_config.virtual_chunk_local_path}"
    registry = ObjectStoreRegistry({url_prefix: LocalStore()})
    urls = [f"file://{path}" for path in sorted(netcdf_paths)]
    virtual_ds = open_virtual_mfdataset(
        urls, registry=registry, parser=HDFParser(), concat_dim="time", coords="minimal", combine="nested"
    )
    # Fix the time encoding explicitly rather than letting the writer pick its own default
    # ("<unit> since <this batch's first time>"), which is inconsistent across separate write
    # calls and corrupts previously-written values on readback. When the store already has
    # data, reuse its exact existing units/calendar so old and new values stay on the same
    # scale; a brand-new store picks a fixed default that every future append will then match.
    existing_encoding = _existing_time_encoding(icechunk_config)
    time_encoding = existing_encoding or {"units": "minutes since 1970-01-01", "calendar": "proleptic_gregorian"}
    virtual_ds["time"].encoding = {**time_encoding, "dtype": "int64"}

    repo = utils.open_writable_icechunk_repo(icechunk_config.store_path, icechunk_config.virtual_chunk_local_path)
    session = repo.writable_session(icechunk_config.branch_name)
    virtual_ds.vz.to_icechunk(session.store, group=icechunk_config.group_name, append_dim="time" if append else None)
    session.commit(icechunk_config.commit_message)
    logger.info(f"Committed {len(netcdf_paths)} new front netCDF file(s) to {icechunk_config.store_path}")


def main() -> None:
    """Entry point: convert new front XML files to netCDF and register them in the icechunk store."""
    parser = argparse.ArgumentParser(description="Convert front XML files to netCDF and update the icechunk store")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML front conversion config")
    parser.add_argument(
        "--convert_only",
        action="store_true",
        help="Write netCDFs but skip the icechunk commit (for parallel per-year jobs; register them in one later run).",
    )
    parser.add_argument("--xml_indir", type=str, default=None, help="Override front_conversion_config.xml_indir.")
    parser.add_argument(
        "--year", type=int, default=None, help="Convert only this year (overrides date_start/date_end)."
    )
    args = parser.parse_args()

    front_config = utils.open_config_yaml_as_dataclass(
        args.config, FrontConversionConfig, config_key="front_conversion_config", type_hooks=utils.YAML_TYPE_HOOKS
    )
    icechunk_config = utils.open_config_yaml_as_dataclass(
        args.config, utils.IcechunkStorageConfig, config_key="icechunk_storage_config"
    )
    if args.xml_indir is not None:
        front_config = dataclasses.replace(front_config, xml_indir=args.xml_indir)
    if args.year is not None:
        front_config = dataclasses.replace(
            front_config,
            date_start=datetime.datetime(args.year, 1, 1),
            date_end=datetime.datetime(args.year, 12, 31, 23, 59),
        )
    logger.info(f"Front conversion config loaded: {front_config}")
    logger.info(f"Icechunk storage config loaded: {icechunk_config}")

    if icechunk_config.virtual_chunk_local_path is None or os.path.normpath(
        front_config.netcdf_outdir
    ) != os.path.normpath(icechunk_config.virtual_chunk_local_path):
        raise ValueError(
            "icechunk_storage_config.virtual_chunk_local_path must be set and match "
            f"front_conversion_config.netcdf_outdir (got "
            f"{icechunk_config.virtual_chunk_local_path!r} vs {front_config.netcdf_outdir!r})"
        )

    available = discover_xml_files(front_config.xml_indir, front_config.date_start, front_config.date_end)
    existing_times = None if args.convert_only else inspect_fronts_store_times(icechunk_config)
    existing_times_set = set(existing_times) if existing_times is not None else set()
    missing_times = sorted(t for t in available if t not in existing_times_set)

    if not missing_times:
        logger.info("All requested front XML files are already represented in the icechunk store.")
        return

    logger.info(f"Converting {len(missing_times)} new front XML file(s) to netCDF...")
    os.makedirs(front_config.netcdf_outdir, exist_ok=True)
    netcdf_paths = []
    for valid_time in missing_times:
        netcdf_path = os.path.join(
            front_config.netcdf_outdir, f"FrontObjects_{valid_time.strftime('%Y%m%d%H%M')}_full.nc"
        )
        netcdf_paths.append(netcdf_path)
        if os.path.exists(netcdf_path):
            continue  # written by an earlier (e.g. --convert_only) run
        xml_path = available[valid_time]
        logger.info(f"Converting {xml_path}...")
        ds = convert_xml_to_dataset(xml_path, valid_time, front_config.coordinates, front_config.distance)
        # Write under a temporary name, then rename: a job killed mid-write leaves no partial file to reuse.
        ds.to_netcdf(f"{netcdf_path}.partial", engine="netcdf4", mode="w")
        os.replace(f"{netcdf_path}.partial", netcdf_path)

    if args.convert_only:
        logger.info(f"Wrote {len(netcdf_paths)} netCDF file(s); skipping the icechunk commit (--convert_only).")
        return

    write_netcdfs_to_icechunk_store(icechunk_config, netcdf_paths, append=existing_times is not None)
    logger.info("Front XML to netCDF conversion and icechunk store update complete.")


if __name__ == "__main__":
    main()
