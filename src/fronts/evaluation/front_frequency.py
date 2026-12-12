"""Front frequency maps: how often forecasters drew each front type, in the style of Justin et al. (2025) Fig. 6.

The paper's figure shows raw counts of front pixels, each panel on its own color scale. This version shows the total
number of synoptic analyses (00, 06, 12, 18 UTC) with a front within ``radius_km`` of each grid point. All panels share
one stepped scale, so front types can be compared directly. The neighborhood is the same box the evaluation code uses.

Usage:
    python -m fronts.evaluation.front_frequency \
        --config_path configs/sooner_train.yaml \
        --coordinates 0.25 80.0 130.0 369.75 \
        --out /ourdisk/hpc/ai2es/tman/figures/front_frequency.png
"""

import argparse
import logging
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.figure
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.ndimage import maximum_filter1d

from fronts import constants, utils
from fronts.data import datasets

log = logging.getLogger(__name__)

KM_PER_DEGREE = 111.2
SYNOPTIC_HOURS = (0, 6, 12, 18)
DEFAULT_FRONT_TYPES = ("CF", "WF", "SF", "OF", "DL", "TROF", "TT")

# Sequential blue ramp, light to dark (steps 100 to 700 of the dataviz reference palette).
BLUE_RAMP = (
    "#cce3fd",
    "#b6d5f8",
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
)
LAND_COLOR = "#efefef"
COAST_COLOR = "#8c8c8c"
TEXT_COLOR = "#3d3d3d"
MUTED_TEXT_COLOR = "#6f6f6f"

# Southern Plains box for the dryline zoom: lon_min, lon_max, lat_min, lat_max (degrees east, 0-360).
DRYLINE_ZOOM = (253.0, 270.0, 25.0, 42.0)


def pixel_radius(lats: np.ndarray, resolution_deg: float, radius_km: float) -> tuple[int, np.ndarray]:
    """Converts a km radius to grid pixels, as ``evaluate.py`` does.

    Args:
        lats: Latitude of each grid row, in degrees.
        resolution_deg: Grid spacing in degrees.
        radius_km: Neighborhood radius in km.

    Returns:
        The radius in latitude pixels (one value for all rows) and in longitude pixels (one value per row).
    """
    lat_res_km = resolution_deg * KM_PER_DEGREE
    lat_px = round(radius_km / lat_res_km)
    lon_px = np.round(radius_km / (lat_res_km * np.cos(np.deg2rad(lats)))).astype(int)
    return lat_px, lon_px


def neighborhood_presence(mask: np.ndarray, lat_px: int, lon_px: np.ndarray) -> np.ndarray:
    """Marks every pixel that has a front within the given box radius.

    Args:
        mask: Boolean front mask of shape (time, lat, lon).
        lat_px: Box radius in latitude pixels.
        lon_px: Box radius in longitude pixels for each latitude row, shape (lat,).

    Returns:
        Boolean array with the same shape as ``mask``.
    """
    out = maximum_filter1d(mask.astype(np.uint8), size=2 * lat_px + 1, axis=1)
    for px in np.unique(lon_px):
        rows = np.where(lon_px == px)[0]
        out[:, rows] = maximum_filter1d(out[:, rows], size=2 * int(px) + 1, axis=2)
    return out.astype(bool)


def select_years(identifier: xr.DataArray, start: int | None = None, end: int | None = None) -> xr.DataArray:
    """Keeps the timesteps from ``start`` through ``end``, even when the time index is out of order.

    A date slice (``.sel(time=slice(...))``) fails on the targets store, because its time index is not sorted.

    Args:
        identifier: Array with a ``time`` coordinate.
        start: First year (inclusive). None keeps everything from the start of the store.
        end: Last year (inclusive). None keeps everything to the end of the store.

    Returns:
        The selected timesteps, in their original order.
    """
    years = identifier.time.dt.year.values
    keep = np.ones(years.shape, dtype=bool)
    if start is not None:
        keep &= years >= start
    if end is not None:
        keep &= years <= end
    return identifier.isel(time=np.flatnonzero(keep))


def front_frequency(identifier: xr.DataArray, front_types: list[str], radius_km: float) -> xr.DataArray:
    """Computes the share of synoptic analyses with each front type within ``radius_km``.

    Forming and dissipating fronts count toward their parent type, as in training. A timestamp that appears more than
    once counts once.

    Args:
        identifier: Raw front codes of shape (time, latitude, longitude). May be dask-backed.
        front_types: Front type keys from ``constants.FRONT_TYPE_CLASS_INDEX``.
        radius_km: Neighborhood radius in km. 0 counts only the front pixels themselves.

    Returns:
        Fractions in [0, 1] with dims (front_type, latitude, longitude). The attrs hold ``n_analyses``,
        ``radius_km`` and ``period``.
    """
    identifier = utils.unwrap_longitude(utils.drop_duplicate_times(identifier))
    identifier = identifier.isel(time=np.isin(identifier.time.dt.hour, SYNOPTIC_HOURS))
    lats = identifier.latitude.values
    lat_px, lon_px = pixel_radius(lats, abs(float(lats[1] - lats[0])), radius_km)
    if identifier.chunks is not None:
        identifier = identifier.chunk({"time": 64, "latitude": -1, "longitude": -1})

    per_type = []
    for front_type in front_types:
        class_index = constants.FRONT_TYPE_CLASS_INDEX[front_type]
        codes = [code for code, cls in constants.FRONT_CLASS_MAP.items() if cls == class_index]
        near_front = xr.apply_ufunc(
            neighborhood_presence,
            identifier.isin(codes),
            kwargs={"lat_px": lat_px, "lon_px": lon_px},
            dask="parallelized",
            output_dtypes=[bool],
        )
        per_type.append(near_front.mean("time"))

    years = identifier.time.dt.year.values
    period = f"{years.min()}" if years.min() == years.max() else f"{years.min()}-{years.max()}"
    freq = xr.concat(per_type, dim=xr.DataArray(front_types, dims="front_type", name="front_type"))
    freq.attrs = {"n_analyses": identifier.sizes["time"], "radius_km": radius_km, "period": period}
    return freq.transpose("front_type", "latitude", "longitude")


def total_counts(freq: xr.DataArray) -> xr.DataArray:
    """Converts the share of analyses to the total number of analyses with a front nearby.

    Args:
        freq: Output of :func:`front_frequency`.

    Returns:
        Analyses with a front nearby over the whole period, with the same dims and attrs as ``freq``.
    """
    return (freq * freq.attrs["n_analyses"]).assign_attrs(freq.attrs)


def count_levels(n_analyses: int) -> list[float]:
    """Picks 1-2-5 color steps from about 1/500 to 1/4 of the number of analyses.

    Totals grow with the length of the period, so the steps must too. The darkest step is open-ended.

    Args:
        n_analyses: Number of analyses in the period.

    Returns:
        Increasing step edges, as whole numbers where they are 1 or more.
    """
    candidates = [m * 10.0**e for e in range(-3, 8) for m in (1, 2, 5)]
    return [int(v) if v >= 1 else v for v in candidates if n_analyses / 500 <= v <= n_analyses / 4]


def plot_front_frequency(freq: xr.DataArray, ncols: int = 2) -> matplotlib.figure.Figure:
    """Draws one map per front type of the total analyses with a front nearby, on a shared stepped scale, plus a key.

    Args:
        freq: Output of :func:`front_frequency`.
        ncols: Number of panel columns.

    Returns:
        The figure.
    """
    lons = freq.longitude.values
    lats = freq.latitude.values
    center = float((lons.min() + lons.max()) / 2)
    proj = ccrs.PlateCarree(central_longitude=center)
    x = lons - center  # plot in the projection's own frame, so ranges past 360 never wrap
    extent = [x.min(), x.max(), lats.min(), lats.max()]
    aspect = (extent[1] - extent[0]) / (extent[3] - extent[2])

    counts = total_counts(freq)
    levels = count_levels(freq.attrs["n_analyses"])
    ramp_index = np.round(np.linspace(0, len(BLUE_RAMP) - 1, len(levels))).astype(int)  # one color per step
    cmap = ListedColormap([BLUE_RAMP[i] for i in ramp_index])
    norm = BoundaryNorm(levels, cmap.N, extend="max")

    n_panels = freq.sizes["front_type"] + 1
    nrows = int(np.ceil(n_panels / ncols))
    panel_width = 7.5 / ncols
    fig = plt.figure(figsize=(7.5, nrows * (panel_width / aspect + 0.32) + 0.1))
    grid = fig.add_gridspec(nrows, ncols, left=0.01, right=0.99, top=0.97, bottom=0.01, wspace=0.03, hspace=0.18)

    def draw(ax: plt.Axes, data: xr.DataArray, box: list[float], detail: bool) -> None:
        ax.set_extent(box, crs=proj)  # pyrefly: ignore[missing-attribute]
        scale = "50m" if detail else "110m"
        ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=LAND_COLOR, edgecolor="none", zorder=0)  # pyrefly: ignore[missing-attribute]
        ax.pcolormesh(
            x,
            lats,
            np.ma.masked_less(data.values, levels[0]),
            cmap=cmap,
            norm=norm,
            transform=proj,
            zorder=1,
            rasterized=True,
        )
        ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor=COAST_COLOR, linewidth=0.4, zorder=2)  # pyrefly: ignore[missing-attribute]
        if detail:
            ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor=COAST_COLOR, linewidth=0.2, zorder=2)  # pyrefly: ignore[missing-attribute]
        ax.spines["geo"].set_edgecolor("#c8c8c8")
        ax.spines["geo"].set_linewidth(0.5)

    for k, front_type in enumerate(freq.front_type.values):
        ax = fig.add_subplot(grid[k // ncols, k % ncols], projection=proj)
        data = counts.sel(front_type=front_type)
        draw(ax, data, extent, detail=False)
        ax.set_title(constants.FRONT_NAMES[str(front_type)], loc="left", fontsize=8.5, color=TEXT_COLOR, pad=3)
        ax.set_title(f"peak {float(data.max()):,.0f}", loc="right", fontsize=7.5, color=MUTED_TEXT_COLOR, pad=3)
        zoom_x = (DRYLINE_ZOOM[0] - center, DRYLINE_ZOOM[1] - center)
        if front_type == "DL" and extent[0] < zoom_x[0] and zoom_x[1] < extent[1] and aspect > 2:
            zoom = [zoom_x[0], zoom_x[1], DRYLINE_ZOOM[2], DRYLINE_ZOOM[3]]
            ax.add_patch(
                matplotlib.patches.Rectangle(
                    (zoom[0], zoom[2]),
                    zoom[1] - zoom[0],
                    zoom[3] - zoom[2],
                    fill=False,
                    edgecolor=TEXT_COLOR,
                    linewidth=0.6,
                    transform=proj,
                    zorder=3,
                )
            )
            inset = ax.inset_axes((0.015, 0.04, 0.3, 0.62), projection=proj)
            draw(inset, data, zoom, detail=True)

    key = fig.add_subplot(grid[(n_panels - 1) // ncols, (n_panels - 1) % ncols])
    key.axis("off")
    bar = key.inset_axes((0.06, 0.62, 0.88, 0.12))
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, orientation="horizontal", extend="max", extendfrac=0.06
    )
    colorbar.set_ticks(levels)
    colorbar.set_ticklabels([f"{v:,g}" for v in levels])
    colorbar.ax.tick_params(labelsize=7, colors=TEXT_COLOR, length=2)
    bar.set_frame_on(False)
    title = f"Analyses with a front within {freq.attrs['radius_km']:g} km, {freq.attrs['period']}"
    key.text(0.06, 0.86, title, fontsize=8, color=TEXT_COLOR, transform=key.transAxes)
    note = (
        f"Total out of {freq.attrs['n_analyses']:,} analyses at 00/06/12/18 UTC.\n"
        f"{freq.attrs.get('source', 'NOAA Unified Surface Analysis')}, {freq.attrs['period']}.\n"
        f"Blank: under {levels[0]:,g}."
    )
    key.text(0.06, 0.36, note, fontsize=7, color=MUTED_TEXT_COLOR, va="top", linespacing=1.5, transform=key.transAxes)
    return fig


def main() -> None:
    """Computes the frequency maps from the targets store (or a cached copy) and saves the figure."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Front frequency maps in the style of Justin et al. (2025) Fig. 6.")
    parser.add_argument("--config_path", type=str, required=True, help="YAML with a data_config section.")
    parser.add_argument(
        "--coordinates",
        type=float,
        nargs=4,
        default=[0.25, 80.0, 130.0, 369.75],
        help="lat_min lat_max lon_min lon_max (default: USAD).",
    )
    parser.add_argument("--start", type=int, default=None, help="First year (inclusive). Default: start of the store.")
    parser.add_argument("--end", type=int, default=None, help="Last year (inclusive). Default: end of the store.")
    parser.add_argument("--radius_km", type=float, default=100.0, help="Neighborhood radius in km.")
    parser.add_argument("--front_types", nargs="+", default=list(DEFAULT_FRONT_TYPES), help="Front types to map.")
    parser.add_argument("--out", type=str, required=True, help="Figure path (.png, .pdf, ...).")
    parser.add_argument("--cache", type=str, default=None, help="Zarr path for the computed maps. Reused if present.")
    args = parser.parse_args()

    if args.cache is not None and os.path.exists(args.cache):
        log.info("Loading cached frequency maps from %s", args.cache)
        freq = xr.open_zarr(args.cache)["frequency"].load()
    else:
        data_cfg = utils.parse_config_section(utils.load_yaml(args.config_path), datasets.DatasetConfig, "data_config")
        store = data_cfg.targets_icechunk_config
        identifier = utils.open_readonly_icechunk_store(
            store.store_path,
            store.branch_name,
            group=store.group_name,
            zarr_format=store.zarr_format,
            virtual_chunk_local_path=store.virtual_chunk_local_path,
        )["identifier"]
        identifier = utils.select_spatial_domain(identifier, utils.BoundingBox(*args.coordinates))
        times = identifier.time.values
        log.info("Targets store covers %s to %s (%d timesteps)", times.min(), times.max(), times.size)
        identifier = select_years(identifier, args.start, args.end)
        log.info("Computing frequency maps over %d timesteps …", identifier.sizes["time"])
        freq = front_frequency(identifier, args.front_types, args.radius_km).compute()
        if args.cache is not None:
            freq.to_dataset(name="frequency").to_zarr(args.cache, mode="w")

    fig = plot_front_frequency(freq)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    log.info("Saved %s", args.out)


if __name__ == "__main__":
    main()
