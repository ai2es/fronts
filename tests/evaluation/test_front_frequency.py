"""Tests for the front frequency climatology (the Justin et al. 2025 Fig. 6 style maps)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections
import matplotlib.figure
import numpy as np
import pytest
import xarray as xr

from fronts.evaluation import front_frequency

N_LAT = 40
N_LON = 60


def make_identifier(codes_by_time: dict[str, list[tuple[int, int, int]]]) -> xr.DataArray:
    """Builds a raw identifier array with the given (code, lat_index, lon_index) points at each time."""
    times = np.array(list(codes_by_time), dtype="datetime64[ns]")
    lats = np.arange(50.0, 50.0 - N_LAT * 0.25, -0.25)
    lons = np.arange(250.0, 250.0 + N_LON * 0.25, 0.25)
    data = np.zeros((len(times), N_LAT, N_LON), dtype=np.int8)
    for t, points in enumerate(codes_by_time.values()):
        for code, i, j in points:
            data[t, i, j] = code
    return xr.DataArray(
        data, dims=("time", "latitude", "longitude"), coords={"time": times, "latitude": lats, "longitude": lons}
    )


class TestPixelRadius:
    def test_latitude_radius_is_uniform(self) -> None:
        lat_px, _ = front_frequency.pixel_radius(np.array([0.0, 60.0]), resolution_deg=0.25, radius_km=100.0)
        assert lat_px == 4  # 100 km / 27.8 km per 0.25 deg

    def test_longitude_radius_grows_toward_the_pole(self) -> None:
        _, lon_px = front_frequency.pixel_radius(np.array([0.0, 60.0]), resolution_deg=0.25, radius_km=100.0)
        np.testing.assert_array_equal(lon_px, [4, 7])

    def test_zero_radius_is_one_pixel(self) -> None:
        lat_px, lon_px = front_frequency.pixel_radius(np.array([0.0, 60.0]), resolution_deg=0.25, radius_km=0.0)
        assert lat_px == 0
        np.testing.assert_array_equal(lon_px, [0, 0])


class TestNeighborhoodPresence:
    def test_one_pixel_grows_into_a_box(self) -> None:
        mask = np.zeros((1, 11, 11), dtype=bool)
        mask[0, 5, 5] = True
        out = front_frequency.neighborhood_presence(mask, lat_px=1, lon_px=np.full(11, 2))
        expected = np.zeros_like(mask)
        expected[0, 4:7, 3:8] = True
        np.testing.assert_array_equal(out, expected)

    def test_times_stay_separate(self) -> None:
        mask = np.zeros((2, 5, 5), dtype=bool)
        mask[0, 2, 2] = True
        out = front_frequency.neighborhood_presence(mask, lat_px=1, lon_px=np.full(5, 1))
        assert out[0].sum() == 9
        assert not out[1].any()


class TestFrontFrequency:
    def test_share_of_synoptic_analyses_with_a_front(self) -> None:
        identifier = make_identifier(
            {
                "2019-01-01T00": [(1, 10, 10)],  # cold front
                "2019-01-01T06": [(5, 10, 10)],  # forming cold front counts as a cold front
                "2019-01-01T12": [],
                "2019-01-01T18": [],
                "2019-01-01T03": [(1, 10, 10)],  # non-synoptic hour: must be ignored
            }
        )
        freq = front_frequency.front_frequency(identifier, ["CF", "WF"], radius_km=0.0)
        assert freq.sel(front_type="CF").isel(latitude=10, longitude=10).item() == pytest.approx(0.5)
        assert freq.sel(front_type="WF").max().item() == 0.0
        assert freq.attrs["n_analyses"] == 4

    def test_radius_spreads_each_front(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(2, 20, 30)]})
        freq = front_frequency.front_frequency(identifier, ["WF"], radius_km=30.0)
        assert freq.sel(front_type="WF").isel(latitude=21, longitude=31).item() == 1.0
        assert freq.attrs["radius_km"] == 30.0

    def test_dims_are_front_type_latitude_longitude(self) -> None:
        identifier = make_identifier({"2019-01-01T00": []})
        freq = front_frequency.front_frequency(identifier, ["CF", "DL"], radius_km=0.0)
        assert freq.dims == ("front_type", "latitude", "longitude")
        assert list(freq.front_type.values) == ["CF", "DL"]


class TestPlotFrontFrequency:
    def test_one_map_per_front_type_plus_a_key(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10), (16, 20, 20)]})
        freq = front_frequency.front_frequency(identifier, ["CF", "DL"], radius_km=50.0)
        freq.attrs["period"] = "2019"
        fig = front_frequency.plot_front_frequency(freq)
        assert isinstance(fig, matplotlib.figure.Figure)
        titles = [ax.get_title(loc="left") for ax in fig.axes]
        assert "Cold front" in titles
        assert "Dryline" in titles

    def test_total_counts_scale_the_share_by_the_number_of_analyses(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)], "2019-01-01T06": []})
        freq = front_frequency.front_frequency(identifier, ["CF"], radius_km=0.0)
        counts = front_frequency.total_counts(freq)
        assert counts.isel(latitude=10, longitude=10).item() == pytest.approx(1.0)
        assert counts.attrs == freq.attrs

    def test_count_levels_follow_the_number_of_analyses(self) -> None:
        assert front_frequency.count_levels(21866) == [50, 100, 200, 500, 1000, 2000, 5000]
        assert front_frequency.count_levels(1461) == [5, 10, 20, 50, 100, 200]

    def test_scale_ticks_are_the_count_levels(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)]})
        freq = front_frequency.front_frequency(identifier, ["CF"], radius_km=0.0)
        freq.attrs["n_analyses"] = 21866
        bar = front_frequency.plot_front_frequency(freq).axes[-1].child_axes[0]
        ticks = [float(t.get_text().replace(",", "")) for t in bar.get_xticklabels() if t.get_text()]
        assert ticks == front_frequency.count_levels(21866)

    def test_map_cells_are_drawn_as_an_image(self) -> None:
        """Vector cells made a 37 MB PDF; rasterizing the mesh keeps the text and outlines as vectors."""
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)]})
        fig = front_frequency.plot_front_frequency(front_frequency.front_frequency(identifier, ["CF"], radius_km=0.0))
        meshes = [c for ax in fig.axes for c in ax.collections if isinstance(c, matplotlib.collections.QuadMesh)]
        assert meshes
        assert all(m.get_rasterized() for m in meshes)

    def test_key_names_the_data_source(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)]})
        freq = front_frequency.front_frequency(identifier, ["CF"], radius_km=0.0)
        default_text = " ".join(
            t.get_text() for ax in front_frequency.plot_front_frequency(freq).axes for t in ax.texts
        )
        assert "NOAA Unified Surface Analysis" in default_text
        freq.attrs["source"] = "Simulated fronts"
        text = " ".join(t.get_text() for ax in front_frequency.plot_front_frequency(freq).axes for t in ax.texts)
        assert "Simulated fronts" in text


class TestDuplicatesAndYears:
    def test_repeated_analyses_count_once(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)], "2019-01-01T06": []})
        repeated = xr.concat([identifier, identifier.isel(time=[0])], dim="time")
        freq = front_frequency.front_frequency(repeated, ["CF"], radius_km=0.0)
        assert freq.attrs["n_analyses"] == 2
        assert freq.isel(latitude=10, longitude=10).item() == pytest.approx(0.5)

    def test_select_years_works_on_unsorted_times(self) -> None:
        identifier = make_identifier(
            {"2021-01-01T00": [], "2008-01-01T00": [], "2015-06-01T00": [], "2007-12-31T18": [], "2008-01-01T06": []}
        )
        unsorted = xr.concat([identifier, identifier.isel(time=[1])], dim="time")  # out of order and repeated
        kept = front_frequency.select_years(unsorted, start=2008, end=2015)
        assert sorted(kept.time.dt.year.values.tolist()) == [2008, 2008, 2008, 2015]

    def test_wrap_crossing_longitudes_come_out_increasing(self) -> None:
        identifier = make_identifier({"2019-01-01T00": [(1, 10, 10)]})
        wrapped = identifier.assign_coords(longitude=(identifier.longitude.values + 105.0) % 360.0)  # 355 ... 9.75
        freq = front_frequency.front_frequency(wrapped, ["CF"], radius_km=0.0)
        lons = freq.longitude.values
        assert np.all(np.diff(lons) > 0)
        assert lons[0] == 355.0
        assert lons[-1] == pytest.approx(369.75)

    def test_select_years_without_bounds_keeps_everything(self) -> None:
        identifier = make_identifier({"2025-12-31T18": [], "2007-01-01T00": [], "2015-06-01T00": []})
        assert front_frequency.select_years(identifier).sizes["time"] == 3
        assert sorted(front_frequency.select_years(identifier, start=2015).time.dt.year.values.tolist()) == [2015, 2025]
        assert front_frequency.select_years(identifier, end=2014).time.dt.year.values.tolist() == [2007]
