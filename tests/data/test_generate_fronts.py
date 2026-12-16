import datetime
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from shapely.geometry import LineString

from fronts import utils
from fronts.data import generate_fronts
from fronts.utils import BoundingBox

FULL_DOMAIN_BB = BoundingBox(lat_min=0.25, lat_max=80.0, lon_min=130.0, lon_max=369.75)
FRONTS_YAML_PATH = pathlib.Path(__file__).parent / "test_generate_fronts.yaml"


def test_grid_coordinates_matches_era5_full_domain_shape():
    latitude, longitude, longitude_unwrapped = generate_fronts.grid_coordinates(FULL_DOMAIN_BB)
    assert latitude.shape == (320,)
    assert longitude.shape == (960,)
    assert longitude[0] == pytest.approx(130.0)
    assert longitude[-1] == pytest.approx(9.75)  # wraps past 360, raw form
    assert np.all(np.diff(longitude_unwrapped) > 0)  # unwrapped form is monotonic
    assert longitude_unwrapped[-1] == pytest.approx(369.75)


def test_haversine_known_value():
    x, y = generate_fronts._haversine(np.array([-95.0]), np.array([35.0]))
    assert x[0] == pytest.approx(-10077.330945462296)
    assert y[0] == pytest.approx(3892.875)


def test_haversine_reverse_haversine_round_trip():
    lon, lat = np.array([-95.0, 10.0, 170.0]), np.array([35.0, 40.0, -20.0])
    x, y = generate_fronts._haversine(lon, lat)
    lon_out, lat_out = generate_fronts._reverse_haversine(x, y)
    np.testing.assert_allclose(lon_out, lon)
    np.testing.assert_allclose(lat_out, lat)


def test_redistribute_vertices_even_spacing():
    line = LineString([(0.0, 0.0), (10.0, 0.0)])  # 10 km long
    out = generate_fronts._redistribute_vertices(line, distance=2.5)
    xs = [pt[0] for pt in out.coords]
    assert len(xs) == 5  # 10 / 2.5 + 1 vertices
    np.testing.assert_allclose(xs, [0.0, 2.5, 5.0, 7.5, 10.0])


def test_redistribute_vertices_shorter_than_distance_returns_endpoints():
    line = LineString([(0.0, 0.0), (1.0, 0.0)])  # shorter than distance
    out = generate_fronts._redistribute_vertices(line, distance=5.0)
    assert len(out.coords) == 2


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        # The middle HHMM field is when the file was issued, not the valid time; valid time is
        # the date combined with the trailing synoptic cycle hour (00/06/12/18 UTC).
        ("20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml", pd.Timestamp("2025-05-11T00:00")),
        ("20250815_1545_12_MPC_final-anal_OPC_SFC_ANAL.xml", pd.Timestamp("2025-08-15T12:00")),
        ("20251021_0945_06_MPC_final-anal_OPC_SFC_ANAL.xml", pd.Timestamp("2025-10-21T06:00")),
    ],
)
def test_parse_xml_valid_time(filename, expected):
    assert generate_fronts.parse_xml_valid_time(filename) == expected


def test_parse_xml_valid_time_returns_none_for_unrecognized_filename():
    assert generate_fronts.parse_xml_valid_time("readme.txt") is None


def test_convert_xml_to_dataset_places_cold_front_code(cold_front_xml):
    valid_time = pd.Timestamp("2025-05-11T00:00")
    ds = generate_fronts.convert_xml_to_dataset(str(cold_front_xml), valid_time, FULL_DOMAIN_BB, distance_km=25.0)
    assert ds["identifier"].dims == ("time", "latitude", "longitude")
    assert ds["time"].values[0] == valid_time.to_datetime64()
    assert (ds["identifier"].values == generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"]).any()
    assert ds["identifier"].values.max() == generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"]


def test_convert_xml_to_dataset_skips_non_front_line_types(tmp_path):
    # The real "final-anal" product's XML mixes fronts with non-front map features
    # (pressure-center symbols, contours, generic lines) under the same <Line> tag.
    xml = """<?xml version="1.0" encoding="utf-8"?>
<Product>
  <Line pgenType="LINE_SOLID">
    <Point Lon="-100.0" Lat="40.0"/>
    <Point Lon="-99.0" Lat="40.0"/>
  </Line>
  <Line pgenType="COLD_FRONT">
    <Point Lon="-100.0" Lat="45.0"/>
    <Point Lon="-99.0" Lat="45.0"/>
  </Line>
</Product>
"""
    path = tmp_path / "mixed.xml"
    path.write_text(xml)
    ds = generate_fronts.convert_xml_to_dataset(str(path), pd.Timestamp("2025-01-01"), FULL_DOMAIN_BB, distance_km=25.0)
    present_codes = set(np.unique(ds["identifier"].values))
    assert present_codes == {0.0, float(generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"])}


def test_convert_xml_to_dataset_skips_front_lines_with_fewer_than_two_points(tmp_path: pathlib.Path) -> None:
    xml = """<?xml version="1.0" encoding="utf-8"?>
<Product>
  <Line pgenType="WARM_FRONT">
    <Point Lon="-100.0" Lat="40.0"/>
  </Line>
  <Line pgenType="WARM_FRONT">
  </Line>
  <Line pgenType="COLD_FRONT">
    <Point Lon="-100.0" Lat="45.0"/>
    <Point Lon="-99.0" Lat="45.0"/>
  </Line>
</Product>
"""
    path = tmp_path / "short_lines.xml"
    path.write_text(xml)
    ds = generate_fronts.convert_xml_to_dataset(str(path), pd.Timestamp("2025-01-01"), FULL_DOMAIN_BB, distance_km=25.0)
    present_codes = set(np.unique(ds["identifier"].values))
    assert present_codes == {0.0, float(generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"])}


def _single_front_document(lon: float, lat: float, lon2: float, lat2: float) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
  <Products xmlns:ns2="http://www.example.org/productType">
    <Product name="Default" type="Default">
      <Layer name="Default">
        <DrawableElement>
          <Line pgenType="COLD_FRONT">
            <Point Lat="{lat}" Lon="{lon}"/>
            <Point Lat="{lat2}" Lon="{lon2}"/>
          </Line>
        </DrawableElement>
      </Layer>
    </Product>
  </Products>
"""


def test_iter_line_elements_handles_concatenated_documents(tmp_path):
    # Some real files concatenate multiple complete XML documents (each with its own <?xml
    # declaration) into a single file rather than merging them into one document.
    xml = _single_front_document(-100.0, 40.0, -99.0, 40.0) + _single_front_document(-100.0, 45.0, -99.0, 45.0)
    path = tmp_path / "concatenated.xml"
    path.write_text(xml)
    lines = generate_fronts._iter_line_elements(str(path))
    assert len(lines) == 2
    assert all(line.get("pgenType") == "COLD_FRONT" for line in lines)


def test_iter_line_elements_handles_single_document(tmp_path):
    path = tmp_path / "single.xml"
    path.write_text(_single_front_document(-100.0, 40.0, -99.0, 40.0))
    lines = generate_fronts._iter_line_elements(str(path))
    assert len(lines) == 1


def test_iter_line_elements_reads_files_with_non_utf8_bytes(tmp_path: pathlib.Path) -> None:
    # Observed in the 2014, 2017 and 2018 archive files: stray bytes such as 0xba and 0xfd that are not UTF-8.
    xml = _single_front_document(-100.0, 40.0, -99.0, 40.0).encode()
    path = tmp_path / "bad_bytes.xml"
    path.write_bytes(xml.replace(b"</Products>", b"<!-- 10\xba W \xfd --></Products>"))
    lines = generate_fronts._iter_line_elements(str(path))
    assert len(lines) == 1
    assert lines[0].get("pgenType") == "COLD_FRONT"


def test_iter_line_elements_skips_incomplete_fragment(tmp_path):
    # Observed on a real file: a repeated header ending mid-element with no closing tags,
    # followed by one genuinely complete document.
    incomplete_fragment = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
  <Products xmlns:ns2="http://www.example.org/productType">
    <Product name="Default" type="Default">
      <Layer name="Default">
        <DrawableElement>
"""
    xml = incomplete_fragment + _single_front_document(-100.0, 40.0, -99.0, 40.0)
    path = tmp_path / "fragment_then_complete.xml"
    path.write_text(xml)
    lines = generate_fronts._iter_line_elements(str(path))
    assert len(lines) == 1
    assert lines[0].get("pgenType") == "COLD_FRONT"


def test_convert_xml_to_dataset_reads_fronts_from_all_concatenated_documents(tmp_path):
    xml = _single_front_document(-100.0, 40.0, -99.0, 40.0) + _single_front_document(-100.0, 60.0, -99.0, 60.0)
    path = tmp_path / "concatenated.xml"
    path.write_text(xml)
    ds = generate_fronts.convert_xml_to_dataset(str(path), pd.Timestamp("2025-01-01"), FULL_DOMAIN_BB, distance_km=25.0)
    front_code = generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"]
    hit_latitudes = ds["latitude"].values[(ds["identifier"].values[0] == front_code).any(axis=1)]
    assert np.any(np.isclose(hit_latitudes, 40.0, atol=0.25))
    assert np.any(np.isclose(hit_latitudes, 60.0, atol=0.25))


def test_convert_xml_to_dataset_handles_dateline_crossing_front(tmp_path):
    xml = """<?xml version="1.0" encoding="utf-8"?>
<Product>
  <Line pgenType="COLD_FRONT">
    <Point Lon="179.0" Lat="50.0"/>
    <Point Lon="-179.0" Lat="50.0"/>
  </Line>
</Product>
"""
    path = tmp_path / "dateline.xml"
    path.write_text(xml)
    ds = generate_fronts.convert_xml_to_dataset(str(path), pd.Timestamp("2025-01-01"), FULL_DOMAIN_BB, distance_km=25.0)
    assert (ds["identifier"].values == generate_fronts.PGEN_TYPE_IDENTIFIERS["COLD_FRONT"]).any()


def test_front_conversion_config_from_yaml():
    with open(FRONTS_YAML_PATH) as f:
        front_config = utils.parse_config_section(
            yaml.safe_load(f), generate_fronts.FrontConversionConfig, "front_conversion_config", utils.YAML_TYPE_HOOKS
        )
    assert front_config.xml_indir == "/tmp/test_xml"
    assert front_config.coordinates == BoundingBox(lat_min=0.25, lat_max=80.0, lon_min=130.0, lon_max=369.75)
    assert front_config.distance == 1.0


@pytest.fixture
def xml_dir(tmp_path) -> pathlib.Path:
    d = tmp_path / "xml"
    d.mkdir()
    for name in [
        "20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml",
        "20250815_1545_12_MPC_final-anal_OPC_SFC_ANAL.xml",
        "not_a_front_file.txt",
    ]:
        (d / name).write_text("<Product/>")
    return d


def test_discover_xml_files_filters_by_date_range_and_pattern(xml_dir):
    found = generate_fronts.discover_xml_files(
        str(xml_dir), datetime.datetime(2025, 5, 1), datetime.datetime(2025, 5, 31)
    )
    assert list(found) == [pd.Timestamp("2025-05-11T00:00")]
    assert found[pd.Timestamp("2025-05-11T00:00")].endswith("20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml")


@pytest.fixture
def fronts_storage_config(tmp_path) -> utils.IcechunkStorageConfig:
    return utils.IcechunkStorageConfig(
        store_path=str(tmp_path / "fronts_store"),
        branch_name="main",
        commit_message="test commit",
        virtual_chunk_local_path=str(tmp_path / "netcdf") + "/",
    )


def test_inspect_fronts_store_times_returns_none_for_nonexistent_store(fronts_storage_config):
    assert generate_fronts.inspect_fronts_store_times(fronts_storage_config) is None


def test_inspect_fronts_store_times_returns_written_times(fronts_storage_config, cold_front_xml):
    netcdf_dir = pathlib.Path(fronts_storage_config.virtual_chunk_local_path)
    netcdf_dir.mkdir()
    valid_time = pd.Timestamp("2025-05-11T00:00")
    ds = generate_fronts.convert_xml_to_dataset(str(cold_front_xml), valid_time, FULL_DOMAIN_BB, distance_km=25.0)
    netcdf_path = netcdf_dir / "FrontObjects_202505110000_full.nc"
    ds.to_netcdf(netcdf_path, engine="netcdf4", mode="w")

    generate_fronts.write_netcdfs_to_icechunk_store(fronts_storage_config, [str(netcdf_path)], append=False)

    times = generate_fronts.inspect_fronts_store_times(fronts_storage_config)

    assert times is not None
    assert times is not None
    assert list(times) == [valid_time]


def test_write_netcdfs_to_icechunk_store_append_increases_time_steps(fronts_storage_config, cold_front_xml):
    netcdf_dir = pathlib.Path(fronts_storage_config.virtual_chunk_local_path)
    netcdf_dir.mkdir()

    first_time = pd.Timestamp("2025-05-11T00:00")
    first_ds = generate_fronts.convert_xml_to_dataset(str(cold_front_xml), first_time, FULL_DOMAIN_BB, distance_km=25.0)
    first_path = netcdf_dir / "FrontObjects_202505110000_full.nc"
    first_ds.to_netcdf(first_path, engine="netcdf4", mode="w")
    generate_fronts.write_netcdfs_to_icechunk_store(fronts_storage_config, [str(first_path)], append=False)

    second_time = pd.Timestamp("2025-05-11T06:00")
    second_ds = generate_fronts.convert_xml_to_dataset(
        str(cold_front_xml), second_time, FULL_DOMAIN_BB, distance_km=25.0
    )
    second_path = netcdf_dir / "FrontObjects_202505110600_full.nc"
    second_ds.to_netcdf(second_path, engine="netcdf4", mode="w")
    generate_fronts.write_netcdfs_to_icechunk_store(fronts_storage_config, [str(second_path)], append=True)

    times = generate_fronts.inspect_fronts_store_times(fronts_storage_config)

    assert times is not None
    assert list(times) == [first_time, second_time]


def test_write_netcdfs_to_icechunk_store_append_reuses_existing_time_encoding(fronts_storage_config, cold_front_xml):
    # Regression test for a real incident: a store built by an independent process (here,
    # "hours since 2000-01-01") had its newly-appended times corrupted because
    # write_netcdfs_to_icechunk_store previously always forced its own fixed encoding
    # ("minutes since 1970-01-01") regardless of what the store already used, producing a
    # scale mismatch against the array's actual stored units/calendar attrs. Seeds the store
    # through the same virtual-chunk (netCDF-backed) write path write_netcdfs_to_icechunk_store
    # itself uses, so the seeded "identifier" chunk's codec matches what gets appended later
    # (a real, non-virtual write would use a different codec and fail with an unrelated
    # "cannot concatenate arrays which were stored using different codecs" error).
    netcdf_dir = pathlib.Path(fronts_storage_config.virtual_chunk_local_path)
    netcdf_dir.mkdir()

    pre_existing_time = pd.Timestamp("2019-06-01T00:00")
    seed_local_ds = generate_fronts.convert_xml_to_dataset(
        str(cold_front_xml), pre_existing_time, FULL_DOMAIN_BB, distance_km=25.0
    )
    seed_path = netcdf_dir / "FrontObjects_201906010000_full.nc"
    seed_local_ds.to_netcdf(seed_path, engine="netcdf4", mode="w")

    url_prefix = f"file://{fronts_storage_config.virtual_chunk_local_path}"
    registry = ObjectStoreRegistry({url_prefix: LocalStore()})
    seed_virtual_ds = generate_fronts.open_virtual_mfdataset(
        [f"file://{seed_path}"],
        registry=registry,
        parser=generate_fronts.HDFParser(),
        concat_dim="time",
        coords="minimal",
        combine="nested",
    )
    seed_virtual_ds["time"].encoding = {
        "units": "hours since 2000-01-01",
        "calendar": "proleptic_gregorian",
        "dtype": "int64",
    }
    repo = utils.open_writable_icechunk_repo(
        fronts_storage_config.store_path, fronts_storage_config.virtual_chunk_local_path
    )
    session = repo.writable_session(fronts_storage_config.branch_name)
    seed_virtual_ds.vz.to_icechunk(session.store, group=fronts_storage_config.group_name)
    session.commit("seed store with an independent time encoding")

    new_time = pd.Timestamp("2025-05-11T00:00")
    new_ds = generate_fronts.convert_xml_to_dataset(str(cold_front_xml), new_time, FULL_DOMAIN_BB, distance_km=25.0)
    new_path = netcdf_dir / "FrontObjects_202505110000_full.nc"
    new_ds.to_netcdf(new_path, engine="netcdf4", mode="w")
    generate_fronts.write_netcdfs_to_icechunk_store(fronts_storage_config, [str(new_path)], append=True)

    times = generate_fronts.inspect_fronts_store_times(fronts_storage_config)

    assert times is not None
    assert list(times) == [pre_existing_time, new_time]


def test_write_netcdfs_to_icechunk_store_raises_on_empty_paths(fronts_storage_config):
    with pytest.raises(ValueError, match="netcdf_paths"):
        generate_fronts.write_netcdfs_to_icechunk_store(fronts_storage_config, [], append=False)


def test_main_raises_when_netcdf_outdir_does_not_match_virtual_chunk_local_path(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"""
front_conversion_config:
  xml_indir: "{tmp_path / "xml"}"
  netcdf_outdir: "{tmp_path / "netcdf_a"}"
  date_start: 2025-01-01T00:00:00
  date_end: 2025-12-31T23:59:00
  coordinates: [0.25, 80, 130, 369.75]
  distance: 1.0

icechunk_storage_config:
  store_path: "{tmp_path / "store"}"
  branch_name: "main"
  virtual_chunk_local_path: "{tmp_path / "netcdf_b"}"
""")
    monkeypatch.setattr("sys.argv", ["generate_fronts.py", "--config", str(config_path)])
    with pytest.raises(ValueError, match="virtual_chunk_local_path"):
        generate_fronts.main()


def test_main_end_to_end_converts_and_registers_new_files(tmp_path, monkeypatch):
    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    netcdf_dir = tmp_path / "netcdf"
    (xml_dir / "20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<Product>
  <Line pgenType="COLD_FRONT">
    <Point Lon="-100.0" Lat="40.0"/>
    <Point Lon="-99.0" Lat="40.0"/>
  </Line>
</Product>
"""
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"""
front_conversion_config:
  xml_indir: "{xml_dir}"
  netcdf_outdir: "{netcdf_dir}"
  date_start: 2025-01-01T00:00:00
  date_end: 2025-12-31T23:59:00
  coordinates: [0.25, 80, 130, 369.75]
  distance: 1.0

icechunk_storage_config:
  store_path: "{tmp_path / "store"}"
  branch_name: "main"
  virtual_chunk_local_path: "{netcdf_dir}/"
""")
    monkeypatch.setattr("sys.argv", ["generate_fronts.py", "--config", str(config_path)])
    generate_fronts.main()

    storage_config = utils.IcechunkStorageConfig(
        store_path=str(tmp_path / "store"), branch_name="main", virtual_chunk_local_path=f"{netcdf_dir}/"
    )
    times = generate_fronts.inspect_fronts_store_times(storage_config)
    assert times is not None
    assert list(times) == [pd.Timestamp("2025-05-11T00:00")]

    # Second run with no new files is a no-op (does not raise, store unchanged).
    generate_fronts.main()
    times_after_rerun = generate_fronts.inspect_fronts_store_times(storage_config)
    assert times_after_rerun is not None
    assert list(times_after_rerun) == [pd.Timestamp("2025-05-11T00:00")]


# --- Regenerating the 2006-2024 labels (fix/regenerate-fronts) ---------------------------------


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("pres_pmsl_2019031512f000.xml", pd.Timestamp("2019-03-15T12:00")),
        ("pres_pmsl_2006122021f000.xml", pd.Timestamp("2006-12-20T21:00")),
    ],
)
def test_parse_xml_valid_time_reads_archive_filenames(filename: str, expected: pd.Timestamp) -> None:
    """Andrew Justin's 2006-2022 archive names files pres_pmsl_YYYYMMDDHHf000.xml."""
    assert generate_fronts.parse_xml_valid_time(filename) == expected


def test_parse_xml_valid_time_skips_archive_forecasts() -> None:
    """Only the analysis (f000) is a label; forecast charts must not become training targets."""
    assert generate_fronts.parse_xml_valid_time("pres_pmsl_2019031512f006.xml") is None


def write_front_xml(path: pathlib.Path, points: list[tuple[float, float]]) -> pathlib.Path:
    """Writes one cold front through the given (lon, lat) points."""
    body = "\n".join(f'    <Point Lon="{lon}" Lat="{lat}"/>' for lon, lat in points)
    header = '<?xml version="1.0" encoding="utf-8"?>\n<Product>\n  <Line pgenType="COLD_FRONT">\n'
    path.write_text(f"{header}{body}\n  </Line>\n</Product>\n")
    return path


def front_pixels(path: pathlib.Path) -> set[tuple[float, float]]:
    """Converts one XML file and returns the (lat, lon) of every front pixel."""
    ds = generate_fronts.convert_xml_to_dataset(str(path), pd.Timestamp("2019-01-01"), FULL_DOMAIN_BB, distance_km=1.0)
    rows, cols = np.nonzero(ds["identifier"].values[0])
    lats, lons = ds["latitude"].values, ds["longitude"].values
    return {(round(float(lats[i]), 2), round(float(lons[j]), 2)) for i, j in zip(rows, cols, strict=True)}


def test_front_east_of_the_prime_meridian_lands_east_of_it(tmp_path: pathlib.Path) -> None:
    """The pre-2025 netCDFs lost almost every front at 0-10E. A front from 4E to 6E must fill 4E to 6E."""
    pixels = front_pixels(write_front_xml(tmp_path / "east.xml", [(4.0, 50.0), (6.0, 50.0)]))
    assert pixels == {(50.0, lon) for lon in np.arange(4.0, 6.01, 0.25)}


def test_points_go_to_the_nearest_grid_cell(tmp_path: pathlib.Path) -> None:
    """np.digitize put each point on the next grid line, shifting fronts about half a cell east and south."""
    pixels = front_pixels(write_front_xml(tmp_path / "near.xml", [(-100.0, 40.2), (-99.0, 40.2)]))
    assert pixels == {(40.25, lon) for lon in np.arange(260.0, 261.01, 0.25)}


def test_points_outside_the_domain_are_dropped(tmp_path: pathlib.Path) -> None:
    """np.digitize gave points north of 80N index 0, drawing them along the 80N row."""
    assert front_pixels(write_front_xml(tmp_path / "north.xml", [(-100.0, 85.0), (-99.0, 85.0)])) == set()
    assert front_pixels(write_front_xml(tmp_path / "west.xml", [(120.0, 40.0), (125.0, 40.0)])) == set()


def test_points_just_west_of_the_domain_snap_to_its_first_column(tmp_path: pathlib.Path) -> None:
    pixels = front_pixels(write_front_xml(tmp_path / "edge.xml", [(129.95, 40.0), (130.05, 40.0)]))
    assert pixels == {(40.0, 130.0)}


def write_config(tmp_path: pathlib.Path, xml_dir: pathlib.Path, netcdf_dir: pathlib.Path) -> pathlib.Path:
    """Writes a conversion config for 2025 whose store and netCDF folder live in ``tmp_path``."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"""
front_conversion_config:
  xml_indir: "{xml_dir}"
  netcdf_outdir: "{netcdf_dir}"
  date_start: 2025-01-01T00:00:00
  date_end: 2025-12-31T23:59:00
  coordinates: [0.25, 80, 130, 369.75]
  distance: 1.0

icechunk_storage_config:
  store_path: "{tmp_path / "store"}"
  branch_name: "main"
  virtual_chunk_local_path: "{netcdf_dir}/"
""")
    return config_path


def test_main_convert_only_writes_netcdfs_without_touching_the_store(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parallel per-year Slurm tasks must not commit to one local icechunk store at the same time."""
    xml_dir, netcdf_dir = tmp_path / "xml", tmp_path / "netcdf"
    xml_dir.mkdir()
    write_front_xml(xml_dir / "20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml", [(-100.0, 40.0), (-99.0, 40.0)])
    config_path = write_config(tmp_path, xml_dir, netcdf_dir)
    monkeypatch.setattr("sys.argv", ["generate_fronts.py", "--config", str(config_path), "--convert_only"])
    generate_fronts.main()
    assert (netcdf_dir / "FrontObjects_202505110000_full.nc").exists()
    assert not (tmp_path / "store").exists()


def test_main_registers_netcdfs_already_on_disk_without_reconverting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_dir, netcdf_dir = tmp_path / "xml", tmp_path / "netcdf"
    xml_dir.mkdir()
    write_front_xml(xml_dir / "20250511_0345_00_MPC_final-anal_OPC_SFC_ANAL.xml", [(-100.0, 40.0), (-99.0, 40.0)])
    config_path = write_config(tmp_path, xml_dir, netcdf_dir)
    monkeypatch.setattr("sys.argv", ["generate_fronts.py", "--config", str(config_path), "--convert_only"])
    generate_fronts.main()

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("an existing netCDF was converted again")

    monkeypatch.setattr(generate_fronts, "convert_xml_to_dataset", fail)
    monkeypatch.setattr("sys.argv", ["generate_fronts.py", "--config", str(config_path)])
    generate_fronts.main()
    storage_config = utils.IcechunkStorageConfig(
        store_path=str(tmp_path / "store"), branch_name="main", virtual_chunk_local_path=f"{netcdf_dir}/"
    )
    times = generate_fronts.inspect_fronts_store_times(storage_config)
    assert times is not None
    assert times is not None
    assert list(times) == [pd.Timestamp("2025-05-11T00:00")]


def test_main_year_and_xml_indir_override_the_config(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One config serves every Slurm array task; each task passes its own year and XML folder."""
    archive_dir, netcdf_dir = tmp_path / "archive", tmp_path / "netcdf"
    archive_dir.mkdir()
    write_front_xml(archive_dir / "pres_pmsl_2019031512f000.xml", [(4.0, 50.0), (6.0, 50.0)])
    write_front_xml(archive_dir / "pres_pmsl_2018031512f000.xml", [(4.0, 50.0), (6.0, 50.0)])
    config_path = write_config(tmp_path, tmp_path / "unused", netcdf_dir)
    argv = ["generate_fronts.py", "--config", str(config_path), "--convert_only"]
    monkeypatch.setattr("sys.argv", [*argv, "--xml_indir", str(archive_dir), "--year", "2019"])
    generate_fronts.main()
    assert sorted(p.name for p in netcdf_dir.iterdir()) == ["FrontObjects_201903151200_full.nc"]


def test_regenerate_config_writes_new_paths_main_accepts() -> None:
    """The regeneration must not touch the broken store, and main() requires the netCDF folder to match it."""
    path = pathlib.Path(__file__).parents[2] / "configs" / "regenerate_fronts.yaml"
    front_config = utils.open_config_yaml_as_dataclass(
        str(path),
        generate_fronts.FrontConversionConfig,
        config_key="front_conversion_config",
        type_hooks=utils.YAML_TYPE_HOOKS,
    )
    store_config = utils.open_config_yaml_as_dataclass(
        str(path), utils.IcechunkStorageConfig, config_key="icechunk_storage_config"
    )
    assert store_config.virtual_chunk_local_path is not None
    assert pathlib.Path(front_config.netcdf_outdir) == pathlib.Path(store_config.virtual_chunk_local_path)
    assert "restructured_front_data" not in store_config.store_path + front_config.netcdf_outdir
    assert front_config.date_start <= datetime.datetime(2006, 12, 20, 12)
    assert front_config.date_end >= datetime.datetime(2025, 12, 31, 18)
    assert front_config.coordinates == FULL_DOMAIN_BB
