import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import robo43
from robo43.polarimetry import (
    SequenceFail,
    SourceFlag,
    read_sequence_product,
    write_sequence_product,
)

META = {
    "INSTRUME": "Cam1", "NIGHT": "20260628", "OBJECT": "HD 110984", "FILTER": "F1",
    "CHANNEL": None, "RETARDER": "half", "NPOS": 16, "POSITIONS": tuple(range(16)),
    "BEAMDX": np.float64(61.8), "BEAMDY": 60.6, "BEAMSCAT": 0.2, "NPAIRS": 2,
    "THETA0": np.nan, "POLSIGN": 1, "KMIN": 0.98, "KMAX": 1.02,
}


def test_round_trip(tmp_path):
    sources = [
        {"id": 1, "x_lower": 10.0, "y_lower": 11.0, "q": 0.03, "u": -0.02, "n_pos": 16,
         "flags": int(SourceFlag.EDGE)},
        {"id": 2, "x_lower": 20.0, "y_lower": 21.0, "q": 0.01, "extra": 5},
    ]
    apertures = Table({"id": [1, 1], "aper_px": [3.0, 4.0], "q": [0.03, 0.031]})
    frames = {"position": [0, 1], "psi": [0.0, 22.5], "dx": [0.0, 0.4], "dy": [0.0, -0.3],
              "raw_name": ["a.fits", "b.fits"], "product_path": ["/p/a_proc.fits", None]}
    path = write_sequence_product(
        tmp_path / "x_pol.fits", meta=META, sources=sources, apertures=apertures, frames=frames
    )
    product = read_sequence_product(path)
    meta = product.meta
    assert meta["OBJECT"] == "HD 110984" and meta["POSLIST"].startswith("0,1,2")
    assert (meta["PIPENAME"], meta["PIPEMODE"]) == ("robo43", "polarimetry")
    assert meta["PIPEVER"] == robo43.pipeline_version()
    assert meta["STATUS"] == "OK" and meta["FAILFLAG"] == 0
    assert "CHANNEL" not in meta and "THETA0" not in meta
    src = product.sources
    assert list(src["id"]) == [1, 2] and src["extra"][1] == 5
    assert src["flux_e"].unit.to_string() == "ct"
    assert src["q"][0] == 0.03 and np.isnan(src["ra"][0]) and np.isnan(src["u"][1])
    assert src["x_lower"].unit.to_string() == "pix" and src["theta"].unit.to_string() == "deg"
    assert src["flags"][0] == SourceFlag.EDGE
    assert list(product.apertures["aper_px"]) == [3.0, 4.0]
    assert list(product.frames["raw_name"]) == ["a.fits", "b.fits"]
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        write_sequence_product(path, meta=META, sources=[], apertures=[], frames=[])


def test_empty_failed_product(tmp_path):
    path = write_sequence_product(
        tmp_path / "f_pol.fits",
        meta={**META, "FAILFLAG": SequenceFail.NO_OFFSET | SequenceFail.TOO_FEW_PAIRS},
        sources=None, apertures=None, frames=None,
    )
    product = read_sequence_product(path)
    assert product.meta["FAILFLAG"] == 3 << 24 and product.meta["STATUS"] == "FAILED"
    assert len(product.sources) == 0 and "sigma_photon" in product.sources.colnames
    assert len(product.positions) == 0 and "in_k" in product.positions.colnames
    with pytest.raises(ValueError, match="id"):
        write_sequence_product(
            tmp_path / "g.fits", meta=META, sources=[{"q": 1.0}], apertures=[], frames=[]
        )


def _tunits(path, name):
    """The literal ``TUNITn`` strings of one table, by column name."""
    with fits.open(path) as hdul:
        hdu = hdul[name]
        return {
            column: hdu.header.get(f"TUNIT{index}")
            for index, column in enumerate(hdu.columns.names, start=1)
        }


def test_electron_fluxes_are_written_as_ct(tmp_path):
    path = write_sequence_product(
        tmp_path / "u_pol.fits", meta={**META, "FLUXUNIT": "electron"},
        sources=None, apertures=None, frames=None,
    )
    for name in ("POLSRC", "POLAPER"):
        units = _tunits(path, name)
        assert units["flux_e"] == units["flux_o"] == "ct", name
    units = _tunits(path, "POLPOS")
    assert {units[c] for c in ("flux_e", "err_e", "flux_o", "err_o")} == {"ct"}
    assert units["sky_e"] == units["sky_o"] == "ct/pix"


def test_failed_and_successful_products_share_the_source_schema(tmp_path):
    row = {
        "id": 1, "q": 0.01, "flux_e": 1.0, "x_lower": 1.0, "r_centre": 12.5, "target": True,
    }
    good = write_sequence_product(
        tmp_path / "g_pol.fits", meta=META, sources=[row], apertures=[], frames=[]
    )
    failed = write_sequence_product(
        tmp_path / "f_pol.fits", meta={**META, "FAILFLAG": SequenceFail.NO_OFFSET},
        sources=None, apertures=None, frames=None,
    )
    schemas = []
    for path in (good, failed):
        table = read_sequence_product(path).sources
        schemas.append(
            [(c.name, c.dtype.kind, c.dtype.itemsize, c.unit) for c in table.columns.values()]
        )
    assert schemas[0] == schemas[1]
    assert [s[0] for s in schemas[1][-2:]] == ["r_centre", "target"]
    sources = read_sequence_product(good).sources
    assert sources["r_centre"][0] == 12.5 and bool(sources["target"][0])
