"""The photometric catalogue: the ``CATALOG`` HDU of a reduced product.

Every reduced frame is written as one multi-extension FITS file whose
``CATALOG`` extension holds the source table plus a header full of the
numbers that describe how it was produced (zero point, seeing, sky level,
and so on).  That header is consumed directly by the database ingester
instead of being recomputed, so :class:`CatalogMetrics` must round-trip
through a FITS header exactly: ``CatalogMetrics.from_header(m.to_header())
== m`` for any instance, including one where most fields are ``None``.

The ``CATALOG`` extension keeps the pipeline's own column names (vector
``*_APER`` columns; relphot, forced photometry and the Gaia calibration read
them).  The delivered per-frame catalogue ``<raw stem>_cat.fits``
(docs/CONTRACT_lnapgdb.md §5) is derived from the same table by
:func:`build_catalog_file`.
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits
from astropy.table import Table

from robo43.exceptions import ProductError
from robo43.io.fits_io import write_fits

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "CATALOG_COLUMNS",
    "CatalogMetrics",
    "aperture_cards",
    "build_catalog_file",
    "build_catalog_hdu",
    "catalog_file_path",
    "clear_photometry_cards",
    "contract_catalog_hdu",
    "extract_catalog",
    "flux_unit_from_bunit",
    "photometry_cards",
    "read_catalog",
    "write_ldac",
]

def flux_tunit(flux_unit: str) -> str:
    """FITS ``TUNITn`` for flux columns: ``ct`` for electrons (FITS has no electron
    unit; ``FLUXUNIT`` = ``electron`` says what was counted), ``adu`` for ADU."""
    return "ct" if flux_unit == "electron" else flux_unit


#: CATALOG columns in flux units (their TUNIT follows the frame's ``BUNIT``).
_FLUX_COLUMNS = frozenset(
    {
        "FLUX_AUTO", "FLUXERR_AUTO", "FLUX_APER", "FLUXERR_APER",
        "BACKGROUND", "FLUX_MAX", "FLUX", "FLUX_ERR", "FLUX_PSF", "FLUXERR_PSF",
    }
)

#: column name -> (fits element format code, TUNIT). The four *_APER columns
#: are vectors; the actual TFORM/TDIM is derived by ``table_to_hdu`` from the
#: array's real width, this entry only documents the element type/unit.
CATALOG_COLUMNS: dict[str, tuple[str, str]] = {
    "NUMBER": ("J", ""),
    "X_IMAGE": ("D", "pix"),
    "Y_IMAGE": ("D", "pix"),
    "ERRX_IMAGE": ("E", "pix"),
    "ERRY_IMAGE": ("E", "pix"),
    "RA_ERR_arcsec": ("E", "arcsec"),
    "DEC_ERR_arcsec": ("E", "arcsec"),
    "KRON_RADIUS": ("E", ""),
    "ISOAREA_IMAGE": ("E", "pix**2"),
    "ERRX2_IMAGE": ("E", "pix**2"),
    "ERRY2_IMAGE": ("E", "pix**2"),
    "ALPHA_J2000": ("D", "deg"),
    "DELTA_J2000": ("D", "deg"),
    "ERRA_WORLD": ("E", "deg"),
    "ERRB_WORLD": ("E", "deg"),
    "FLUX_AUTO": ("E", "count"),
    "FLUXERR_AUTO": ("E", "count"),
    "MAG_AUTO": ("E", "mag"),
    "MAGERR_AUTO": ("E", "mag"),
    "FLUX_APER": ("E", "count"),
    "FLUXERR_APER": ("E", "count"),
    "MAG_APER": ("E", "mag"),
    "MAGERR_APER": ("E", "mag"),
    "MAG_CALIB": ("E", "mag"),
    "MAGERR_CALIB": ("E", "mag"),
    # Gaia-referenced absolute calibration (robo43.photometry.gaia_zp,
    # optional, off by default): MAG_CALIB/MAGERR_CALIB above are the
    # AUTO-flavoured calibrated magnitude; these two are their _APER
    # (vector, one value per aperture) counterparts. REFMAG/REFMAGERR are
    # the matched Gaia reference magnitude and its uncertainty, in the
    # frame's own filter -- populated for any cross-matched source, whether
    # or not that source also fed the zero-point fit itself.
    "MAG_APER_CAL": ("E", "mag"),
    "MAGERR_APER_CAL": ("E", "mag"),
    # Total zero point applied per source (MAG_*_CAL = ZPSRC - 2.5 log10(FLUX_*))
    # and the Gaia BP-RP the colour term used (NaN: none, term 0).
    "ZPSRC": ("E", "mag"),
    "ZPSRC_PSF": ("E", "mag"),
    "BP_RP_ZP": ("E", "mag"),
    "REFMAG": ("E", "mag"),
    "REFMAGERR": ("E", "mag"),
    # PSF photometry at the detected positions (robo43.photometry.psf_stage);
    # MAG_PSF_CAL/MAGERR_PSF_CAL are calibrated with ZPPSF.
    "FLUX_PSF": ("E", "count"),
    "FLUXERR_PSF": ("E", "count"),
    "MAG_PSF": ("E", "mag"),
    "MAGERR_PSF": ("E", "mag"),
    "FLAGS_PSF": ("J", ""),
    "CHI2_CORE": ("E", ""),
    "CHI2_STAMP": ("E", ""),
    "NSRC_FIT": ("I", ""),
    "SKY_FIT": ("E", "count/pix"),
    "SPREAD_PSF": ("E", "mag"),
    "MAG_PSF_CAL": ("E", "mag"),
    "MAGERR_PSF_CAL": ("E", "mag"),
    "BACKGROUND": ("E", "count"),
    "FLUX_MAX": ("E", "count"),
    "FLUX_RADIUS": ("E", "pix"),
    "FWHM_IMAGE": ("E", "pix"),
    "FWHM_WORLD": ("E", "deg"),
    "A_IMAGE": ("E", "pix"),
    "B_IMAGE": ("E", "pix"),
    "THETA_IMAGE": ("E", "deg"),
    "ELONGATION": ("E", ""),
    "ELLIPTICITY": ("E", ""),
    "FLAGS": ("J", ""),
    "IMAFLAGS_ISO": ("J", ""),
    "NIMAFLAGS_ISO": ("J", ""),
    "CLASS_STAR": ("E", ""),
    "SPREAD_MODEL": ("E", ""),
    "SNR": ("E", ""),
    "QUALITY_MASK": ("J", ""),
    "GAIA_SOURCE_ID": ("K", ""),
    "GAIA_SEP_ARCSEC": ("E", "arcsec"),
    # Convenience aliases of the canonical SExtractor-style columns above,
    # requested by name; each is an exact copy of its canonical column (or,
    # for FWHM, that column converted to arcsec), not an independent
    # measurement.
    "RA": ("D", "deg"),  # alias of ALPHA_J2000
    "DEC": ("D", "deg"),  # alias of DELTA_J2000
    "FWHM": ("E", "arcsec"),  # FWHM_IMAGE converted to arcsec
    "FLUX": ("E", "count"),  # alias of FLUX_AUTO
    "FLUX_ERR": ("E", "count"),  # alias of FLUXERR_AUTO
    "MAG": ("E", "mag"),  # alias of MAG_AUTO
    "MAG_ERR": ("E", "mag"),  # alias of MAGERR_AUTO
}


@dataclass(slots=True)
class CatalogMetrics:
    """Everything that goes into the ``CATALOG`` HDU header.

    Every field defaults to ``None``; ``None`` means "omit this card", it is
    never written as a sentinel value.
    """

    cat_soft: str | None = None
    cat_softv: str | None = None
    cat_cfg: str | None = None
    cat_date: str | None = None
    pipe_ver: str | None = None
    pipe_git: str | None = None
    det_thrsh: float | None = None
    det_minar: int | None = None
    det_filt: str | None = None
    debl_nth: int | None = None
    debl_minc: float | None = None
    back_size: int | None = None
    back_filt: int | None = None
    weight_tp: str | None = None
    n_sources: int | None = None
    n_stars: int | None = None
    n_clean: int | None = None
    n_reject: int | None = None
    n_satur: int | None = None
    n_badpix: int | None = None
    zp: float | None = None
    zp_err: float | None = None
    zp_nstar: int | None = None
    zp_rms: float | None = None
    zp_cat: str | None = None
    zp_band: str | None = None
    magsys: str | None = None
    extinct: float | None = None
    airmass: float | None = None
    photomet: bool | None = None
    aper_rad: tuple[float, ...] | None = None
    aper_unit: str | None = None
    fwhm_pix: float | None = None
    fwhm_arc: float | None = None
    ellip: float | None = None
    theta: float | None = None
    sky_lev: float | None = None
    sky_rms: float | None = None
    sky_unit: str | None = None
    lim_mag3: float | None = None
    lim_mag5: float | None = None
    snr_lim: float | None = None
    gain: float | None = None
    rdnoise: float | None = None
    sat_level: float | None = None
    pix_scale: float | None = None
    exptime: float | None = None
    filter: str | None = None
    ast_solvr: str | None = None
    ast_rms1: float | None = None
    ast_rms2: float | None = None
    ast_nref: int | None = None
    ast_epoch: float | None = None
    radesys: str | None = None
    wcssolvd: bool | None = None
    texptime: float | None = None
    ncombine: int | None = None
    zp_meth: str | None = None
    zp_nxp: int | None = None
    zp_colb: float | None = None
    zp_colc0: float | None = None
    #: Aperture DIAMETER (arcsec) of the zero-point fit, or "AUTO".
    zp_aper: float | str | None = None
    psf_soft: str | None = None
    psf_softv: str | None = None
    psf_nstar: int | None = None
    psf_fwhm: float | None = None
    psf_chi2: float | None = None
    psf_hs: int | None = None
    zp_psf: float | None = None
    zp_psf_err: float | None = None
    zp_psf_n: int | None = None
    #: Zero point of the instrumental ``MAG_*`` columns (``photometry.instrumental_zp``).
    zp_inst: float | None = None
    zp_colnm: str | None = None
    zp_surfo: int | None = None
    #: Spatial-surface coefficients of ZP and ZPPSF (cards ``ZPSFnn``/``ZPPSnn``).
    zp_surf: tuple[float, ...] | None = None
    zp_psf_colb: float | None = None
    zp_psf_colc0: float | None = None
    zp_psf_surf: tuple[float, ...] | None = None
    #: Aperture correction of apertures 1.. and its errors (cards ``APCORn``/``APCOREn``),
    #: see :mod:`robo43.photometry.apcor`.
    apcor: tuple[float, ...] | None = None
    apcor_err: tuple[float, ...] | None = None
    apcor_n: int | None = None
    apcor_meth: str | None = None

    def to_header(self) -> fits.Header:
        header = fits.Header()
        for field, (keyword, comment) in _FIELD_KEYWORDS.items():
            value = getattr(self, field)
            if value is None:
                continue
            if field == "aper_rad":
                header[keyword] = (_format_aper_rad(value), comment)
            else:
                header[keyword] = (value, comment)
        for field in _SERIES_FIELDS:
            for keyword, value, comment in _series_cards(field, getattr(self, field)):
                header[keyword] = (value, comment)
        return header

    @classmethod
    def from_header(cls, header: fits.Header) -> CatalogMetrics:
        kwargs: dict[str, Any] = {}
        for field, (keyword, _comment) in _FIELD_KEYWORDS.items():
            if keyword not in header:
                continue
            value = header[keyword]
            if field == "aper_rad":
                kwargs[field] = tuple(float(x) for x in str(value).split(","))
            elif field in ("photomet", "wcssolvd"):
                kwargs[field] = bool(value)
            else:
                kwargs[field] = value
        for field, (keyword, _comment, first) in _SERIES_FIELDS.items():
            values: list[float] = []
            while keyword.format(first + len(values)) in header:
                values.append(float(header[keyword.format(first + len(values))]))
            if values:
                kwargs[field] = tuple(values)
        return cls(**kwargs)


#: field name -> (FITS keyword, card comment). Single source of truth for
#: both ``CatalogMetrics.to_header`` and ``CatalogMetrics.from_header``.
_FIELD_KEYWORDS: dict[str, tuple[str, str]] = {
    "cat_soft": ("CATSOFT", "source-detection software"),
    "cat_softv": ("CATSOFTV", "software version"),
    "cat_cfg": ("CATCFG", "detection config identifier"),
    "cat_date": ("CATDATE", "UTC of cataloguing"),
    "pipe_ver": ("PIPEVER", "pipeline version"),
    "pipe_git": ("PIPEGIT", "pipeline git SHA"),
    "det_thrsh": ("DETTHRSH", "detection threshold, sigma"),
    "det_minar": ("DETMINAR", "detection min area, px"),
    "det_filt": ("DETFILT", "detection convolution filter"),
    "debl_nth": ("DEBLNTH", "deblend n thresholds"),
    "debl_minc": ("DEBLMINC", "deblend min contrast"),
    "back_size": ("BACKSIZE", "background mesh size, px"),
    "back_filt": ("BACKFILT", "background filter size"),
    "weight_tp": ("WEIGHTTP", "weight map type"),
    "n_sources": ("NSOURCES", "total sources detected"),
    "n_stars": ("NSTARS", "sources classed as stars"),
    "n_clean": ("NCLEAN", "sources passing all cuts"),
    "n_reject": ("NREJECT", "sources rejected by QC"),
    "n_satur": ("NSATUR", "saturated sources"),
    "n_badpix": ("NBADPIX", "sources touching bad pixels"),
    "zp": ("ZP", "photometric zero point, mag"),
    "zp_err": ("ZPERR", "zero point uncertainty, mag"),
    "zp_nstar": ("ZPNSTAR", "stars used for zero point"),
    "zp_rms": ("ZPRMS", "zero point fit RMS, mag"),
    "zp_cat": ("ZPCAT", "reference catalogue"),
    "zp_band": ("ZPBAND", "reference photometric band"),
    "magsys": ("MAGSYS", "magnitude system"),
    "extinct": ("EXTINCT", "atmospheric extinction, mag"),
    "airmass": ("AIRMASS", "airmass"),
    "photomet": ("PHOTOMET", "photometric conditions"),
    "aper_rad": ("APERRAD", "aperture radii used"),
    "aper_unit": ("APERUNIT", "aperture radius unit"),
    "fwhm_pix": ("FWHMPIX", "median FWHM, px"),
    "fwhm_arc": ("FWHMARC", "median FWHM, arcsec"),
    "ellip": ("ELLIP", "median ellipticity"),
    "theta": ("THETA", "median position angle, deg"),
    "sky_lev": ("SKYLEV", "sky background level"),
    "sky_rms": ("SKYRMS", "sky background RMS"),
    "sky_unit": ("SKYUNIT", "sky level/RMS unit"),
    "lim_mag3": ("LIMMAG3", "3-sigma limiting mag"),
    "lim_mag5": ("LIMMAG5", "5-sigma limiting mag"),
    "snr_lim": ("SNRLIM", "SNR threshold used for limits"),
    "gain": ("GAIN", "detector gain, e-/ADU"),
    "rdnoise": ("RDNOISE", "read noise, e-"),
    "sat_level": ("SATLEVEL", "saturation level, data units"),
    "pix_scale": ("PIXSCALE", "pixel scale, arcsec/px"),
    "exptime": ("EXPTIME", "exposure time, s"),
    "filter": ("FILTER", "filter name"),
    "ast_solvr": ("ASTSOLVR", "astrometric solver used"),
    "ast_rms1": ("ASTRMS1", "astrometric RMS axis 1, arcsec"),
    "ast_rms2": ("ASTRMS2", "astrometric RMS axis 2, arcsec"),
    "ast_nref": ("ASTNREF", "astrometric reference stars"),
    "ast_epoch": ("ASTEPOCH", "astrometric solution epoch"),
    "radesys": ("RADESYS", "WCS reference frame"),
    "wcssolvd": ("WCSSOLVD", "astrometric solution present"),
    "texptime": ("TEXPTIME", "total exposure time, s"),
    "ncombine": ("NCOMBINE", "frames combined"),
    "zp_meth": ("ZPMETH", "gaia_xp, gaia_phot, mixed or none"),
    "zp_nxp": ("ZPNXP", "ZP stars with a Gaia XP magnitude"),
    "zp_colb": ("ZPCOLB", "ZP Gaia BP-RP colour-term slope"),
    "zp_colc0": ("ZPCOLC0", "ZP colour-term pivot, Gaia BP-RP, mag"),
    "zp_aper": ("ZPAPER", "ZP aperture diameter, arcsec, or AUTO"),
    "psf_soft": ("PSFSOFT", "PSFEx model + robo43 stamp fit"),
    "psf_softv": ("PSFSOFTV", "PSFEx version"),
    "psf_nstar": ("PSFNSTAR", "stars accepted in the PSF model"),
    "psf_fwhm": ("PSFFWHM", "[px] PSF model FWHM"),
    "psf_chi2": ("PSFCHI2", "PSFEx reduced chi2"),
    "psf_hs": ("PSFHS", "[px] PSF fit stamp half-size"),
    "zp_psf": ("ZPPSF", "zero point of MAG_PSF, mag"),
    "zp_psf_err": ("ZPPSFERR", "ZPPSF uncertainty, mag"),
    "zp_psf_n": ("ZPPSFN", "stars used for ZPPSF"),
    "zp_inst": ("ZPINST", "zero point of the instrumental MAG_*, mag"),
    "zp_colnm": ("ZPCOLNM", "colour of the ZP colour term (Gaia)"),
    "zp_surfo": ("ZPSURFO", "ZP spatial surface order (0=none)"),
    "zp_psf_colb": ("ZPPCOLB", "ZPPSF Gaia BP-RP colour-term slope"),
    "zp_psf_colc0": ("ZPPCOLC0", "ZPPSF colour-term pivot, Gaia BP-RP, mag"),
    "apcor_n": ("APCORN", "stars in the aperture correction"),
    "apcor_meth": ("APCORMT", "empirical, psf_cog or none"),
}

#: tuple field -> (keyword format, comment format, number of the first card): one card per
#: element.  Surface coefficients are numbered from 00, apertures from 1 (as ``APERDn``).
_SERIES_FIELDS: dict[str, tuple[str, str, int]] = {
    "zp_surf": ("ZPSF{:02d}", "ZP spatial surface coefficient {}", 0),
    "zp_psf_surf": ("ZPPS{:02d}", "ZPPSF spatial surface coefficient {}", 0),
    "apcor": ("APCOR{}", "aperture {} correction, mag", 1),
    "apcor_err": ("APCORE{}", "APCOR{} standard error, mag", 1),
}


def _series_cards(
    field: str, values: Sequence[float] | None
) -> list[tuple[str, float, str]]:
    keyword, comment, first = _SERIES_FIELDS[field]
    return [
        (keyword.format(i), float(v), comment.format(i))
        for i, v in enumerate(values or (), start=first)
    ]


def _format_aper_rad(radii: Sequence[float]) -> str:
    return ",".join(str(float(r)) for r in radii)


def build_catalog_hdu(
    table: Table,
    metrics: CatalogMetrics,
    *,
    aperture_radii: Sequence[float] | None = None,
    flux_unit: str | None = None,
) -> fits.BinTableHDU:
    """Assemble the ``CATALOG`` HDU from a source table and its metrics.

    ``flux_unit`` (``electron`` or ``adu``) sets ``FLUXUNIT`` and the flux
    columns' ``TUNITn``.
    """
    for name in table.colnames:
        if name not in CATALOG_COLUMNS:
            msg = f"unknown catalog column: {name!r}"
            raise ProductError(msg)

    if metrics.zp is None and (
        "MAG_CALIB" in table.colnames or "MAGERR_CALIB" in table.colnames
    ):
        msg = "MAG_CALIB/MAGERR_CALIB present without a zero point (metrics.zp is None)"
        raise ProductError(msg)

    hdu = fits.table_to_hdu(table)
    hdu.name = "CATALOG"

    for index, name in enumerate(table.colnames, start=1):
        unit = CATALOG_COLUMNS[name][1]
        if flux_unit is not None and name in _FLUX_COLUMNS:
            unit = flux_tunit(flux_unit)
        elif flux_unit is not None and name == "SKY_FIT":
            unit = f"{flux_tunit(flux_unit)}/pix"
        hdu.header[f"TUNIT{index}"] = unit
    if flux_unit is not None:
        hdu.header["FLUXUNIT"] = (flux_unit, "unit of the flux columns (total per exposure)")

    for card in metrics.to_header().cards:
        hdu.header[card.keyword] = (card.value, card.comment)

    if metrics.zp is None:
        hdu.header["MAGSYS"] = ("INSTRUMENTAL", "magnitude system")

    if aperture_radii is not None:
        hdu.header["APERRAD"] = (_format_aper_rad(aperture_radii), "aperture radii used")
        n_aper = len(aperture_radii)
        for name in ("FLUX_APER", "FLUXERR_APER", "MAG_APER", "MAGERR_APER"):
            if name in table.colnames:
                width = table[name].shape[-1] if table[name].ndim > 1 else 1
                if width != n_aper:
                    msg = (
                        f"{name} has {width} apertures, "
                        f"but aperture_radii has {n_aper}"
                    )
                    raise ProductError(msg)

    return hdu


def flux_unit_from_bunit(bunit: object) -> str:
    """``adu`` for a product left in ADU (no gain), otherwise ``electron``."""
    text = str(bunit or "").strip().lower()
    return "adu" if text in {"adu", "count", "counts"} else "electron"


def aperture_cards(diameters: Sequence[float], scale: float) -> list[tuple[str, Any, str]]:
    """``APERDn`` (diameters, arcsec) and ``APERRn`` (radii, px at ``scale`` arcsec/px)."""
    cards: list[tuple[str, Any, str]] = [
        (f"APERD{i}", float(d), f"aperture {i} diameter, arcsec")
        for i, d in enumerate(diameters, start=1)
    ]
    cards += [
        (f"APERR{i}", float(d) / 2.0 / scale, f"aperture {i} radius, px")
        for i, d in enumerate(diameters, start=1)
    ]
    return cards


#: CatalogMetrics fields of the contract's §4.3 card block, in header order.
_CONTRACT_FIELDS: tuple[str, ...] = (
    "n_sources", "n_satur", "fwhm_pix", "fwhm_arc", "sky_lev", "sky_rms", "pix_scale",
    "airmass", "det_thrsh", "cat_soft", "cat_softv",
    "zp_meth", "zp_nxp", "zp", "zp_err", "zp_rms", "zp_nstar", "zp_cat", "zp_band",
    "zp_colb", "zp_colc0", "zp_aper", "photomet", "magsys", "lim_mag5",
    "psf_soft", "psf_softv", "psf_nstar", "psf_fwhm", "psf_chi2", "psf_hs",
    "zp_psf", "zp_psf_err", "zp_psf_n",
    "zp_inst", "zp_colnm", "zp_surfo", "zp_surf", "zp_psf_colb", "zp_psf_colc0", "zp_psf_surf",
    "apcor", "apcor_err", "apcor_n", "apcor_meth",
)

#: Cards a rerun must drop from a SCI header before writing the new ones.
#: ``AIRMASS`` and ``PIXSCALE`` may come from the raw header and are only overwritten.
_STALE_CARD_RE = re.compile(
    r"^(ZPABS\w*|ZPT\d\d|ZPSF\d\d|ZPPS\d\d|ZPSURFO|SPZPRNG|SPZPRES|APER[DR]\d+|APCORE?\d+)$"
)


def clear_photometry_cards(header: fits.Header) -> None:
    """Remove the photometry/calibration cards of an earlier run from ``header``."""
    keys = {
        _FIELD_KEYWORDS[f][0]
        for f in _CONTRACT_FIELDS
        if f not in ("airmass", "pix_scale") and f not in _SERIES_FIELDS
    }
    for key in [k for k in header if k in keys or _STALE_CARD_RE.match(k)]:
        del header[key]


def photometry_cards(
    metrics: CatalogMetrics, *, diameters: Sequence[float], scale: float
) -> list[tuple[str, Any, str]]:
    """The contract's §4.3 cards (SCI header and catalogue primary header).

    ``None`` and non-finite values are omitted.
    """
    cards: list[tuple[str, Any, str]] = []
    for name in _CONTRACT_FIELDS:
        value = getattr(metrics, name)
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            continue
        if name in _SERIES_FIELDS:
            cards += _series_cards(name, value)
            continue
        keyword, comment = _FIELD_KEYWORDS[name]
        cards.append((keyword, value, comment))
    return cards + aperture_cards(diameters, scale)


#: Identity and provenance cards mirrored from the product onto the catalogue file.
_IDENTITY_CARDS: tuple[str, ...] = (
    "RAWFILE", "RAWPATH", "PROCSTAT", "FAILFLAG",
    "PIPENAME", "PIPEMODE", "PIPEVER", "PIPEGIT", "PIPETAG", "PIPECFG", "PIPEDATE",
    "INSTPROF", "INSTPVER", "INSTPSHA",
    "BIASUUID", "DARKUUID", "FLATUUID", "MASKUUID",
    "BIASSHA", "DARKSHA", "FLATSHA", "MASKSHA",
    "BIASFIL", "DARKFIL", "FLATFIL", "MASKFIL", "CALSUB",
    "MEDRAW", "MEDBIAS", "MEDDARK", "MEDFLAT", "GAINVAL", "GAINSRC", "GAINRN",
    "OSCANLVL", "TRIMREG", "DARKMETH", "CRNPIX", "CRFRAC", "CALFBACK", "NBADCOL",
)

_CONTEXT_CARDS: tuple[str, ...] = (
    "DATE-OBS", "EXPTIME", "AIRMASS", "FILTER", "OBJECT", "TELESCOP", "INSTRUME",
)

_WCS_CARD_RE = re.compile(
    r"^(CTYPE\d|CUNIT\d|CRVAL\d|CRPIX\d|CDELT\d|CROTA\d|CD\d_\d|PC\d_\d|PV\d_\d+"
    r"|LONPOLE|LATPOLE|RADESYS|EQUINOX|MJD-OBS|WCSSRC|(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+))$"
)


def _copy_card(source: fits.Header, target: fits.Header, key: str) -> None:
    if key in source:
        target[key] = (source[key], source.comments[key])


def _column(table: Table, name: str, index: int | None = None) -> np.ndarray:
    """``table[name]`` (column ``index`` of a vector column), all-NaN when absent."""
    if name not in table.colnames:
        return np.full(len(table), np.nan)
    values = np.asarray(table[name])
    return values if index is None else values[:, index]


def contract_catalog_hdu(
    table: Table, *, n_aper: int, flux_unit: str, calibrated: bool
) -> fits.BinTableHDU:
    """The ``CATALOG`` table of ``<stem>_cat.fits`` (docs/CONTRACT_lnapgdb.md §5).

    ``table`` is the pipeline's own catalogue; vector aperture columns are
    flattened to ``*_1 .. *_n``.  Calibrated columns are NaN unless the frame
    was calibrated, and ``REFMAG``/``REFMAGERR`` likewise (no reference used).
    A table without PSF columns (``photometry.psf = false``) gets NaN ones with
    ``FLAGS_PSF`` = 32 and ``NSRC_FIT`` = 0, so the schema is fixed.
    """
    flux_unit = flux_tunit(flux_unit)
    columns: list[fits.Column] = []

    def add(name: str, fmt: str, unit: str, values: np.ndarray) -> None:
        columns.append(fits.Column(name=name, format=fmt, unit=unit or None, array=values))

    def copy(name: str, fmt: str, unit: str, source: str | None = None) -> None:
        add(name, fmt, unit, _column(table, source or name))

    def apertures(name: str, unit: str) -> None:
        for i in range(n_aper):
            add(f"{name}_{i + 1}", "E", unit, _column(table, name, i))

    add("NUMBER", "J", "", np.asarray(table["NUMBER"]))
    copy("X_IMAGE", "D", "pix")
    copy("Y_IMAGE", "D", "pix")
    copy("ERRX_IMAGE", "E", "pix")
    copy("ERRY_IMAGE", "E", "pix")
    copy("RA_deg", "D", "deg", "ALPHA_J2000")
    copy("DEC_deg", "D", "deg", "DELTA_J2000")
    copy("RA_ERR_arcsec", "E", "arcsec")
    copy("DEC_ERR_arcsec", "E", "arcsec")
    copy("FLUX_AUTO", "E", flux_unit)
    copy("FLUXERR_AUTO", "E", flux_unit)
    copy("MAG_AUTO", "E", "mag")
    copy("MAGERR_AUTO", "E", "mag")
    apertures("FLUX_APER", flux_unit)
    apertures("FLUXERR_APER", flux_unit)
    apertures("MAG_APER", "mag")
    apertures("MAGERR_APER", "mag")
    copy("FLUX_PSF", "E", flux_unit)
    copy("FLUXERR_PSF", "E", flux_unit)
    copy("MAG_PSF", "E", "mag")
    copy("MAGERR_PSF", "E", "mag")

    def integers(name: str, fmt: str, absent: int) -> None:
        values = table[name] if name in table.colnames else np.full(len(table), absent)
        add(name, fmt, "", np.asarray(values))

    integers("FLAGS_PSF", "J", 32)
    copy("CHI2_CORE", "E", "")
    copy("CHI2_STAMP", "E", "")
    integers("NSRC_FIT", "I", 0)
    copy("SKY_FIT", "E", f"{flux_unit}/pix")
    copy("SPREAD_PSF", "E", "mag")
    copy("BACKGROUND", "E", flux_unit)
    copy("FLUX_MAX", "E", flux_unit)
    copy("FWHM_IMAGE", "E", "pix")
    copy("FWHM", "E", "arcsec")
    copy("A_IMAGE", "E", "pix")
    copy("B_IMAGE", "E", "pix")
    copy("THETA_IMAGE", "E", "deg")
    copy("ELONGATION", "E", "")
    copy("ELLIPTICITY", "E", "")
    copy("FLUX_RADIUS", "E", "pix")
    copy("KRON_RADIUS", "E", "")
    copy("ISOAREA_IMAGE", "E", "pix**2")
    copy("SNR", "E", "")
    add("FLAGS", "J", "", np.asarray(table["FLAGS"]))
    add("IMAFLAGS_ISO", "J", "", np.asarray(table["IMAFLAGS_ISO"]))
    add("NIMAFLAGS_ISO", "J", "", np.asarray(table["NIMAFLAGS_ISO"]))
    copy("MAG_AUTO_CAL", "E", "mag", "MAG_CALIB")
    copy("MAGERR_AUTO_CAL", "E", "mag", "MAGERR_CALIB")
    apertures_cal = "MAG_APER_CAL" in table.colnames
    for prefix in ("MAG_APER_CAL", "MAGERR_APER_CAL"):
        for i in range(n_aper):
            values = _column(table, prefix, i) if apertures_cal else np.full(len(table), np.nan)
            add(f"{prefix}_{i + 1}", "E", "mag", values)
    copy("MAG_PSF_CAL", "E", "mag")
    copy("MAGERR_PSF_CAL", "E", "mag")
    copy("ZPSRC", "E", "mag")
    copy("ZPSRC_PSF", "E", "mag")
    copy("BP_RP_ZP", "E", "mag")
    gaia_id = (
        np.asarray(table["GAIA_SOURCE_ID"], dtype=np.int64)
        if "GAIA_SOURCE_ID" in table.colnames
        else np.full(len(table), -1, dtype=np.int64)
    )
    add("GAIA_SOURCE_ID", "K", "", gaia_id)
    copy("GAIA_SEP_ARCSEC", "E", "arcsec")
    for name in ("REFMAG", "REFMAGERR"):
        add(name, "E", "mag", _column(table, name) if calibrated else np.full(len(table), np.nan))

    return fits.BinTableHDU.from_columns(columns, name="CATALOG")


def build_catalog_file(
    table: Table,
    metrics: CatalogMetrics,
    *,
    sci_header: fits.Header,
    image_shape: tuple[int, int],
    diameters: Sequence[float],
    scale: float,
    flux_unit: str,
    catalog_uuid: str | None = None,
) -> fits.HDUList:
    """``<raw stem>_cat.fits``: a data-less primary header plus the ``CATALOG`` table.

    ``image_shape`` is ``(ny, nx)``; a fresh ``CATUUID`` is drawn unless
    ``catalog_uuid`` is given.
    """
    primary = fits.PrimaryHDU()
    header = primary.header
    header["CATUUID"] = (catalog_uuid or str(uuid.uuid4()), "uuid of this catalogue")
    if "PRODUUID" in sci_header:
        header["PARNUUID"] = (sci_header["PRODUUID"], "parent product PRODUUID")
    for key in _IDENTITY_CARDS:
        _copy_card(sci_header, header, key)
    # A catalogue is a photometry product, whatever module its parent frame feeds.
    header["PIPEMODE"] = ("photometry", "pipeline module")
    header["IMNAXIS1"] = (int(image_shape[1]), "image width, px")
    header["IMNAXIS2"] = (int(image_shape[0]), "image height, px")
    for key in _CONTEXT_CARDS:
        _copy_card(sci_header, header, key)
    if "FILTER" not in header and metrics.zp_band:
        header["FILTER"] = metrics.zp_band
    header["FLUXUNIT"] = (flux_unit, "unit of the flux columns (total per exposure)")
    if "CTYPE1" in sci_header:
        header["WCSAXES"] = 2
        for key in sci_header:
            if _WCS_CARD_RE.match(key):
                _copy_card(sci_header, header, key)
    for key, value, comment in photometry_cards(metrics, diameters=diameters, scale=scale):
        header[key] = (value, comment)

    table_hdu = contract_catalog_hdu(
        table, n_aper=len(diameters), flux_unit=flux_unit, calibrated=bool(metrics.photomet)
    )
    return fits.HDUList([primary, table_hdu])


def catalog_file_path(product_path: Path) -> Path:
    """``<raw stem>_cat.fits`` next to ``<raw stem>_proc.fits``."""
    return product_path.with_name(f"{product_path.stem.removesuffix('_proc')}_cat.fits")


def read_catalog(
    path_or_hdul: str | os.PathLike[str] | fits.HDUList,
) -> tuple[Table, CatalogMetrics]:
    """Read the ``CATALOG`` HDU of a reduced product."""
    if isinstance(path_or_hdul, fits.HDUList):
        return _read_catalog_hdul(path_or_hdul)
    with fits.open(path_or_hdul) as hdul:
        return _read_catalog_hdul(hdul)


def _read_catalog_hdul(hdul: fits.HDUList) -> tuple[Table, CatalogMetrics]:
    if "CATALOG" not in hdul:
        msg = "no CATALOG extension present"
        raise ProductError(msg)
    hdu = hdul["CATALOG"]
    return Table(hdu.data), CatalogMetrics.from_header(hdu.header)


def write_ldac(
    table: Table,
    path: str | os.PathLike[str],
    *,
    image_header: fits.Header,
) -> Path:
    """Write ``table`` as a FITS-LDAC file for SCAMP/PSFEx."""
    header_text = image_header.tostring(sep="", endcard=True, padding=True)
    imhead = fits.BinTableHDU.from_columns(
        [fits.Column(name="Field Header Card", format=f"{len(header_text)}A", array=[header_text])]
    )
    imhead.name = "LDAC_IMHEAD"

    objects = fits.table_to_hdu(table)
    objects.name = "LDAC_OBJECTS"

    hdul = fits.HDUList([fits.PrimaryHDU(), imhead, objects])
    return write_fits(path, hdul, overwrite=True)


def extract_catalog(
    path: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    fmt: str = "fits",
) -> Path:
    """Pull the catalogue out of a MEF product and write it standalone."""
    table, metrics = read_catalog(path)

    if fmt == "fits":
        hdu = build_catalog_hdu(table, metrics)
        hdul = fits.HDUList([fits.PrimaryHDU(), hdu])
        return write_fits(out, hdul, overwrite=True)
    if fmt == "parquet":
        table.write(out, format="parquet", overwrite=True)
        return Path(out)
    if fmt == "csv":
        table.write(out, format="csv", overwrite=True)
        return Path(out)

    msg = f"unknown catalog format: {fmt!r}"
    raise ProductError(msg)
