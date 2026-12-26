"""Pitarch & Brando (PB24) HydroLight ensemble: a netCDF reader.

Data source
-----------
Pitarch, J. & Brando, V. E. (2025), a synthetic dataset of water constituents,
IOPs and HydroLight-simulated AOPs over a full grid of sun and view
geometries. Zenodo, doi:10.5281/zenodo.11637178 (release ``v5``).

The release is 5,000 independent realisations ("SD", synthetic dataset), each
stored as one netCDF file, at two spectral resolutions:

- ``"hyp"``  -> ``SD_hyp_no_R_NNNN.nc``: 451 bands, 350-800 nm at 1 nm
  (~5.8 MB per file);
- ``"olci"`` -> ``SD_OLCI_no_R_NNNN.nc``: the 12 OLCI bands
  400, 412, 443, 490, 510, 560, 620, 665, 673, 681, 709, 753 nm.

``NNNN`` is the realisation index, 0001-5000. ``no_R`` means no Raman
scattering: the runs are elastic. There are no depth profiles. The files are
expected under ``$OS_COLOR/SD/v5/``. (The water-class sidecar
``classes_Rrs_OLCI_v5_20240214.mat`` lives in the same directory but is not
read here.)

Grids (shared by every file of a resolution; see :func:`grids`)
----------------------------------------------------------------
- ``lambda``  (nm, in vacuum): 451 or 12 values;
- ``theta_s`` (deg): sun zenith, 0, 10, ..., 80, 87.75 (10 values);
- ``theta``   (deg): zenith of the radiance *propagation* direction,
  0, 10, ..., 80, 87.5 (10 values);
- ``phi``     (deg): azimuth of the radiance propagation direction relative
  to the sun, 0-180 by 15 (13 values).

All variables are float32.

Variables
---------
- Scalars (dim ``scalar``, length 1): ``C`` (Chl, mg m^-3), ``N`` (non-algal
  particles, g m^-3), ``Y`` (a_CDOM(440), m^-1).
- On ``(lambda,)``, m^-1: absorption ``aw``, ``aph``, ``ag``, ``aNAP``;
  scattering ``bw``, ``bph``, ``bNAP``; backscattering ``bbw``, ``bbph``,
  ``bbNAP`` (water at 20 C, S = 35 PSU).
- On ``(lambda, phi, theta, theta_s)``: ``Rrs`` (sr^-1, above-water
  L_w/E_s), ``rrs`` (sr^-1, underwater L_u/E_d), ``Q`` (sr, underwater
  E_u/L_u).
- On ``(lambda, theta_s)``: ``Kd``, ``Ku``, ``Ko``, ``Kod``, ``Kou``,
  ``Knet``, ``KLu`` (m^-1; ``KLu`` is for the nadir-viewing, i.e.
  zenith-propagating, radiance), ``mu_d``, ``mu_u``, ``mu_tot``, ``R``
  (E_u/E_d), and ``Esdir_Es_ratio`` (above-surface direct-to-total
  downwelling irradiance; 1 - Esdir_Es_ratio is the diffuse fraction).

Direction conventions (read these before pairing ``rrs`` with ``Rrs``)
----------------------------------------------------------------------
- ``rrs`` and ``Q`` are tabulated at the **in-water** zenith ``theta``
  (the ``rrs`` variable's own ``comment`` says so: "Corresponding zenith
  angles are underwater too. To have it aligned with above-water magnitudes
  such as Rrs, Snel's law must be applied").
- ``Rrs`` is tabulated at the **above-water** zenith ``theta``.
  So ``Rrs[..., theta=t, ...]`` pairs with ``rrs`` at the in-water angle
  asin(sin t / n_w), not with ``rrs[..., theta=t, ...]``. In-water nodes
  beyond the critical angle (~48 deg) have no above-water counterpart.
- ``phi = 0`` is towards the sun (azimuth of the propagation direction).

This module does **no** Snell refraction or interpolation; it returns the
files as written. Pairing is the caller's job.

Readers
-------
- :func:`load_ds` reads a whole file (every variable above).
- :func:`load_iops` reads only the constituents and the IOPs: ``C``, ``N``,
  ``Y`` and the ten components on ``(lambda,)`` (:data:`IOP_VARS`). The 4-D
  reflectances and the AOPs (:data:`NON_IOP_VARS`) are skipped with xarray's
  ``drop_variables``, so they are never read from disk. Use it when only the
  IOPs are needed (e.g. to drive a forward model); the values it returns are
  bit-identical to the same variables from :func:`load_ds`.

Notes
-----
- The files are read with the ``netcdf4`` engine by default. ``h5netcdf``
  returns identical data, but it decodes the non-ASCII degree sign in some
  attributes (``aw``, ``bw``, ``bbw``, ``theta_s``, ``theta``, ``phi``) as
  surrogate escapes, and is ~2x slower on these files.
- ``lambda`` is a Python keyword: use ``ds['lambda']``, not ``ds.lambda``.
"""

import os
import re
import warnings

import numpy as np
import xarray

#: Version of this reader's output contract. Bump it when what
#: :func:`load_ds` returns changes, so caches built from it can tell.
READER_VERSION = 1

#: Allowed spectral resolutions and their file prefixes.
RESOLUTIONS = {'hyp': 'SD_hyp_no_R_', 'olci': 'SD_OLCI_no_R_'}

#: Names of the coordinate grids shared by every file of a resolution.
GRID_NAMES = ('lambda', 'theta_s', 'theta', 'phi')

#: Number of realisations in the v5 release.
N_REALISATIONS = 5000

#: Variables returned by :func:`load_iops`: the constituent scalars, then the
#: absorption, scattering and backscattering components on ``(lambda,)``.
IOP_VARS = ('C', 'N', 'Y',
            'aw', 'aph', 'ag', 'aNAP',
            'bw', 'bph', 'bNAP',
            'bbw', 'bbph', 'bbNAP')

#: Variables of a v5 file that :func:`load_iops` skips (passed to xarray's
#: ``drop_variables``): the 4-D reflectances and the surface AOPs.
NON_IOP_VARS = ('Rrs', 'rrs', 'Q',
                'Esdir_Es_ratio',
                'Kd', 'Ku', 'Ko', 'Kod', 'Kou', 'Knet', 'KLu',
                'mu_d', 'mu_u', 'mu_tot', 'R')

if os.getenv('OS_COLOR') is not None:
    pb24_path = os.path.join(os.getenv('OS_COLOR'), 'SD', 'v5')
else:
    warnings.warn("OS_COLOR not set. Using current directory for PB24.")
    pb24_path = './'

# Grids read from the first available file, per resolution (see grids()).
_GRID_CACHE = {}


def _check_resolution(resolution: str) -> str:
    """Return ``resolution`` if valid, else raise ``ValueError``."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {sorted(RESOLUTIONS)}, "
                         f"got {resolution!r}")
    return resolution


def file_path(index: int, resolution: str = 'hyp') -> str:
    """Path of one realisation's netCDF file.

    Args:
        index (int): realisation index, 1-5000.
        resolution (str, optional): ``"hyp"`` (default) or ``"olci"``.

    Returns:
        str: ``<pb24_path>/SD_<hyp|OLCI>_no_R_NNNN.nc`` (not checked for
        existence).
    """
    prefix = RESOLUTIONS[_check_resolution(resolution)]
    index = int(index)
    if index < 1:
        raise ValueError(f"realisation index must be >= 1, got {index}")
    return os.path.join(pb24_path, f'{prefix}{index:04d}.nc')


def available(resolution: str = 'hyp') -> np.ndarray:
    """Realisation indices present on disk for one resolution.

    Args:
        resolution (str, optional): ``"hyp"`` (default) or ``"olci"``.

    Returns:
        np.ndarray: sorted int array of indices (empty if the directory is
        missing). The full v5 release gives 1..5000.
    """
    prefix = RESOLUTIONS[_check_resolution(resolution)]
    if not os.path.isdir(pb24_path):
        return np.array([], dtype=int)
    pattern = re.compile(rf'^{re.escape(prefix)}(\d{{4}})\.nc$')
    idx = [int(m.group(1)) for f in os.listdir(pb24_path)
           if (m := pattern.match(f)) is not None]
    return np.array(sorted(idx), dtype=int)


def _read(index: int, resolution: str, engine: str) -> xarray.Dataset:
    """Eagerly read one file into memory (file closed on return)."""
    return xarray.load_dataset(file_path(index, resolution), engine=engine)


def grids(resolution: str = 'hyp', engine: str = 'netcdf4') -> dict:
    """The coordinate grids shared by every file of one resolution.

    Read once from the first available file and cached for the session;
    every later :func:`load_ds` (with ``verify_grids=True``) asserts its own
    grids equal these exactly.

    Args:
        resolution (str, optional): ``"hyp"`` (default) or ``"olci"``.
        engine (str, optional): xarray engine. Defaults to ``"netcdf4"``.

    Returns:
        dict: ``{'lambda', 'theta_s', 'theta', 'phi'}`` -> float32
        ``np.ndarray`` (read-only copies).

    Raises:
        FileNotFoundError: if no file of that resolution is on disk.
    """
    _check_resolution(resolution)
    if resolution not in _GRID_CACHE:
        idx = available(resolution)
        if idx.size == 0:
            raise FileNotFoundError(
                f"No PB24 {resolution!r} files in {pb24_path}")
        ds = _read(int(idx[0]), resolution, engine)
        g = {}
        for name in GRID_NAMES:
            arr = np.array(ds[name].values, copy=True)
            arr.flags.writeable = False
            g[name] = arr
        _GRID_CACHE[resolution] = g
    return dict(_GRID_CACHE[resolution])


def check_grids(ds: xarray.Dataset, resolution: str = 'hyp') -> None:
    """Assert a dataset's grids equal the cached :func:`grids` exactly.

    Args:
        ds (xarray.Dataset): one realisation, as from :func:`load_ds`.
        resolution (str, optional): resolution it was read at.

    Raises:
        ValueError: on any difference in dtype, shape or value.
    """
    ref = grids(resolution)
    for name in GRID_NAMES:
        got = ds[name].values
        if got.dtype != ref[name].dtype or not np.array_equal(got, ref[name]):
            raise ValueError(
                f"PB24 {resolution!r} grid {name!r} differs from the shared "
                f"grid read from the first file")


def load_ds(index: int, resolution: str = 'hyp', engine: str = 'netcdf4',
            verify_grids: bool = True) -> xarray.Dataset:
    """Load one PB24 realisation as a plain ``xarray.Dataset``.

    The file is read eagerly (``xarray.load_dataset``) so the returned data
    are in memory and the file handle is closed. Values are returned exactly
    as stored (float32, no rescaling, no refraction or interpolation); see the
    module docstring for the variables and the direction conventions.

    Args:
        index (int): realisation index, 1-5000.
        resolution (str, optional): ``"hyp"`` (451 bands, default) or
            ``"olci"`` (12 bands).
        engine (str, optional): xarray engine. Defaults to ``"netcdf4"``.
        verify_grids (bool, optional): assert the file's ``lambda``,
            ``theta_s``, ``theta`` and ``phi`` equal :func:`grids` exactly.
            Defaults to True.

    Returns:
        xarray.Dataset: the realisation, dims ``scalar``, ``lambda``,
        ``theta_s``, ``theta``, ``phi``.
    """
    ds = _read(index, resolution, engine)
    if verify_grids:
        check_grids(ds, resolution)
    return ds


def load_iops(index: int, resolution: str = 'hyp', engine: str = 'netcdf4',
              verify_grids: bool = True) -> xarray.Dataset:
    """Load only the constituents and IOPs of one PB24 realisation.

    Reads ``C``, ``N``, ``Y`` and the ten IOP components on ``(lambda,)``
    (:data:`IOP_VARS`) eagerly, skipping the 4-D reflectances and the AOPs
    (:data:`NON_IOP_VARS`) with xarray's ``drop_variables`` so they are never
    read. Values are returned exactly as stored (float32), bit-identical to
    the same variables from :func:`load_ds`. The four coordinate grids are
    kept, so the dataset can be checked with :func:`check_grids`.

    Generated by JXP and Claude.

    Args:
        index (int): realisation index, 1-5000.
        resolution (str, optional): ``"hyp"`` (451 bands, default) or
            ``"olci"`` (12 bands).
        engine (str, optional): xarray engine. Defaults to ``"netcdf4"``.
        verify_grids (bool, optional): assert the file's ``lambda``,
            ``theta_s``, ``theta`` and ``phi`` equal :func:`grids` exactly.
            Defaults to True.

    Returns:
        xarray.Dataset: data variables exactly :data:`IOP_VARS`; dims
        ``scalar`` (for ``C``, ``N``, ``Y``) and ``lambda`` (for the IOPs),
        with the ``theta_s``, ``theta`` and ``phi`` coordinates retained.

    Raises:
        ValueError: if the file holds data variables other than
            :data:`IOP_VARS` once :data:`NON_IOP_VARS` are dropped, or lacks
            any of them (the file layout differs from the v5 release).
    """
    # Eager read of everything except the skipped variables; the file is
    # closed on return.
    ds = xarray.load_dataset(file_path(index, resolution), engine=engine,
                             drop_variables=list(NON_IOP_VARS))
    # Guard against a file layout that differs from v5: an unexpected extra
    # variable would otherwise be returned silently, a missing one later as
    # a KeyError far from here.
    got = set(ds.data_vars)
    if got != set(IOP_VARS):
        raise ValueError(
            f"PB24 {resolution!r} file {index}: expected data variables "
            f"{sorted(IOP_VARS)} after dropping the non-IOP fields, got "
            f"{sorted(got)}")
    if verify_grids:
        check_grids(ds, resolution)
    return ds
