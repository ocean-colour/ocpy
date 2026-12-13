"""Tests for the PB24 (Pitarch & Brando 2025) reader, ``ocpy.hydrolight.pb24``.

The data-dependent tests skip (never fail) when ``$OS_COLOR`` is unset or the
``$OS_COLOR/SD/v5`` files are absent. The argument-checking tests run
everywhere.
"""

import os

import numpy as np
import pytest
import xarray

from ocpy.hydrolight import pb24


def _have(resolution):
    """True if ``$OS_COLOR`` is set and realisation 1 exists at ``resolution``."""
    if os.getenv('OS_COLOR') is None:
        return False
    return os.path.isfile(pb24.file_path(1, resolution))


needs_hyp = pytest.mark.skipif(
    not _have('hyp'), reason='requires the PB24 hyperspectral files')
needs_olci = pytest.mark.skipif(
    not _have('olci'), reason='requires the PB24 OLCI files')
needs_both = pytest.mark.skipif(
    not (_have('hyp') and _have('olci')), reason='requires both PB24 sets')

# Golden values: (resolution, realisation, lambda, theta_s, theta, phi) ->
# float32 values of rrs, Rrs (both at that node, as tabulated), aph(lambda)
# and Esdir_Es_ratio(lambda, theta_s). Printed once from the v5 files
# (2026-10-31) and pasted, so a silently changed file is caught.
GOLDEN = [
    (('hyp', 1, 443., 30., 10., 90.),
     dict(rrs=0.007187156938016415, Rrs=0.003785103326663375,
          aph=0.08816500008106232, Esdir_Es_ratio=0.7778172492980957)),
    (('hyp', 2500, 560., 60., 40., 135.),
     dict(rrs=0.08657927066087723, Rrs=0.044745102524757385,
          aph=0.014034999534487724, Esdir_Es_ratio=0.7885347008705139)),
    (('hyp', 5000, 700., 0., 0., 0.),
     dict(rrs=6.950949318706989e-05, Rrs=3.67506145266816e-05,
          aph=6.299999949987978e-05, Esdir_Es_ratio=0.9163848161697388)),
    (('olci', 1, 443., 30., 10., 90.),
     dict(rrs=0.007186921313405037, Rrs=0.0037860486190766096,
          aph=0.08816500008106232, Esdir_Es_ratio=0.7773049473762512)),
    (('olci', 4321, 560., 60., 40., 135.),
     dict(rrs=0.10777553915977478, Rrs=0.05898367241024971,
          aph=0.008190999738872051, Esdir_Es_ratio=0.7880697250366211)),
]

# Grid sample spread across the release.
SAMPLE = (1, 2, 499, 1000, 1717, 2500, 3333, 4096, 4999, 5000)

EXPECTED_ZENITHS = dict(
    theta_s=[0., 10., 20., 30., 40., 50., 60., 70., 80., 87.75],
    theta=[0., 10., 20., 30., 40., 50., 60., 70., 80., 87.5])
OLCI_BANDS = [400., 412., 443., 490., 510., 560., 620., 665., 673., 681.,
              709., 753.]


# --------------------------------------------------------------------
# Data-independent
# --------------------------------------------------------------------
def test_file_path_names():
    assert pb24.file_path(7).endswith('SD_hyp_no_R_0007.nc')
    assert pb24.file_path(4321, 'olci').endswith('SD_OLCI_no_R_4321.nc')


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match='resolution'):
        pb24.file_path(1, 'modis')
    with pytest.raises(ValueError, match='resolution'):
        pb24.available('HYP')
    with pytest.raises(ValueError):
        pb24.file_path(0)


def test_reader_version_is_an_int():
    assert isinstance(pb24.READER_VERSION, int) and pb24.READER_VERSION >= 1


# --------------------------------------------------------------------
# Data-dependent
# --------------------------------------------------------------------
def _golden_params():
    marks = {'hyp': needs_hyp, 'olci': needs_olci}
    return [pytest.param(key, vals, marks=marks[key[0]],
                         id=f'{key[0]}-{key[1]}') for key, vals in GOLDEN]


@pytest.mark.parametrize('key,vals', _golden_params())
def test_golden_values(key, vals):
    """Reader == direct xarray read == pasted value, bit for bit."""
    res, idx, lam, ts, th, ph = key
    node = {'lambda': lam, 'theta_s': ts, 'theta': th, 'phi': ph}
    ds = pb24.load_ds(idx, res)
    with xarray.open_dataset(pb24.file_path(idx, res)) as raw:
        for name, expected in vals.items():
            sel = {d: node[d] for d in ds[name].dims}
            got = ds[name].sel(sel).values
            ref = raw[name].sel(sel).values
            assert got.dtype == np.float32
            assert got.tobytes() == ref.tobytes(), name
            assert got == np.float32(expected), name


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_whole_file_matches_direct_read(res):
    """Every variable of one file equals a direct xarray read exactly."""
    ds = pb24.load_ds(2500, res)
    with xarray.open_dataset(pb24.file_path(2500, res)) as raw:
        assert set(ds.variables) == set(raw.variables)
        for name in raw.variables:
            assert ds[name].dims == raw[name].dims
            assert ds[name].values.tobytes() == raw[name].values.tobytes()


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_grids_values(res):
    g = pb24.grids(res)
    assert set(g) == set(pb24.GRID_NAMES)
    for name, arr in g.items():
        assert arr.dtype == np.float32, name
    np.testing.assert_array_equal(g['theta_s'], EXPECTED_ZENITHS['theta_s'])
    np.testing.assert_array_equal(g['theta'], EXPECTED_ZENITHS['theta'])
    np.testing.assert_array_equal(g['phi'], np.arange(0., 181., 15.))
    if res == 'hyp':
        np.testing.assert_array_equal(g['lambda'], np.arange(350., 801., 1.))
    else:
        np.testing.assert_array_equal(g['lambda'], OLCI_BANDS)


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_grids_identical_across_sample(res):
    """load_ds asserts the grids; check them explicitly as well."""
    ref = pb24.grids(res)
    for idx in SAMPLE:
        ds = pb24.load_ds(idx, res)  # raises on any mismatch
        for name in pb24.GRID_NAMES:
            assert ds[name].values.tobytes() == ref[name].tobytes(), (idx, name)


@needs_hyp
def test_a_changed_grid_is_refused():
    ds = pb24.load_ds(1)
    bad = ds.assign_coords(phi=ds['phi'].values + np.float32(1e-3))
    with pytest.raises(ValueError, match='phi'):
        pb24.check_grids(bad, 'hyp')


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_all_realisations_found(res):
    idx = pb24.available(res)
    assert idx.size == pb24.N_REALISATIONS
    np.testing.assert_array_equal(idx, np.arange(1, pb24.N_REALISATIONS + 1))


@needs_both
def test_same_realisation_in_both_resolutions():
    """hyp and OLCI file NNNN share their constituents and IOP draw."""
    h = pb24.load_ds(1717, 'hyp')
    o = pb24.load_ds(1717, 'olci')
    for name in ('C', 'N', 'Y'):
        assert h[name].values.tobytes() == o[name].values.tobytes()
    np.testing.assert_array_equal(
        h['aph'].sel({'lambda': o['lambda'].values}).values, o['aph'].values)


# --------------------------------------------------------------------
# load_iops (IOP-only reader)
# --------------------------------------------------------------------
def test_iop_and_non_iop_vars_are_disjoint():
    """The kept and skipped names do not overlap and have no repeats."""
    assert len(set(pb24.IOP_VARS)) == len(pb24.IOP_VARS) == 13
    assert len(set(pb24.NON_IOP_VARS)) == len(pb24.NON_IOP_VARS)
    assert not set(pb24.IOP_VARS) & set(pb24.NON_IOP_VARS)


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_kept_plus_skipped_is_the_whole_file(res):
    """IOP_VARS + NON_IOP_VARS is exactly a v5 file's data variables."""
    with xarray.open_dataset(pb24.file_path(1, res)) as raw:
        assert set(raw.data_vars) == (set(pb24.IOP_VARS)
                                      | set(pb24.NON_IOP_VARS))


@pytest.mark.parametrize('res', [pytest.param('hyp', marks=needs_hyp),
                                 pytest.param('olci', marks=needs_olci)])
def test_load_iops_returns_exactly_the_iops(res):
    ds = pb24.load_iops(1, res)
    assert set(ds.data_vars) == set(pb24.IOP_VARS)
    for name in ('C', 'N', 'Y'):
        assert ds[name].dims == ('scalar',), name
    for name in pb24.IOP_VARS[3:]:
        assert ds[name].dims == ('lambda',), name
    # The grids are kept, so check_grids still applies.
    pb24.check_grids(ds, res)


@pytest.mark.parametrize('res,idx', [
    pytest.param('hyp', i, marks=needs_hyp, id=f'hyp-{i}')
    for i in (1, 1717, 2500, 5000)] + [
    pytest.param('olci', i, marks=needs_olci, id=f'olci-{i}')
    for i in (1, 4321)])
def test_load_iops_matches_load_ds_bit_for_bit(res, idx):
    """Every variable load_iops returns equals load_ds's, word for word."""
    iops = pb24.load_iops(idx, res)
    full = pb24.load_ds(idx, res)
    for name in pb24.IOP_VARS:
        assert iops[name].dims == full[name].dims, name
        assert iops[name].dtype == full[name].dtype == np.float32, name
        assert iops[name].values.tobytes() == full[name].values.tobytes(), \
            (idx, name)


@needs_hyp
def test_load_iops_refuses_an_unexpected_layout(monkeypatch):
    """A file with variables beyond IOP_VARS after the drop is refused."""
    # Drop one name fewer than the module does, so 'R' survives the read.
    monkeypatch.setattr(pb24, 'NON_IOP_VARS',
                        tuple(v for v in pb24.NON_IOP_VARS if v != 'R'))
    with pytest.raises(ValueError, match='expected data variables'):
        pb24.load_iops(1)
