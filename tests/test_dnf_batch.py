import numpy as np
import tables_io
from rail.utils.path_utils import find_rail_file
from sklearn import neighbors

from rail.estimation.algos import dnf


def _load(name, n=None):
    path = find_rail_file(f"examples_data/testdata/test_dc2_{name}_9816.hdf5")
    data = tables_io.read(path)["photometry"]
    bands = ["u", "g", "r", "i", "z", "y"]
    mag = np.array([data[f"mag_{b}_lsst"] for b in bands], dtype=float).T[:n]
    err = np.array([data[f"mag_err_{b}_lsst"] for b in bands], dtype=float).T[:n]
    mag[mag > 90] = 28.0  # non-detections
    return mag, err, np.array(data["redshift"], dtype=float)[:n]


def test_dnf_result_does_not_depend_on_batch():
    """The redshift of an object must not depend on the objects processed with it."""
    T, Terr, z = _load("training")
    V, Verr, _ = _load("validation", 120)
    clf = neighbors.KNeighborsRegressor().fit(T, z)
    zgrid = np.linspace(0.0, 3.0, 301)

    def run(i0, i1):
        out = dnf.dnf_photometric_redshift(
            T,
            Terr,
            z,
            clf,
            np.linalg.norm(T, axis=1),
            V[i0:i1].copy(),
            Verr[i0:i1].copy(),
            zgrid,
            metric="ANF",
            presel=500,
        )
        return out[0], out[10]

    zall, pdfall = run(0, 120)
    for i0 in range(0, 120, 30):
        zpart, pdfpart = run(i0, i0 + 30)
        assert np.array_equal(zpart, zall[i0 : i0 + 30])
        assert np.allclose(pdfpart, pdfall[i0 : i0 + 30])


def test_compute_pdfs_fit_bad_widths():
    zgrid = np.linspace(0.0, 3.0, 301)
    photoz = np.array([0.5, 0.5, 0.5, 0.5, -0.6, 1.2345])
    photozerr = np.array([0.05, 0.0, np.nan, -1.0, 0.02, 1e-6])
    pdfs = dnf.compute_pdfs_fit(photoz, photozerr, zgrid)
    assert np.all(np.isfinite(pdfs))
    assert np.allclose(np.trapezoid(pdfs, zgrid, axis=1), 1.0)
    assert zgrid[np.argmax(pdfs[4])] == 0.0  # outside the grid: nearest edge
