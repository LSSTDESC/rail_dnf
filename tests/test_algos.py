import pytest

# from rail.core.stage import RailStage
from rail.utils.testing_utils import one_algo

from rail.estimation.algos import dnf


def test_dnf_ANF():
    train_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "model": "model.tmp",
    }
    estim_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "min_n": 15,
        "bad_redshift_val": 99.0,
        "bad_redshift_err": 10.0,
        "model": "model.tmp",
        "nondetect_replace": True,
    }

    train_algo = dnf.DNFInformer
    pz_algo = dnf.DNFEstimator
    results, rerun_results, _ = one_algo(
        "DNF_ANF", train_algo, pz_algo, train_config_dict, estim_config_dict
    )


def test_dnf_ENF():
    train_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "model": "model.tmp",
    }
    estim_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "min_n": 15,
        "bad_redshift_val": 99.0,
        "bad_redshift_err": 10.0,
        "model": "model.tmp",
        "nondetect_replace": True,
        "selection_mode": 0,
    }

    train_algo = dnf.DNFInformer
    pz_algo = dnf.DNFEstimator
    results, rerun_results, _ = one_algo(
        "DNF_ENF", train_algo, pz_algo, train_config_dict, estim_config_dict
    )


def test_dnf_DNF():
    train_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "model": "model.tmp",
    }
    estim_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "min_n": 15,
        "bad_redshift_val": 99.0,
        "bad_redshift_err": 10.0,
        "model": "model.tmp",
        "nondetect_replace": True,
        "selection_mode": 2,
    }

    train_algo = dnf.DNFInformer
    pz_algo = dnf.DNFEstimator
    results, rerun_results, _ = one_algo(
        "DNF_DNF", train_algo, pz_algo, train_config_dict, estim_config_dict
    )


def test_dnf_badval():
    train_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "model": "model.tmp",
    }
    estim_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "min_n": 15,
        "bad_redshift_val": 99.0,
        "bad_redshift_err": 10.0,
        "model": "model.tmp",
        "nondetect_replace": True,
        "selection_mode": "BADVAL",
    }

    train_algo = dnf.DNFInformer
    pz_algo = dnf.DNFEstimator
    with pytest.raises(TypeError):
        results, rerun_results, _ = one_algo(
            "DNF_DNF", train_algo, pz_algo, train_config_dict, estim_config_dict
        )


def test_dnf_badint():
    train_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "model": "model.tmp",
    }
    estim_config_dict = {
        "zmin": 0.0,
        "zmax": 3.0,
        "nzbins": 301,
        "hdf5_groupname": "photometry",
        "min_n": 15,
        "bad_redshift_val": 99.0,
        "bad_redshift_err": 10.0,
        "model": "model.tmp",
        "nondetect_replace": True,
        "selection_mode": 99,
    }

    train_algo = dnf.DNFInformer
    pz_algo = dnf.DNFEstimator
    with pytest.raises(ValueError):
        results, rerun_results, _ = one_algo(
            "DNF_DNF", train_algo, pz_algo, train_config_dict, estim_config_dict
        )


def test_prepare_photometry_bad_values():
    import numpy as np

    bands, errs = ["a", "b", "c"], ["ea", "eb", "ec"]
    lims = {"a": 27.0, "b": 28.0, "c": 29.0}
    data = {
        "a": np.array([20.0, 99.0, np.nan, 20.0, -99.0]),
        "b": np.array([21.0, 21.0, 21.0, np.inf, 999.0]),
        "c": np.array([22.0, 22.0, 22.0, 22.0, -5.0]),
        "ea": np.array([0.1, 0.1, 0.1, np.nan, 0.1]),
        "eb": np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
        "ec": np.array([0.0, 0.1, -1.0, 0.1, 0.1]),
    }
    mag, err, usable = dnf._prepare_photometry(
        data, bands, errs, 99.0, lims, -99.0, [0.2, 0.2, 0.2]
    )
    assert np.all(np.isfinite(mag)) and np.all(np.isfinite(err)) and np.all(err > 0)
    assert list(usable.sum(axis=1)) == [3, 3, 2, 2, 0]  # 99 = non-detection, usable
    assert mag[1, 0] == 27.0 and err[1, 0] == 1.0  # non-detection -> limit
    assert mag[3, 0] == 20.0 and err[3, 0] == 0.2  # bad error keeps the magnitude
    assert err[0, 2] == 0.2 and err[2, 2] == 0.2  # zero / negative errors replaced
    assert np.isnan(data["a"][2])  # input data is not modified

    faint = {"a": np.array([30.0]), "ea": np.array([0.5])}
    mag, _, usable = dnf._prepare_photometry(faint, ["a"], ["ea"], 99.0, lims)
    assert mag[0, 0] == 27.0 and usable[0, 0]  # clipped to the limit, still usable
    mag, _, _ = dnf._prepare_photometry(
        faint, ["a"], ["ea"], 99.0, lims, clip_mag_limits=False
    )
    assert mag[0, 0] == 30.0

    nan_nondet = {"a": np.array([np.nan, 20.0]), "ea": np.array([0.1, 0.1])}
    mag, err, usable = dnf._prepare_photometry(nan_nondet, ["a"], ["ea"], np.nan, lims)
    assert mag[0, 0] == 27.0 and err[0, 0] == 1.0 and usable[0, 0]  # NaN = non-detection

    nan_nondet = {"a": np.array([np.nan, 20.0]), "ea": np.array([0.1, 0.1])}
    mag, err, usable = dnf._prepare_photometry(nan_nondet, ["a"], ["ea"], np.nan, lims)
    assert mag[0, 0] == 27.0 and err[0, 0] == 1.0 and usable[0, 0]  # NaN = non-detection


def test_dnf_bad_photometry_is_masked(tmp_path):
    """A corrupted band gives the same result as not using that band at all."""
    import numpy as np
    import tables_io
    from rail.core.data import DataStore
    from rail.utils.path_utils import find_rail_file

    DataStore.allow_overwrite = True
    path = "examples_data/testdata/test_dc2_{}_9816.hdf5"
    train = tables_io.read(find_rail_file(path.format("training")))["photometry"]
    valid = tables_io.read(find_rail_file(path.format("validation")))["photometry"]
    valid = {k: np.array(v[:200]) for k, v in valid.items()}
    all_bands = [
        "mag_u_lsst",
        "mag_g_lsst",
        "mag_r_lsst",
        "mag_i_lsst",
        "mag_z_lsst",
        "mag_y_lsst",
    ]

    def run(data, bands, name):
        errs = [b.replace("mag_", "mag_err_") for b in bands]
        kw = dict(bands=bands, err_bands=errs, replace_error_vals=[0.1] * len(bands))
        inf = dnf.DNFInformer.make_stage(
            name=f"inf_{name}",
            model=str(tmp_path / f"model_{name}.pkl"),
            hdf5_groupname="",
            **kw,
        )
        inf.inform(train)
        est = dnf.DNFEstimator.make_stage(
            name=f"est_{name}",
            model=inf.get_handle("model"),
            hdf5_groupname="",
            output=str(tmp_path / f"output_{name}.hdf5"),
            **kw,
        )
        return est.estimate(data).data

    bad = {k: v.copy() for k, v in valid.items()}
    bad["mag_r_lsst"][:100] = np.nan  # corrupted band
    bad["mag_r_lsst"][100:150] = np.inf
    for band in all_bands:  # nothing usable
        bad[band][150:] = np.nan
    out = run(bad, all_bands, "bad")
    ref = run(valid, [b for b in all_bands if b != "mag_r_lsst"], "nor")

    z, zref = np.ravel(out.ancil["DNF_Z"]), np.ravel(ref.ancil["DNF_Z"])
    assert np.allclose(z[:150], zref[:150])
    zmode, nbands = np.ravel(out.ancil["zmode"]), np.ravel(out.ancil["nbands"])
    assert np.all(nbands[150:] == 0)
    assert np.allclose(zmode[:150], np.clip(z[:150], 0.0, 3.0))  # zmode is DNF_Z
    prior = out.objdata["yvals"][150:]  # no information: training n(z) as PDF
    assert np.allclose(prior, prior[0]) and np.all(zmode[150:] == z[150:])
    assert np.all(np.isfinite(out.objdata["yvals"]))


def test_dnf_summarizer():
    """DNFSummarizer histograms DNF_ZN of each tomographic bin"""
    import os

    import numpy as np
    from rail.core.data import QPHandle, TableHandle
    from rail.estimation.algos.uniform_binning import UniformBinningClassifier
    from rail.utils.path_utils import find_rail_file

    train_data = find_rail_file("examples_data/testdata/test_dc2_training_9816.hdf5")
    test_data = find_rail_file("examples_data/testdata/test_dc2_validation_9816.hdf5")
    common = {"zmin": 0.0, "zmax": 3.0, "nzbins": 301, "hdf5_groupname": "photometry"}

    informer = dnf.DNFInformer.make_stage(name="dnf_sum_inform", model="dnf_sum_model.pkl", **common)
    informer.inform(TableHandle("train", path=train_data))
    estimator = dnf.DNFEstimator.make_stage(
        name="dnf_sum_estimate", model=informer.get_handle("model"), **common
    )
    pz = estimator.estimate(TableHandle("test", path=test_data))

    edges = [0.0, 0.5, 1.0, 3.0]
    classifier = UniformBinningClassifier.make_stage(
        name="dnf_sum_classify", zbin_edges=edges, n_tom_bins=len(edges) - 1
    )
    classifier.classify(pz)
    # read the full assignment back from file: the in-memory data of a
    # chunked stage only holds the last chunk
    bins = TableHandle(
        "dnf_sum_bins",
        path=classifier.get_output(classifier.get_aliased_tag("output"), final_name=True),
    )

    summarizer = dnf.DNFSummarizer.make_stage(
        name="dnf_sum_summarize",
        zmin=0.0,
        zmax=3.0,
        nzbins=60,
        selected_bin=0,
        n_tomo_bins=len(edges) - 1,
        n_samples=20,
    )
    assert summarizer.config.point_estimate_key == "DNF_ZN"
    samples = summarizer.summarize(pz, bins).data
    single = summarizer.get_handle("single_NZ").data
    assert single.npdf == len(edges) - 1
    assert samples.npdf == (len(edges) - 1) * 20

    # n(z) of each bin is the histogram of DNF_ZN of the objects in that bin
    zgrid = np.linspace(0.0, 3.0, 61)
    zn = np.squeeze(pz.data.ancil["DNF_ZN"])
    bin_index = np.asarray(bins.read()["tomo_bin_index"])
    for i in range(len(edges) - 1):
        counts = np.histogram(zn[bin_index == i], bins=zgrid)[0]
        expected = counts / (counts.sum() * np.diff(zgrid))
        np.testing.assert_allclose(single.objdata["pdfs"][i], expected, rtol=1e-6)

    for stage in (informer, estimator, classifier, summarizer):
        for tag, _ in stage.outputs:
            path = stage.get_output(stage.get_aliased_tag(tag), final_name=True)
            if os.path.exists(path):
                os.remove(path)
