"""
Implementation of the DNF algorithm

DNF (Directional Neighbourhood Fitting) is a nearest-neighbor approach for photometric redshift estimation developed at the CIEMAT (Centro de Investigaciones Energéticas, Medioambientales y Tecnológicas) at Madrid. DNF computes the photo-z hyperplane that best fits the directional neighbourhood of a photometric galaxy in the training sample.

See https://academic.oup.com/mnras/article/459/3/3078/2595234
for more details.

"""

# import math
import numpy as np
import qp

# from scipy.stats import chi2
from ceci.config import StageParameter as Param
from rail.core.common_params import SHARED_PARAMS
from rail.estimation.algos.point_est_hist import PointEstHistMaskedSummarizer
from rail.estimation.estimator import CatEstimator, CatInformer
from scipy.ndimage import gaussian_filter1d
from sklearn import neighbors


def _prepare_photometry(
    data,
    bands,
    err_bands,
    nondetect_val,
    mag_limits,
    nonobserved_val=-99.0,
    replace_error_vals=None,
    mag_range=(5.0, 40.0),
    clip_mag_limits=True,
    nondetect_err=1.0,
):
    """
    Build the (N_samples, N_bands) magnitude and error arrays and flag which
    entries are usable. Used by both the informer and the estimator.

    - Non-detections (``nondetect_val``) are replaced by the band limiting
      magnitude with error ``nondetect_err`` and are considered usable.
    - Values that are NaN, +-inf, ``nonobserved_val`` or outside ``mag_range``
      carry no information: they are flagged as not usable (and filled with
      the limiting magnitude only to keep the arrays finite).
    - If ``clip_mag_limits``, measured magnitudes fainter than the band limit
      are set to the limit, as non-detections are.
    - Errors that are NaN, inf or <= 0 are replaced by ``replace_error_vals``.

    The input data is not modified.

    Returns:
    - magdata: numpy array (N_samples, N_bands), finite.
    - errdata: numpy array (N_samples, N_bands), finite and > 0.
    - usable: boolean array (N_samples, N_bands).
    """
    if len(bands) != len(err_bands):  # pragma: no cover
        raise ValueError("number of magnitude and error columns must be the same!")
    if replace_error_vals is None:  # pragma: no cover
        replace_error_vals = [0.1] * len(bands)

    def _is(values, sentinel):
        if np.isnan(sentinel):
            return np.isnan(values)
        return np.isclose(values, sentinel, atol=0.01)

    magdata, errdata, usable = [], [], []
    for band, eband, erepl in zip(bands, err_bands, replace_error_vals):
        # copies (input untouched), keeping the input float precision
        mag = np.array(data[band], dtype=np.result_type(data[band], np.float32))
        err = np.array(data[eband], dtype=np.result_type(data[eband], np.float32))
        nondet = _is(mag, nondetect_val)
        bad = ~nondet & (
            ~np.isfinite(mag)
            | _is(mag, nonobserved_val)
            | (mag < mag_range[0])
            | (mag > mag_range[1])
        )
        err[~np.isfinite(err) | (err <= 0.0)] = erepl
        if clip_mag_limits:
            mag = np.minimum(mag, mag_limits[band])
        mag[nondet | bad] = mag_limits[band]
        err[nondet | bad] = nondetect_err
        magdata.append(mag)
        errdata.append(err)
        usable.append(~bad)

    return np.array(magdata).T, np.array(errdata).T, np.array(usable).T


class DNFInformer(CatInformer):
    """
    A class for photometric redshift estimation.

    This class extends `CatInformer` and processes photometric data to train
    for estimating redshifts. It handles missing data by replacing
    non-detections with predefined magnitude limits and assigns errors accordingly.

    """

    name = "DNFInformer"
    entrypoint_function = "inform"  # the user-facing science function for this class
    interactive_function = "dnf_informer"
    config_options = CatInformer.config_options.copy()
    config_options.update(
        bands=SHARED_PARAMS,
        err_bands=SHARED_PARAMS,
        redshift_col=SHARED_PARAMS,
        mag_limits=SHARED_PARAMS,
        nondetect_val=SHARED_PARAMS,
        nonobserved_val=SHARED_PARAMS,
        replace_error_vals=SHARED_PARAMS,
        hdf5_groupname=SHARED_PARAMS,
        mag_range=Param(
            list,
            [5.0, 40.0],
            msg="magnitudes outside this range are treated as missing",
        ),
        clip_mag_limits=Param(
            bool, True, msg="set magnitudes fainter than mag_limits to mag_limits"
        ),
    )

    def __init__(self, args, **kwargs):
        """Constructor
        Do CatInformer specific initialization, then check on bands"""
        super().__init__(args, **kwargs)

    def run(self):
        if self.config.hdf5_groupname:
            training_data = self.get_data("input")[self.config.hdf5_groupname]
        else:
            training_data = self.get_data("input")  # pragma: no cover
        specz = np.array(training_data[self.config["redshift_col"]], dtype=float)

        mag_data, mag_err, usable = _prepare_photometry(
            training_data,
            self.config.bands,
            self.config.err_bands,
            self.config.nondetect_val,
            self.config.mag_limits,
            self.config.nonobserved_val,
            self.config.replace_error_vals,
            self.config.mag_range,
            self.config.clip_mag_limits,
        )

        # Discard training galaxies without a valid spec-z or usable bands
        keep = np.isfinite(specz) & (specz >= 0.0) & usable.any(axis=1)
        mag_data, mag_err, usable, specz = (
            mag_data[keep],
            mag_err[keep],
            usable[keep],
            specz[keep],
        )

        # Training euclidean metric
        clf = neighbors.KNeighborsRegressor()
        clf.fit(mag_data, specz)

        # Training variables
        Tnorm = np.linalg.norm(mag_data, axis=1)

        self.model = dict(
            train_mag=mag_data,
            train_err=mag_err,
            truez=specz,
            clf=clf,
            train_norm=Tnorm,
            train_usable=usable,
            mag_range=self.config.mag_range,
            clip_mag_limits=self.config.clip_mag_limits,
        )
        self.add_data("model", self.model)


class DNFEstimator(CatEstimator):
    """
    A class for estimating photometric redshifts using the DNF method.

    This class extends `CatEstimator` and predicts redshifts based on photometric.
    It supports multiple selection  modes for redshift estimation, processes missing data, and generates probability
    density functions (PDFs) for photometric redshifts.

    Metrics (selection_mode):
    - ENF (1): Euclidean neighbourhood. It's a common distance metric used in kNN (k-Nearest Neighbors) for photometric redshift prediction.
    - ANF (2): uses normalized inner product for more accurate photo-z predictions. It is particularly recommended when working with datasets containing more than four filters.
    - DNF (3): combines Euclidean and angular metrics, improving accuracy, especially for larger neighborhoods, and maintaining proportionality in observable content.
    """

    name = "DNFEstimator"
    entrypoint_function = "estimate"  # the user-facing science function for this class
    interactive_function = "dnf_estimator"
    config_options = CatEstimator.config_options.copy()
    config_options.update(
        zmin=SHARED_PARAMS,
        zmax=SHARED_PARAMS,
        nzbins=SHARED_PARAMS,
        bands=SHARED_PARAMS,
        err_bands=SHARED_PARAMS,
        nondetect_val=SHARED_PARAMS,
        nonobserved_val=SHARED_PARAMS,
        replace_error_vals=SHARED_PARAMS,
        mag_limits=SHARED_PARAMS,
        redshift_col=SHARED_PARAMS,
        min_valid_bands=Param(
            int,
            2,
            msg="objects with fewer usable bands get the training n(z) as PDF",
        ),
        selection_mode=Param(
            int,
            1,
            msg="select which mode to choose the redshift estimate:"
            "0: ENF, 1: ANF, 2: DNF",
        ),
    )

    def __init__(self, args, **kwargs):
        """Constructor:
        Do Estimator specific initialization
        """
        self.truezs = None
        self.model = None
        self.zgrid = None
        self.metric = "ANF"
        super().__init__(args, **kwargs)
        usecols = self.config.bands.copy()
        usecols.append(self.config.redshift_col)
        self.usecols = usecols
        # set up selection mode metric choice
        if self.config.selection_mode == 0:
            self.metric = "ENF"
            self.log.info("using metric ENF")
        elif self.config.selection_mode == 1:
            self.metric = "ANF"
            self.log.info("using metric ANF")
        elif self.config.selection_mode == 2:
            self.metric = "DNF"
            self.log.info("using metric DNF")
        else:
            raise ValueError(
                "invalid value for config parameter selection_mode! Valid values are 0, 1, and 2"
            )

    def open_model(self, **kwargs):
        CatEstimator.open_model(self, **kwargs)
        if self.model is None:  # pragma: no cover
            return
        self.train_mag = self.model["train_mag"]
        self.train_err = self.model["train_err"]
        self.truez = self.model["truez"]
        self.clf = self.model["clf"]
        self.Tnorm = self.model["train_norm"]
        self.train_usable = self.model.get(
            "train_usable", np.ones(self.train_mag.shape, dtype=bool)
        )
        self._train_subsets = {}
        # photometry is prepared exactly as in the training (older models: no clipping)
        self.mag_range = self.model.get("mag_range", [5.0, 40.0])
        self.clip_mag_limits = self.model.get("clip_mag_limits", False)

    def _training_subset(self, cols):
        """
        Training sample restricted to the bands in ``cols`` (only galaxies
        usable in all of them). Equivalent to setting the unused bands to
        zero in both the training and the validation magnitudes.
        """
        key = tuple(cols)
        if key not in self._train_subsets:
            rows = np.flatnonzero(self.train_usable[:, cols].all(axis=1))
            if len(cols) == self.train_mag.shape[1] and len(rows) == len(self.truez):
                clf, Tnorm = self.clf, self.Tnorm  # full model, as trained
            else:
                T = self.train_mag[np.ix_(rows, cols)]
                clf = neighbors.KNeighborsRegressor().fit(T, self.truez[rows])
                Tnorm = np.linalg.norm(T, axis=1)
            self._train_subsets[key] = (rows, clf, Tnorm)
        return self._train_subsets[key]

    def _process_chunk(self, start, end, data, first):

        self.log.info(f"Process {self.rank} estimating PZ PDF for rows {start:,} - {end:,}")
        test_mag, test_mag_err, usable = _prepare_photometry(
            data,
            self.config.bands,
            self.config.err_bands,
            self.config.nondetect_val,
            self.config.mag_limits,
            self.config.nonobserved_val,
            self.config.replace_error_vals,
            self.mag_range,
            self.clip_mag_limits,
        )
        num_gals = test_mag.shape[0]
        Nneighbors = 80

        self.zgrid = np.linspace(self.config.zmin, self.config.zmax, self.config.nzbins)

        # Objects without enough usable bands carry no information: their PDF is
        # the training n(z) (the prior), z is its mode and DNF_ZN a random
        # training redshift (so that n(z) computed from DNF_ZN stays unbiased)
        dz = self.zgrid[1] - self.zgrid[0]
        prior, _ = np.histogram(
            self.truez,
            len(self.zgrid),
            (self.zgrid[0] - dz / 2, self.zgrid[-1] + dz / 2),
        )
        prior = gaussian_filter1d(prior.astype(float), 0.05 / dz, mode="constant")
        prior /= np.trapezoid(prior, self.zgrid)
        rng = np.random.default_rng(start)
        id1 = rng.integers(0, len(self.truez), num_gals)
        z1 = self.truez[id1]
        photoz = np.full(num_gals, self.zgrid[np.argmax(prior)])
        photozerr = np.full(num_gals, np.std(self.truez))
        photozerr_param = photozerr.copy()
        photozerr_fit = photozerr.copy()
        nneighbors = np.zeros(num_gals)
        de1 = np.full(num_gals, np.nan)
        d1 = np.full(num_gals, np.nan)
        pdfs = np.tile(prior, (num_gals, 1))

        # Run DNF once per pattern of usable bands, using only those bands
        good = usable.sum(axis=1) >= self.config.min_valid_bands
        for pattern in np.unique(usable[good], axis=0):
            sel = np.flatnonzero(good & (usable == pattern).all(axis=1))
            cols = np.flatnonzero(pattern)
            rows, clf, Tnorm = self._training_subset(cols)
            if len(rows) <= Nneighbors:  # pragma: no cover
                continue  # not enough training galaxies with these bands
            out = dnf_photometric_redshift(
                self.train_mag[np.ix_(rows, cols)],
                self.train_err[np.ix_(rows, cols)],
                self.truez[rows],
                clf,
                Tnorm,
                test_mag[np.ix_(sel, cols)],
                test_mag_err[np.ix_(sel, cols)],
                self.zgrid,
                metric=self.metric if len(cols) > 1 else "ENF",  # no angle in 1D
                fit=True,
                pdf=True,
                Nneighbors=Nneighbors,
                presel=4000,
            )
            (
                photoz[sel],
                photozerr[sel],
                photozerr_param[sel],
                photozerr_fit[sel],
                z1[sel],
                nneighbors[sel],
                de1[sel],
                d1[sel],
                id1[sel],
                _,
                pdfs[sel],
            ) = out
            id1[sel] = rows[id1[sel]]  # index in the full training sample

        ancil_dictionary = dict()
        qp_dnf = qp.Ensemble(qp.interp, data=dict(xvals=self.zgrid, yvals=pdfs))

        ancil_dictionary.update(
            DNF_Z=photoz,
            photozerr=photozerr,
            photozerr_param=photozerr_param,
            photozerr_fit=photozerr_fit,
            DNF_ZN=z1,
            nneighbors=nneighbors,
            de1=de1,
            d1=d1,
            id1=id1,
            zmode=np.clip(photoz, self.config.zmin, self.config.zmax),
            nbands=usable.sum(axis=1),
        )  # , C=C, Vpdf=Vpdf
        qp_dnf.set_ancil(ancil_dictionary)

        self._do_chunk_output(qp_dnf, start, end, first, data=data)


def dnf_photometric_redshift(
    T,
    Terr,
    z,
    clf,
    Tnorm,
    V,
    Verr,
    zgrid,
    metric="ANF",
    fit=True,
    pdf=True,
    Nneighbors=80,
    presel=500,
):
    """
    Compute the photometric redshifts for the validation or science sample.

    Returns
    -------
        - photoz: Estimated photometric redshift.
        - photozerr: Error on the photometric redshift.
        - photozerr_param: Redshift error due to parameters.
        - photozerr_fit:Redshift error due to fit.
        - z1: Closest redshift estimate.
        - nneighbors: Number of neighbors considered.
        - de1: Distances Euclidea to the closest neighbor.
        - d1: Distances to the closest neighbor.
        - id1: Index of the closest neighbor.
        - C: Additional computed parameters.
        - zpdf: Matrix containing the redshifts of neighboring galaxies.
        - wpdf: Matrix of weights corresponding to the neighboring redshifts.
        - Vpdf: Probability Density Functions (PDFs) for the photometric redshifts of the validation set.
    """

    C = 0  # coefficients by default

    # Step 0: Manage NaNs
    V, Verr = manage_nan(V, Verr)

    # Step 1: Preselection
    NEIGHBORS, Ts, Tsnorm, de1, Nvalid = preselection(
        V, Verr, Nneighbors, presel, T, clf, Tnorm, z
    )

    # Step 2: Metric computation
    NEIGHBORS, z1, d1, id1 = metric_computation(
        V, NEIGHBORS, Ts, Tsnorm, metric, Nneighbors
    )

    # Step 3: Compute mean redshift removing outliers
    photoz, photozerr, photozerr_param, photozerr_fit, nneighbors, Vpdf, NEIGHBORS = (
        compute_photoz_mean_routliers(NEIGHBORS, Verr, pdf, Nvalid, zgrid)
    )

    # Step 4: Optional fitting of redshifts
    if fit:
        photoz, photozerr, photozerr_param, photozerr_fit, nneighbors, C, Vpdf = (
            compute_photoz_fit(
                NEIGHBORS,
                V,
                Verr,
                T,
                z,
                fit,
                photoz,
                photozerr,
                photozerr_param,
                photozerr_fit,
                pdf,
                zgrid,
                nneighbors_sel=nneighbors,
            )
        )

    # Return
    return (
        photoz,
        photozerr,
        photozerr_param,
        photozerr_fit,
        z1,
        nneighbors,
        de1,
        d1,
        id1,
        C,
        Vpdf,
    )


def validate_columns(V, T):
    """
    Validates that the columns of T and V have the same names.

    Parameters
    ----------
    T : np.ndarray
      Training data.
    V : np.ndarray
      Validation data.

    Raises
    ------
    ValueError
      If the column names of T and V do not match.
    """
    if not np.array_equal(T.dtype.names, V.dtype.names):  # pragma: no cover
        raise ValueError(
            "The columns of T and V do not match. Please ensure that both T and V have the same features."
        )


def manage_nan(V, Verr):
    """
    Change NaNs by 0 in V and Verr to use only proper measurements
    """
    bad = np.isnan(V) | np.isnan(Verr)
    V[bad] = 0.0
    Verr[bad] = 0.0
    return V, Verr


def preselection(V, Verr, Nneighbors, presel, T, clf, Tnorm, z):
    """
    Perform the preselection process for photometric redshift estimation.
    """
    # Ensure V is set
    if V is None:  # pragma: no cover
        raise ValueError("Validation data 'V' is not set. Ensure it is initialized.")

    # Size training
    Ntrain = T.shape[0]
    Nneighbors_presel = presel if Ntrain > presel else Ntrain

    # Validation variables
    validate_columns(V, T)

    Nvalid = V.shape[0]
    nneighbors = np.full(Nvalid, Nneighbors, dtype="int")

    # Compute distances and indices for preselected neighbors
    Ndistances, Nindices = clf.kneighbors(V, n_neighbors=Nneighbors_presel)

    # Handle cases where distance is zero
    mask = Ndistances[:, 0] == 0
    Ndistances[mask] = np.roll(Ndistances[mask], -1, axis=1)
    Nindices[mask] = np.roll(Nindices[mask], -1, axis=1)
    Ndistances[mask, -1] = Ndistances[mask, 0]
    Nindices[mask, -1] = Nindices[mask, 0]

    # Store distances and indices
    de1 = Ndistances[:, 0]

    # Initialize NEIGHBORS array to store indices, distances, and redshifts
    NEIGHBORS = np.zeros(
        (Nvalid, Nneighbors_presel),
        dtype=[("index", "i4"), ("distance", "f8"), ("z", "f8")],
    )
    NEIGHBORS["index"] = Nindices
    NEIGHBORS["distance"] = Ndistances
    NEIGHBORS["z"] = z[Nindices]

    # Extract training preselection data
    Ts = T[Nindices]
    Tsnorm = Tnorm[Nindices]

    return NEIGHBORS, Ts, Tsnorm, de1, Nvalid


def metric_computation(V, NEIGHBORS, Ts, Tsnorm, metric, Nneighbors):
    """
    Compute distances based on the selected metric, sort neighbors, and store the closest neighbors.
    """
    # Compute distances based on the chosen metric
    if metric == "ENF":
        NEIGHBORS["distance"] = compute_euclidean_distance(V, Ts)
    elif metric == "ANF":
        NEIGHBORS["distance"] = compute_angular_distance(V, Ts, Tsnorm)
    elif metric == "DNF":
        NEIGHBORS["distance"] = compute_directional_distance(V, Ts, Tsnorm)

    # Get the indices of the k nearest neighbors
    partial_indices = np.argpartition(NEIGHBORS["distance"], Nneighbors, axis=1)[
        :, :Nneighbors
    ]

    # Use those indexes to select neighbors
    row_indices = np.arange(NEIGHBORS.shape[0])[:, None]
    top_k_neighbors = NEIGHBORS[row_indices, partial_indices]

    # Sort only those k neighbors (so they are sorted by distance)
    sorted_order = np.argsort(top_k_neighbors["distance"], axis=1)
    top_k_neighbors = np.take_along_axis(top_k_neighbors, sorted_order, axis=1)

    # top_k_neighbors is equivalent to NEIGHBORS[:,:Nneighbors] sorted
    NEIGHBORS = top_k_neighbors

    # Store nearest redshift, distance and index
    z1 = NEIGHBORS[:, 0]["z"]
    id1 = NEIGHBORS[:, 0]["index"]
    d1 = NEIGHBORS[:, 0]["distance"]

    return NEIGHBORS, z1, d1, id1


def compute_euclidean_distance(V, Ts):
    """
    Compute distances based on Euclidean metric.
    """

    D = V[:, np.newaxis, :] - Ts
    Dsquare = D[:] * D[:]
    D2 = np.sum(Dsquare[:], axis=2)
    d = np.sqrt(D2)
    return d


def compute_angular_distance(V, Ts, Tsnorm):
    """
    Compute distances based on angular (ANF) metric.
    """

    Vnorm = np.linalg.norm(V, axis=1)  # [:,np.newaxis])
    # Vnorm2 = np.sum(V**2, axis=1) #[:,np.newaxis])
    pescalar = np.sum(V[:, np.newaxis, :] * Ts, axis=2)  # np.inner(self.V[:], Ts[:,:])
    normalization = Vnorm[:, np.newaxis] * Tsnorm
    NIP = pescalar / normalization
    alpha = np.sqrt(1.0 - NIP**2)
    return alpha


def compute_directional_distance(V, Ts, Tsnorm):
    """
    Compute distances based on directional (DNF) metric.
    """

    d1 = compute_euclidean_distance(V, Ts)
    d2 = compute_angular_distance(V, Ts, Tsnorm)
    d = d1 * d2
    return d


def compute_photoz_mean_routliers(NEIGHBORS, Verr, pdf, Nvalid, zgrid):
    """
    Compute the mean photometric redshift removing outliers
    """

    # Extract distances and redshifts from neighbors
    distances = NEIGHBORS["distance"]
    zmatrix = NEIGHBORS["z"]
    indices = NEIGHBORS["index"]

    # --- Outlier Detection and Weighting ---
    # Calculate mean distance for each sample
    median_absolute_deviation = distances.mean(axis=1)

    # Define the threshold for outlier detection
    threshold = median_absolute_deviation  # Adjust multiplier if needed (e.g., *2)

    # Create a mask for non-outlier distances
    outliers_weights = distances < threshold[:, None]

    # Update the number of valid neighbors per sample
    nneighbors = np.sum(outliers_weights, axis=1)
    cutNneighbors = np.max(nneighbors)  # Maximum number of valid neighbors

    # --- Distance Weighting ---
    # Compute inverse distances for weighting
    inverse_distances = 1.0 / distances

    # Apply the outlier weigh to inverse distances and distances
    inverse_distances = inverse_distances * outliers_weights
    distances = distances * outliers_weights

    # Normalize weights by the sum of inverse distances per sample
    row_sum = inverse_distances.sum(axis=1, keepdims=True)
    wmatrix = inverse_distances / row_sum
    wmatrix = np.nan_to_num(
        wmatrix
    )  # Handle potential NaN values from division by zero

    # --- Photometric Redshift Computation ---
    # Compute the weighted mean redshift for each sample
    photozmean = np.sum(zmatrix * wmatrix, axis=1)
    photoz = photozmean

    # --- Redshift Error Computation ---
    # Compute the standard deviation of redshifts (fit error)
    zt = photozmean[:, np.newaxis]  # column vector
    zerrmatrix = (zmatrix - zt) ** 2

    # Compute the error based in the fit and the parameters
    Verrnorm = np.linalg.norm(Verr, axis=1)
    photozerr_fit = np.sqrt(np.sum(zerrmatrix * wmatrix, axis=1))
    photozerr_param = np.std(NEIGHBORS["z"], axis=1)

    # Combine errors to calculate the total redshift error
    photozerr = np.sqrt(photozerr_param**2 + photozerr_fit**2)

    # --- PDF Computation Setup ---
    # Select the top Nneighbors redshifts and weights for PDF computation
    zpdf = zmatrix[:, :cutNneighbors]
    wpdf = wmatrix[:, :cutNneighbors]

    # NEIGHBORS is not cut to cutNneighbors (the maximum over the batch): the fit
    # uses the neighbours selected for each object (nneighbors), so the result
    # of an object does not depend on the other objects processed with it

    if pdf:
        Vpdf = compute_pdfs(zpdf, wpdf, pdf, Nvalid, zgrid)
    else:  # pragma: no cover
        Vpdf = None

    return (
        photoz,
        photozerr,
        photozerr_param,
        photozerr_fit,
        nneighbors,
        Vpdf,
        NEIGHBORS,
    )


def compute_photoz_fit(
    NEIGHBORS,
    V,
    Verr,
    T,
    z,
    fit,
    photoz,
    photozerr,
    photozerr_param,
    photozerr_fit,
    pdf,
    zgrid,
    nneighbors_sel=None,
):
    """
    Compute the photometric redshift fit by iteratively removing outliers.

    nneighbors_sel: number of (distance-sorted) neighbours selected for each object in
    the previous step; if None, all neighbours in NEIGHBORS are used.
    """
    # Initialize output parameters
    Nvalid = V.shape[0]
    nfilters = V.shape[1]
    Ntrain = T.shape[0]

    fitIterations = 4
    badtag = 99

    rss = badtag * np.zeros(Nvalid, dtype="double")
    photoz = photoz
    photozerr = photozerr
    photozerr_param = photozerr_param
    photozerr_fit = photozerr_fit
    nneighbors = np.zeros(Nvalid, dtype="double")
    C = np.zeros((Nvalid, nfilters + 1), dtype="double")

    # Increase dimensionality of validation and training data for offsets in fit
    Te = np.hstack([T, np.ones((Ntrain, 1), dtype="double")])
    Ve = np.hstack([V, np.ones((Nvalid, 1), dtype="double")])

    # Loop over all validation samples
    for i in range(0, Nvalid):
        NEIGHBORSs = NEIGHBORS[i]  # Get neighbors for the current sample
        # neighbours selected for this object, at least nfilters + 2
        if nneighbors_sel is not None:
            NEIGHBORSs = NEIGHBORSs[: max(int(nneighbors_sel[i]), nfilters + 2)]
        nneighbors[i] = len(NEIGHBORSs)
        # if nneighbors[i] < nfilters:
        #       continue

        # Perform iterative fitting
        for h in range(0, fitIterations):
            # Build the design matrix (A) and target vector (B) for the neighbors
            A = Te[NEIGHBORSs["index"]]
            B = z[NEIGHBORSs["index"]]

            # Solve the least squares problem
            X = np.linalg.lstsq(A, B, rcond=-1)
            residuals = B - np.dot(A, X[0])  # Compute residuals

            # Identify outliers using a 3-sigma threshold
            abs_residuals = np.abs(residuals)
            sigma3 = 3.0 * np.mean(abs_residuals)
            selection = abs_residuals < sigma3

            # Update the number of selected neighbors
            nsel = np.sum(selection)

            # If enough neighbors remain, update NEIGHBORSs; otherwise, stop iteration
            if nsel < nfilters:  # pragma: no cover
                break
            NEIGHBORSs = NEIGHBORSs[selection]
            nneighbors[i] = nsel

            # Save the solution vector
        C[i] = X[0]

        # Compute the photometric redshift fit for the current sample
        photoz[i] = np.inner(X[0], Ve[i])
        rss[i] = np.sum(X[1] ** 2)

    # Calculate error metrics
    photozerr_param = np.sqrt(np.sum((C[:, :-1] * Verr) ** 2, axis=1))
    photozerr_fit = np.sqrt(rss / np.maximum(nneighbors - nfilters, 1))
    ## photozerr_neig = np.std(NEIGHBORS["z"], axis=1)
    # Note: Neighbor scatter is only required when photozerr is poorly calibrated.
    photozerr = np.sqrt(photozerr_param**2 + photozerr_fit**2)  ## + photozerr_neig**2)

    Vpdf = None
    if pdf:
        Vpdf = compute_pdfs_fit(photoz, photozerr, zgrid)

    return photoz, photozerr, photozerr_param, photozerr_fit, nneighbors, C, Vpdf


def compute_pdfs(zpdf, wpdf, pdf, Nvalid, zgrid):
    """
    Compute the PDFs from neighbor redshifts and weights

    Parameters:
    - zpdf: (Nvalid, Nneighbors) array with redshift values of neighbors.
    - wpdf: (Nvalid, Nneighbors) array with corresponding weights.
    - pdf: bool, if True, compute PDFs.
    - Nvalid: int, number of galaxies.
    - zgrid: (Nz,) array, redshift grid.

    Returns:
    - Vpdf: (Nvalid, Nz) array with probability distributions.
    """
    if not pdf:  # pragma: no cover
        return np.zeros((Nvalid, len(zgrid)))

    Nz = len(zgrid)
    Vpdf = np.zeros((Nvalid, Nz), dtype="double")

    # Select only the first 5 neighbors
    zpdf_top5 = zpdf[:, :5]
    wpdf_top5 = wpdf[:, :5]

    # Expand dimensions to facilitate comparison with the grid
    zpdf_exp = zpdf_top5[:, :, np.newaxis]  # (Nvalid, Nneighbors, 1)
    zgrid_exp = zgrid[np.newaxis, np.newaxis, :]  # (1, 1, Nz)

    # Create a weight matrix based on proximity to grid points
    weights = np.exp(
        -((zpdf_exp - zgrid_exp) ** 2) / (2 * (0.05**2))
    )  # Gaussian with sigma=0.05
    weights *= wpdf_top5[:, :, np.newaxis]  # Apply the original weights

    # Sum the weights for each grid point
    Vpdf = weights.sum(axis=1)

    # Normalize each row to sum to 1 (correct PDFs)
    Vpdf /= Vpdf.sum(axis=1, keepdims=True) + 1e-12  # Avoid division by zero

    return Vpdf


def compute_pdfs_fit(photoz, photozerr, zgrid):
    """
    Computed the gaussian PDFs for the objects

    Parameters:
    - photoz : z mean values
    - photozzerr : zerr values
    - zgrid: grid

    Return:
    ---------
    pdfs : np.ndarray

    """
    z = np.asarray(photoz)[:, None]
    zerr = np.asarray(photozerr, dtype=float)[:, None]
    dz = zgrid[1] - zgrid[0]
    zerr = np.where(np.isfinite(zerr) & (zerr > 0), zerr, dz)

    # Direct formula of the Gaussian
    norm_factor = 1 / (np.sqrt(2 * np.pi) * zerr)
    exponent = -0.5 * ((zgrid - z) / zerr) ** 2
    pdfs = norm_factor * np.exp(exponent)

    # Normalization using numerical integration
    norm = np.trapezoid(pdfs, zgrid, axis=1)
    # Too narrow for the grid, or far outside it: limit of the truncated Gaussian,
    # i.e. all the probability at the nearest grid point
    narrow = ~(norm > 0)
    if np.any(narrow):
        znear = np.clip(z[narrow], zgrid[0], zgrid[-1])
        pdfs[narrow] = np.exp(-0.5 * ((zgrid - znear) / dz) ** 2)
        norm[narrow] = np.trapezoid(pdfs[narrow], zgrid, axis=1)
    pdfs /= norm[:, None]

    return pdfs


class DNFSummarizer(PointEstHistMaskedSummarizer):
    """Estimate the redshift distribution n(z) of a sample with DNF.

    The n(z) is the histogram of ``DNF_ZN``, the redshift of the nearest
    training neighbour of each galaxy as computed by ``DNFEstimator``.
    Each value is a draw from the training redshifts that resemble the galaxy,
    so the stacked histogram follows the redshift distribution of the sample
    better than a histogram of ``DNF_Z``, which is a fitted mean and narrows
    the distribution.

    The input is the output of ``DNFEstimator``. Tomographic bins are given
    with ``tomography_bins`` and ``selected_bin``, as in
    ``PointEstHistMaskedSummarizer``; bins can be assigned with any RAIL
    classifier, which use ``zmode`` (``DNF_Z``) by default.
    """

    name = "DNFSummarizer"
    entrypoint_function = "summarize"  # the user-facing science function for this class
    interactive_function = "dnf_summarizer"
    config_options = PointEstHistMaskedSummarizer.config_options.copy()
    config_options.update(
        point_estimate_key=Param(
            str, "DNF_ZN", msg="Which point estimate to use (DNF_ZN for DNF n(z))"
        ),
    )
