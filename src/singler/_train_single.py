from typing import Any, Literal, Optional, Sequence, Union

import biocutils
import numpy
import mattress
import delayedarray
import warnings
import singlecellexperiment

from . import _lib_singler as _lib
from . import _utils as _ut
from ._get_classic_markers import get_classic_markers
from ._aggregate_reference import aggregate_reference


class TrainedSingleReference:
    """
    A prebuilt reference object, typically created by :py:meth:`~singler.train_single`.
    This should not be serialized.
    """

    def __init__(
        self,
        ptr: int,
        labels: Sequence,
        features: Sequence,
        other: tuple
    ):
        self._ptr = ptr
        self._labels = labels
        self._features = features
        self._other = other

    def __del__(self):
        _lib.free_single_reference(self._ptr)

    def get_features(self) -> list:
        """
        Returns:
            List of feature identifiers.
        """
        return self._features

    def get_subset(self, report_indices: bool = False) -> list:
        """
        Args:
            report_indices:
                Whether to report markers as row indices of the reference matrix.
                If ``False``, the identifiers in :py:meth:`~get_features` are used instead.

        Returns:
            Union of all markers from all pairwise comparisons between labels.
        """
        sub = _lib.fetch_subset_from_single_reference(self._ptr)
        if not report_indices:
            sub = biocutils.subset(self._features, sub)
        return sub

    def get_labels(self) -> list:
        """
        Returns:
            List of unique labels.
        """
        return self._labels

    def get_markers(self, report_indices: bool = False) -> dict:
        """
        Args:
            report_indices:
                Whether to report markers as row indices of the reference matrix.
                If ``False``, the identifiers in :py:meth:`~get_features` are used instead.

        Returns:
            Dictionary of markers for each pairwise comparison between labels.
            Specifically, ``markers[a][b]`` should contain features that are upregulated in ``a`` compared to ``b``.
        """
        raw = _lib.fetch_markers_from_single_reference(self._ptr)
        output = {}
        for i, g1 in enumerate(self._labels):
            current = {}
            for j, g2 in enumerate(self._labels):
                curmrk = raw[i][j]
                if not report_indices:
                    curmrk = biocutils.subset(self._features, curmrk)
                current[g2] = curmrk
            output[g1] = current
        return output


def _markers_from_dict(markers: dict[Any, dict[Any, Sequence]], labels: Sequence, available_features: Sequence):
    fmapping = {}
    for i, x in enumerate(available_features):
        fmapping[x] = i
    return outer_instance


def train_single(
    ref_data: Any,
    ref_labels: Sequence,
    ref_features: Optional[Sequence] = None,
    assay_type: Union[str, int] = "logcounts",
    markers: Optional[dict] = None,
    marker_method: Literal["classic", "auc", "cohens_d"] = "classic",
    num_markers: Optional[int] = None,
    marker_args: dict = {},
    marker_indices: bool = False,
    hint_sce_markers: bool = True,
    aggregate: bool = False,
    aggregate_args: dict = {},
    num_threads: int = 1,
) -> TrainedSingleReference:
    """
    Build a single reference dataset in preparation for classification.

    Args:
        ref_data:
            A matrix-like object where rows are features, columns are reference profiles, and each entry is the expression value.
            If ``markers`` is not provided, expression should be normalized and log-transformed in preparation for marker prioritization via differential expression analyses.
            Otherwise, any expression values are acceptable as only the ranking within each column is used.

            Alternatively, a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing such a matrix in one of its assays.

        ref_labels:
            Sequence of labels for each reference profile, i.e., column in ``ref_data``.

        ref_features:
            Sequence of identifiers for each feature, i.e., row in ``ref_data``.
            This may be ``None`` if ``ref_data`` is a ``SummarizedExperiment``, in which case it will default to the row names of ``ref_data``.

        assay_type:
            Assay containing the expression matrix, if ``ref_data`` is a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.

        markers:
            Dictionary of dictionaries of sequences containing upregulated markers for each pairwise comparison between labels. 
            Specifically, ``markers[a][b]`` should be a sequence of marker genes that are upregulated in ``a`` compared to ``b``.
            All labels in ``labels`` should have keys in the inner and outer dictionaries.

            In each innermost sequence, the marker genes should be represented by feature identifiers that are present in ``ref_features``.
            The exception is if ``marker_indices = True``, in which each marker gene should be represented by an index to a row of ``ref_data``.

        marker_method:
            Method to identify markers from each pairwise comparisons between labels in ``ref_data``.
            If ``classic``, we call :py:func:`~singler.get_classic_markers`.
            If ``auc`` or ``cohens_d``, we call :py:func:`~scranpy.score_markers`.
            Only used if ``markers`` is not supplied.

        num_markers:
            Number of differentially expressed genes to use as markers for each pairwise comparison between labels.
            If ``None`` and ``marker_method = "classic"``, an appropriate number of genes is determined by :py:func:`~singler.get_classic_markers`.
            Otherwise, it is set to 10.
            Only used if ``markers`` is not supplied.

        marker_indices:
            Whether the predefined markers in ``markers`` are row indices instead of feature identifiers.
            Only used if ``markers`` is supplied.

        hint_sce_markers:
            Whether to print a hint to change ``marker_method`` when ``ref_data`` is a :py:class:`~singlecellexperiment.SingleCellExperiment.SingleCellExperiment`.
            It will also suggest setting ``aggregate = True`` for greater efficiency when ``ref_data`` contains 1000 cells or more.
            Only used if ``markers`` is not supplied.

        marker_args:
            Further arguments to pass to the chosen marker detection method.
            If ``marker_method = "classic"``, this is :py:func:`~singler.get_classic_markers`, otherwise it is :py:func:`~scranpy.score_markers`.
            Only used if ``markers`` is not supplied.

        aggregate:
            Whether the reference dataset should be aggregated to pseudo-bulk samples for speed, see :py:func:`~singler.aggregate_reference` for details.

        aggregate_args:
            Further arguments to pass to :py:func:`~singler.aggregate_reference` when ``aggregate = True``.

        nn_parameters:
            Algorithm for constructing the neighbor search index, used to compute scores during classification.

        num_threads:
            Number of threads to use for reference building.

    Returns:
        The pre-built reference, ready for use in downstream methods like :py:meth:`~singler.classify_single`.

    Examples:
        >>> # Mocking up data.
        >>> import singler
        >>> ref = singler.mock_reference_data(num_replicates=8)
        >>> test = singler.mock_test_data(ref)
        >>> 
        >>> import scranpy
        >>> ref = scranpy.normalize_rna_counts_se(ref)
        >>> 
        >>> # Training a classifier.
        >>> built = singler.train_single(ref, ref.get_column_data()["label"])
        >>> built.get_labels()
        >>> built.get_markers()["A"]["B"] # markers for A over B.
        >>> len(built.get_subset()) 
    """

    _hint_sce_markers(ref_data, markers, hint_sce_markers)
    ref_data, ref_features = _ut._extract_from_se(ref_data, ref_features, assay_type)
    ref_data, ref_labels = _strip_missing_labels(ref_data, ref_labels)
    unique_labels, label_idx = biocutils.factorize(ref_labels, sort_levels = True, dtype = numpy.uint32, fail_missing = True)

    if markers is None:
        markers = _identify_new_markers(
            ref_data = ref_data,
            ref_labels = ref_labels,
            marker_method = marker_method,
            num_markers = num_markers,
            marker_args = marker_args,
            num_threads = num_threads
        )
    else:
        markers = _validate_predefined_markers(
            markers = markers,
            ref_features = ref_features,
            unique_labels = unique_labels,
            marker_indices = marker_indices
        )

    if aggregate:
        aggr = aggregate_reference(ref_data, ref_labels, ref_features, **aggregate_args, num_threads = num_threads)
        ref_data = aggr.assay(0)
        label_idx = biocutils.match(aggr.get_column_data().get_column("label"), unique_labels, dtype=numpy.uint32)

    markers_idx = []
    for g1 in unique_labels:
        inner_instance = []
        for g2 in unique_labels:
            current = markers[g1][g2]
            inner_instance.append(numpy.array(current, dtype=numpy.uint32, copy=None))
        markers_idx.append(inner_instance)

    ref_ptr = mattress.initialize(ref_data)
    trained_ptr = _lib.train_single(
        ref_ptr.ptr,
        label_idx,
        markers_idx,
        num_threads
    )

    return TrainedSingleReference(
        trained_ptr,
        labels = unique_labels,
        features = ref_features,
        other = (ref_data, label_idx)
    )


def _hint_sce_markers(ref_data, markers, hint_sce_markers):
    if markers is not None:
        return
    if not isinstance(ref_data, singlecellexperiment.SingleCellExperiment):
        return
    if not hint_sce_markers:
        return

    hints = []
    what = "SingleCellExperiment"
    if de_method == "classic":
        hints.append("'marker_method = \"auc\"' or \"cohens_d\"")
    if ref_data.shape[1] >= 1000 and not aggregate:
        what = "large " + what
        hints.append("'aggregate = TRUE' for speed")
    if len(hints) > 0:
        msg = "Detected a " + what + " as the reference dataset, consider setting " + " and ".join(hints) + " in train_single()."
        msg += " If you know better, this hint can be disabled with 'hint.sce=FALSE'."
        import textwrap
        print('\n'.join(textwrap.wrap(msg, width=80)))


def _strip_missing_labels(ref_data, ref_labels) -> tuple:
    if None not in ref_labels:
        return ref_data, ref_labels
    keep = []
    for i, f in enumerate(ref_labels):
        if not f is None:
            keep.append(i)
    ref_data = delayedarray.DelayedArray(ref_data)[:,keep]
    ref_labels = biocutils.subset_sequence(ref_labels, keep)
    return ref_data, ref_labels


def _identify_new_markers(ref_data, ref_labels, marker_method, num_markers, marker_args, num_threads):
    if marker_method == "classic":
        return get_classic_markers(
            ref_data = ref_data,
            ref_labels = ref_labels,
            ref_features = None,
            num_threads = num_threads,
            num_markers = num_markers,
            check_missing = False, # assume that no NaNs are present at this point.
            report_index = True,
            **marker_args,
        )

    if marker_method == "auc":
        compute_auc = True
        compute_cohens_d = False 
        effect_size = "auc"
        boundary = 0.5
    else:
        compute_auc = False 
        compute_cohens_d = True
        effect_size = "cohens_d"
        boundary = 0

    if num_markers is None:
        num_markers = 10

    import scranpy
    stats = scranpy.score_markers(
        ref_data,
        groups = ref_labels,
        num_threads = num_threads,
        all_pairwise = num_markers,
        compute_group_mean = False,
        compute_group_detected = False,
        compute_delta_detected = False,
        compute_delta_mean = False,
        compute_auc = compute_auc,
        compute_cohens_d = compute_cohens_d,
        **marker_args
    )
    allbest = stats[effect_size]
    groups = stats["group_ids"]

    markers = {}
    for i, g1 in enumerate(groups):
        group_markers = {}
        g1best = allbest[i]
        for j, g2 in enumerate(groups):
            if i == j:
                group_markers[g2] = numpy.array([], dtype=numpy.uint32)
            else:
                group_markers[g2] = g1best[j].get_column("index")
        markers[g1] = group_markers 
    return markers


def _validate_predefined_markers(markers, ref_features, unique_labels, marker_indices):
    if not isinstance(markers, dict):
        if isinstance(markers, biocutils.NamedList):
            markers = markers.to_dict()
        else:
            raise ValueError("'markers' should be a dictionary where the labels are keys")

    if not marker_indices:
        matcher = biocutils.MatchIndex(ref_features, dtype = numpy.uint32, fail_missing = True)

    new_markers = {}
    for g1 in unique_labels:
        g1markers = markers[g1]
        if not isinstance(g1markers, dict):
            if isinstance(g1markers, biocutils.NamedList):
                g1markers = g1markers.to_dict()
            else:
                raise ValueError("'markers[" + g1 + "]' should be a dictionary where the labels are keys")
        outmarkers = {}
        for g2 in unique_labels:
            if g1 == g2:
                outmarkers[g2] = numpy.array([], dtype = numpy.uint32) 
                continue
            g2markers = g1markers[g2]
            if marker_indices:
                for m in g2markers: 
                    if m < 0 or m >= len(ref_features):
                        raise ValueError("'markers[" + g1 + "][" + g2 + "]' contains out-of-range indices")
                outmarkers[g2] = g2markers
            else:
                outmarkers[g2] = matcher.match(g2markers)
        new_markers[g1] = outmarkers

    return new_markers
