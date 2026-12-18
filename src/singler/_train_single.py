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
        other: tuple
    ):
        self._ptr = ptr
        self._labels = labels
        self._other = other

    def __del__(self):
        _lib.free_single_reference(self._ptr)

    def get_num_features(self) -> int:
        """
        Returns:
            Number of features in the reference dataset.
        """
        return _lib.num_features_for_single_reference(self._ptr)

    def get_subset(self, features: Optional[list] = None) -> list | numpy.ndarray:
        """
        Args:
            features:
                List of length equal to :py:meth:`~get_num_features`, containing the feature identifier for each row of the reference dataset.

        Returns:
            Union of all markers from all pairwise comparisons between labels.
            If ``features`` is supplied, this is a list of feature identifiers.
            Otherwise, it is an array of sorted and unique row indices into the reference dataset.
        """
        sub = _lib.fetch_subset_from_single_reference(self._ptr)
        if features is not None:
            sub = biocutils.subset(features, sub)
        return sub

    def get_labels(self) -> list:
        """
        Returns:
            List of unique labels.
        """
        return self._labels

    def get_markers(self, features: Optional[list] = None) -> dict:
        """
        Args:
            features:
                List of length equal to :py:meth:`~get_num_features`, containing the feature identifier for each row of the reference dataset.

        Returns:
            Dictionary of markers for each pairwise comparison between labels.
            Specifically, ``markers[a][b]`` will contain markers that are upregulated in ``a`` compared to ``b``.
            If ``features`` is supplied, markers are represented by feature identifiers, otherwise they are represented by row indices into the reference dataset.
        """
        raw = _lib.fetch_markers_from_single_reference(self._ptr)
        output = {}
        for i, g1 in enumerate(self._labels):
            current = {}
            for j, g2 in enumerate(self._labels):
                curmrk = raw[i][j]
                if features is not None:
                    curmrk = biocutils.subset(features, curmrk)
                current[g2] = curmrk
            output[g1] = current
        return output


def train_single(
    ref_data: Any,
    ref_labels: Sequence,
    markers: Optional[dict | biocutils.NamedList] = None,
    marker_method: Literal["classic", "auc", "cohens_d"] = "classic",
    num_markers: Optional[int] = None,
    marker_args: dict = {},
    aggregate: bool = False,
    aggregate_args: dict = {},
    hint_large: bool = True,
    num_threads: int = 1,
) -> TrainedSingleReference:
    """
    Build a single reference dataset in preparation for classification.

    Args:
        ref_data:
            A matrix-like object where rows are features, columns are reference profiles, and each entry is the expression value.
            If ``markers`` is not provided, expression should be normalized and log-transformed in preparation for marker prioritization via differential expression analyses.
            If ``markers`` is provided, any relative expression values are acceptable as only the ranking within each column is used.

        ref_labels:
            Sequence of labels for each reference profile, i.e., column in ``ref_data``.

        markers:
            Dictionary of dictionaries of sequences containing upregulated markers for each pairwise comparison between labels. 
            Specifically, ``markers[a][b]`` should be a sequence of marker genes that are upregulated in ``a`` compared to ``b``.
            All labels in ``labels`` should have keys in the inner and outer dictionaries.

            Each marker gene in the innermost sequence should be represented by an index to a row of ``ref_data``.
            While not strictly required, it is recommended that marker genes are ordered by decreasing importance,
            i.e., ``markers[a][b][0]`` should be the strongest marker gene that is upregulated in ``a`` compared to ``b``.
            This ordering is used by :py:func:`~singler.train_integrated` to assemble a concise subset of markers for each label.

            Alternatively, a named :py:class:`~biocutils.NamedList` may be used in place of any dictionary.
            Each label should be present in the names of the ``NamedList``. 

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

        marker_args:
            Further arguments to pass to the chosen marker detection method.
            If ``marker_method = "classic"``, this is :py:func:`~singler.get_classic_markers`, otherwise it is :py:func:`~scranpy.score_markers`.

            Only used if ``markers`` is not supplied.

        aggregate:
            Whether the reference dataset should be aggregated to pseudo-bulk samples for speed, see :py:func:`~singler.aggregate_reference` for details.

        aggregate_args:
            Further arguments to pass to :py:func:`~singler.aggregate_reference` when ``aggregate = True``.

        hint_large:
            Whether to print a hint to set ``marker_method`` and ``aggregate`` appropriately when ``ref_data`` is a large (possibly single-cell) dataset.
            Currently, the defaults are designed for bulk RNA-seq or microarray references.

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
        >>> built = singler.train_single(ref.get_assay("logcounts"), ref.get_column_data()["label"])
        >>> built.get_labels()
        >>> ref_names = ref.get_row_names().as_list()
        >>> built.get_markers(ref_names)["A"]["B"] # markers for A over B.
        >>> len(built.get_subset())
    """

    if hint_large and ref_data.shape[1] >= 5000:
        hints = []
        if de_method == "classic":
            hints.append("'marker_method = \"auc\"' or \"cohens_d\"")
        if not aggregate:
            what = "large " + what
            hints.append("'aggregate = TRUE' for speed")
        if len(hints) > 0:
            msg = "Detected a large reference dataset, consider setting " + " and ".join(hints) + " in train_single()."
            msg += " If you know better, this hint can be disabled with 'hint_large = False'."
            import textwrap
            print('\n'.join(textwrap.wrap(msg, width=80)))

    ref_data, ref_labels = _strip_missing_labels(ref_data, ref_labels)
    unique_labels, label_idx = biocutils.factorize(ref_labels, sort_levels = True, dtype = numpy.uint32, fail_missing = True)

    if markers is None:
        check_markers = False
        markers = _identify_new_markers(
            ref_data = ref_data,
            ref_labels = ref_labels,
            marker_method = marker_method,
            num_markers = num_markers,
            marker_args = marker_args,
            num_threads = num_threads
        )
    else:
        check_markers = True

    if aggregate:
        aggr = aggregate_reference(ref_data, ref_labels, **aggregate_args, num_threads = num_threads)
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
        check_markers,
        num_threads
    )

    return TrainedSingleReference(
        trained_ptr,
        labels = unique_labels,
        other = (ref_data, label_idx)
    )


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
            num_threads = num_threads,
            num_markers = num_markers,
            check_missing = False, # assume that no NaNs are present at this point.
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
