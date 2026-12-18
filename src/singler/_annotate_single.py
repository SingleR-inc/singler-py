from typing import Any, Optional, Sequence, Union

import biocframe
import biocutils
import summarizedexperiment
import delayedarray
import numpy

from ._train_single import train_single 
from ._classify_single import classify_single
from . import _utils as _ut


def annotate_single(
    test_data: Any,
    ref_data: Any,
    ref_labels: Sequence,
    test_features: Optional[Sequence] = None,
    ref_features: Optional[Sequence] = None,
    test_assay_type: Union[str, int] = 0,
    ref_assay_type: Union[str, int] = "logcounts",
    test_check_missing: bool = False,
    ref_check_missing: bool = True,
    markers: Optional[dict | biocutils.NamedList] = None,
    restrict_features: Optional[Sequence] = None,
    train_args: dict = {},
    classify_args: dict = {},
    num_threads: int = 1,
) -> biocframe.BiocFrame:
    """
    Annotate a single-cell expression dataset based on the correlation of each cell to profiles in a labelled reference.

    Args:
        test_data:
            A matrix-like object representing the test dataset, where rows are features and columns are samples (usually cells).
            Entries can be expression values of any kind; only the ranking within each column will be used.

            Alternatively, a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing such a matrix in one of its assays.

        ref_data:
            A matrix-like object representing the reference dataset, where rows are features and columns are samples.
            Entries should be expression values, usually log-transformed (see comments for the ``ref_data`` argument in :py:func:`~singler.train_single`).

            Alternatively, a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing such a matrix in one of its assays.

        ref_labels:
            Sequence of length equal to the number of columns of ``ref_data``, containing the label associated with each column.

        test_features:
            Sequence of length equal to the number of rows in ``test_data``, containing the feature identifier for each row.
            Alternatively ``None``, to use the row names of the experiment as features.

        ref_features:
            Sequence of length equal to the number of rows of ``ref_data``, containing the feature identifier for each row.
            Alternatively ``None``, to use the row names of the experiment as features.

        test_assay_type:
            Assay containing the expression matrix, if ``test_data`` is a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.

        ref_assay_type:
            Assay containing the expression matrix, if ``ref_data`` is a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.

        test_check_missing:
            Whether to remove rows with missing values from the test dataset.

        ref_check_missing:
            Whether to remove rows with missing values from the reference dataset.

        restrict_features:
            Sequence of any length, specifying a restricted subset of features with which to perform the classification.
            If ``None``, no restrictions are applied.

        train_args:
            Further arguments to pass to :py:func:`~singler.train_single`.

            If ``markers`` is provided, each marker should be represented by its feature identifier.
            Each identifier should be present in the intersection of ``ref_features`` and ``test_features``.
            The marker identifier will be internally converted to its row index before calling :py:func:`~singler.train_single`.
            We accept an identifier instead of the row index directly as the latter may be different between the test and reference datasets. 

        classify_args:
            Further arguments to pass to :py:func:`~singler.classify_single`.

        num_threads:
            Number of threads to use for the various steps.

    Returns:
        A :py:class:`~biocframe.BiocFrame.BiocFrame` of labelling results, see :py:func:`~singler.classify_single` for details.

    Examples:
        >>> # Mocking up data with log-normalized expression values:
        >>> import singler
        >>> ref = singler.mock_reference_data()
        >>> test = singler.mock_test_data(ref)
        >>> 
        >>> import scranpy
        >>> ref = scranpy.normalize_rna_counts_se(ref)
        >>> test = scranpy.normalize_rna_counts_se(test)
        >>> 
        >>> # Running the classification:
        >>> pred = singler.annotate_single(test, ref, ref_labels=ref.get_column_data()["label"])
        >>> print(pred)
        >>> import collections
        >>> print(collections.Counter(zip(pred["best"], test.get_column_data()["label"])))
    """

    ref_data, ref_features = _ut._extract_from_se(ref_data, ref_features, ref_assay_type)
    test_data, test_features = _ut._extract_from_se(test_data, test_features, test_assay_type)

    ref_data, ref_features, r = _ut._clean_matrix(ref_data, ref_features, check_missing = ref_check_missing, num_threads = num_threads)
    test_data, test_features, f = _ut._clean_matrix(test_data, test_features, check_missing = test_check_missing, num_threads = num_threads)

    # Only keeping genes in the intersection.
    to_unify = [test_features, ref_features]
    if restrict_features is not None:
        to_unify.append(restrict_features)
    unified = _ut._stable_intersect(*to_unify)

    test_keep = biocutils.match(unified, test_features)
    test_data = delayedarray.DelayedArray(test_data)[test_keep,:]

    ref_keep = biocutils.match(unified, ref_features)
    ref_data = delayedarray.DelayedArray(ref_data)[ref_keep,:]

    # Editing the markers.
    if "markers" in train_args:
        old_markers = _ut._to_dict(train_args["markers"], "markers", "labels")
        matcher = biocutils.MatchIndex(unified, dtype = numpy.uint32, fail_missing = True)
        markers = {} 
        for l1, v1 in old_markers.items():
            current = {}
            v1 = _ut._to_dict(v1, "markers[\"" + l1 + "\"]", "labels")
            for l2, v2 in v1.items():
                current[l2] = matcher.match(v2)
            markers[l1] = current
        train_args = train_args.copy()
        train_args["markers"] = markers

    # Finally doing the classification.
    built = train_single(ref_data, ref_labels, **train_args, num_threads = num_threads)
    output = classify_single(test_data, ref_prebuilt = built, **classify_args, num_threads=num_threads)
    output.set_metadata({ "used": built.get_subset(unified), "markers": built.get_markers(unified) }, in_place=True)
    return output
