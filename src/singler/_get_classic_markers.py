from typing import Any, Optional, Sequence, Union

import delayedarray
import mattress
import numpy
import biocutils

from . import _lib_singler as _lib
from . import _utils as _ut


def get_classic_markers(
    ref_data: Any,
    ref_labels: Sequence,
    ref_features: Optional[Sequence] = None, 
    block: Optional[Sequence] = None,
    assay_type: Union[str, int] = "logcounts",
    check_missing: bool = True,
    num_markers: Optional[int] = None,
    report_index: bool = False,
    num_threads: int = 1,
) -> dict[Any, dict[Any, list]]:
    """
    Compute markers from a reference using the classic SingleR algorithm.
    This is typically done for reference datasets derived from replicated bulk transcriptomic experiments.

    Args:
        ref_data:
            A matrix-like object containing the log-normalized expression values of a reference dataset.
            Each column is a reference profile and each row is a feature.

            Alternatively, this can be a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing a matrix-like object in one of its assays.

        ref_labels:
            Sequence of label assignments corresponding to the columns of ``ref_data``.

        ref_features:
            Sequence of feature identifiers corresponding to the rows of ``ref_data``.
            This may be ``None`` if ``ref_data`` is a ``SummarizedExperiment``, in which case it will default to the row names of ``ref_data``.

        block:
            Sequence of block assignments corresponding to the columns of ``ref_data``.
            If provided, differences are computed within each block to avoid confounding effects from variable label composition between blocks.
            If ``None``, all reference profiles are assigned to the same block.

        assay_type:
            Name or index of the assay of interest, if ``ref`` is or contains :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` objects.

        check_missing:
            Whether to check for and remove rows with missing (NaN) values in the reference matrices.
            This can be set to ``False`` if it is known that no NaN values exist.

        num_markers:
            Number of differentially expressed genes to use as markers for each pairwise comparison between labels.
            If ``None``, an appropriate number of genes is automatically determined.

        report_index:
            Whether to report markers as row indices into ``ref_data``.
            If ``False``, markers are instead identified based on ``ref_features``.

        num_threads:
            Number of threads to use for the calculations.

    Returns:
        A dictionary of dictionary of lists containing the markers for each pairwise comparison between labels,
        i.e., ``markers[a][b]`` contains the upregulated markers for label ``a`` over label ``b``.

    Examples:
        >>> import singler
        >>> ref = singler.mock_reference_data()
        >>> import scranpy
        >>> ref = scranpy.normalize_rna_counts_se(ref)
        >>> classical = singler.get_classic_markers(ref, ref.get_column_data()["label"])
        >>> classical["A"]["B"]
    """

    ref_data, ref_features = _ut._extract_from_se(ref_data, ref_features, assay_type, fail_unnamed = False)
    ref_data, ref_features, retained = _ut._clean_matrix(ref_data, ref_features, check_missing = check_missing, num_threads = num_threads)

    unique_labels, label_idx = biocutils.factorize(ref_labels, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
    if block is not None:
        blocklev, blockind = biocutils.factorize(block, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None

    ref_mat = mattress.initialize(ref_data)
    raw_markers = _lib.find_classic_markers(
        ref_mat.ptr,
        label_idx,
        len(unique_labels),
        blockind,
        nblocks,
        num_markers,
        num_threads
    )

    if not report_index and ref_features is None:
        raise ValueError("'ref_features' must be provided if 'report_index = False'")
    markers = {}
    for i, x in enumerate(unique_labels):
        current = {}
        for j, y in enumerate(unique_labels):
            curraw = raw_markers[i][j]
            if report_index:
                if retained is None:
                    current[y] = curraw
                else:
                    current[y] = biocutils.subset(retained, curraw)
            else:
                current[y] = biocutils.StringList(ref_features[k] for k in curraw)
        markers[x] = current

    return markers


def number_of_classic_markers(num_labels: int) -> int:
    """
    Compute the number of markers to detect for a given number of labels,
    using the classic SingleR marker detection algorithm.

    Args:
        num_labels:
            Number of labels.

    Returns:
        Number of markers.

    Examples:
        >>> import singler
        >>> singler.number_of_classic_markers(15)
    """
    return _lib.number_of_classic_markers(num_labels)
