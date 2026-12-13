from typing import Any, Optional, Sequence, Union

import delayedarray
import mattress
import numpy
import biocutils

from . import _lib_singler as lib
from ._utils import (
    _clean_matrix,
    _create_map,
    _stable_intersect,
    _stable_union,
)


def get_classic_markers(
    ref_data: Any,
    ref_labels: Sequence,
    ref_features: Sequence, 
    block: Optional[Sequence] = None,
    assay_type: Union[str, int] = "logcounts",
    check_missing: bool = True,
    num_de: Optional[int] = None,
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

        block:
            Sequence of block assignments corresponding to the columns of ``ref_data``.
            If provided, differences are computed within each block to avoid confounding effects from variable label composition between blocks.
            If ``None``, all reference profiles are assigned to the same block.

        assay_type:
            Name or index of the assay of interest, if ``ref`` is or contains :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` objects.

        check_missing:
            Whether to check for and remove rows with missing (NaN) values in the reference matrices.
            This can be set to ``False`` if it is known that no NaN values exist.

        num_de:
            Number of differentially expressed genes to use as markers for each pairwise comparison between labels.
            If ``None``, an appropriate number of genes is automatically determined.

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
        >>> classical = singler.get_classic_markers(ref, ref.get_column_data()["label"], ref.get_row_names())
        >>> classical["A"]["B"]
    """

    ref, feats = _clean_matrix(
        ref_data,
        ref_features,
        assay_type=assay_type,
        check_missing=check_missing,
        num_threads=num_threads,
    )
    mat = mattress.initialize(ref)

    unique_labels, label_idx = biocutils.factorize(ref_labels, sort_levels=True, dtype=numpy.uint32, fail_missing=True)
    if block is not None:
        blocklev, blockind = biocutils.factorize(block, dtype=numpy.uint32, fail_missing=True)
        nblocks = len(blocklev)
    else:
        blockind = None
        nblocks = None

    raw_markers = lib.find_classic_markers(
        mat.ptr,
        label_idx,
        len(unique_labels),
        blockind,
        nblocks,
        num_de,
        num_threads
    )

    markers = {}
    for i, x in enumerate(unique_labels):
        current = {}
        for j, y in enumerate(unique_labels):
            current[y] = biocutils.StringList(feats[k] for k in raw_markers[i][j])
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
    return lib.number_of_classic_markers(num_labels)
