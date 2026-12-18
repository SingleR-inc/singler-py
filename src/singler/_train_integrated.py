from typing import Sequence, Optional, Union, Any

import numpy 
import biocutils
import warnings
import mattress

from ._train_single import TrainedSingleReference
from . import _lib_singler as _lib


class TrainedIntegratedReferences:
    """
    Integrated references, typically constructed by :py:func:`~singler.train_integrated`.
    This is intended for advanced users only and should not be serialized.
    """

    def __init__(self, ptr: int, ref_names: list, ref_labels: list):
        self._ptr = ptr
        self._reference_names = ref_names
        self._labels = ref_labels

    def __del__(self):
        _lib.free_integrated_reference(self._ptr)

    def get_num_features(self) -> int:
        """
        Returns:
            Number of features in the reference dataset.
        """
        return _lib.num_features_for_integrated_reference(self._ptr)

    @property
    def get_reference_labels(self) -> list:
        """
        List of lists containing the names of the labels for each reference.
        """
        return self._labels

    def get_subset(self, features: Optional[list] = None) -> list:
        """
        Args:
            features:
                List of length equal to :py:meth:`~get_num_features`, containing the feature identifier for each row of the reference dataset.

        Returns:
            Union of all markers from all pairwise comparisons between labels.
            If ``features`` is supplied, markers are represented by feature identifiers.
            Otherwise, it is an array of sorted and unique row indices into the reference dataset.
        """
        sub = _lib.fetch_subset_from_integrated_reference(self._ptr)
        if features:
            sub = biocutils.subset(features, sub)
        return sub

    def get_reference_names(self) -> list:
        """
        Returns:
            List of the names of the references.
        """
        return self._reference_names

    def get_labels(self, ref: int | str) -> list:
        """
        Args:
            ref:
                Index or name of the reference of interest.

        Returns:
            List of unique labels.
        """
        if isinstance(ref, str):
            ref = self._reference_names.index(ref)
            if ref < 0:
                raise ValueError("'ref' should be a valid reference name") 
        return self._labels[ref]

    def get_markers(self, ref: int | str, features: Optional[list] = None) -> dict:
        """
        Args:
            ref:
                Index or name of the reference of interest.

            features:
                List of length equal to :py:meth:`~get_num_features`, containing the feature identifier for each row of the reference dataset.

        Returns:
            Dictionary of markers for each label in reference ``ref``.
            Specifically, ``markers[a]`` will contain markers that are upregulated in ``a`` compared to other labels in this reference.
            If ``features`` is supplied, markers are represented by feature identifiers, otherwise they are represented by row indices into the reference dataset.
        """
        if isinstance(ref, str):
            ref = self._reference_names.index(ref)
            if ref < 0:
                raise ValueError("'ref' should be a valid reference name") 

        raw = _lib.fetch_markers_from_integrated_reference(self._ptr, ref)
        output = {}
        for i, g in enumerate(self._labels[ref]):
            curmrk = raw[i]
            if features is not None:
                curmrk = biocutils.subset(features, curmrk)
            output[g] = curmrk
        return output


def prepare_for_train_integrated(
    ref_built: TrainedSingleReference,
    markers: Optional[dict | biocutils.NamedList] = None,
    top_markers: Optional[int] = 10,
) -> tuple:
    """
    Prepare a reference dataset for :py:func:`~train_integrated`.

    Args:
        ref_built:
            A prebuilt single reference from :py:func:`~singler.train_single`.

        markers:
            Dictionary where each key is a label and each value is a sequence of label-specific markers for each label,
            i.e., ``markers[a]`` is a sequence orepresented by f markers for label ``a``.
            Each marker should be represented by a row index into the reference dataset used to construct ``ref_built``.

            Alternatively, a named :py:class:`~biocutils.NamedList` where each entry is a sequence of label specific markers.
            Each label should be present in the names of the ``NamedList``.

            If ``None``, the marker set for each label is constructed from ``ref_built.get_markers()``.
            This is done by merging the upregulated markers from each pairwise comparison involving a given label.

        top_markers:
            Number of top markers to use from each pairwise comparison between labels when constructing the label-specific markers from ``ref_built``.
            Specifically, the marker set for label ``a`` is constructed from the union of top markers from each pairwise comparison in ``ref_built.get_markers()[a]``.

            We only use the top markers to reduce the size of the union and speed up the various calculations in :py:func:`~singler.classify_integrated`.
            This strategy assumes that the pairwise markers are sorted in order of decreasing importance, see the description for ``markers`` in :py:func:`~singler.train_single`.
            If ``top_markers = None``, all available markers are used.

            Ignored if ``markers`` is supplied.
            
    Return:
        A tuple to be used in the ``references`` argument of :py:func:`~train_integrated`.
        This contains:

        1. Matrix-like object containing expression values for the reference dataset.
        2. List of the unique labels.
        3. List of integer codes containing the label assignment for each column of the reference dataset in (1).
           Each label in (2) should be used at least once.
        4. List of label-specific markers.
           This should have the same length as (2), where each entry corresponds to a label in (2) and is a list of markers for that label.
           Each marker should be a row index into the matrix in (1).
    """

    ref_data, ref_label_idx = ref_built._other
    ref_unique_labels = ref_built.get_labels()
    if markers is None:
        markers = _lib.consolidate_markers_from_single_reference(ref_built._ptr, top_markers)
    else:
        markers = _validate_predefined_markers_integrated(markers, ref_unique_labels, ref_data.shape[0])
    return (ref_data, ref_unique_labels, ref_label_idx, markers)


def _validate_predefined_markers_integrated(markers, unique_labels, num_genes):
    new_markers = []
    for g in unique_labels:
        gmarkers = markers[g]
        for m in gmarkers: 
            if m < 0 or m >= num_genes:
                raise ValueError("'markers[" + g + "]' contains out-of-range indices")
        new_markers.append(numpy.array(gmarkers, copy = None, dtype = numpy.uint32))
    return new_markers


def train_integrated(
    references: dict | biocutils.NamedList,
    num_threads: int = 1,
) -> TrainedIntegratedReferences:
    """
    Build a set of integrated references for classification of a test dataset.

    Arguments:
        references:
            Dictionary where the keys are the names of the references and the values are tuples of reference-specific information.
            Each tuple is typically generated by :py:func:`~prepare_for_train_integrated`, but users can also supply their own tuples with the same structure.

            Alternatively, a named :py:class:`~biocutils.NamedList` where each entry is a tuple of reference-specific information that is named with the reference name. 

        num_threads:
            Number of threads.

    Returns:
        An integrated reference object, for classification with :py:meth:`~singler.classify_integrated`.

    Examples:
        >>> # Mocking up data.
        >>> import singler
        >>> ref = singler.mock_reference_data(num_replicates=8)
        >>> ref1 = ref[:,[True, False] * int(ref.shape[1]/2)]
        >>> ref2 = ref[:,[False, True] * int(ref.shape[1]/2)]
        >>> 
        >>> cd2 = ref2.get_column_data()
        >>> label2 = [l.lower() for l in cd2["label"]] # converting to lower case for some variety.
        >>> cd2.set_column("label", label2, in_place=True)
        >>> ref2.set_column_data(cd2, in_place=True)
        >>> 
        >>> import scranpy
        >>> ref1 = scranpy.normalize_rna_counts_se(ref1)
        >>> ref2 = scranpy.normalize_rna_counts_se(ref2)
        >>> 
        >>> built1 = singler.train_single(ref1.get_assay("logcounts"), ref1.get_column_data()["label"])
        >>> built2 = singler.train_single(ref2.get_assay("logcounts"), ref2.get_column_data()["label"])
        >>> 
        >>> # Creating an integrated classifier across references.
        >>> references = {
        >>>     "first": singler.prepare_for_train_integrated(built1),
        >>>     "second": singler.prepare_for_train_integrated(built2)
        >>> }
        >>> in_built = singler.train_integrated(references)
        >>> in_built.get_reference_names()
        >>> in_built.get_labels(0)
        >>> in_built.get_markers("second")
    """

    if not isinstance(references, dict):
        if isinstance(references, biocutils.NamedList):
            references = references.as_dict()
        else:
            raise ValueError("'references' should be a dictionary where the reference names are keys")

    ref_data = [] 
    ref_num_features = None
    ref_unique_labels = []
    ref_label_idx = []
    ref_markers = []
    ref_names = []

    for ref_name, ref_info in references.items():
        ref_names.append(ref_name)
        ref_data.append(ref_info[0])
        if ref_num_features is None:
            ref_num_features = ref_info[0].shape[0]
        elif ref_num_features != ref_info[0].shape[0]:
            raise ValueError("number of features should be the same across references")
        ref_unique_labels.append(ref_info[1])
        ref_label_idx.append(numpy.array(ref_info[2], copy = None, dtype = numpy.uint32))
        ref_markers.append(ref_info[3])

    ref_mats = [mattress.initialize(x) for x in ref_data]
    ibuilt = _lib.train_integrated(
        [x.ptr for x in ref_mats],
        ref_label_idx,
        ref_markers,
        num_threads
    )

    return TrainedIntegratedReferences(
        ptr = ibuilt,
        ref_labels = ref_unique_labels,
        ref_names = ref_names
    )
