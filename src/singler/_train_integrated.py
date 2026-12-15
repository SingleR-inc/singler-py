from typing import Sequence, Optional, Union, Any

import numpy 
import biocutils
import warnings
import mattress

from ._train_single import TrainedSingleReference
from . import _lib_singler as _lib


class TrainedIntegratedReferences:
    """
    Integrated references, typically constructed by :py:meth:`~singler.train_integrated`.
    This is intended for advanced users only and should not be serialized.
    """

    def __init__(self, ptr: int, ref_names: list, ref_labels: list, ref_features: list):
        self._ptr = ptr
        self._reference_names = ref_names
        self._labels = ref_labels
        self._features = ref_features

    def __del__(self):
        _lib.free_integrated_reference(self._ptr)

    @property
    def get_reference_labels(self) -> list:
        """
        List of lists containing the names of the labels for each reference.
        """
        return self._labels

    def get_features(self) -> list:
        """
        Returns:
            List of feature identifiers.
        """
        return self._names

    def get_subset(self, report_indices: bool = False) -> list:
        """
        Args:
            report_indices:
                Whether to report markers as row indices of the reference matrix.
                If ``False``, the identifiers in :py:meth:`~get_features` are used instead.

        Returns:
            Union of all markers from all pairwise comparisons between labels.
        """
        sub = _lib.fetch_subset_from_integrated_reference(self._ptr)
        if not report_indices:
            sub = biocutils.subset(self._features, sub)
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

    def get_markers(self, ref: int | str, report_indices: bool = False) -> dict:
        """
        Args:
            ref:
                Index or name of the reference of interest.

            report_indices:
                Whether to report markers as row indices of the reference matrix.
                If ``False``, the identifiers in :py:meth:`~get_features` are used instead.

        Returns:
            Dictionary of markers for each label.
        """
        if isinstance(ref, str):
            ref = self._reference_names.index(ref)
            if ref < 0:
                raise ValueError("'ref' should be a valid reference name") 

        raw = _lib.fetch_markers_from_integrated_reference(self._ptr, ref)
        output = {}
        for i, g in enumerate(self._labels[ref]):
            curmrk = raw[i]
            if not report_indices:
                curmrk = biocutils.subset(self._features, curmrk)
            output[g] = curmrk
        return output


def prepare_single_reference_for_integration(
    ref_built: TrainedSingleReference,
    markers: Optional[dict] = None,
    top_markers: Optional[int] = 10,
    marker_indices: bool = False
) -> tuple:
    """
    """

    ref_data, ref_label_idx = ref_built._other
    ref_features = ref_built.get_features()
    ref_unique_labels = ref_built.get_labels()
    if markers is None:
        markers = _lib.consolidate_markers_from_single_reference(ref_built._ptr, top_markers)
    else:
        markers = _validate_predefined_markers_integrated(markers, ref_features, ref_unique_labels, marker_indices)
    return (ref_data, ref_features, ref_unique_labels, ref_label_idx, markers)


def _validate_predefined_markers_integrated(markers, ref_features, unique_labels, marker_indices):
    if not isinstance(markers, dict):
        if isinstance(markers, biocutils.NamedList):
            markers = markers.to_dict()
        else:
            raise ValueError("'markers' should be a dictionary where the labels are keys")

    if not marker_indices:
        matcher = biocutils.MatchIndex(ref_features, dtype = numpy.uint32, fail_missing = True)

    new_markers = []
    for g in unique_labels:
        gmarkers = markers[g]
        if marker_indices:
            for m in gmarkers: 
                if m < 0 or m >= len(ref_features):
                    raise ValueError("'markers[" + g + "]' contains out-of-range indices")
            new_markers.append(numpy.array(gmarkers, copy = None, dtype = numpy.uint32))
        else:
            new_markers.append(matcher.match(gmarkers))

    return new_markers


def train_integrated(
    references: Sequence,
    num_threads: int = 1,
) -> TrainedIntegratedReferences:
    """
    Build a set of integrated references for classification of a test dataset.

    Arguments:
        references:
            List of prebuilt references, typically created by calling :py:meth:`~singler.train_single`.

        warn_lost:
            Whether to emit a warning if the markers for each reference are not all present in all references.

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
        >>> built1 = singler.train_single(ref1, ref1.get_column_data()["label"])
        >>> built2 = singler.train_single(ref2, ref2.get_column_data()["label"])
        >>> 
        >>> # Creating an integrated classifier across references.
        >>> in_built = singler.train_integrated({ "first": built1, "second": built2 })
        >>> in_built.get_reference_names()
        >>> in_built.get_labels(0)
        >>> in_built.get_markers("second")
    """

    if not isinstance(references, dict):
        if isinstance(references, biocutils.NamedList):
            references = references.to_dict()
        else:
            raise ValueError("'references' should be a dictionary where the reference names are keys")

    ref_data = [] 
    ref_features = None
    ref_unique_labels = []
    ref_label_idx = []
    ref_markers = []
    ref_names = []

    for ref_name, ref_info in references.items():
        ref_names.append(ref_name)
        if isinstance(ref_info, TrainedSingleReference):
            ref_info = prepare_single_reference_for_integration(ref_info)

        ref_data.append(ref_info[0])
        if ref_features is None:
            ref_features = ref_info[1]
        elif ref_features != ref_info[1]:
            raise ValueError("number and ordering of features should be the same across references")
        ref_unique_labels.append(ref_info[2])
        ref_label_idx.append(ref_info[3])
        ref_markers.append(ref_info[4])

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
        ref_names = ref_names,
        ref_features = ref_features
    )
