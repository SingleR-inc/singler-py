from typing import Any, Optional, Sequence, Tuple, Union

import biocutils
import biocframe
import delayedarray
import numpy

from ._train_single import train_single
from ._train_integrated import train_integrated, prepare_for_train_integrated
from ._classify_single import classify_single
from ._classify_integrated import classify_integrated
from . import _utils as _ut


def prepare_for_annotate_integrated( 
    ref_data: Any,
    ref_labels: Sequence,
    ref_features: Optional[Sequence] = None,
    ref_assay_type: Union[str, int] = "logcounts",
    ref_check_missing: bool = True,
    train_single_args: dict = {},
    classify_single_args: dict = {}
) -> tuple:
    """
    Prepare a reference dataset for :py:func:`~annotate_integrated`.

    Args:
        ref_data:
            A matrix-like object representing the reference dataset, where rows are features and columns are samples.
            Entries should be expression values, usually log-transformed (see comments for the ``ref_data`` argument in :py:func:`~singler.train_single`).

            Alternatively, a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing such a matrix in one of its assays.

        ref_labels:
            Sequence of length equal to the number of columns of ``ref_data``, containing the label associated with each column.

        ref_features:
            Sequence of length equal to the number of rows of ``ref_data``, containing the feature identifier for each row.
            Alternatively ``None``, to use the row names of the experiment as features.

        ref_assay_type:
            Assay containing the expression matrix, if ``ref_data`` is a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.

        ref_check_missing:
            Whether to remove rows with missing values from the reference dataset.

        train_single_args:
            Further arguments to pass to :py:func:`~singler.train_single` for this reference.

            If ``markers`` is provided, each marker should be represented by its feature identifier.
            Each identifier should be present in the intersection of ``ref_features`` across all references and ``test_features`` in :py:func:`~annotate_single`.
            The marker identifier will be internally converted instead of its row index before calling :py:func:`~singler.train_single`.
            We accept an identifier instead of the row index directly as the latter may be different between the test and reference datasets. 

        classify_single_args:
            Further arguments to pass to :py:func:`~singler.classify_single` for this reference.

    Return:
        A tuple to be used in the ``references`` argument of :py:func:`~annotate_integrated`.
        The structure of this tuple is considered an implementation detail.
    """
    ref_data, ref_features = _ut._extract_from_se(ref_data, ref_features, ref_assay_type)
    return (ref_data, ref_labels, ref_features, ref_check_missing, train_single_args, classify_single_args)


def annotate_integrated(
    test_data: Any,
    references: dict | biocutils.NamedList,
    test_features: Optional[Sequence] = None,
    test_assay_type: Union[str, int] = 0,
    test_check_missing: bool = False,
    restrict_features: Optional[Sequence] = None,
    train_integrated_args: dict = {},
    classify_integrated_args: dict = {},
    num_threads: int = 1,
) -> biocutils.NamedList:
    """
    Annotate a single-cell expression dataset based on the correlation of each cell to profiles in multiple labelled references.
    The results from each reference are then combined across references.

    Args:
        test_data:
            A matrix-like object representing the test dataset, where rows are features and columns are samples (usually cells).
            Entries may be expression values of any kind, only the ranking within each column is used.

            Alternatively, a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment` containing such a matrix in one of its assays.

        references:
            Dictionary where the keys are the names of the references and the values are tuples of reference-specific information.
            Each tuple should be constructed by :py:func:`~prepare_for_annotate_integrated`.

            Alternatively, a named :py:class:`~biocutils.NamedList` may be provided.
            Each entry should be a reference-specific tuple while each name should be that of the reference.

        test_features:
            Sequence of length equal to the number of rows in ``test_data``, containing the feature identifier for each row.
            Alternatively ``None``, to use the row names of the experiment as features.

        test_assay_type:
            Assay of ``test_data`` containing the expression matrix, if ``test_data`` is a :py:class:`~summarizedexperiment.SummarizedExperiment.SummarizedExperiment`.

        test_check_missing:
            Whether to check for and remove missing (i.e., NaN) values from the test dataset.

        train_integrated_args:
            Further arguments to pass to :py:func:`~singler.train_integrated`.

        classify_integrated_args:
            Further arguments to pass to :py:func:`~singler.classify_integrated`.

        num_threads:
            Number of threads to use for the various steps.

    Returns:
        A :py:class:`~biocframe.BiocFrame` containing the following columns:

        - ``single``: a ``BiocFrame`` where each column is named after a reference and contains the classification results for that reference.
          Each column is another ``BiocFrame`` that is equivalent to running :py:func:`~singler.annotate_single` for ``test_data`` with the corresponding reference. 
        - ``integrated``: a ``BiocFrame`` from :py:func:`~singler.classify_integrated`, containing the integrated results across references.

    Examples:
        >>> # Mocking up data.
        >>> import singler
        >>> ref = singler.mock_reference_data(num_replicates=8)
        >>> ref1 = ref[:,[True, False] * int(ref.shape[1]/2)]
        >>> ref2 = ref[:,[False, True] * int(ref.shape[1]/2)]
        >>> 
        >>> cd2 = ref2.get_column_data()
        >>> label2 = [l.lower() for l in cd2["label"]] # converting to lower-case for some variety.
        >>> cd2.set_column("label", label2, in_place=True)
        >>> ref2.set_column_data(cd2, in_place=True)
        >>> 
        >>> import scranpy
        >>> ref1 = scranpy.normalize_rna_counts_se(ref1)
        >>> ref2 = scranpy.normalize_rna_counts_se(ref2)
        >>> 
        >>> # Classifying within and across references.
        >>> test = singler.mock_test_data(ref)
        >>> references = {
        >>>     "first": singler.prepare_for_annotate_integrated(ref1, ref1.get_column_data()["label"]),
        >>>     "second": singler.prepare_for_annotate_integrated(ref2, ref2.get_column_data()["label"])
        >>> }
        >>> full_res = singler.annotate_integrated(test, references)
        >>> 
        >>> print(full_res["single"]["first"])
        >>> print(full_res["single"]["second"])
        >>> print(full_res["integrated"])
    """

    test_data, test_features = _ut._extract_from_se(test_data, test_features, test_assay_type)
    test_data, test_features, _ = _ut._clean_matrix(test_data, test_features, check_missing = test_check_missing, num_threads = num_threads)

    references = _ut._to_dict(references, "references", "reference names")
    ref_names = []
    ref_data_all = []
    ref_labels_all = []
    ref_features_all = []
    train_args_all = []
    classify_args_all = []

    for ref_name, ref_info in references.items():
        ref_names.append(ref_name)
        ref_data, ref_labels, ref_features, ref_check_missing, train_args, classify_args = ref_info
        ref_data, ref_features, _ = _ut._clean_matrix(ref_data, ref_features, check_missing = ref_check_missing, num_threads = num_threads)
        ref_data_all.append(ref_data)
        ref_labels_all.append(ref_labels)
        ref_features_all.append(ref_features)
        train_args_all.append(train_args)
        classify_args_all.append(classify_args)

    # Only keeping genes in the intersection.
    to_unify = [test_features] + ref_features_all
    if restrict_features is not None:
        to_unify.append(restrict_features)
    unified = _ut._stable_intersect(*to_unify)

    test_keep = biocutils.match(unified, test_features)
    test_data = delayedarray.DelayedArray(test_data)[test_keep,:]

    all_built = []
    all_results = []
    matcher = None
    for i, ref_data in enumerate(ref_data_all):
        ref_keep = biocutils.match(unified, ref_features_all[i])
        subref = delayedarray.DelayedArray(ref_data)[ref_keep,:]

        # Converting the markers from names to row indices.
        train_args = train_args_all[i]
        if "markers" in train_args:
            old_markers = _ut._to_dict(train_args["markers"], "markers", "labels")
            if matcher is None:
                matcher = biocutils.MatchIndex(unified, dtype = numpy.uint32, fail_missing = True)
            markers = {} 
            for l1, v1 in old_markers.items():
                submarkers = {}
                v1 = _ut._to_dict(v1, "markers[\"" + l1 + "\"]", "labels")
                for l2, v2 in v1.items():
                    submarkers[l2] = matcher.match(v2)
                markers[l1] = submarkers
            train_args = train_args.copy()
            train_args["markers"] = markers

        # Performing the single classification.
        curbuilt = train_single(
            ref_data = subref,
            ref_labels = ref_labels_all[i],
            **train_args,
            num_threads = num_threads
        )

        res = classify_single(
            test_data,
            ref_prebuilt = curbuilt,
            **classify_args_all[i],
            num_threads = num_threads,
        )

        res.set_metadata({ "used": curbuilt.get_subset(unified), "markers": curbuilt.get_markers(unified) }, in_place = True)
        all_built.append(prepare_for_train_integrated(curbuilt))
        all_results.append(res)

    # Performing the integrated annotation.
    ibuilt = train_integrated(
        biocutils.NamedList(all_built, ref_names),
        **train_integrated_args,
        num_threads = num_threads,
    )

    ires = classify_integrated(
        test_data,
        biocutils.NamedList([x.get_column("best") for x in all_results], ref_names),
        integrated_prebuilt = ibuilt,
        **classify_integrated_args,
        num_threads = num_threads,
    )

    imarkers = {}
    for i, r in enumerate(ibuilt.get_reference_names()):
        imarkers[r] = ibuilt.get_markers(i, unified)
    ires.set_metadata({ "used": ibuilt.get_subset(unified), "markers": imarkers }, in_place = True)

    return biocframe.BiocFrame({ "single": biocframe.BiocFrame(all_results, column_names = ref_names), "integrated": ires })
