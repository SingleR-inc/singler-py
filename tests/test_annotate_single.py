import singler
import numpy
import biocutils
import summarizedexperiment

from utils import mock_pairwise_markers


def test_annotate_single_sanity():
    numpy.random.seed(123456) # ensure we don't get surprised by different results.

    ref = numpy.random.rand(10000, 10) + 1
    ref[:2000, :2] = 0
    ref[2000:4000, 2:4] = 0
    ref[4000:6000, 4:6] = 0
    ref[6000:8000, 6:8] = 0
    ref[8000:, 8:] = 0
    labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]

    test = numpy.random.rand(10000, 5) + 1
    test[2000:4000, 0] = 0  # B
    test[6000:8000, 1] = 0  # D
    test[:2000, 2] = 0  # A
    test[8000:, 3] = 0  # E
    test[4000:6000, 4] = 0  # C

    expected_labels = ["B", "D", "A", "E", "C"]
    all_features = [str(i) for i in range(10000)]

    output = singler.annotate_single(
        test,
        test_features = all_features,
        ref_data = ref,
        ref_features = all_features,
        ref_labels = labels,
    )
    assert output.column("best") == expected_labels

    # Works correctly with aggregation.
    output = singler.annotate_single(
        test,
        test_features = all_features,
        ref_data = ref,
        ref_features = all_features,
        ref_labels = labels,
        train_args = { "aggregate": True }
    )
    assert output.column("best") == expected_labels

    # Works correctly with some intersection.
    rkeep = list(range(0, ref.shape[0], 2))
    tkeep = list(range(0, ref.shape[0], 3))
    output = singler.annotate_single(
        test[tkeep,:],
        test_features = biocutils.subset_sequence(all_features, tkeep),
        ref_data = ref[rkeep,:],
        ref_features = biocutils.subset_sequence(all_features, rkeep),
        ref_labels = labels
    )
    assert output.column("best") == expected_labels


def test_annotate_single_intersect_block():
    ref = numpy.random.rand(10000, 10)
    ref_features = [str(i) for i in range(10000)]
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = numpy.random.rand(10000, 50)
    test_features = [str(i + 2000) for i in range(10000)]

    output = singler.annotate_single(
        test,
        test_features=test_features,
        ref_data=ref,
        ref_features=ref_features,
        ref_labels=ref_labels,
    )

    built = singler.train_single(ref[2000:,:], ref_labels = ref_labels)
    expected = singler.classify_single(test[:8000,:], built)

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("B") == expected.column("scores").column("B")).all()


def test_annotate_single_intersect_intermingled():
    ref = numpy.random.rand(10000, 10)
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = numpy.random.rand(10000, 50)
    feature_names = [str(i) for i in range(10000)]

    rkeep = list(range(0, ref.shape[0], 2))
    tkeep = list(range(0, ref.shape[0], 3))
    output = singler.annotate_single(
        test[tkeep,:],
        test_features = biocutils.subset_sequence(feature_names, tkeep),
        ref_data = ref[rkeep,:],
        ref_features = biocutils.subset_sequence(feature_names, rkeep),
        ref_labels = ref_labels
    )

    refkeep = list(range(0, ref.shape[0], 6))
    built = singler.train_single(ref[refkeep,:], ref_labels = ref_labels)
    expected = singler.classify_single(test[refkeep,:], built)

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("C") == expected.column("scores").column("C")).all()


def test_annotate_single_intersect_missing():
    ref = numpy.random.rand(10000, 10)
    ref[0:ref.shape[0]:3,:] = numpy.nan 
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = numpy.random.rand(10000, 50)
    test[0:test.shape[0]:5,:] = numpy.nan 
    feature_names = [str(i) for i in range(10000)]

    output = singler.annotate_single(
        test,
        test_features = feature_names,
        ref_data = ref,
        ref_features = feature_names,
        ref_labels = ref_labels,
        test_check_missing = True
    )

    refkeep = numpy.ones(ref.shape[0])
    refkeep[0:ref.shape[0]:3] = False 
    refkeep[0:test.shape[0]:5] = False
    refkeep = numpy.where(refkeep)[0]
    built = singler.train_single(ref[refkeep,:], ref_labels = ref_labels)
    expected = singler.classify_single(test[refkeep,:], built)

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("A") == expected.column("scores").column("A")).all()


def test_annotate_single_intersect_restricted():
    ref = numpy.random.rand(10000, 10)
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = numpy.random.rand(10000, 50)
    feature_names = [str(i) for i in range(10000)]
    restrict_to = feature_names[::2]

    output = singler.annotate_single(
        test[:8000,:],
        test_features = feature_names[:8000],
        ref_data = ref[2000:,:],
        ref_features = feature_names[2000:],
        ref_labels = ref_labels,
        restrict_features = restrict_to
    )

    built = singler.train_single(ref[2000:8000:2,:], ref_labels = ref_labels)
    expected = singler.classify_single(test[2000:8000:2,:], built)

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("E") == expected.column("scores").column("E")).all()


def test_annotate_single_intersect_markers():
    ref = numpy.random.rand(10000, 10)
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = numpy.random.rand(10000, 50)
    feature_names = [str(i) for i in range(10000)]

    markers, named_markers = mock_pairwise_markers(sorted(set(ref_labels)), ref.shape[0], 10, feature_names)

    output = singler.annotate_single(
        test,
        test_features = feature_names,
        ref_data = ref,
        ref_features = feature_names,
        ref_labels = ref_labels,
        train_args = { "markers": named_markers }
    )

    built = singler.train_single(ref, ref_labels = ref_labels, markers = markers)
    expected = singler.classify_single(test, built)

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("E") == expected.column("scores").column("E")).all()
    assert named_markers == built.get_markers(feature_names)


def test_annotate_single_intersect_se():
    ref = summarizedexperiment.SummarizedExperiment({ "logcounts": numpy.random.rand(10000, 10) })
    ref_labels = ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"]
    test = summarizedexperiment.SummarizedExperiment({ "counts": numpy.random.rand(10000, 20) })
    feature_names = [str(i) for i in range(10000)]
    ref.set_row_names(feature_names, in_place = True)
    test.set_row_names(feature_names, in_place = True)

    output = singler.annotate_single(test, ref, ref_labels = ref_labels)
    expected = singler.annotate_single(
        test.get_assay("counts"),
        ref.get_assay("logcounts"),
        test_features = test.get_row_names(),
        ref_features = ref.get_row_names(),
        ref_labels = ref_labels
    )

    assert output.column("best") == expected.column("best")
    assert (output.column("delta") == expected.column("delta")).all()
    assert (output.column("scores").column("D") == expected.column("scores").column("D")).all()
