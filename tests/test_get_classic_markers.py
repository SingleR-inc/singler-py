import numpy
import singler
import biocutils
import summarizedexperiment


def test_get_classic_markers_simple():
    ref = numpy.random.rand(10000, 10)
    labels = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]

    all_labels = sorted(set(labels))
    markers = singler.get_classic_markers(ref, labels)
    assert sorted(markers.keys()) == all_labels

    for k, d in markers.items():
        assert sorted(d.keys()) == all_labels
        for k2, d2 in d.items():
            if k == k2:
                assert len(d2) == 0
                continue
            expected = singler.number_of_classic_markers(len(all_labels))
            assert len(d2) == expected
            assert expected < ref.shape[0]
            for m in d2:
                assert m >= 0 and m < ref.shape[0]

    features = [str(i) for i in range(ref.shape[0])]
    fmarkers = singler.get_classic_markers(ref, labels, ref_features = features)
    for k, d in fmarkers.items():
        for k2, d2 in d.items():
            assert d2 == biocutils.subset(features, markers[k][k2])


def test_get_classic_markers_medians():
    ref = numpy.random.rand(10000, 10)
    labels = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    features = [str(i) for i in range(ref.shape[0])]
    markers = singler.get_classic_markers(ref, labels, ref_features = features)

    averaged = (ref[:, 0:5] + ref[:, [9, 8, 7, 6, 5]]) / 2
    ave_markers = singler.get_classic_markers(averaged, ["A", "B", "C", "D", "E"], ref_features = features)
    assert markers == ave_markers


def test_get_classic_markers_batch():
    features = [str(i) for i in range(10000)]

    ref1 = numpy.random.rand(10000, 5)
    labels1 = ["A", "B", "C", "D", "E"]
    markers1 = singler.get_classic_markers(ref1, labels1, ref_features = features, num_markers = 50)

    ref2 = numpy.random.rand(10000, 3)
    labels2 = ["B", "D", "F"]
    markers2 = singler.get_classic_markers(ref2, labels2, ref_features = features, num_markers = 50)

    averaged = (ref1[:, [1, 3]] + ref2[:, [0, 1]]) / 2
    ave_markers = singler.get_classic_markers(averaged, ["B", "D"], ref_features = features, num_markers = 50)

    combined_markers = singler.get_classic_markers(
        numpy.concat((ref1, ref2), axis = 1),
        labels1 + labels2,
        ref_features = features,
        block = [0] * ref1.shape[1] + [1] * ref2.shape[1],
        num_markers = 50
    )

    for k in ["A", "C", "E"]:
        for k2 in ["A", "B", "C", "D", "E"]:
            assert combined_markers[k][k2] == markers1[k][k2]
            assert combined_markers[k2][k] == markers1[k2][k]
        assert len(combined_markers["F"][k]) == 0
        assert len(combined_markers[k]["F"]) == 0

    for k in ["B", "D"]:
        for k2 in ["B", "D"]:
            assert combined_markers[k][k2] == ave_markers[k][k2]
            assert combined_markers[k2][k] == ave_markers[k2][k]
        assert combined_markers[k]["F"] == markers2[k]["F"]
        assert combined_markers["F"][k] == markers2["F"][k]


def test_get_classic_markers_se():
    features = [str(i) for i in range(10000)]
    labels = ["A", "B", "C", "D", "E"]

    ref = numpy.random.rand(10000, 5)
    se = summarizedexperiment.SummarizedExperiment({ "logcounts": ref }, row_names = features)
    markers = singler.get_classic_markers(se, labels)

    ref = singler.get_classic_markers(ref, labels, ref_features = features)
    assert ref == markers


def test_get_classic_markers_missing():
    features = [str(i) for i in range(10000)]
    labels = ["A", "B", "C", "D", "E"]

    ref = numpy.random.rand(10000, 5)
    ref[0,0] = numpy.nan
    ref[9999,4] = numpy.nan

    se = summarizedexperiment.SummarizedExperiment({ "logcounts": ref }, row_names = features)
    markers = singler.get_classic_markers(se, labels)

    ref = singler.get_classic_markers(ref[1:9999,:], labels, ref_features = features[1:9999])
    assert ref == markers
