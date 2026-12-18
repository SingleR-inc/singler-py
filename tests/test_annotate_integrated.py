import singler
import numpy
import biocutils
import summarizedexperiment

from utils import mock_pairwise_markers


def test_annotate_integrated_sanity():
    numpy.random.seed(6969) # ensure we don't get surprised by different results.

    ref1 = numpy.random.rand(1000, 10)
    ref2 = numpy.random.rand(1000, 20)
    all_features = ["GENE_" + str(i) for i in range(ref1.shape[0])]

    ref1[0:100,1:5] += 5
    ref1[200:300,6:10] += 5
    ref2[100:200,1:10] += 5
    ref2[200:300,11:20] += 5

    labels1 = ["A"] * 5 + ["C"] * 5
    labels2 = ["B"] * 10 + ["C"] * 10

    test = numpy.random.rand(1000, 20)
    test[0:100,0:20:2] += 5
    test[100:200,1:20:2] += 5

    all_res = singler.annotate_integrated(
        test,
        test_features = all_features,
        references = {
            "FOO": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = all_features),
            "BAR": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = all_features)
        }
    )
    single_results = all_res["single"]
    assert single_results.get_column_names().as_list() == ["FOO", "BAR"]
    integrated_results = all_res["integrated"]
    assert integrated_results.column("best_label") == ["A", "B"] * 10
    assert integrated_results.column("best_reference") == ["FOO", "BAR"] * 10

    # Testing with some intersections.
    tkeep = list(range(0, ref1.shape[0], 5))
    rkeep1 = list(range(0, ref1.shape[0], 2))
    rkeep2 = list(range(0, ref2.shape[0], 3))
    all_res2 = singler.annotate_integrated(
        test[tkeep,:],
        test_features = biocutils.subset(all_features, tkeep),
        references = {
            "FOO": singler.prepare_for_annotate_integrated(ref1[rkeep1,:], labels1, ref_features = biocutils.subset(all_features, rkeep1)),
            "BAR": singler.prepare_for_annotate_integrated(ref2[rkeep2,:], labels2, ref_features = biocutils.subset(all_features, rkeep2))
        }
    )
    integrated_results2 = all_res2["integrated"]
    assert integrated_results2.column("best_label") == ["A", "B"] * 10
    assert integrated_results2.column("best_reference") == ["FOO", "BAR"] * 10


def test_annotate_integrated_intersected():
    all_features = [str(i) for i in range(10000)]

    ref1 = numpy.random.rand(8000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    features1 = [all_features[i] for i in range(8000)]

    ref2 = numpy.random.rand(8000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    features2 = [all_features[i] for i in range(2000, 10000)]

    test_features = [all_features[i] for i in range(0, 10000, 2)]
    test = numpy.random.rand(len(test_features), 50)

    res = singler.annotate_integrated(
        test,
        test_features = test_features,
        references = {
            "foo": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = features1),
            "bar": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = features2)
        }
    )

    # Computing everything from scratch.
    trained1 = singler.train_single(ref1[2000::2,:], labels1)
    trained2 = singler.train_single(ref2[:6000:2,:], labels2)

    subtest = test[1000:4000,:]
    res1 = singler.classify_single(subtest, trained1)
    res2 = singler.classify_single(subtest, trained2)

    itrained = singler.train_integrated({
        "foo": singler.prepare_for_train_integrated(trained1),
        "bar": singler.prepare_for_train_integrated(trained2),
    })
    ires = singler.classify_integrated(
        subtest, 
        {
            "foo": res1.get_column("best"),
            "bar": res2.get_column("best")
        },
        itrained
    )

    assert res.get_column("integrated").get_column("best_reference") == ires.get_column("best_reference")
    assert res.get_column("integrated").get_column("best_label") == ires.get_column("best_label")
    assert (res.get_column("integrated").get_column("delta") == ires.get_column("delta")).all()


def test_annotate_integrated_restricted():
    all_features = [str(i) for i in range(10000)]

    ref1 = numpy.random.rand(8000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    features1 = [all_features[i] for i in range(8000)]

    ref2 = numpy.random.rand(8000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    features2 = [all_features[i] for i in range(2000, 10000)]

    test_features = [all_features[i] for i in range(0, 10000, 2)]
    test = numpy.random.rand(len(test_features), 50)

    restrict_to = [all_features[i] for i in range(0, 10000, 5)]
    res = singler.annotate_integrated(
        test,
        test_features = test_features,
        restrict_features = restrict_to,
        references = {
            "foo": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = features1),
            "bar": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = features2)
        }
    )

    # Computing everything from scratch.
    trained1 = singler.train_single(ref1[2000::10,:], labels1)
    trained2 = singler.train_single(ref2[:6000:10,:], labels2)

    subtest = test[1000:4000:5,:]
    res1 = singler.classify_single(subtest, trained1)
    res2 = singler.classify_single(subtest, trained2)

    itrained = singler.train_integrated({
        "foo": singler.prepare_for_train_integrated(trained1),
        "bar": singler.prepare_for_train_integrated(trained2),
    })
    ires = singler.classify_integrated(
        subtest, 
        {
            "foo": res1.get_column("best"),
            "bar": res2.get_column("best")
        },
        itrained
    )

    assert res.get_column("integrated").get_column("best_reference") == ires.get_column("best_reference")
    assert res.get_column("integrated").get_column("best_label") == ires.get_column("best_label")
    assert (res.get_column("integrated").get_column("delta") == ires.get_column("delta")).all()


def test_annotate_integrated_missing():
    all_features = [str(i) for i in range(10000)]

    ref1 = numpy.random.rand(10000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    ref1[0:ref1.shape[0]:3,:] = numpy.nan 

    ref2 = numpy.random.rand(10000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    ref2[0:ref2.shape[0]:5,:] = numpy.nan 

    test = numpy.random.rand(10000, 50)
    test[0:test.shape[0]:2,:] = numpy.nan 

    res = singler.annotate_integrated(
        test,
        test_features = all_features,
        references = {
            "foo": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = all_features),
            "bar": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = all_features)
        },
        test_check_missing = True
    )

    # Computing everything from scratch.
    refkeep = numpy.ones(10000)
    refkeep[0:ref1.shape[0]:3] = False 
    refkeep[0:ref2.shape[0]:5] = False
    refkeep[0:test.shape[0]:2] = False
    refkeep = numpy.where(refkeep)[0]

    trained1 = singler.train_single(ref1[refkeep,:], labels1)
    trained2 = singler.train_single(ref2[refkeep,:], labels2)

    subtest = test[refkeep,:]
    res1 = singler.classify_single(subtest, trained1)
    res2 = singler.classify_single(subtest, trained2)

    itrained = singler.train_integrated({
        "foo": singler.prepare_for_train_integrated(trained1),
        "bar": singler.prepare_for_train_integrated(trained2),
    })
    ires = singler.classify_integrated(
        subtest, 
        {
            "foo": res1.get_column("best"),
            "bar": res2.get_column("best")
        },
        itrained
    )

    assert res.get_column("integrated").get_column("best_reference") == ires.get_column("best_reference")
    assert res.get_column("integrated").get_column("best_label") == ires.get_column("best_label")
    assert (res.get_column("integrated").get_column("delta") == ires.get_column("delta")).all()


def test_annotate_integrated_markers():
    all_features = [str(i) for i in range(10000)]

    ref1 = numpy.random.rand(10000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    ref2 = numpy.random.rand(10000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    test = numpy.random.rand(10000, 50)

    markers1, named_markers1 = mock_pairwise_markers(sorted(set(labels1)), ref1.shape[0], 30, all_features)
    markers2, named_markers2 = mock_pairwise_markers(sorted(set(labels2)), ref2.shape[0], 20, all_features)

    res = singler.annotate_integrated(
        test,
        test_features = all_features,
        references = {
            "foo": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = all_features, train_single_args = { "markers": named_markers1 }),
            "bar": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = all_features, train_single_args = { "markers": named_markers2 })
        },
        test_check_missing = True
    )

    # Computing everything from scratch.
    trained1 = singler.train_single(ref1, labels1, markers = markers1)
    trained2 = singler.train_single(ref2, labels2, markers = markers2)

    res1 = singler.classify_single(test, trained1)
    res2 = singler.classify_single(test, trained2)

    itrained = singler.train_integrated({
        "foo": singler.prepare_for_train_integrated(trained1),
        "bar": singler.prepare_for_train_integrated(trained2),
    })
    ires = singler.classify_integrated(
        test, 
        {
            "foo": res1.get_column("best"),
            "bar": res2.get_column("best")
        },
        itrained
    )

    assert res.get_column("integrated").get_column("best_reference") == ires.get_column("best_reference")
    assert res.get_column("integrated").get_column("best_label") == ires.get_column("best_label")
    assert (res.get_column("integrated").get_column("delta") == ires.get_column("delta")).all()


def test_annotate_integrated_se():
    all_features = [str(i) for i in range(10000)]

    ref1 = summarizedexperiment.SummarizedExperiment({ "logcounts": numpy.random.rand(10000, 10) })
    ref1.set_row_names(all_features, in_place = True)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]

    ref2 = summarizedexperiment.SummarizedExperiment({ "logcounts": numpy.random.rand(10000, 6) })
    ref2.set_row_names(all_features, in_place = True)
    labels2 = ["z", "y", "x", "z", "y", "z"]

    test = summarizedexperiment.SummarizedExperiment({ "counts": numpy.random.rand(10000, 50) })
    test.set_row_names(all_features, in_place = True)

    references = {
        "foo": singler.prepare_for_annotate_integrated(ref1, labels1, ref_features = all_features),
        "bar": singler.prepare_for_annotate_integrated(ref2, labels2, ref_features = all_features)
    }
    res = singler.annotate_integrated(test, references = references)
    expected = singler.annotate_integrated(test.get_assay(0), test_features = all_features, references = references)

    assert res.get_column("integrated").get_column("best_reference") == expected.get_column("integrated").get_column("best_reference")
    assert res.get_column("integrated").get_column("best_label") == expected.get_column("integrated").get_column("best_label")
    assert (res.get_column("integrated").get_column("delta") == expected.get_column("integrated").get_column("delta")).all()
