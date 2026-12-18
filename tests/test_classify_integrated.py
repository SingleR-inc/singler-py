import singler
import numpy
import pytest


def test_classify_integrated_basic():
    ref1 = numpy.random.rand(10000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    built1 = singler.train_single(ref1, labels1)

    ref2 = numpy.random.rand(10000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    built2 = singler.train_single(ref2, labels2)

    integrated = singler.train_integrated({
        "first": singler.prepare_for_train_integrated(built1),
        "second": singler.prepare_for_train_integrated(built2)
    })

    # Running the full analysis.
    test = numpy.random.rand(10000, 20)
    results1 = singler.classify_single(test, built1)
    results2 = singler.classify_single(test, built2)
    best1 = results1.get_column("best")
    best2 = results2.get_column("best")

    results = singler.classify_integrated(
        test,
        results = { "first": best1, "second": best2 },
        integrated_prebuilt = integrated
    )

    assert results.shape[0] == 20
    assert set(results.get_column("best_reference")) == set(["first", "second"])
    assert list(results.get_column("scores").get_column_names()) == ['first', 'second']
    assert results.get_column("scores").get_column("first").get_column("label") == best1
    assert results.get_column("scores").get_column("second").get_column("label") == best2

    for i, l in enumerate(results.get_column("best_label")):
        assert l == best1[i] or l == best2[i]

    # Same results in parallel.
    presults = singler.classify_integrated(
        test,
        results = { "first": best1, "second": best2 },
        integrated_prebuilt = integrated,
        num_threads = 2
    )
    assert presults.column("best_label") == results.column("best_label")
    assert presults.column("best_reference") == results.column("best_reference")
    assert (presults.column("delta") == results.column("delta")).all()


def test_classify_integrated_sanity():
    numpy.random.seed(42) # ensure we don't get surprised by different results.

    ref1 = numpy.random.rand(1000, 10)
    ref2 = numpy.random.rand(1000, 20)

    ref1[0:100,0:5] += 3
    ref1[200:300,5:10] += 3 
    ref2[100:200,0:10] += 3
    ref2[200:300,10:20] += 3

    lab1 = ["A"] * 5 + ["C"] * 5
    lab2 = ["B"] * 10 + ["C"] * 10

    test = numpy.random.rand(1000, 20)
    test[0:100,0:20:2] += 3 
    test[100:200,1:20:2] += 3

    train1 = singler.train_single(ref1, lab1)
    pred1 = singler.classify_single(test, train1)
    train2 = singler.train_single(ref2, lab2)
    pred2 = singler.classify_single(test, train2)

    integrated = singler.train_integrated({
        "foo": singler.prepare_for_train_integrated(train1),
        "bar": singler.prepare_for_train_integrated(train2)
    })
    results = singler.classify_integrated(
        test,
        results = {
            "foo": pred1.get_column("best"),
            "bar": pred2.get_column("best")
        },
        integrated_prebuilt=integrated,
    )

    assert results.column("best_label") == ["A", "B"] * 10
    assert results.column("best_reference") == ["foo", "bar"] * 10
