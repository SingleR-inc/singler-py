import singler
import numpy


def test_train_integrated():
    ref1 = numpy.random.rand(8000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    built1 = singler.train_single(ref1, labels1)

    ref2 = numpy.random.rand(8000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    built2 = singler.train_single(ref2, labels2)

    integrated = singler.train_integrated({
        "first": singler.prepare_for_train_integrated(built1),
        "second": singler.prepare_for_train_integrated(built2)
    })

    assert integrated.get_num_features() == 8000
    assert integrated.get_labels(0) == ["A", "B", "C", "D", "E"]
    assert integrated.get_labels("first") == integrated.get_labels(0) 
    assert integrated.get_labels(1) == ["x", "y", "z"]
    assert integrated.get_labels("second") == integrated.get_labels(1) 
    assert integrated.get_reference_names() == ["first", "second"]

    # Checking the markers and the subset.
    per_labels = {}
    subs = integrated.get_subset()
    markers1 = integrated.get_markers(0)
    accumulated = set()
    top_markers = 10

    for k, d in built1.get_markers().items():
        current_per_label = set()
        for k2, d2 in d.items():
            chosen = set(d2[:top_markers])
            accumulated |= chosen
            current_per_label |= chosen
        assert sorted(list(markers1[k])) == sorted(current_per_label)

    markers2 = integrated.get_markers("second")
    for k, d in built2.get_markers().items():
        current_per_label = set()
        for k2, d2 in d.items():
            chosen = set(d2[:top_markers])
            accumulated |= chosen
            current_per_label |= chosen
        assert sorted(list(markers2[k])) == sorted(current_per_label)

    assert sorted(accumulated) == list(subs)

    # Works in parallel.
    pintegrated = singler.train_integrated(
        {
            "first": singler.prepare_for_train_integrated(built1),
            "second": singler.prepare_for_train_integrated(built2)
        },
        num_threads = 2,
    )
    assert pintegrated.get_labels("first") == integrated.get_labels(0) 
    assert pintegrated.get_labels("second") == integrated.get_labels(1) 
    assert pintegrated.get_reference_names() == integrated.get_reference_names()
    assert (pintegrated.get_subset() == integrated.get_subset()).all()


def test_train_integrated_top():
    ref1 = numpy.random.rand(8000, 10)
    labels1 = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    built1 = singler.train_single(ref1, labels1)

    ref2 = numpy.random.rand(8000, 6)
    labels2 = ["z", "y", "x", "z", "y", "z"]
    built2 = singler.train_single(ref2, labels2)

    integrated = singler.train_integrated({
        "first": singler.prepare_for_train_integrated(built1, top_markers = 5),
        "second": singler.prepare_for_train_integrated(built2, top_markers = None)
    })

    per_labels = {}
    subs = integrated.get_subset()
    markers1 = integrated.get_markers(0)
    accumulated = set()

    for k, d in built1.get_markers().items():
        current_per_label = set()
        for k2, d2 in d.items():
            chosen = set(d2[:5])
            accumulated |= chosen
            current_per_label |= chosen
        assert sorted(list(markers1[k])) == sorted(current_per_label)

    markers2 = integrated.get_markers("second")
    for k, d in built2.get_markers().items():
        current_per_label = set()
        for k2, d2 in d.items():
            chosen = set(d2)
            accumulated |= chosen
            current_per_label |= chosen
        assert sorted(list(markers2[k])) == sorted(current_per_label)

    assert sorted(accumulated) == list(subs)

    assert integrated.get_labels(0) == ["A", "B", "C", "D", "E"]
    assert integrated.get_labels(1) == ["x", "y", "z"]
    assert integrated.get_reference_names() == ["first", "second"]
