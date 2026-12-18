import singler
import numpy
import biocutils
import pytest


def test_train_single_basic():
    ref = numpy.random.rand(10000, 10)
    labels = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]

    built = singler.train_single(ref, labels)
    assert built.get_labels() == sorted(set(labels))
    assert built.get_num_features() == ref.shape[0]

    assert sorted(built.get_markers().keys()) == built.get_labels()
    collected = set()
    for k, d in built.get_markers().items():
        assert sorted(d.keys()) == built.get_labels()
        for k2, markers in d.items():
            if k == k2:
                assert len(markers) == 0
            else:
                assert len(markers) > 0
                assert min(markers) >= 0
                assert max(markers) < ref.shape[0] 
                collected |= set(markers)

    collected = sorted(collected)
    assert (built.get_subset() == numpy.array(collected)).all()

    # Same results when run in parallel.
    pbuilt = singler.train_single(ref, labels, num_threads=2)
    assert (built.get_subset() == pbuilt.get_subset()).all()
    pmarkers = pbuilt.get_markers()
    for k, d in built.get_markers().items():
        for k2, d2 in d.items():
            assert (d2 == pmarkers[k][k2]).all()


def test_train_single_markers():
    ref = numpy.random.rand(10000, 10)
    labels = ["A", "B", "C", "D", "E", "E", "D", "C", "B", "A"]
    features = [str(i) for i in range(ref.shape[0])]
    markers_idx = singler.get_classic_markers(ref, labels)
    built = singler.train_single(ref, labels, markers = markers_idx)

    markers = singler.get_classic_markers(ref, labels, ref_features = features) 
    assert built.get_markers(features) == markers
    all_subs = set()
    for k, d in built.get_markers().items():
        for k2, d2 in d.items():
            assert (d2 == markers_idx[k][k2]).all()
            all_subs |= set(markers[k][k2])

    subs = built.get_subset(features)
    assert sorted(subs) == sorted(all_subs)

    with pytest.raises(match="out-of-range"):
        markers_idx["A"]["B"][0] = 1000000
        singler.train_single(ref, labels, markers = markers_idx)


def test_train_single_missing_label():
    ref = numpy.random.rand(10000, 10)
    labels = ["A", "B", "C", "D", None, "E", "D", "C", "B", "A"]
    built = singler.train_single(ref, labels)

    keep = []
    for i, l in enumerate(labels):
        if l is not None:
            keep.append(i)
    refbuilt = singler.train_single(ref[:,keep], biocutils.subset(labels, keep))

    assert built.get_num_features() == refbuilt.get_num_features()
    assert built.get_labels() == refbuilt.get_labels()
    assert (built.get_subset() == refbuilt.get_subset()).all()
    refmarkers = refbuilt.get_markers()
    for k, d in built.get_markers().items():
        for k2, d2 in d.items():
            assert (d2 == refmarkers[k][k2]).all()


def test_train_single_scranpy():
    ref = numpy.random.rand(10000, 1000)
    labels = ["A", "B", "C", "D"] * 250

    import scranpy
    effects = scranpy.score_markers(ref, labels, all_pairwise=True)
    groups = effects["group_ids"]

    def verify(ref_markers, effect_sizes, hard_limit, extra):
        all_labels = sorted(list(ref_markers.keys()))
        assert all_labels == sorted(groups)

        for g1, group1 in enumerate(groups):
            current_markers = ref_markers[group1]
            assert all_labels == sorted(list(current_markers.keys()))

            for g2, group2 in enumerate(groups):
                if g1 == g2:
                    assert len(current_markers[group2]) == 0
                else:
                    my_effects = effect_sizes[g2, g1, :]
                    assert len(my_effects) == ref.shape[0]
                    my_markers = current_markers[group2]
                    assert len(my_markers) > 0
                    is_chosen = numpy.zeros(ref.shape[0], dtype = numpy.bool_)
                    is_chosen[my_markers] = True
                    min_chosen = my_effects[is_chosen].min() 
                    assert min_chosen >= my_effects[numpy.logical_not(is_chosen)].max()
                    assert min_chosen > hard_limit
                    if extra is not None:
                        extra(group1, group2, my_markers)

    built = singler.train_single(ref, labels, marker_method="auc")
    verify(built.get_markers(), effects["auc"], 0.5, extra=None)

    built = singler.train_single(ref, labels, marker_method="cohens_d", num_markers = 20)
    def extra_cohen(n, n2, my_markers):
        assert len(my_markers) <= 20
        markerref = ref[my_markers,:]
        left = markerref[:,[n == l for l in labels]].mean(axis=1)
        right = markerref[:,[n2 == l for l in labels]].mean(axis=1)
        assert (left > right).all()
    verify(built.get_markers(), effects["cohens_d"], 0, extra=extra_cohen)


def test_train_single_aggregate():
    ref = numpy.random.rand(10000, 1000)
    labels = ["A", "B", "C", "D"] * 250

    built = singler.train_single(ref, labels)
    aggr = singler.train_single(ref, labels, aggregate=True)
    assert aggr.get_labels() == ["A", "B", "C", "D"]
    assert (aggr.get_subset() == built.get_subset()).all()

    assert sorted(aggr.get_markers().keys()) == aggr.get_labels()
    refmarkers = built.get_markers()
    for k, d in aggr.get_markers().items():
        assert sorted(d.keys()) == aggr.get_labels()
        for k2, d2 in d.items():
            assert (d2 == refmarkers[k][k2]).all()

    aggr_data, _ = aggr._other
    ref_data, _ = built._other
    assert aggr_data.shape[0] == ref_data.shape[0]
    assert aggr_data.shape[1] < ref_data.shape[1]
