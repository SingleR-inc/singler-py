from singler._utils import  _stable_intersect, _clean_matrix, _to_dict

import numpy
import summarizedexperiment
import pytest
import biocutils


def test_intersect():
    out = _stable_intersect(["B", "C", "A", "D", "E"], ["A", "C", "E"])
    assert out == ["C", "A", "E"]

    out = _stable_intersect(["B", "C", "A", "D", "E"], ["A", "C", "E"], ["E", "A"])
    assert out == ["A", "E"]

    out = _stable_intersect(["B", "B", "C", "A", "D", "D", "E"], ["A", "A", "C", "E", "F", "F"])
    assert out == ["C", "A", "E"]

    out = _stable_intersect(["B", None, "C", "A", None, "D", "E"], ["A", None, "C", "E", None, "F"])
    assert out == ["C", "A", "E"]

    assert _stable_intersect() == []


def test_clean_matrix():
    out = numpy.random.rand(20, 10)
    features = ["FEATURE_" + str(i) for i in range(out.shape[0])]

    out2, feats, keep = _clean_matrix(out, features, check_missing=True, num_threads=1)
    assert feats == features
    assert (out2[1, :] == out[1, :]).all()
    assert (out2[:, 2] == out[:, 2]).all()
    assert keep is None

    out2, feats, keep = _clean_matrix(out, features,  check_missing=False, num_threads=1)
    assert feats == features
    assert (out2[3, :] == out[3, :]).all()
    assert (out2[:, 4] == out[:, 4]).all()
    assert keep is None

    tmp = numpy.copy(out)
    tmp[0, 5] = numpy.nan
    out2, feats, keep = _clean_matrix(tmp, features, check_missing=True, num_threads=1)
    assert feats == features[1:]
    assert (out2[:, 4] == out[1:, 4]).all()
    assert list(keep) == list(range(1, 20))


def test_to_dict():
    a = { "a": 2 }
    assert _to_dict(a, "foo", "bars") == a

    b = biocutils.NamedList([2], ["a"])
    assert _to_dict(b, "foo", "bars") == a

    with pytest.raises(match="foo"):
        assert _to_dict([], "foo", "bar")
