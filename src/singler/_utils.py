from typing import Sequence, Tuple, Union

import biocutils
import numpy
import delayedarray
import summarizedexperiment
import mattress
import warnings


def _stable_intersect(*args) -> list:
    nargs = len(args)
    if nargs == 0:
        return []

    occurrences = {}
    for f in args[0]:
        if f is not None and f not in occurrences:
            occurrences[f] = [1, 0]

    for i in range(1, len(args)):
        for f in args[i]:
            if f is not None and f in occurrences:
                state = occurrences[f]
                if state[1] < i:
                    state[0] += 1
                    state[1] = i

    output = []
    for f in args[0]:
        if f is not None and f in occurrences:
            state = occurrences[f]
            if state[0] == nargs and state[1] >= 0:
                output.append(f)
                state[1] = -1  # avoid duplicates

    return output


def _extract_from_se(x, features, assay_type: str, fail_unnamed: bool = True) -> tuple:
    if isinstance(x, summarizedexperiment.SummarizedExperiment):
        if features is None and x.get_row_names() is not None:
            features = x.get_row_names().as_list()
        x = x.assay(assay_type)

    curshape = x.shape
    if len(curshape) != 2:
        raise ValueError("expected a matrix")

    if features is not None:
        if curshape[0] != len(features):
            raise ValueError("number of rows in the input matrix should be equal to the number of features")
    elif fail_unnamed:
        raise ValueError("feature names should not be None")
    return x, features


def _clean_matrix(data, features, check_missing, num_threads):
    if not check_missing:
        return data, features, None

    ptr = mattress.initialize(data)
    retain = ptr.nan_count(True, num_threads=num_threads) == 0
    if retain.all():
        return data, features, None

    retain = biocutils.which(retain)
    subdata = delayedarray.DelayedArray(data)[retain, :]
    subfeat = biocutils.subset(features, retain)
    return subdata, subfeat, retain


def _to_dict(obj, objname, keyname):
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, biocutils.NamedList):
        return obj.as_dict()
    raise ValueError("'" + objname + "' should be a dictionary where the keys are " + keyname)
