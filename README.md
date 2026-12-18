[![PyPI-Server](https://img.shields.io/pypi/v/singler.svg)](https://pypi.org/project/singler/)
[![Monthly Downloads](https://static.pepy.tech/badge/singler/month)](https://pepy.tech/project/singler)
![Unit tests](https://github.com/SingleR-inc/singler-py/actions/workflows/run-tests.yml/badge.svg)

# Python bindings for SingleR

## Overview

This package provides Python bindings to the [C++ implementation](https://github.com/SingleR-inc/singlepp) of the [**SingleR** method](https://github.com/SingleR-inc/SingleR),
originally developed by [Aran et al. (2019)](https://www.nature.com/articles/s41590-018-0276-y).
It is designed to annotate cell types by matching cells to known references based on their expression profiles.
So kind of like Tinder, but for cells.

## Quick start

Firstly, let's load in an example dataset.
Any [`SummarizedExperiment`](https://github.com/biocpy/SummarizedExperiment) can be used here;
we'll use Zeisel's famous mouse brain dataset.

```python
import scrnaseq
sce = scrnaseq.fetch_dataset("zeisel-brain-2015", "2023-12-14", realize_assays=True)
```

Now, we fetch a suitable mouse reference from the [**celldex**](https://pypi.org/project/celldex) package:

```python
import celldex
ref_data = celldex.fetch_reference("mouse_rnaseq", "2024-02-26", realize_assays=True)
```

We annotate each cell in `sce` against the chosen reference.
This yields a data frame that contains all of the assignments and the scores for each label.

```python
import singler
results = singler.annotate_single(
    test_data = sce,
    ref_data = ref_data,
    ref_labels = ref_data.get_column_data().column("label.main"),
)
```

## Calling low-level functions

The `annotate_single()` function is a convenient wrapper around a number of lower-level functions in **singler**.
Advanced users may prefer to build the reference and run the classification separately.
This allows us to re-use the same reference for multiple datasets without repeating the build step.

```python
import biocutils
common = biocutils.intersect(sce.get_row_names(), ref_data.get_row_names())

built = singler.train_single(
    ref_data = ref_data[biocutils.match(common, ref_data.get_row_names()),:].get_assay("logcounts"),
    ref_labels = ref_data.get_column_data().column("label.main")
)
```

Then, we apply the pre-built reference to the test dataset to obtain our label assignments.
This can be repeated with different datasets that have the same features as `common`.

```python
output = singler.classify_single(
    sce[biocutils.match(common, sce.get_row_names()),:].get_assay(0),
    ref_prebuilt = built
)
```

## Integrating labels across references

We can use annotations from multiple references through the `annotate_integrated()` function.
This annotates the test dataset against each reference individually to obtain the best per-reference label,
and then it compares across references to find the best label from all references.

```python
import singler
import celldex
ref1 = celldex.fetch_reference("mouse_rnaseq", "2024-02-26", realize_assays=True)
ref2 = celldex.fetch_reference("immgen", "2024-02-26", realize_assays=True)

integrated_res = singler.annotate_integrated(
    sce,
    references = {
        "mouse": singler.prepare_for_annotate_integrated(ref1, ref1.get_column_data()["label.main"]),
        "immgen": singler.prepare_for_annotate_integrated(ref2, ref2.get_column_data()["label.main"])
    }
)
```

The `best_label` column contains the best label for each cell across all references,
while `best_reference` specifies the reference that contains the best label.
