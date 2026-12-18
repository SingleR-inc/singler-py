import singler
import celldex
import scrnaseq
from biocframe import BiocFrame

def test_celldex_single():
    sce = scrnaseq.fetch_dataset("zeisel-brain-2015", "2023-12-14", realize_assays=True)
    immgen_ref = celldex.fetch_reference("mouse_rnaseq", "2024-02-26", realize_assays=True)

    matches = singler.annotate_single(
        test_data=sce,
        ref_data=immgen_ref,
        ref_labels=immgen_ref.get_column_data().column("label.main"),
    )
    assert isinstance(matches, BiocFrame)
    assert len(matches.get_metadata()["used"]) > 0


def text_celldex_integrated():
    sce = scrnaseq.fetch_dataset("zeisel-brain-2015", "2023-12-14", realize_assays=True)

    ref1 = celldex.fetch_reference("mouse_rnaseq", "2024-02-26", realize_assays=True)
    ref2 = celldex.fetch_reference("immgen", "2024-02-26", realize_assays=True)

    res = singler.annotate_integrated(
        test_data = sce,
        references = {
            "mouse": singler.prepare_for_annotate_integrated(ref1, ref1.get_column_data()["label.main"]),
            "imm": singler.prepare_for_annotate_integrated(ref2, ref2.get_column_data()["label.main"])
        },
        num_threads = 2
    )
    assert res["single"].get_column_names().as_list() == ["mouse", "imm"]
    assert isinstance(res["integrated"], BiocFrame)
