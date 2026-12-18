import numpy
import biocutils

def mock_pairwise_markers(labels, num_genes, num_markers, feature_names):
    markers = {}
    named_markers = {}
    for l1 in labels: 
        submarkers = {}
        named_submarkers = {}
        for l2 in labels: 
            if l1 == l2:
                submarkers[l2] = []
                named_submarkers[l2] = []
            else:
                submarkers[l2] = numpy.random.choice(num_genes, num_markers)
                named_submarkers[l2] = biocutils.subset(feature_names, submarkers[l2])
        markers[l1] = submarkers
        named_markers[l1] = named_submarkers
    return markers, named_markers
