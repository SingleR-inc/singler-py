#include "def.h"
#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"
#include "sanisizer/sanisizer.hpp"

#include <vector>
#include <memory>

pybind11::tuple train_single(
    mattress::Index test_nrow,
    pybind11::array intersection_test,
    std::uintptr_t ref_ptr,
    pybind11::array intersection_ref,
    const pybind11::array& labels,
    const pybind11::list& markers,
    int nthreads
) {
    const auto& ref = mattress::cast(ref_ptr)->ptr;

    // Use all available markers; assume subsetting was applied on the Python side.
    singlepp::TrainSingleOptions opts;
    opts.num_threads = nthreads;

    auto NC = ref->ncol();
    if (!sanisizer::is_equal(labels.size(), NC)) {
        throw std::runtime_error("length of 'labels' is equal to the number of columns of 'ref'");
    }

    // Setting up the markers.
    const auto ngroups = markers.size();
    auto markers2 = sanisizer::create<singlepp::Markers<mattress::MatrixIndex> >(ngroups);
    for (I<decltype(ngroups)> m = 0; m < ngroups; ++m) {
        auto curmarkers = markers[m].cast<pybind11::list>();
        auto& curmarkers2 = markers2[m];
        const auto inner_ngroups = curmarkers.size();
        curmarkers2.reserve(inner_ngroups);
        for (I<decltype(inner_ngroups)> n = 0; n < inner_ngroups; ++n) {
            auto seq = curmarkers[n].cast<pybind11::array>();
            auto sptr = check_numpy_array<mattress::MatrixIndex>(seq);
            curmarkers2.emplace_back(sptr, sptr + seq.size());
        }
    }

    // Preparing the features.
    const auto ninter = intersection_test.size();
    if (!sanisizer::is_equal(ninter, intersection_ref.size())) {
        throw std::runtime_error("length of 'intersection_test' and 'intersection_ref' should be the same");
    }

    auto tfptr = check_numpy_array<mattress::Index>(intersection_test);
    auto rfptr = check_numpy_array<mattress::Index>(intersection_ref);
    singlepp::Intersection<mattress::MatrixIndex> inter;
    inter.reserve(ninter);
    for (I<decltype(ninter)> i = 0; i < ninter; ++i) {
        inter.emplace_back(tfptr[i], rfptr[i]);
    }

    // Building the indices.
    std::vector<mattress::Index> ref_subset;
    auto built = singlepp::train_single(
        test_nrow,
        inter,
        *ref,
        check_numpy_array<Label>(labels),
        std::move(markers2),
        &ref_subset,
        opts
    );

    pybind11::tuple output(2);
    output[0] = TrainedSinglePointer(new decltype(built)(std::move(built)));
    output[1] = sanisizer::create<pybind11::array_t<mattress::Index> >(ref_subset.size(), ref_subset.data());
    return output;
}

Label get_num_labels_from_single_reference(const TrainedSinglePointer& ptr) {
    return ptr->num_labels();
}

void init_train_single(pybind11::module& m) {
    m.def("train_single", &train_single);
    m.def("get_num_labels_from_single_reference", &get_num_labels_from_single_reference);
}
