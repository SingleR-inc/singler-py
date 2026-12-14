#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"
#include "sanisizer/sanisizer.hpp"

#include <vector>
#include <memory>
#include <cstdint>

std::uintptr_t train_single(
    std::uintptr_t ref_ptr,
    pybind11::array labels,
    pybind11::list markers,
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

    // Building the indices.
    auto built = singlepp::train_single(
        *ref,
        check_numpy_array<Label>(labels),
        std::move(markers2),
        opts
    );

    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(new decltype(built)(std::move(built))));
}

pybind11::array fetch_subset_from_single_reference(std::uintptr_t ptr) {
    const auto& built = *static_cast<TrainedSingle*>(reinterpret_cast<void*>(ptr));
    const auto& sub = built.subset();
    return sanisizer::create<pybind11::array_t<mattress::Index> >(sub.size(), sub.data());
}

pybind11::list fetch_markers_from_single_reference(std::uintptr_t ptr) {
    const auto& built = *static_cast<TrainedSingle*>(reinterpret_cast<void*>(ptr));
    const auto& sub = built.subset();
    const auto& markers = built.markers();

    const auto nlabels1 = markers.size();
    auto output1 = sanisizer::create<pybind11::list>(nlabels1);
    for (I<decltype(nlabels1)> g1 = 0; g1 < nlabels1; ++g1) {
        const auto nlabels2 = markers[g1].size();
        auto output2 = sanisizer::create<pybind11::list>(nlabels2);

        for (I<decltype(nlabels2)> g2 = 0; g2 < nlabels2; ++g2) {
            const auto& ivec = markers[g1][g2];
            const auto nmarkers = ivec.size();
            auto ovec = sanisizer::create<pybind11::array_t<mattress::Index> >(nmarkers);
            auto optr = static_cast<mattress::Index*>(ovec.request().ptr);

            for (I<decltype(nmarkers)> m = 0; m < nmarkers; ++m) {
                optr[m] = sub[ivec[m]];
            }
            output2[g2] = std::move(ovec);
        }
        output1[g1] = std::move(output2);
    }

    return output1;
}

void free_single_reference(std::uintptr_t ptr) {
    delete static_cast<TrainedSingle*>(reinterpret_cast<void*>(ptr));
}

void init_train_single(pybind11::module& m) {
    m.def("train_single", &train_single);
    m.def("fetch_subset_from_single_reference", &fetch_subset_from_single_reference);
    m.def("fetch_markers_from_single_reference", &fetch_markers_from_single_reference);
    m.def("free_single_reference", &free_single_reference);
}
