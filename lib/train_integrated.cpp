#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"

#include <cstdint>
#include <vector>
#include <memory>

std::uintptr_t train_integrated(
    pybind11::list references,
    pybind11::list labels,
    pybind11::list markers,
    int nthreads
) {
    const auto nrefs = references.size();
    std::vector<singlepp::TrainIntegratedInput<mattress::MatrixValue, mattress::MatrixIndex, Label> > inputs;
    inputs.reserve(nrefs);

    for (I<decltype(nrefs)> r = 0; r < nrefs; ++r) {
        const auto& curref = mattress::cast(references[r].cast<std::uintptr_t>())->ptr;
        const auto& curlabels = labels[r].cast<pybind11::array>();

        singlepp::PerLabelMarkers<mattress::Index> curmarkers;
        {
            const auto mlist = markers[r].cast<pybind11::list>();
            const auto nlabels = mlist.size();
            curmarkers.reserve(nlabels);
            for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
                const auto current = mlist[l].template cast<pybind11::array>();
                const auto curptr = check_numpy_array<mattress::MatrixIndex>(current);
                curmarkers.emplace_back(curptr, curptr + current.size());
            }
        }

        inputs.push_back(singlepp::prepare_integrated_input<mattress::Value, mattress::Index>(
            curref,
            check_numpy_array<Label>(curlabels),
            std::move(curmarkers)
        ));
    }

    singlepp::TrainIntegratedOptions opts;
    opts.num_threads = nthreads;
    auto finished = singlepp::train_integrated(std::move(inputs), opts);

    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(new TrainedIntegrated(std::move(finished))));
}

auto num_features_for_integrated_reference(std::uintptr_t ptr) {
    const auto& built = *static_cast<TrainedIntegrated*>(reinterpret_cast<void*>(ptr));
    return built.num_genes();
}

pybind11::array fetch_subset_from_integrated_reference(std::uintptr_t ptr) {
    const auto& built = *static_cast<TrainedIntegrated*>(reinterpret_cast<void*>(ptr));
    const auto& sub = built.subset();
    return sanisizer::create<pybind11::array_t<mattress::Index> >(sub.size(), sub.data());
}

pybind11::list fetch_markers_from_integrated_reference(std::uintptr_t ptr, std::size_t r) {
    const auto& built = *static_cast<TrainedIntegrated*>(reinterpret_cast<void*>(ptr));
    const auto& sub = built.subset();
    const auto& markers = built.markers(r);

    const auto nlabels = markers.size();
    auto output = sanisizer::create<pybind11::list>(nlabels);
    for (I<decltype(nlabels)> g = 0; g < nlabels; ++g) {
        const auto& ivec = markers[g];
        const auto nmarkers = ivec.size();
        auto ovec = sanisizer::create<pybind11::array_t<mattress::Index> >(nmarkers);
        auto optr = static_cast<mattress::Index*>(ovec.request().ptr);
        for (I<decltype(nmarkers)> m = 0; m < nmarkers; ++m) {
            optr[m] = sub[ivec[m]];
        }
        output[g] = std::move(ovec);
    }

    return output;
}

void free_integrated_reference(std::uintptr_t ptr) {
    delete static_cast<TrainedIntegrated*>(reinterpret_cast<void*>(ptr));
}

pybind11::list consolidate_markers_from_single_reference(std::uintptr_t ptr, std::optional<std::size_t> top) {
    const auto& built = *static_cast<TrainedSingle*>(reinterpret_cast<void*>(ptr));
    const auto& sub = built.subset();
    const auto& markers = built.markers();

    const auto nlabels = markers.size();
    auto output = sanisizer::create<pybind11::list>(nlabels);
    auto used = sanisizer::create<std::vector<unsigned char> >(built.num_genes());
    std::vector<mattress::Index> store;

    for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
        for (const auto& curmarkers : markers[l]) {
            auto in_use = curmarkers.size();
            if (top.has_value()) {
                in_use = sanisizer::min(*top, in_use);
            }
            for (I<decltype(in_use)> i = 0; i < in_use; ++i) {
                const auto actual = sub[curmarkers[i]];
                if (used[actual] == 0) {
                    used[actual] = 1;
                    store.push_back(actual);
                }
            }
        }

        output[l] = sanisizer::create<pybind11::array_t<mattress::Index> >(store.size(), store.data());
        for (auto s : store) {
            used[s] = 0;
        }
        store.clear();
    }

    return output;
}

void init_train_integrated(pybind11::module& m) {
    m.def("train_integrated", &train_integrated);
    m.def("num_features_for_integrated_reference", &num_features_for_integrated_reference);
    m.def("fetch_subset_from_integrated_reference", &fetch_subset_from_integrated_reference);
    m.def("fetch_markers_from_integrated_reference", &fetch_markers_from_integrated_reference);
    m.def("free_integrated_reference", &free_integrated_reference);
    m.def("consolidate_markers_from_single_reference", &consolidate_markers_from_single_reference);
}
