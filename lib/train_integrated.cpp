#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"

#include <cstdint>
#include <vector>
#include <memory>

std::uintptr_t train_integrated(
    mattress::Index test_nrow,
    pybind11::list test_features,
    pybind11::list references,
    pybind11::list ref_features,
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

        singlepp::Intersection<mattress::MatrixIndex> curinter;
        {
            const auto& test_ids = test_features[r].cast<pybind11::array>();
            const auto& ref_ids = ref_features[r].cast<pybind11::array>();
            const auto ninter = test_ids.size();
            if (!sanisizer::is_equal(ninter, ref_ids.size())) {
                throw std::runtime_error("length of each entry of 'test_features' and 'ref_features' should be the same");
            }
            const auto* test_ids_ptr = check_numpy_array<mattress::MatrixIndex>(test_ids);
            const auto* ref_ids_ptr = check_numpy_array<mattress::MatrixIndex>(ref_ids);
            curinter.reserve(ninter);
            for (I<decltype(ninter)> i = 0; i < ninter; ++i) {
                curinter.emplace_back(test_ids_ptr[i], ref_ids_ptr[i]);
            }
        }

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

        inputs.push_back(singlepp::prepare_integrated_input<mattress::Index, mattress::Value>(
            test_nrow,
            std::move(curinter),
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

void init_train_integrated(pybind11::module& m) {
    m.def("train_integrated", &train_integrated);
}
