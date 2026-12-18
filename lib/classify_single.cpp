#include "utils.h"
#include "mattress.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"
#include "pybind11/pybind11.h"

#include <vector>
#include <cstdint>
#include <stdexcept>

pybind11::tuple classify_single(    
    std::uintptr_t test_ptr,
    std::uintptr_t built_ptr,
    double quantile,
    bool use_fine_tune,
    double fine_tune_threshold,
    int nthreads
) {
    const auto& test = mattress::cast(test_ptr)->ptr;
    const auto& built = *static_cast<TrainedSingle*>(reinterpret_cast<void*>(built_ptr));

    // Setting up outputs.
    const auto ncells = test->ncol();
    auto best = tatami::create_container_of_Index_size<pybind11::array_t<Label> >(ncells);
    auto delta = tatami::create_container_of_Index_size<pybind11::array_t<mattress::Value> >(ncells);

    singlepp::ClassifySingleBuffers<mattress::Index, mattress::Value> buffers;
    buffers.best = static_cast<mattress::Index*>(best.request().ptr);
    buffers.delta = static_cast<mattress::Value*>(delta.request().ptr);

    const auto nlabels = built.num_labels();
    auto scores = sanisizer::create<pybind11::list>(nlabels);
    buffers.scores.reserve(nlabels);
    for (I<decltype(nlabels)> l = 0; l < nlabels; ++l) {
        scores[l] = tatami::create_container_of_Index_size<pybind11::array_t<mattress::Value> >(ncells);
        buffers.scores.push_back(static_cast<mattress::Value*>(scores[l].template cast<pybind11::array>().request().ptr)); // cast should not make a copy.
    }

    // Running the analysis.
    singlepp::ClassifySingleOptions opts;
    opts.num_threads = nthreads;
    opts.quantile = quantile;
    opts.fine_tune = use_fine_tune;
    opts.fine_tune_threshold = fine_tune_threshold;
    singlepp::classify_single(*test, built, buffers, opts);

    pybind11::tuple output(3);
    output[0] = best;
    output[1] = scores;
    output[2] = delta;
    return output;
}

void init_classify_single(pybind11::module& m) {
    m.def("classify_single", &classify_single);
}
