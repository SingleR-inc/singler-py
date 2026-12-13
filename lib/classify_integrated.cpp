#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"

#include "singlepp/singlepp.hpp"
#include "tatami/tatami.hpp"

#include <vector>
#include <cstdint>
#include <stdexcept>

pybind11::tuple classify_integrated(
    std::uintptr_t test_ptr, 
    pybind11::list results,
    std::uintptr_t built_ptr,
    double quantile,
    bool use_fine_tune,
    double fine_tune_threshold,
    int nthreads
) {
    const auto& test = mattress::cast(test_ptr)->ptr;
    const auto& built = *static_cast<TrainedIntegrated*>(reinterpret_cast<void*>(built_ptr)); 

    // Setting up the previous results.
    const auto num_refs = results.size();
    std::vector<const Label*> previous_results;
    previous_results.reserve(num_refs);
    for (I<decltype(num_refs)> r = 0; r < num_refs; ++r) {
        const auto& curres = results[r].cast<pybind11::array>();
        previous_results.push_back(check_numpy_array<Label>(curres));
    }

    // Setting up outputs.
    const auto ncells = test->ncol();
    auto best = tatami::create_container_of_Index_size<pybind11::array_t<mattress::MatrixIndex> >(ncells);
    auto delta = tatami::create_container_of_Index_size<pybind11::array_t<mattress::MatrixValue> >(ncells);

    singlepp::ClassifyIntegratedBuffers<mattress::MatrixIndex, mattress::MatrixValue> buffers;
    buffers.best = static_cast<mattress::MatrixIndex*>(best.request().ptr);
    buffers.delta = static_cast<mattress::MatrixValue*>(delta.request().ptr);

    auto scores = sanisizer::create<pybind11::list>(num_refs);
    buffers.scores.reserve(num_refs);
    for (I<decltype(num_refs)> l = 0; l < num_refs; ++l) {
        scores[l] = tatami::create_container_of_Index_size<pybind11::array_t<mattress::MatrixValue> >(ncells);
        buffers.scores.push_back(static_cast<mattress::MatrixValue*>(scores[l].template cast<pybind11::array>().request().ptr)); // cast should not make a copy!
    }

    // Running the integrated scoring.
    singlepp::ClassifyIntegratedOptions<double> opts;
    opts.num_threads = nthreads;
    opts.quantile = quantile;
    opts.fine_tune = use_fine_tune;
    opts.fine_tune_threshold = fine_tune_threshold;
    singlepp::classify_integrated(*test, previous_results, built, buffers, opts);

    pybind11::tuple output(3);
    output[0] = best;
    output[1] = scores;
    output[2] = delta;
    return output;
}

void init_classify_integrated(pybind11::module& m) {
    m.def("classify_integrated", &classify_integrated);
}
