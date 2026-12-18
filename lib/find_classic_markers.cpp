#include "utils.h"
#include "mattress.h"

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "tatami/tatami.hpp"
#include "singler_classic_markers/singler_classic_markers.hpp"
#include "sanisizer/sanisizer.hpp"

#include <vector>
#include <cstdint>
#include <stdexcept>

typedef std::uint32_t Block;

pybind11::list find_classic_markers(
    std::uintptr_t ref_data,
    pybind11::array labels,
    Label num_labels,
    std::optional<pybind11::array> maybe_block,
    std::optional<Block> maybe_num_blocks,
    std::optional<std::size_t> de_n,
    int nthreads
) {
    const auto& mat = *(mattress::cast(ref_data)->ptr);
    const auto lptr = check_numpy_array<Label>(labels);
    if (!sanisizer::is_equal(labels.size(), mat.ncol())) {
        throw std::runtime_error("length of labels should equal the number of columns");
    }

    std::vector<std::vector<std::vector<mattress::Index> > > res;
    if (maybe_block.has_value()) {
        singler_classic_markers::ChooseBlockedOptions opts;
        if (de_n.has_value()) {
            opts.number = sanisizer::cast<I<decltype(*(opts.number))> >(*de_n);
        }
        opts.num_threads = nthreads;

        if (!sanisizer::is_equal(maybe_block->size(), mat.ncol())) {
            throw std::runtime_error("length of labels should equal the number of columns");
        }
        const auto bptr = check_numpy_array<Block>(*maybe_block);
        if (!maybe_num_blocks.has_value()) {
            throw std::runtime_error("number of blocks should be provided if 'block' is specified");
        }

        res = singler_classic_markers::choose_blocked_index(mat, lptr, num_labels, bptr, *maybe_num_blocks, opts);

    } else {
        singler_classic_markers::ChooseOptions opts;
        if (de_n.has_value()) {
            opts.number = sanisizer::cast<I<decltype(*(opts.number))> >(*de_n);
        }
        opts.num_threads = nthreads;
        res = singler_classic_markers::choose_index(mat, lptr, num_labels, opts);
    }

    auto output = sanisizer::create<pybind11::list>(num_labels);
    for (I<decltype(num_labels)> l = 0; l < num_labels; ++l) {
        const auto& src = res[l];
        auto dest = sanisizer::create<pybind11::list>(num_labels);
        for (I<decltype(num_labels)> l2 = 0; l2 < num_labels; ++l2) {
            dest[l2] = pybind11::array_t<mattress::Index>(src[l2].size(), src[l2].data());
        }
        output[l] = std::move(dest);
    }

    return output;
}

std::size_t number_of_classic_markers(Label num_labels) {
    return singler_classic_markers::default_number(num_labels);
}

void init_find_classic_markers(pybind11::module& m) {
    m.def("find_classic_markers", &find_classic_markers);
    m.def("number_of_classic_markers", &number_of_classic_markers);
}
