#ifndef DEF_H
#define DEF_H

#include <cstdint>
#include <memory>
#include "singlepp/singlepp.hpp"
#include "mattress.h"

typedef std::uint32_t Label;
typedef singlepp::TrainedSingle<mattress::MatrixIndex, mattress::MatrixValue> TrainedSingle;
typedef std::shared_ptr<TrainedSingle> TrainedSinglePointer;
typedef singlepp::TrainedIntegrated<mattress::MatrixIndex> TrainedIntegrated;
typedef std::shared_ptr<TrainedIntegrated> TrainedIntegratedPointer;

#endif
