#pragma once

#include <cstdint>

namespace main1 {

enum class Check : uint8_t {
    Pending = 0, Pass = 1, IoError = 2, Mismatch = 3, Timeout = 4,
};

}  // namespace main1
