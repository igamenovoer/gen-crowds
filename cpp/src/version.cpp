#include "gen_crowds/version.hpp"

#ifndef GEN_CROWDS_VERSION
#define GEN_CROWDS_VERSION "0.1.0"
#endif

namespace gen_crowds {

std::string_view core_version() noexcept {
    return GEN_CROWDS_VERSION;
}

int cpp_standard() noexcept {
    return static_cast<int>(__cplusplus);
}

}  // namespace gen_crowds
