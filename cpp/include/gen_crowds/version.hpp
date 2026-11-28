#pragma once

#include <string_view>

namespace gen_crowds {

std::string_view core_version() noexcept;
int cpp_standard() noexcept;

}  // namespace gen_crowds
