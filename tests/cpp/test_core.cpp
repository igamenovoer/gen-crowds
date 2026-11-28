#include <iostream>

#include "gen_crowds/version.hpp"

int main() {
    if (gen_crowds::core_version() != "0.1.0") {
        std::cerr << "Unexpected core_version: " << gen_crowds::core_version() << '\n';
        return 1;
    }
    if (gen_crowds::cpp_standard() < 202002) {
        std::cerr << "Expected C++20 or newer, got: " << gen_crowds::cpp_standard() << '\n';
        return 1;
    }
    return 0;
}
