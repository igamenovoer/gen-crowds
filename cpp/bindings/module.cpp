#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include "gen_crowds/version.hpp"

namespace nb = nanobind;

NB_MODULE(_core, m) {
    m.doc() = "C++20 core extension module for gen-crowds.";
    m.def("core_version", &gen_crowds::core_version, "Return the compiled C++ core library version.");
    m.def("cpp_standard", &gen_crowds::cpp_standard, "Return the C++ standard value used to compile the core library.");
}
