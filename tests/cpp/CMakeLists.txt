add_executable(gen_crowds_core_tests
    test_core.cpp
)

target_link_libraries(gen_crowds_core_tests
    PRIVATE
        gen_crowds::core
)

add_test(NAME gen_crowds_core_tests COMMAND gen_crowds_core_tests)
