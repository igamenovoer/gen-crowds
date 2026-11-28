add_executable(gen_crowds_core_tests
    test_core.cpp
)

target_link_libraries(gen_crowds_core_tests
    PRIVATE
        gen_crowds::core
)

add_test(NAME gen_crowds_core_tests COMMAND gen_crowds_core_tests)

add_executable(gen_crowds_nav_and_sim_tests
    test_nav_and_sim.cpp
)

target_link_libraries(gen_crowds_nav_and_sim_tests
    PRIVATE
        gen_crowds::core
)

add_test(NAME gen_crowds_nav_and_sim_tests COMMAND gen_crowds_nav_and_sim_tests)
