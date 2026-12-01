# Modified by the FrugalANN authors.
# All C++ test/tool executables in this directory get the tcmalloc allocator
# (no-op when USE_TCMALLOC=OFF). Applies to every target defined below.
link_libraries(pipeann_tcmalloc)

add_executable(build_disk_index build_disk_index.cpp)
target_link_libraries(build_disk_index ${PROJECT_NAME})

add_executable(build_memory_index build_memory_index.cpp)
target_link_libraries(build_memory_index ${PROJECT_NAME})

add_executable(overall_performance overall_performance.cpp)
target_link_libraries(overall_performance ${PROJECT_NAME})

add_executable(test_insert_search test_insert_search.cpp)
target_link_libraries(test_insert_search ${PROJECT_NAME})

add_executable(overall_perf_mem overall_perf_mem.cpp)
target_link_libraries(overall_perf_mem ${PROJECT_NAME})

add_executable(search_disk_index search_disk_index.cpp)
target_link_libraries(search_disk_index ${PROJECT_NAME})

add_executable(search_disk_index_mem search_disk_index_mem.cpp)
target_link_libraries(search_disk_index_mem ${PROJECT_NAME})

add_executable(pad_partition pad_partition.cpp)
target_link_libraries(pad_partition ${PROJECT_NAME})

add_executable(normalize_data normalize_data.cpp)
target_link_libraries(normalize_data ${PROJECT_NAME})

add_executable(build_disk_index_filtered build_disk_index_filtered.cpp)
target_link_libraries(build_disk_index_filtered ${PROJECT_NAME})

add_executable(search_disk_index_filtered search_disk_index_filtered.cpp)
target_link_libraries(search_disk_index_filtered ${PROJECT_NAME})

if(FRUGALANN)
	add_executable(build_graph build_graph.cpp)
	target_link_libraries(build_graph ${PROJECT_NAME})

	add_executable(search_frugalann search_fold.cpp)
	target_link_libraries(search_frugalann ${PROJECT_NAME})

	add_executable(insert_frugalann insert_fold.cpp)
	target_link_libraries(insert_frugalann ${PROJECT_NAME})

	add_executable(build_frugalann build_fold.cpp)
	target_link_libraries(build_frugalann ${PROJECT_NAME})
	add_executable(accuracy_frugalann accuracy_fold.cpp)
	target_link_libraries(accuracy_frugalann ${PROJECT_NAME})

	add_executable(prepare_insert prepare_insert.cpp)
	# without FMA contraction the ground truth does not depend on -march
	set_source_files_properties(prepare_insert.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
