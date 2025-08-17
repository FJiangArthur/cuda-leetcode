cmake_minimum_required(VERSION 3.18)
project(cuda_leetcode_questions CUDA CXX)

# Set CUDA architecture for your target GPU
# Fix: Use proper CUDA architecture format
set(CMAKE_CUDA_ARCHITECTURES "72;87;89")

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)

# Include directories
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Fix: Remove problematic CUDA flags
# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -arch=sm_${CMAKE_CUDA_ARCHITECTURES}")

# Create include directory structure
file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Copy required header files to include directory
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cudaMath.h ${CMAKE_CURRENT_SOURCE_DIR}/include/cudaMath.h COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cudaVector.h ${CMAKE_CURRENT_SOURCE_DIR}/include/cudaVector.h COPYONLY)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cudaUtility.h ${CMAKE_CURRENT_SOURCE_DIR}/include/cudaUtility.h COPYONLY)


# Function to add a CUDA question
function(add_cuda_question QUESTION_NAME QUESTION_DIR)
    # Find all .cu files in the question directory
    file(GLOB ALL_CUDA_SOURCES "${QUESTION_DIR}/*.cu")
    file(GLOB CPP_SOURCES "${QUESTION_DIR}/*.cpp")

    message(STATUS "Processing question: ${QUESTION_NAME}")
    message(STATUS "All CUDA sources: ${ALL_CUDA_SOURCES}")
    message(STATUS "CPP sources: ${CPP_SOURCES}")

    if(ALL_CUDA_SOURCES)
        if(CPP_SOURCES)
            # Exclude reference solutions (can be named various ways)
            list(FILTER ALL_CUDA_SOURCES EXCLUDE REGEX "(reference|solution|correct).*\\.cu$")

            message(STATUS "Including student implementations: ${ALL_CUDA_SOURCES}")
            message(STATUS "Reference solutions will NOT be compiled")

            add_executable(${QUESTION_NAME} ${ALL_CUDA_SOURCES} ${CPP_SOURCES})

            set_target_properties(${QUESTION_NAME} PROPERTIES
                CUDA_SEPARABLE_COMPILATION ON
            )

            target_link_libraries(${QUESTION_NAME}
                ${CUDA_LIBRARIES}
                ${CUDA_CUDART_LIBRARY}
            )

            add_dependencies(all_questions ${QUESTION_NAME})
            message(STATUS "Added executable: ${QUESTION_NAME}")
        else()
            # Create library if only .cu files (no main function)
            # Also exclude reference solutions
            list(FILTER ALL_CUDA_SOURCES EXCLUDE REGEX "(reference_|solution_|correct_).*\\.cu$")

            if(ALL_CUDA_SOURCES)
                add_library(${QUESTION_NAME} STATIC ${ALL_CUDA_SOURCES})

                set_target_properties(${QUESTION_NAME} PROPERTIES
                    CUDA_SEPARABLE_COMPILATION ON
                )

                target_link_libraries(${QUESTION_NAME} ${CUDA_LIBRARIES})
                add_dependencies(all_questions ${QUESTION_NAME})
                message(STATUS "Added library: ${QUESTION_NAME}")
            else()
                message(WARNING "No student implementation files found in ${QUESTION_DIR}")
            endif()
        endif()
    else()
        message(WARNING "No .cu files found in ${QUESTION_DIR}")
    endif()
endfunction()

# Create a target that builds all questions
add_custom_target(all_questions)

# Automatically discover and add all question folders
file(GLOB QUESTION_DIRS LIST_DIRECTORIES true "question_*")

foreach(QUESTION_DIR ${QUESTION_DIRS})
    if(IS_DIRECTORY ${QUESTION_DIR})
        # Extract question name from directory name
        get_filename_component(QUESTION_NAME ${QUESTION_DIR} NAME)

        # Fix: Replace hyphens with underscores for target names
        string(REPLACE "-" "_" QUESTION_NAME ${QUESTION_NAME})
        add_cuda_question(${QUESTION_NAME} ${QUESTION_DIR})
    endif()
endforeach()