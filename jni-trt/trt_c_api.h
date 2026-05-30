#ifndef TRT_C_API_H
#define TRT_C_API_H

#include <iostream>
#include <vector>
#include <fstream>
#include <memory>
#include <cassert>
#include <chrono>
#include <NvInferRuntime.h>
#include <NvInfer.h>
#include <cuda_runtime.h>


struct TrtContext {
    nvinfer1::IRuntime *runtime = nullptr;
    nvinfer1::ICudaEngine *engine = nullptr;
    nvinfer1::IExecutionContext *context = nullptr;
    cudaStream_t stream = nullptr;

    std::string main_square_input_name;
    std::string other_squares_input_name;
    std::string output_name;

    int width, height;
    int max_other_squares_count;
    int output_dim3_size;

    float *main_square_GPU = nullptr; 
    float *other_squares_GPU = nullptr; 
    float *output_GPU = nullptr;
    

    TrtContext(
        const std::string& engine_path, 
        const char* main_square_input_name="input2d", const char* other_squares_input_name="input3d",
        const char* output_name="output",
        int width=401, int height=401, int max_other_squares_count=32, int output_dim3_size=12
    );

    ~TrtContext();
};

TrtContext* create_trt_context(
        const std::string& engine_path, 
        const char* main_square_input_name="main_square", 
        const char* other_squares_input_name="other_squares",
        const char* output_name="output",
        int width=401, int height=401, int max_other_squares_count=32, int output_dim3_size=1
);

void delete_trt_context(TrtContext *ctx);

void run_inference(TrtContext *ctx, float *main_square_host, float* other_squares_host, 
    float *output_host, int other_squares_count
);
#endif // TRT_C_API_H