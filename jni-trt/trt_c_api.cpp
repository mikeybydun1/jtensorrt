#include <iostream>
#include <vector>
#include <fstream>
#include <memory>
#include <cassert>
#include <chrono>
#include <NvInfer.h>
#include <cuda_runtime.h>

#include "trt_c_api.h"

using namespace nvinfer1;

#define checkCuda(res) { checkCudaInline(res, __FILE__, __LINE__, false); }
#define assertCuda(res) { checkCudaInline(res, __FILE__, __LINE__, true); }

inline cudaError_t checkCudaInline(cudaError_t result, const char* file, int line, bool abort=false)
{
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA Runtime Error: %s:%d: %s\n", file, line, cudaGetErrorString(result));
    if (abort) {
      assert(result == cudaSuccess);
    }
  }
  return result;
}


class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TensorRT] " << msg << std::endl;
    }
} gLogger;


// Load serialized engine into memory
std::vector<char> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Unable to open file: " + path);
    size_t size = file.tellg();
    file.seekg(0);
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    return buffer;
}


int size_of_datatype(DataType d) {
    switch (d) {
        case DataType::kFLOAT:
        case DataType::kINT32:
            return 4;
        case DataType::kHALF:
        case DataType::kBF16:
            return 2;
        case DataType::kINT8:
        case DataType::kBOOL:
        case DataType::kUINT8:
        case DataType::kFP8:
            return 1;
        case DataType::kINT64:
            return 8;
        default:
            throw std::invalid_argument("Unknown or unsupported DataType.");
    }
}

const char* get_datatype_name(DataType d) {
    switch (d) {
        case DataType::kFLOAT: return "float32";
        case DataType::kHALF:  return "float16";
        case DataType::kINT8:  return "int8";
        case DataType::kINT32: return "int32";
        case DataType::kBOOL:  return "bool";
        case DataType::kUINT8: return "uint8";
        case DataType::kFP8:   return "float8";
        case DataType::kBF16:  return "bfloat16";
        case DataType::kINT64: return "int64";
        case DataType::kINT4:  return "int4";
        case DataType::kFP4:   return "fp4";
        default:
            throw std::invalid_argument("Unknown or unsupported DataType.");
    }
}


TrtContext::TrtContext(
        const std::string& engine_path, 
        const char* main_square_input_name, const char* other_squares_input_name,
        const char* output_name,
        int width, int height, int max_other_squares_count, int output_dim3_size
) 
:main_square_input_name(main_square_input_name), other_squares_input_name(other_squares_input_name), 
output_name(output_name),
width(width), height(height), 
max_other_squares_count(max_other_squares_count), output_dim3_size(output_dim3_size) {
    std::vector<char> engineData = readFile(engine_path);
    runtime = createInferRuntime(gLogger);
    
    engine = runtime -> deserializeCudaEngine(engineData.data(), engineData.size());
    if (!engine) { throw std::runtime_error("Failed to deserialize TensorRT engine"); }
    
    int num_io_tensors = engine->getNbIOTensors();
    for (int i=0; i < num_io_tensors; i++) {
        const char *io_tensor_name = engine->getIOTensorName(i);
        bool io_tensor_is_input = (TensorIOMode::kINPUT == engine->getTensorIOMode(io_tensor_name));
        DataType dtype = engine->getTensorDataType(io_tensor_name);

        std::cout << "*** " << (io_tensor_is_input ? "INPUT " : "OUTPUT") << " tensor " << i
            << ": [" << get_datatype_name(dtype) << ":" << size_of_datatype(dtype) << "-bytes] "
            << io_tensor_name << std::endl;
    }
    context = engine -> createExecutionContext();
    if (!context) { throw std::runtime_error("Failed to create TensorRT execution context"); }
    
    assertCuda( cudaStreamCreate(&stream) );
    
    assertCuda( cudaMalloc(&main_square_GPU, width * height * sizeof(float)) ); 
    assertCuda( cudaMalloc(&other_squares_GPU, max_other_squares_count * width * height * sizeof(float)) ); 
    assertCuda( cudaMalloc(&output_GPU, width * height * output_dim3_size * sizeof(float)) );
    
    assert( this -> context -> setInputTensorAddress(main_square_input_name, this -> main_square_GPU) );
    assert( this -> context -> setInputTensorAddress(other_squares_input_name, this -> other_squares_GPU) );
    assert( this -> context -> setOutputTensorAddress(output_name, this -> output_GPU) );
}

TrtContext::~TrtContext() {
    cudaDeviceSynchronize();
    if (context) delete context;
    if (engine) delete engine;
    if (runtime) delete runtime;
    if (stream) cudaStreamDestroy(stream);
    if (main_square_GPU) cudaFree(main_square_GPU);
    if (other_squares_GPU) cudaFree(other_squares_GPU);
    if (output_GPU) cudaFree(output_GPU);
}


TrtContext* create_trt_context(
    const std::string& engine_path, 
    const char* main_square_input_name, const char* other_squares_input_name,
    const char* output_name,
    int width, int height, int max_other_squares_count, int output_dim3_size
) {
    return new TrtContext(engine_path, main_square_input_name, other_squares_input_name, output_name,
        width, height, max_other_squares_count, output_dim3_size);
}


void delete_trt_context(TrtContext *ctx) {
    if (ctx) {
        delete ctx;
    }
}


void run_inference(TrtContext *ctx, float *main_square_host, float* other_squares_host, 
    float *output_host, int other_squares_count
) {
    assert(other_squares_count <= ctx->max_other_squares_count && 
        "other_squares_count size exceeds maximum allowed size");

    int main_square_bytes = ctx->width * ctx->height * sizeof(float);
    int other_squares_bytes = other_squares_count * ctx->width * ctx->height * sizeof(float);
    int output_bytes = ctx->width * ctx->height * ctx->output_dim3_size * sizeof(float);

    // Copy inputs to device
    assertCuda( cudaMemcpyAsync(ctx->main_square_GPU, main_square_host, main_square_bytes, 
        cudaMemcpyHostToDevice, ctx->stream) );
    assertCuda( cudaMemcpyAsync(ctx->other_squares_GPU, other_squares_host, other_squares_bytes, 
        cudaMemcpyHostToDevice, ctx->stream) );
    
    auto main_square_dims = Dims2{ctx->width, ctx->height};
    auto other_squares_dims = Dims3{other_squares_count, ctx->width, ctx->height};

    assert( ctx->context->setInputShape(ctx->main_square_input_name.c_str(), main_square_dims) );
    assert( ctx->context->setInputShape(ctx->other_squares_input_name.c_str(), other_squares_dims) );

    // Run inference (new API)
    ctx->context->enqueueV3(ctx->stream);  

    // Copy output back
    assertCuda( cudaMemcpyAsync(output_host, ctx->output_GPU, output_bytes, cudaMemcpyDeviceToHost, ctx->stream));
    
    // Wait for inference to complete
    assertCuda( cudaStreamSynchronize(ctx->stream) );
}

int main(int argc, char** argv) {
    const int BATCH = 4;
    
    std::string enginePath = "model_2p.plan";
    int width = 401, height = 401;
    if (argc > 1) {
        enginePath = argv[1];
    } 
    if (argc > 2) {
        width = std::stoi(argv[2]);
        height = width; // Assuming square input
    } 
    if (argc > 3) {
        height = std::stoi(argv[3]);
    }
    
    TrtContext *trtContext = create_trt_context(
        enginePath,
        "input2d", "input3d",
        "output",
        width, height,
        32, // max input3d batch size
        12  // output dim3 size
    );
    
    int input2d_elements = trtContext->width * trtContext->height;
    int input3d_elements = BATCH * trtContext->width * trtContext->height;
    int output_elements = trtContext->width * trtContext->height * trtContext->output_dim3_size;

    // float *input2d = new float[input2d_elements];
    // float *input3d = new float[input3d_elements];
    // float *output = new float[output_elements];

    float *input2d, *input3d, *output;
    assertCuda( cudaMallocHost(&input2d, input2d_elements * sizeof(float)) );
    assertCuda( cudaMallocHost(&input3d, input3d_elements * sizeof(float)) );
    assertCuda( cudaMallocHost(&output, output_elements * sizeof(float)) ); 

    // Initialize inputs to 1s
    for(int i=0; i<input2d_elements; i++)
        input2d[i] = 1.0f;

    for(int i=0; i<input3d_elements; i++)
        input3d[i] = 1.0f;

    // Run several iterations of inference
    int iterations=500;
    auto ts = std::chrono::high_resolution_clock::now();

    for(int i=0; i<iterations; i++) {
        // Copy input to device TODO change to Async
        input2d[0] = i;  // Change input for each iteration to see different outputs
        run_inference(trtContext, input2d, input3d, output, BATCH);
    }
    
    long long ela = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - ts
    ).count();

    std::cout << "First output float: " << output[0] << std::endl;
    std::cout << "Time taken for " << iterations << " iterations: " << ela/1000 << " ms" << std::endl;
    std::cout << "Iters/second: " << (iterations * 1000000.0 / ela) << std::endl;
    std::cout << "Samples/second: " << BATCH * (iterations * 1000000.0 / ela) << std::endl;

    delete trtContext;
    assertCuda( cudaFreeHost(input2d) );
    assertCuda( cudaFreeHost(input3d) );
    assertCuda( cudaFreeHost(output) );
    return 0;
}
