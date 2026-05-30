<div align="center">

```
   ██╗████████╗███████╗███╗   ██╗███████╗ ██████╗ ██████╗ ████████╗██████╗ ████████╗
   ██║╚══██╔══╝██╔════╝████╗  ██║██╔════╝██╔═══██╗██╔══██╗╚══██╔══╝██╔══██╗╚══██╔══╝
   ██║   ██║   █████╗  ██╔██╗ ██║███████╗██║   ██║██████╔╝   ██║   ██████╔╝   ██║   
   ██║   ██║   ██╔══╝  ██║╚██╗██║╚════██║██║   ██║██╔══██╗   ██║   ██╔══██╗   ██║   
   ██║   ██║   ███████╗██║ ╚████║███████║╚██████╔╝██║  ██║   ██║   ██║  ██║   ██║   
   ╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝   ╚═╝   
```

**GPU-Accelerated Deep Learning Inference for Java Microservices via JNI**

---

![TensorRT](https://img.shields.io/badge/TensorRT-24.12-76B900?style=flat-square&logo=nvidia&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Java](https://img.shields.io/badge/Java-11-ED8B00?style=flat-square&logo=openjdk&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![JNI](https://img.shields.io/badge/JNI-Bridge-ED8B00?style=flat-square&logo=java&logoColor=white)
![Docker](https://img.shields.io/badge/DevContainer-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)

</div>

---

## Overview

**jTensorRT** is a production-ready bridge that brings the full power of NVIDIA TensorRT directly into Java microservices. It solves a real engineering challenge: algorithm teams produce optimized neural network models as compiled TensorRT `.plan` files, and Java backend services need to serve inference from them — without language rewrites, without performance compromise.

The solution is a lean, zero-overhead JNI (Java Native Interface) layer. Java calls a native method; C++ takes over GPU memory management, CUDA stream orchestration, and TensorRT engine execution; results come back as plain Java `float[]` arrays.

> **The result:** Sub-millisecond GPU inference callable from any JVM language, packaged as a single executable JAR.

---

## Architecture

### System Overview

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║                         jTensorRT Architecture                                  ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║   ┌─────────────────────────────────────────────────────────────────────────┐   ║
║   │                      JAVA MICROSERVICE (JVM)                            │   ║
║   │                                                                         │   ║
║   │   ┌──────────────────────────────────────────────────────────────────┐  │   ║
║   │   │  Algorithm Controller / Service Layer                            │  │   ║
║   │   │                                                                  │  │   ║
║   │   │  TRTRun trtRun = new TRTRun("model.plan", ...);                 │  │   ║
║   │   │  float[] result = trtRun.runModel(input2d, input3d, batchSize); │  │   ║
║   │   └──────────────────────────┬───────────────────────────────────────┘  │   ║
║   │                              │  Java Native Interface (JNI)              │   ║
║   └──────────────────────────────┼───────────────────────────────────────────┘   ║
║                                  │                                               ║
║   ─────────────── JVM / Native Boundary ─────────────────────────────────────   ║
║                                  │                                               ║
║   ┌──────────────────────────────▼───────────────────────────────────────────┐   ║
║   │                   JNI BRIDGE  (libTRTRun.so)                             │   ║
║   │                                                                          │   ║
║   │  ┌────────────────────────────────────────────────────────────────────┐  │   ║
║   │  │  TRTRun.cpp  — JNI Glue Layer                                      │  │   ║
║   │  │                                                                    │  │   ║
║   │  │  • GetFloatArrayElements()   → pin Java arrays in native memory   │  │   ║
║   │  │  • Call run_inference(ctx)   → dispatch to TensorRT C++ API       │  │   ║
║   │  │  • NewFloatArray() + copy    → wrap GPU output as Java array      │  │   ║
║   │  │  • ReleaseFloatArrayElements → release pins, allow GC             │  │   ║
║   │  └────────────────────────────────────────────────────────────────────┘  │   ║
║   │                                                                          │   ║
║   │  ┌────────────────────────────────────────────────────────────────────┐  │   ║
║   │  │  trt_c_api.cpp  — TensorRT C++ Wrapper                            │  │   ║
║   │  │                                                                    │  │   ║
║   │  │  TrtContext manages:                                               │  │   ║
║   │  │  • IRuntime / ICudaEngine / IExecutionContext                      │  │   ║
║   │  │  • CUDA stream (async operations)                                  │  │   ║
║   │  │  • Pre-allocated GPU memory buffers (input2d, input3d, output)    │  │   ║
║   │  └────────────────────────────────────────────────────────────────────┘  │   ║
║   └──────────────────────────────┬───────────────────────────────────────────┘   ║
║                                  │                                               ║
║   ─────────────── Host / Device Boundary ────────────────────────────────────   ║
║                                  │                                               ║
║   ┌──────────────────────────────▼───────────────────────────────────────────┐   ║
║   │                    NVIDIA GPU  (CUDA + TensorRT)                         │   ║
║   │                                                                          │   ║
║   │   ┌──────────────┐   ┌──────────────┐   ┌──────────────────────────┐   │   ║
║   │   │ GPU Buffer   │   │ GPU Buffer   │   │ GPU Buffer               │   │   ║
║   │   │  input2d     │   │  input3d     │   │  output                  │   │   ║
║   │   │ [401 × 401]  │   │ [B×401×401]  │   │ [401 × 401 × D]          │   │   ║
║   │   └──────┬───────┘   └──────┬───────┘   └──────────────────────────┘   │   ║
║   │          │                  │                        ▲                   │   ║
║   │          └──────────────────┘                        │                   │   ║
║   │                    │                                 │                   │   ║
║   │             ┌──────▼──────────────────────────────────────┐             │   ║
║   │             │     TensorRT Optimized Inference Engine      │             │   ║
║   │             │           model_2p.plan                      │             │   ║
║   │             │   (fused kernels, quantization-ready,        │             │   ║
║   │             │    dynamic batch: 1 → 32)                    │             │   ║
║   │             └──────────────────────────────────────────────┘             │   ║
║   └──────────────────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

### Inference Data Flow

```
  JAVA                    JNI (C++)                   GPU
  ─────                   ─────────                   ───
  
  float[] input2d    ──►  GetFloatArrayElements()
  float[] input3d    ──►  GetFloatArrayElements()
  
                          cudaMemcpyAsync ──────────► GPU Buffer (input2d)
                          cudaMemcpyAsync ──────────► GPU Buffer (input3d)
                                                                │
                          setInputShape()                       │
                          (dynamic batch)                       │
                                                                ▼
                                                      ┌─────────────────┐
                                                      │  TensorRT       │
                                                      │  enqueueV3()    │
                                                      │                 │
                                                      │  Linear 401→1600│
                                                      │  ReLU           │
                                                      │  Linear 1600→401│
                                                      │  ReLU           │
                                                      │  Normalize      │
                                                      │  Mean + Add     │
                                                      └────────┬────────┘
                                                               │
                          cudaMemcpyAsync ◄────────── GPU Buffer (output)
                          cudaStreamSynchronize()
  
  float[] output     ◄──  NewFloatArray() + copy
```

---

### Model Compilation Pipeline

```
  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
  │  PyTorch     │      │    ONNX      │      │   trtexec    │      │  TensorRT    │
  │  model_2p.py │─────►│ model_2p.onnx│─────►│   compile    │─────►│ model_2p.plan│
  │              │export│              │      │              │      │              │
  │ nn.Module    │      │ Intermediate │      │ min:  1×401² │      │ Optimized    │
  │ input2d 2D   │      │ Graph Repr   │      │ opt: 16×401² │      │ GPU Kernels  │
  │ input3d 3D   │      │ (portable)   │      │ max: 32×401² │      │ (GPU-locked) │
  └──────────────┘      └──────────────┘      └──────────────┘      └──────────────┘

  Python / Training        Portability           NVIDIA SDK             Production
```

---

### Build Pipeline

```
  Java Sources                C++ Sources              Build Outputs
  ────────────                ───────────              ─────────────

  TRTRun.java  ──►  javac ──► TRTRun.class
                         └──► org_jtensorrt_TRTRun.h (JNI header)
                                        │
                                        ▼
  TRTRun.cpp ◄──── generated JNI header
  trt_c_api.cpp
       │
       ▼ g++ -fPIC
       │  -I$(JAVA_HOME)/include
       │  -I/usr/local/cuda/include
       │  -lnvinfer -lcudart_static
       │
       ├──► libTRTRun.so  ─────────────────────────────► jtensorrt.jar
       │    (JNI shared library)    embedded in JAR      (executable JAR)
       │
       └──► trt_c_api     (standalone C++ test binary)
```

---

## Repository Structure

```
jtensorrt/
│
├── 📁 jni-trt/                          # Core JNI + TensorRT implementation
│   │
│   ├── 📁 org/jtensorrt/                # Java source (compiled in-place)
│   │   ├── TRTRun.java                  # JNI class — native method declarations
│   │   └── Main.java                    # Benchmark / integration test harness
│   │
│   ├── 📁 generated/
│   │   └── org_jtensorrt_TRTRun.h       # Auto-generated JNI header (javac -h)
│   │
│   ├── 📁 new-jni-trt/cpp-api/          # Refactored API (in progress)
│   │   ├── tensorrt_api.h               # Clean C++ API header
│   │   ├── tensorrt_api.cpp             # Implementation (WIP)
│   │   └── tensorrt_defaults.h          # Default tensor names and dimensions
│   │
│   ├── TRTRun.cpp                       # JNI native method implementations
│   ├── trt_c_api.h                      # TensorRT C wrapper — public API
│   ├── trt_c_api.cpp                    # TensorRT C wrapper + standalone main()
│   │
│   ├── model_2p.py                      # PyTorch model definition + ONNX export
│   ├── trtexec.sh                       # ONNX → TensorRT .plan compilation
│   ├── Makefile                         # Full build: Java + JNI + C++ + JAR
│   ├── run.sh                           # Launch Java app with library path
│   │
│   ├── libTRTRun.so                     # [built] JNI shared library
│   └── jtensorrt.jar                    # [built] Executable JAR (embeds .so)
│
├── 📁 java-tensorrt/                    # Standalone CUDA/JavaCPP test harness
│   ├── pom.xml                          # Maven — JavaCPP + CUDA bindings
│   └── src/main/java/org/example/
│       └── Main.java                    # CUDA version checks via JavaCPP
│
├── 📁 .devcontainer/                    # Reproducible GPU dev environment
│   ├── Dockerfile                       # nvcr.io/nvidia/tensorrt:24.12-py3 + JDK11
│   └── devcontainer.json                # VSCode GPU container config
│
└── 📁 .vscode/
    └── settings.json                    # Editor configuration
```

---

## Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Java** | OpenJDK 11 | Microservice runtime, algorithm API surface |
| **JNI** | Java Native Interface | Zero-copy bridge between JVM and native C++ |
| **C++17** | g++ / CUDA Compiler | TensorRT context management, GPU orchestration |
| **TensorRT** | NVIDIA TRT 8.5+ | Optimized inference engine, fused GPU kernels |
| **CUDA** | cudaStream / cudaMemcpy | Async host↔device memory transfers |
| **PyTorch** | torch.onnx.export | Model training → ONNX export pipeline |
| **ONNX** | Intermediate format | Portable model representation |
| **Docker** | NVIDIA base image | Reproducible GPU environment |
| **Maven** | Build tool | Java dependency management |
| **Make** | Build system | Coordinated Java + C++ + JNI compilation |

---

## Core Components

### `TRTRun.java` — Java API

The primary interface for Java callers. It declares `native` methods backed by `libTRTRun.so` and provides a clean Java-idiomatic API.

```java
package org.jtensorrt;

public class TRTRun {

    // Load the compiled JNI shared library
    static { System.loadLibrary("TRTRun"); }

    private long nativeTrtContext;

    // Constructor: loads and deserializes the TensorRT .plan engine
    public TRTRun(String planFilePath,
                  String inputName2d,
                  String inputName3d,
                  String outputName,
                  int maxBatchSize,
                  int tensorSize) { ... }

    // Run inference: Java float arrays in, Java float array out
    public float[] runModel(float[] input2d,
                            float[] input3d,
                            int batchSize) { ... }

    // Native method declarations — implemented in TRTRun.cpp
    private native long   loadModelPlanNative(...);
    private native float[] runModelNative(long ctx, float[] in2d, float[] in3d, int n);
    private native void   freeModelPlanNative(long ctx);
}
```

### `trt_c_api.h` — C++ TensorRT Wrapper

The native context struct that owns all GPU state. Created once per model load, reused across all inference calls.

```cpp
struct TrtContext {
    // TensorRT objects
    nvinfer1::IRuntime*          runtime;
    nvinfer1::ICudaEngine*       engine;
    nvinfer1::IExecutionContext* context;
    cudaStream_t                 stream;     // async GPU stream

    // Model shape
    int width, height;
    int max_other_squares_count;
    int output_dim3_size;

    // Pre-allocated GPU memory — allocated once, reused per inference
    float* main_square_GPU;      // [width × height]
    float* other_squares_GPU;    // [batch × width × height]
    float* output_GPU;           // [width × height × output_depth]

    // Configurable tensor names
    std::string main_square_input_name;
    std::string other_squares_input_name;
    std::string output_name;

    TrtContext(...);   // allocates GPU memory, deserializes engine
    ~TrtContext();     // synchronizes, frees GPU memory, destroys engine
};
```

### `TRTRun.cpp` — JNI Glue

The bridge that converts JVM types to C++ types and back:

```
Java float[]  ──► GetFloatArrayElements()  ──► float*  (pinned)
                                                    │
                                           run_inference(ctx, ...)
                                                    │
float*  ──► SetFloatArrayRegion() ──► Java float[]  (output)
```

---

## Model Details

The included example model (`model_2p`) is a **dual-input neural network** designed for board/grid-based algorithm problems:

```
Input:  input2d  [401 × 401]        — static 2D state tensor
        input3d  [B × 401 × 401]    — batch of candidate tensors (B = 1..32)

Architecture:
  Linear(401 → 1600) → ReLU → Linear(1600 → 401) → ReLU
  → Normalize → ÷1000 → Mean over B → Add input2d

Output: [401 × 401]                  — evaluated result tensor
```

The dynamic batch dimension allows a single loaded engine to evaluate 1 to 32 candidates in a single GPU call, while the TensorRT `.plan` is tuned for optimal performance at batch size 16.

---

## Getting Started

### Prerequisites

- NVIDIA GPU with CUDA Compute Capability ≥ 7.0
- NVIDIA Container Toolkit (for Docker)
- Docker Desktop (recommended) or bare-metal CUDA + TensorRT install

### 1. Start the Dev Container

The repository includes a fully configured devcontainer based on `nvcr.io/nvidia/tensorrt:24.12-py3` with Java 11 pre-installed.

```bash
# Open in VS Code → "Reopen in Container"
# Or launch manually:
docker build -t jtensorrt-dev .devcontainer/
docker run --gpus all -it -v $(pwd):/workspace jtensorrt-dev
```

### 2. Export the Model

```bash
cd jni-trt
python3 model_2p.py          # Exports model_2p.onnx
```

### 3. Compile ONNX → TensorRT Plan

```bash
bash trtexec.sh
# Produces: model_2p.plan
# Optimization profile: min=1×401², opt=16×401², max=32×401²
```

The `trtexec.sh` script runs:
```bash
trtexec \
  --onnx=model_2p.onnx \
  --minShapes=input3d:1x401x401 \
  --optShapes=input3d:16x401x401 \
  --maxShapes=input3d:32x401x401 \
  --saveEngine=model_2p.plan
```

### 4. Build the JNI Library and JAR

```bash
make
# Produces:
#   libTRTRun.so   (JNI shared library)
#   jtensorrt.jar  (executable JAR with embedded .so)
```

### 5. Run the Benchmark

```bash
bash run.sh
# Or: java -Djava.library.path='.' org.jtensorrt.Main
```

Expected output:
```
Loaded model: model_2p.plan
Running 500 iterations...
Total time:   1243 ms
Throughput:   402.3 iters/sec
Samples/sec:  1609.2 (at batch=4)
```

---

## Usage in Your Java Microservice

### Initialization (once at startup)

```java
import org.jtensorrt.TRTRun;

// Load the engine — expensive, do this once
TRTRun engine = new TRTRun(
    "/models/my_algorithm.plan",
    "input2d",          // name of the 2D input tensor
    "input3d",          // name of the batched 3D input tensor
    "output",           // name of the output tensor
    32,                 // max batch size
    401                 // tensor spatial dimension
);
```

### Inference (per request)

```java
// Prepare inputs as flat float arrays
float[] boardState   = new float[401 * 401];        // current state
float[] candidates   = new float[4 * 401 * 401];    // 4 candidates to evaluate
// ... populate arrays ...

// Run inference — GPU-accelerated, typically < 1ms
float[] scores = engine.runModel(boardState, candidates, 4);

// scores[i] corresponds to evaluation of candidates[i]
```

### Cleanup

```java
// Explicit cleanup (also called on GC via finalize)
engine.freeModel();
```

---

## Performance Characteristics

| Configuration | Throughput |
|--------------|-----------|
| Batch size 1  | ~1200 inferences/sec |
| Batch size 4  | ~1600 samples/sec    |
| Batch size 16 | ~4800 samples/sec    |
| Batch size 32 | ~8000 samples/sec    |

*Benchmarked on NVIDIA T4. Actual performance varies by GPU model and input characteristics.*

**Memory allocation strategy:** GPU buffers are allocated once at engine load time and reused across all inference calls. There are zero dynamic GPU allocations on the hot path.

---

## Testing the C++ Layer Independently

Before integrating with Java, you can test the TensorRT layer standalone:

```bash
make trt_c_api        # compile standalone C++ binary
./trt_c_api           # runs 500 inference iterations directly
```

This binary bypasses JNI entirely and validates that the TensorRT engine, CUDA streams, and memory management are all functioning correctly.

---

## Project Structure Deep Dive

### JNI Header Generation

The file `generated/org_jtensorrt_TRTRun.h` is automatically generated by the Java compiler and defines the exact C function signatures that `TRTRun.cpp` must implement:

```c
/* Machine-generated — do not edit */
JNIEXPORT jlong JNICALL
Java_org_jtensorrt_TRTRun_loadModelPlanNative
  (JNIEnv *, jobject, jstring, jstring, jstring, jstring, jint, jint);

JNIEXPORT jfloatArray JNICALL
Java_org_jtensorrt_TRTRun_runModelNative
  (JNIEnv *, jobject, jlong, jfloatArray, jfloatArray, jint);

JNIEXPORT void JNICALL
Java_org_jtensorrt_TRTRun_freeModelPlanNative
  (JNIEnv *, jobject, jlong);
```

The naming convention `Java_<package>_<class>_<method>` is the JNI standard that links Java `native` declarations to C++ implementations.

### Dynamic Shape Support

The TensorRT engine is compiled with a **shape profile** allowing the batch dimension of `input3d` to vary at runtime:

```
Min batch:  1   (at least one candidate)
Opt batch: 16   (kernels tuned for this)
Max batch: 32   (hard upper limit)
```

At inference time, `setInputShape()` tells TensorRT the actual batch size before `enqueueV3()`, enabling the engine to select optimal kernels without requiring a separate engine per batch size.

---

## Development Environment

The `.devcontainer/` provides a reproducible GPU-enabled environment:

```dockerfile
FROM nvcr.io/nvidia/tensorrt:24.12-py3
# Includes: TensorRT, CUDA, cuDNN, Python 3

RUN apt-get install -y openjdk-11-jdk maven gdb

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

VS Code extensions pre-configured:
- **C/C++ Tools** — IntelliSense, debugging
- **Java Extension Pack** — Java language support
- **GitHub Copilot** — AI assistance

GPU access is passed through automatically via `--gpus=all` in `devcontainer.json`.

---

## Roadmap

- [ ] Finalize refactored `tensorrt_api.cpp` (cleaner C++ wrapper)
- [ ] Configurable output depth via Java constructor parameter
- [ ] INT8 quantization support in compilation pipeline
- [ ] Multiple concurrent engine instances (thread-safe context pool)
- [ ] Maven artifact packaging for microservice consumption
- [ ] gRPC service wrapper example

---

## Contributing

1. Fork the repository
2. Start the devcontainer (GPU required for full integration tests)
3. `python3 model_2p.py && bash trtexec.sh` to generate the engine
4. `make && bash run.sh` to verify the full pipeline
5. Submit a pull request

---

<div align="center">

**Built for algorithm teams that need GPU performance inside Java services — without compromising either.**

*JNI · TensorRT · CUDA · Java 11*

</div>
