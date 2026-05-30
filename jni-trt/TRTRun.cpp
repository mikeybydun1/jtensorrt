#include <iostream>
#include <string>
#include "generated/org_jtensorrt_TRTRun.h"
#include "trt_c_api.h"


JNIEXPORT jlong JNICALL Java_org_jtensorrt_TRTRun_loadModelPlanNative(
    JNIEnv *env, jclass cls, jstring fname, 
    jstring main_square_input_name, jstring other_squares_input_name, jstring output_name, 
    jint max_square_count, jint square_size
) {
    const char *c_modelPath = env->GetStringUTFChars(fname, nullptr);
    std::string modelPath(c_modelPath);
    env->ReleaseStringUTFChars(fname, c_modelPath);

    const char *c_main_square_input_name = env->GetStringUTFChars(main_square_input_name, nullptr);
    const char *c_other_squares_input_name = env->GetStringUTFChars(other_squares_input_name, nullptr);
    const char *c_output_name = env->GetStringUTFChars(output_name, nullptr);

    // Load the TensorRT model plan from the specified file
    std::cout << "Loading model plan from: " << modelPath << std::endl;
    TrtContext *ctx = create_trt_context(
        modelPath, 
        c_main_square_input_name,
        c_other_squares_input_name,
        c_output_name,
        square_size, square_size,
        max_square_count,
        1  // output dim3 size
    );
    env->ReleaseStringUTFChars(main_square_input_name, c_main_square_input_name);
    env->ReleaseStringUTFChars(other_squares_input_name, c_other_squares_input_name);
    env->ReleaseStringUTFChars(output_name, c_output_name);

    std::cout << "TRTTun.cpp: loadModelPlan: &ctx: " << std::hex << ctx << std::endl;
    assert(ctx != nullptr && "Failed to create TrtContext");
    
    // Return pointer to the new TrtContext reprsented as java long (64bit) type
    jlong java_long_trtctx_ptr = static_cast<jlong>( reinterpret_cast<intptr_t>(ctx) );
    std::cout << "Model plan loaded successfully." << std::endl << std::endl;
    return java_long_trtctx_ptr;
}

JNIEXPORT void JNICALL Java_org_jtensorrt_TRTRun_freeModelPlanNative(JNIEnv *env, jclass cls, jlong nativeTrtContext) {
    std::cout << "Freeing model plan" << std::endl;
    
    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = reinterpret_cast<TrtContext*>(static_cast<intptr_t>(nativeTrtContext));
    assert(ctx != nullptr && "TrtContext is null");
    std::cout << "TRTTun.cpp: freeModelPlan: &ctx: " << std::hex << ctx << std::endl;
    
    // Delete the TrtContext to free resources
    delete_trt_context(ctx);
    std::cout << "Model plan freed successfully." << std::endl << std::endl;
  }


JNIEXPORT jfloatArray JNICALL Java_org_jtensorrt_TRTRun_runModelNative(
    JNIEnv *env, jclass cls, jlong nativeTrtContext,
    jfloatArray jmain_square, jfloatArray jother_squares, jint jother_squares_count
) {
    // Retrieve the TrtContext pointer from the Java object
    TrtContext *ctx = reinterpret_cast<TrtContext*>(static_cast<intptr_t>(nativeTrtContext));
    assert(ctx != nullptr && "TrtContext is null");

    // Get the input arrays from Java
    float *input2d_host = env->GetFloatArrayElements(jmain_square, nullptr);
    float *input3d_host = env->GetFloatArrayElements(jother_squares, nullptr);
    int input2d_length = env->GetArrayLength(jmain_square);
    int input3d_length = env->GetArrayLength(jother_squares);

    // Validate inputs
    assert(input2d_length == ctx->width * ctx->height && "Input2D array size mismatch");
    assert(input3d_length == jother_squares_count * ctx->width * ctx->height
        && "Input3D array size mismatch");
    assert(input2d_host != nullptr && "Failed to get input2d array elements");
    assert(input3d_host != nullptr && "Failed to get input3d array elements");

    // Prepare output array
    int output_elements = ctx->width * ctx->height * ctx->output_dim3_size;
    jfloatArray joutput = env->NewFloatArray(output_elements);
    assert(joutput != nullptr && "Failed to create output array");

    jfloat *output_host = env->GetFloatArrayElements(joutput, nullptr);
    assert(output_host != nullptr && "Failed to get output array elements");

    // Run inference
    run_inference(ctx, input2d_host, input3d_host, output_host, jother_squares_count);

    // Release handle on float arrays to allow garbage collection
    env->ReleaseFloatArrayElements(jmain_square, input2d_host, 0);
    env->ReleaseFloatArrayElements(jother_squares, input3d_host, 0);
    env->ReleaseFloatArrayElements(joutput, output_host, 0);

    // std::cout << "Inference completed. Result: " << output_host[0] << std::endl;
    return joutput;
}