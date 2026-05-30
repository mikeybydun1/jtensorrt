package org.jtensorrt;

public class TRTRun {
    static {
        System.loadLibrary("TRTRun");
    }
    private long nativeTrtContext;

    private static native long loadModelPlanNative(
        String fname, 
        String trt_main_square_input_name, String trt_other_squares_input_name, String trt_output_name,
        int max_square_count, int square_size
    );
    public TRTRun(
        String fname, 
        String trt_main_square_input_name, String trt_other_squares_input_name, String trt_output_name,
        int max_square_count, int square_size
    ) {
        nativeTrtContext = loadModelPlanNative(
            fname, 
            trt_main_square_input_name, trt_other_squares_input_name, trt_output_name,
            max_square_count, square_size
        );
    }
    
    private static native float[] runModelNative(
        long trt_context, float[] main_square, float[] other_squares, int other_squares_count
    );
    public float[] runModel(float[] main_square, float[] other_squares, int other_squares_count) {
        return runModelNative(nativeTrtContext, main_square, other_squares, other_squares_count);
    }

    private static native void freeModelPlanNative(long trt_context);

    @Override
    protected void finalize() throws Throwable {
        if (nativeTrtContext != 0) {
            freeModelPlanNative(nativeTrtContext);
        }
        super.finalize();
    }
}
