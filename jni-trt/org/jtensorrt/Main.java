package org.jtensorrt;

public class Main {
    public static void main(String[] args)  throws Exception {
        int square_size = 401;

        TRTRun trtRun = new TRTRun(
            "model_2p.plan", 
            "input2d",
            "input3d", 
            "output",
            32, square_size
        );        
        
        float main_square[] = new float[square_size * square_size];
        int other_squares_count = 4;
        float other_squares[] = new float[other_squares_count * square_size * square_size];
        
        for (int i = 0; i < main_square.length; i++) {
            // input2d[i] = (i+1) % 256 + 0.3f;
            main_square[i] = 1.0f;
        }
        for (int i = 0; i < other_squares.length; i++) {
            // input3d[i] = (i+1) / 256.0f;
            other_squares[i] = 1.0f;
        }

        // Run the model multiple times to test performance
        // measure time for 500 iterations
        int iterations = 500;
        float result[] = {};
        long ts = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            main_square[0] = i;
            result = trtRun.runModel(main_square, other_squares, other_squares_count);
        }
        ts = System.nanoTime() - ts;

        System.out.println("Model output: " + result[0]);
        System.out.printf("Time taken for %d iterations: %.3f ms\n",  iterations, ts / 1000000.0);
        System.out.printf("Iters/second: %.3f\n", iterations * 1000000000.0 / ts);
        System.out.printf("Samples/second: %.3f\n",
            other_squares_count * (iterations * 1000000000.0 / ts)
        );
        trtRun = null;
        System.gc();  // TODO remove and verify that freeModelPlan is called
    }
}