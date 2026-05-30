package org.example;

import static org.bytedeco.cuda.global.cudart.*;   // cuda* functions & enums

import org.bytedeco.cuda.presets.cudart;
import org.bytedeco.javacpp.Loader;

public class Main {

    /** Check every CUDA call and throw if it failed. */
    private static void check(int status, String op) {
        if (status != cudaSuccess) {
            throw new RuntimeException(
                    op + " failed: " + cudaGetErrorString(status).getString());
        }
    }

    public static void main(String[] args) {
        Loader.load(cudart.class);

        int[] driver  = {0};
        int[] runtime = {0};
        int[] gpus    = {0};

        check(cudaDriverGetVersion(driver),  "cudaDriverGetVersion");
        check(cudaRuntimeGetVersion(runtime),"cudaRuntimeGetVersion");
        check(cudaGetDeviceCount(gpus),      "cudaGetDeviceCount");

        System.out.printf("Driver API version  : %d%n", driver[0]);
        System.out.printf("Runtime API version : %d%n", runtime[0]);
        System.out.printf("Visible CUDA GPUs   : %d%n", gpus[0]);
    }
}
