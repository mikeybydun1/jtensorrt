# Use the official NVIDIA TensorRT base image with Python 3
FROM nvcr.io/nvidia/tensorrt:24.12-py3
    
# -- The NVidia repo is already configured in the base image --
#RUN apt-get update && \
#    apt-get install -y --no-install-recommends cuda-compat-11-6 && \
#    ln -s /usr/local/cuda/compat/lib.real/libcudart.so.11.0 /usr/local/lib/ && \
#    ldconfig && \
#    apt-get clean && rm -rf /var/lib/apt/lists/*

# Install JDK
RUN apt-get update \
    && apt-get install -y \
        openjdk-11-jdk \
        gdb \
        file \
        maven \
    && apt clean \
    && rm -rf /var/lib/apt/lists/*

 # Set environment variables for Java
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"