#!/bin/bash

# LD_PRELOAD=/lib/x86_64-linux-gnu/libnvinfer.so java -Djava.library.path='.' Main
java -Djava.library.path='.' org.jtensorrt.Main
