#!/bin/bash

PLAN_FILE=model_2p.plan

if ! [ -f "$PLAN_FILE" ]; then
    trtexec --onnx=model_2p.onnx --minShapes=input3d:1x401x401 --optShapes=input3d:16x401x401 --maxShapes=input3d:32x401x401 --saveEngine=$PLAN_FILE
else
    echo "$PLAN_FILE exists, aborting"
fi

