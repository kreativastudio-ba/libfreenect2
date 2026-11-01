"""Write a half-precision copy of an ONNX model (inputs and outputs stay float32).
Usage: python3 body_pose_fp16.py in.onnx out.onnx   (needs: pip install onnx onnxconverter-common)"""
import os
import sys
import warnings

import onnx
from onnxconverter_common import float16

warnings.filterwarnings("ignore")  # weights below FP16's range are rounded; harmless for this network
model = float16.convert_float_to_float16(onnx.load(sys.argv[1]), keep_io_types=True)
onnx.save(model, sys.argv[2] + ".part")
os.replace(sys.argv[2] + ".part", sys.argv[2])
