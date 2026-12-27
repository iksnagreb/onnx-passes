# Demonstration of Post-Training Quantization
This demo model comprises a batch normalization followed by a Gelu activation
function and comes with a batch of 1024 calibration inputs. Quantization and
verification are configured in [`passes.yaml`](passes.yaml).
```bash
onnx-passes --browse -o out.onnx model.onnx \
  canonicalize compression.quantize fold_constants verify
```
