from onnx_passes.base import Analysis

from pathlib import Path

import onnx_ir as ir
import numpy as np

from onnx_passes.analysis.range import RangeEstimates


class RangeEstimates_v1(Analysis):
    """Estimate value ranges for all tensors in the model on reference data."""

    metadata_key = "range_estimates"

    def analyze(self, model: ir.Model) -> RangeEstimates | None:
        if self.config.analysis.inputs:
            inputs = []

            for file_or_value in self.config.analysis.inputs:
                if isinstance(file_or_value, Path | str):
                    file_or_value = np.load(file_or_value)
                inputs.append(file_or_value)

            return RangeEstimates.from_eval(model, inputs)

        return None
