from onnx_passes.base import Transformation, Configurable
from onnx_passes.verify import Verify, tolerance

from pydantic_settings import BaseSettings, SettingsConfigDict

import onnx_ir as ir


class BatchSize(BaseSettings, use_attribute_docstrings=True):
    """Configuration for fixing dynamic batch sizes."""

    batch_symbol: str = "batch"
    """Symbol name for dynamic batch size."""

    batch_size: int = 1
    """Static replacement batch size."""

    model_config = SettingsConfigDict(
        cli_kebab_case=True,
        cli_ignore_unknown_args=True,
    )


@tolerance
class FixBatchSize_v1(Transformation, Verify, Configurable):
    """Set a static size for symbolic batch size placeholder dimensions."""

    settings_key = "fix_batch_size"
    settings = BatchSize

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        # Replace each occurrence of the dynamic batch size symbol in the model
        # graph and its sub graphs
        symbol = self.config.fix_batch_size.batch_symbol
        size = self.config.fix_batch_size.batch_size

        value_map = ir.convenience.create_value_mapping(model.graph)
        modified = False

        for key, value in value_map.items():
            if (shape := value.shape) is not None and shape.is_dynamic():
                if symbol in shape.free_symbols():
                    value.shape = ir.Shape([
                        dim if dim != symbol else size for dim in shape.dims
                    ])

                    modified = True

        return ir.passes.PassResult(model, modified)
