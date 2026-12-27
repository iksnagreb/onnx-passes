from onnx_passes.base import Pass

from textwrap import indent

import onnx_ir as ir


class PrintMetadata_v1(Pass):
    """Print serialized model metadata to stdout."""

    @property
    def in_place(self) -> bool:
        return True

    @property
    def changes_input(self) -> bool:
        return False

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        for key, value in model.metadata_props.items():
            print(f"\n{key}:\n{indent(value, prefix='  ')}")

        return ir.passes.PassResult(model, False)
