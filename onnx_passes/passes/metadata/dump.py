from onnx_passes.base import Configurable

from pydantic_settings import BaseSettings, SettingsConfigDict
from textwrap import indent

import onnx_ir as ir


class DumpMetadataSettings(BaseSettings, use_attribute_docstrings=True):
    """Settings for DumpMetadata_v1 pass."""

    metadata_files: dict[str, list[str]] = {}
    """Output files with metadata keys to dump."""

    model_config = SettingsConfigDict(
        cli_kebab_case=True,
        cli_ignore_unknown_args=True,
    )


class DumpMetadata_v1(Configurable):
    """Dump serialized model metadata to file."""

    settings_key = "dump_metadata"
    settings = DumpMetadataSettings

    @property
    def in_place(self) -> bool:
        return True

    @property
    def changes_input(self) -> bool:
        return False

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        for path, keys in self.config.dump_metadata.metadata_files.items():
            with open(path, "w") as file:
                for key in keys:
                    if key in model.metadata_props:
                        data = model.metadata_props[key]
                        file.write(f"{key}:\n{indent(data, prefix='  ')}")

        return ir.passes.PassResult(model, False)
