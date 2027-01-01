from pydantic import BaseModel, computed_field

from onnx_passes.eval import evaluate_model

import onnx_ir as ir
import numpy as np


class Range(BaseModel, arbitrary_types_allowed=True):
    """Structured range information for a single tensor.

    Attributes
    ----------
    min : np.ndarray
        Per-element minimum value of the tensor.
    max : np.ndarray
        Per-element maximum value of the tensor.
    """

    min: np.ndarray
    """Minimum value of the tensor."""

    max: np.ndarray
    """Maximum value of the tensor."""

    @computed_field
    @property
    def range(self) -> np.ndarray | None:
        try:
            return np.asarray(self.max - self.min)
        except:  # noqa: broad on purpose
            return None


class RangeEstimates(BaseModel, use_attribute_docstrings=True):
    """Heuristic range estimates from model evaluation."""

    per_value: dict[str, Range] = {}
    """Range information for named values in the model."""

    def __getitem__(self, key):
        """Get range information for value by name."""
        return self.per_value[key]

    def __setitem__(self, key, value):
        """Set range information for value by name."""
        self.per_value[key] = value

    def __contains__(self, key):
        """Check whether there are range estimates for value by name."""
        return key in self.per_value

    @classmethod
    def from_eval(cls, model: ir.Model, inputs: list) -> "RangeEstimates":
        """Gather heuristic range estimates from model evaluation."""

        # Evaluate the model to gather the execution context and ensure the
        # context is always a list of dictionaries
        outputs, contexts = evaluate_model(model, inputs)

        if not isinstance(contexts, list):
            contexts = [contexts]

        # Collect values from the execution context, differentiating inputs,
        # outputs and intermediates from constants.
        value_map = ir.convenience.create_value_mapping(model.graph)
        constants = {}
        values = {}

        for key, value in value_map.items():
            if (value := ir.convenience.get_const_tensor(value)) is not None:
                constants[key] = value.numpy()

        for context in contexts:
            for key, value in context.items():
                # 1. Constants are extracted directly form the model as these do
                #    not change (they do not really have a range).
                if key in constants:
                    values[key] = constants[key]
                    continue

                # 2. Global inputs and values produced by the model (outputs and
                #    intermediates) are stacked along the batch dimension.
                if key and value is not None:
                    if key not in values:
                        values[key] = value
                    else:
                        if value.ndim == 0 and values[key].ndim == 0:
                            if value != values[key]:
                                raise RuntimeError(
                                    f"Inconsistent value for non-batched {key}"
                                )
                        else:
                            values[key] = np.concat(
                                (values[key], value), axis=0
                            )

        # Generate range estimates by summarizing input, output and intermediate
        # values along the batch axis (constants are not summarized).
        estimates = RangeEstimates()

        for key, value in values.items():
            if key in constants:
                estimates[key] = Range(min=value, max=value)
            else:
                try:
                    estimates[key] = Range(
                        min=np.asarray(np.min(value, keepdims=True)),
                        max=np.asarray(np.max(value, keepdims=True)),
                    )
                except:  # noqa: broad on purpose
                    del estimates.per_value[key]

        return estimates
