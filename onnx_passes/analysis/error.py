from pydantic import BaseModel, computed_field

import numpy as np


class MaxAbsError(BaseModel, use_attribute_docstrings=True):
    """Model maximum absolute error analysis result."""

    per_output: list[float] = []
    """Maximum absolute error per model output."""

    @computed_field()
    @property
    def total(self) -> float:
        """Maximum absolute error over all model outputs."""
        return max(self.per_output)

    @classmethod
    def from_outputs(cls, produced, expected) -> "MaxAbsError":
        """Calculate maximum absolute error from produced and expected outputs.
        """

        max_abs_error = MaxAbsError()

        for i, (x, y) in enumerate(zip(produced, expected)):
            try:
                max_abs_error.per_output.append(float(np.max(np.abs(x - y))))
            except TypeError:
                # Try fallback interpreting all values as 32-bit floats
                x = x.astype(np.float32)
                y = y.astype(np.float32)

                max_abs_error.per_output.append(float(np.max(np.abs(x - y))))

        return max_abs_error


class MeanAbsError(BaseModel, use_attribute_docstrings=True):
    """Model mean absolute error analysis result."""

    per_output: list[float] = []
    """Mean absolute error per model output."""

    @computed_field()
    @property
    def total(self) -> float:
        """Maximum mean absolute error over all model outputs."""
        return max(self.per_output)

    @classmethod
    def from_outputs(cls, produced, expected) -> "MeanAbsError":
        """Calculate mean absolute error from produced and expected outputs."""

        mean_abs_error = MeanAbsError()

        for i, (x, y) in enumerate(zip(produced, expected)):
            try:
                mean_abs_error.per_output.append(float(np.mean(np.abs(x - y))))
            except TypeError:
                # Try fallback interpreting all values as 32-bit floats
                x = x.astype(np.float32)
                y = y.astype(np.float32)

                mean_abs_error.per_output.append(float(np.mean(np.abs(x - y))))

        return mean_abs_error


class MeanSquaredError(BaseModel, use_attribute_docstrings=True):
    """Model mean squared error analysis result."""

    per_output: list[float] = []
    """Mean squared error per model output."""

    @computed_field()
    @property
    def total(self) -> float:
        """Maximum mean squared error over all model outputs."""
        return max(self.per_output)

    @classmethod
    def from_outputs(cls, produced, expected) -> "MeanSquaredError":
        """Calculate mean squared error from produced and expected outputs."""

        mean_squared_error = MeanSquaredError()

        for i, (x, y) in enumerate(zip(produced, expected)):
            try:
                mean_squared_error.per_output.append(
                    float(np.mean((x - y) ** 2))
                )
            except TypeError:
                # Try fallback interpreting all values as 32-bit floats
                x = x.astype(np.float32)
                y = y.astype(np.float32)

                mean_squared_error.per_output.append(
                    float(np.mean((x - y) ** 2))
                )

        return mean_squared_error
