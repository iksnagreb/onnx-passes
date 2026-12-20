import os
import inspect
import yaml
import time

from pydantic import BaseModel
from pydantic_settings import CliApp, BaseSettings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import onnx_ir as ir
import numpy as np

# Common cleanup passes already implemented in ONNX IR, used here without any
# custom infrastructure.
import onnx_ir.passes.common

from onnx_passes.config import Config
from onnx_passes.ops import link_ops

from onnx_passes.analysis.summary import Summary
from onnx_passes.analysis.profile import Time, Metrics


class VerificationError(Exception):
    """Exception indicating verification failure evaluating the model."""
    ...


def enter_pass(model: ir.Model, p: "Pass"):
    """Log a pass to the active_pass metadata of the model."""
    model.meta.setdefault("active_passes", []).append(p)

    if "passes_list" not in model.meta:
        model.meta["passes_list"] = []

    if "modified_by" not in model.meta:
        model.meta["modified_by"] = []

    if "verified_by" not in model.meta:
        model.meta["verified_by"] = []

    if "analyzed_by" not in model.meta:
        model.meta["analyzed_by"] = []

    if "profiled_by" not in model.meta:
        model.meta["profiled_by"] = []


def leave_pass(model: ir.Model, p: "Pass"):
    """Remove the pass from the active_pass metadata of the model."""
    if (active := model.meta["active_passes"].pop()) != p:
        raise RuntimeError(
            f"Tried to exit {p.identifier} while {active.identifier} is active"
        )

    model.meta.setdefault("passes_list", []).append(p.identifier)


def active_pass(model: ir.Model) -> "Pass | None":
    """Get the active_pass metadata from the model."""
    if "active_passes" in model.meta:
        return model.meta["active_passes"][-1]

    return None


def active_pass_id(model: ir.Model) -> str | None:
    """Get the id (enumerating named passes) of the active pass."""
    if "active_passes" in model.meta:
        name = model.meta["active_passes"][-1].__class__.__name__
        counter = len(model.meta.setdefault("passes_list", []))

        return f"{counter:010d}-{name}"

    return None


def modified_by(model: ir.Model, p: "Pass"):
    """Add the active pass to the modified_by metadata of the model."""
    if (active := model.meta["active_passes"][-1]) != p:
        raise RuntimeError(
            f"Tried to log {p.identifier} while {active.identifier} is active"
        )

    model.meta.setdefault("modified_by", []).append(
        (len(model.meta["passes_list"]), p.identifier)
    )


def verified_by(model: ir.Model, p: "Pass", result: Any):
    """Add verification result the verified_by metadata of the model."""
    if (active := model.meta["active_passes"][-1]) != p:
        raise RuntimeError(
            f"Tried to log {p.identifier} while {active.identifier} is active"
        )

    model.meta.setdefault("verified_by", []).append(
        (len(model.meta["passes_list"]), p.identifier, result)
    )


def analyzed_by(model: ir.Model, p: "Pass", result: Any):
    """Add analysis result the analyzed_by metadata of the model."""
    if (active := model.meta["active_passes"][-1]) != p:
        raise RuntimeError(
            f"Tried to log {p.identifier} while {active.identifier} is active"
        )

    model.meta.setdefault("analyzed_by", []).append(
        (len(model.meta["passes_list"]), p.identifier, result)
    )


def profiled_by(model: ir.Model, p: "Pass", result: Any):
    """Add profiling result the profiled_by metadata of the model."""
    if (active := model.meta["active_passes"][-1]) != p:
        raise RuntimeError(
            f"Tried to log {p.identifier} while {active.identifier} is active"
        )

    model.meta.setdefault("profiled_by", []).append(
        (len(model.meta["passes_list"]), p.identifier, result)
    )


# Registry of ONNX pass implementations: Do not use directly, deriving from Pass
# base class registers implementations to and resolve_pass gets implementations
# from the registry.
_registry = {}


class Pass(ir.passes.PassBase, ABC):
    """Base class for ONNX passes implementation and registration.

    The base class takes care of registering new passes and uniformly
    orchestrating pass application, verification and logging.
    """

    def __init_subclass__(
            cls, module: str | None = None, name: str | None = None,
            version: int | None = None
    ):
        """Registers the subclass implementing the ONNX pass."""

        # Only register fully specialized classes, partial specializations are
        # marked abstract by deriving from ABC once more
        if ABC not in cls.__bases__:
            # If no pass module is given, use the module implementing the
            # operator subclass
            if module is None:
                module = cls.__module__

            # If no version is given explicitly, derive from the class name by
            # splitting on the version suffix _v
            if version is None:
                name, version = cls.__name__.split("_v")

            # Put into the registry uniquely identified by module-name-version
            # combination
            _registry[(module, name, int(version))] = cls

    @property
    def identifier(self):
        return f"{self.__class__.__module__}.{self.__class__.__name__}"

    def __init__(self, config=Config()):
        """Initializes the pass with a pass configuration."""
        self.config = config

    def __call__(self, model_or_result: ir.Model | ir.passes.PassResult, /):
        """Applies the pass to the model or result from previous pass."""

        # Accepts both, ir.Model and ir.passes.PassResult from any previous pass
        # application in a sequence of passes
        if isinstance(model_or_result, ir.passes.PassResult):
            model = model_or_result.model
        else:
            model = model_or_result

        # Write to log when entering the pass: Always log the pass to the
        # metadata and if configured write to the output and store checkpoints
        enter_pass(model, self)
        t0 = time.time()

        if self.config.logging.verbose:
            print(f"Entering {self.identifier}")

        if self.config.logging.checkpoint:
            ir.save(model, f"before-{self.config.logging.checkpoint}")

        # Evaluate the precondition on the model, which raises an exception to
        # indicate failure. Pass through any PreconditionError and wrap all
        # other exceptions in PreconditionError as well
        try:
            self.requires(model)
        except ir.passes.PreconditionError:
            raise
        except Exception as e:
            raise ir.passes.PreconditionError(
                f"Pre-condition for pass '{self.identifier}' failed"
            ) from e

        # Prepares the model and state for verification, e.g., by computing
        # expected outputs with the not-yet transformed model
        try:
            self.prepare_verify(model)
        except VerificationError:
            raise
        except Exception as e:
            raise VerificationError(
                f"Verification of pass '{self.identifier}' failed"
            ) from e

        # Call the pass implementation (provided by the specialization) on the
        # model producing a PassResult
        result = self.cleanup(self.call(model))

        # Ensure the implementation respects the API signature and yields a
        # PassResult and not simply a model or something entirely different
        if not isinstance(result, ir.passes.PassResult):
            raise TypeError(
                f"The result of the pass '{self.identifier}' should be"
                f" type PassResult."
                f" Please create one with ir.passes.PassResult()."
            )

        # Ensure the implementation respects the declared properties/categories
        # regarding in-place pass application
        if self.in_place and result.model is not model:
            raise ir.passes.PassError(
                f"The pass '{self.identifier}' is declared in-place,"
                f" but the model returned is *not* the same object as the input"
                f" model. Pass developer: Pass should return the same model"
                f" object or the in_place property should return False."
            )

        if not self.in_place and result.model is model:
            raise ir.passes.PassError(
                f"The pass '{self.identifier}' is declared not"
                f" in-place, but the model returned *is* the same object as the"
                f" input model. Pass developer: Pass should return a new model"
                f" object or the in_place property should return True."
            )

        # Write to log when leaving the pass: Always log the pass to the
        # metadata and if configured write to the output and store checkpoints
        if self.config.logging.checkpoint:
            ir.save(result.model, f"after-{self.config.logging.checkpoint}")

        # Detailed logging of intermediate models after pass application
        if self.config.logging.keep_intermediates:
            # Get the logging directory pathname
            path = Path(self.config.logging.keep_intermediates)  # noqa: Path
            # Make sure the directory exists...
            os.makedirs(path, exist_ok=True)
            # Mark this as the after-the-pass checkpoint
            filename = os.path.join(
                path, f"{active_pass_id(result.model)}.onnx"
            )
            # Save the model checkpoint
            ir.save(result.model, filename)

        # If the pass modified the model, apply the ONNX checker pass to check
        # the consistency of the model
        if result.modified:
            modified_by(result.model, self)

            if self.config.logging.verbose:
                print(f"Checking modified model after {self.identifier}")

            ir.passes.common.CheckerPass(full_check=True)(result.model)

            if self.config.logging.verbose:
                print(f"Successfully checked model after {self.identifier}")

        # Evaluate the postcondition on the pass result (model and indication on
        # whether the model has been modified), which raises an exception to
        # indicate failure. Pass through any PostconditionError and wrap all
        # other exceptions in PostconditionError as well
        try:
            self.ensures(result)
        except ir.passes.PostconditionError:
            raise
        except Exception as e:
            raise ir.passes.PostconditionError(
                f"Post-condition for pass '{self.identifier}' failed"
            ) from e

        # Finish verification of the transformed model, e.g., by comparing to
        # expected outputs from the not transformed model
        try:
            self.verify(result)
        except VerificationError:
            raise
        except Exception as e:
            raise VerificationError(
                f"Verification of pass '{self.identifier}' failed"
            ) from e

        # Final log message when leaving the pass and collect profiling
        # statistics into the metadata store if enabled.
        if self.config.logging.verbose:
            print(f"Leaving {self.identifier}")

        t1 = time.time()

        # Profile after pass application if enabled: Always logs pass execution
        # time, followed by either a selection of analysis passes (without graph
        # annotation) or model summary statistics.
        if self.config.analysis.profile:
            profiled_by(result.model, self, Time(start=t0, end=t1))

            if not isinstance(self.config.analysis.profile, bool):
                metrics = Metrics()

                for metric in self.config.analysis.profile.metrics:
                    for metric_pass in resolve_passes(metric):
                        metric_pass: Analysis = metric_pass(self.config)  # noqa
                        analysis = metric_pass.analyze(model)

                        metrics.by_name[metric_pass.identifier] = analysis
            else:
                metrics = Summary.from_model(result.model)

            profiled_by(result.model, self, metrics)

            # Collect basic pass application statistics from the metadata state
            # dictionary tracked via model metadata
            result.model.metadata_props["passes"] = yaml.dump({
                # Note: +1 as the currently active pass will only count after
                # leaving
                "total": len(result.model.meta["passes_list"]) + 1,
                "modified_by": len(result.model.meta["modified_by"]),
                "verified_by": len(result.model.meta["verified_by"]),
                "analyzed_by": len(result.model.meta["analyzed_by"]),
            }, sort_keys=False)

        leave_pass(result.model, self)

        return result

    def requires(self, model: ir.Model):
        """Evaluates the precondition on the model."""
        ...

    def ensures(self, result: ir.passes.PassResult):
        """Evaluates the postcondition on the pass result."""
        ...

    def prepare_verify(self, model: ir.Model):
        """Prepare model verification before applying the pass."""
        ...

    def verify(self, result: ir.passes.PassResult):
        """Verify the model after applying the pass."""
        ...

    @staticmethod
    def cleanup(result: ir.passes.PassResult):
        """Performs cleanup of the pass result."""
        return result


# Use importlib for dynamic imports
from importlib import import_module


def resolve_passes(identifier: Any) -> list[type[Pass]]:
    """Resolves a passes from the identifier string."""

    # Pass through already resolved pass classes and resolve module instances by
    # using the module name as the identifier
    if isinstance(identifier, type) and issubclass(identifier, Pass):
        return [identifier]

    if inspect.ismodule(identifier):
        identifier: str = identifier.__name__

    if not isinstance(identifier, str):
        raise SyntaxError(
            f"Illegal pass identifier: {identifier}"  # noqa: Might not have str
        )

    # First try to interpret as a fully qualified pass identifier, i.e., a
    # complete <module>.<name>_v<version> string
    *module, cls = identifier.split(".")
    name, *version = cls.split("_v")

    module = ".".join(module)

    if len(version) > 1:
        raise SyntaxError(f"Illegal pass identifier: {identifier}")

    try:
        version = int(version[0]) if version else None
    except ValueError:
        version = None

    try:
        return [_registry[(module, name, version)]]
    except KeyError:
        # Try dynamically importing (a) relative to the onnx_passes.passes
        # and (b) interpreting the module as a python module.
        try:
            m = import_module(f"onnx_passes.passes.{module}".strip("."))
            module = m.__name__
        except ModuleNotFoundError:
            try:
                import_module(f"{module}")
            except ModuleNotFoundError:
                pass

    # If no version is specified, try with the largest supported version
    # available in the registry
    if version is None:
        try:
            version = max(v for _, n, v in _registry.keys() if n == name)

            try:
                return [_registry[(module, name, version)]]
            except KeyError:
                pass
        except ValueError:
            pass

    # If name-version uniquely identifies a pass without the module, we can
    # resolve this
    passes = [
        cls for (_, n, v), cls in _registry.items() if
        n == name and v == version
    ]

    if len(passes) == 1:
        return passes

    # Does not seem to be a fully qualified pass identifier, but maybe this
    # refers to an entire module of passes to collect

    # Try dynamically importing (a) relative to the onnx_passes.passes
    # and (b) interpreting the identifier as a python module.
    try:
        m = import_module(f"onnx_passes.passes.{identifier}".strip("."))
        identifier = m.__name__
    except ModuleNotFoundError:
        try:
            import_module(f"{identifier}")
        except ModuleNotFoundError:
            if identifier not in {module for module, _, _ in _registry.keys()}:
                raise KeyError(f"Could not resolve passes: {identifier}")

    # Collect all passes registered within the module referred to by identifier
    passes = []

    for (module, name, version), cls in _registry.items():
        if module == identifier:
            passes.append(cls)

    if not passes:
        raise KeyError(f"Could not resolve passes: {identifier}")

    return passes


def resolve_module(identifier: str):
    """Resolves the module implementing a collection of passes."""

    # Try dynamically importing (a) relative to the onnx_passes.passes
    # and (b) interpreting the identifier as a python module.
    try:
        return import_module(f"onnx_passes.passes.{identifier}".strip("."))
    except ModuleNotFoundError:
        try:
            return import_module(f"{identifier}")
        except ModuleNotFoundError:
            return None


def give_canonical_names(model: ir.Model,
                         inplace: bool = True) -> ir.passes.PassResult:
    """Assigns canonical names to all nodes and values in the model graph."""

    # Optionally apply this to a deep copy of the model and keep the original
    # model unmodified. Deep copy to not entangle the metadata stores.
    if not inplace:
        model = model.clone(deep_copy=True)

    # Keep track of whether the model is actually modified, i.e., at least one
    # name (node or value) is changed
    modified = False

    # Give canonical names to all nodes in the graph based on their op-type and
    # the order of appearance, i.e., first Add will be Add_0, second Add_1, ...
    counts_per_op_type = {}

    for node in ir.traversal.RecursiveGraphIterator(model.graph):
        count = counts_per_op_type.setdefault(node.op_type, 0)
        counts_per_op_type[node.op_type] += 1

        new_name = f"{node.op_type}_{count}"
        modified = modified or new_name != node.name
        node.name = new_name

    # Give canonical names to all values derived by their producer's name or, in
    # case of constant values without producer, their consumers' names, i.e.,
    # the first output of Add_0 will be Add_0_output_0, etc.
    for name, value in ir.convenience.create_value_mapping(model.graph).items():
        if value in model.graph.inputs:
            index = model.graph.inputs.index(value)

            new_name = f"global_input__{index}"
            modified = modified or name != value.name
            value.name = new_name

            continue

        if value in model.graph.outputs:
            index = model.graph.outputs.index(value)

            new_name = f"global_output__{index}"
            modified = modified or name != value.name
            value.name = new_name

            continue

        if (producer := value.producer()) is not None:
            index = producer.outputs.index(value)

            new_name = f"{producer.name}_output_{index}"
            modified = modified or name != value.name
            value.name = new_name

            continue

        # Neither global input or output, nor produced in the graph: Must be a
        # constant initializer value: Name derived from all consumers in order.
        if value.consumers():
            new_names = []

            for consumer in value.consumers():
                index = consumer.inputs.index(value)
                new_names.append(f"{consumer.name}_input_{index}")

            new_name = "_".join(new_names)

            # If there already is an initializer of this name, rename to
            # the initializer to avoid a conflict
            if new_name in model.graph.initializers:
                if model.graph.initializers[new_name] != value:
                    model.graph.initializers[new_name].name = \
                        f"{new_name}_initializer"

            modified = modified or name != value.name
            value.name = new_name

    return ir.passes.PassResult(model, modified)


def cleanup(model: ir.Model, inplace: bool = True) -> ir.passes.PassResult:
    """Performs basic cleanup of the model graph."""

    # Optionally cleanup a deep copy of the model and keep the original
    # model unmodified. Deep copy to not entangle the metadata stores.
    if not inplace:
        model = model.clone(deep_copy=True)

    cleanup_passes = ir.passes.PassManager([
        ir.passes.common.TopologicalSortPass(),
        ir.passes.common.IdentityEliminationPass(),
        ir.passes.common.RemoveUnusedNodesPass(),
        ir.passes.common.RemoveUnusedFunctionsPass(),
        ir.passes.common.RemoveUnusedOpsetsPass(),
        # Lift all constants without any size limit
        ir.passes.common.LiftConstantsToInitializersPass(True, 0),
        ir.passes.common.RemoveInitializersFromInputsPass(),
        ir.passes.common.LiftSubgraphInitializersToMainGraphPass(),
        # Deduplicate all initializers without size limit (2**64 is effectively
        # no limit...)
        ir.passes.common.DeduplicateInitializersPass(size_limit=2 ** 64),
        ir.passes.common.ShapeInferencePass()
    ])

    result = cleanup_passes(model)
    result = give_canonical_names(result.model, inplace=True)

    return result


class Transformation(Pass, ABC):
    """Base class for deriving transformation passes modifying the model."""

    @property
    def in_place(self) -> bool:
        return True

    @property
    def changes_input(self) -> bool:
        return True

    def cleanup(self, result: ir.passes.PassResult):
        """Performs cleanup of the pass result."""

        # Apply basic ONNX IR cleanup transformations to the model if the result
        # indicates the model to be modified, skip cleaning up unchanged models
        if result.modified:
            if self.config.logging.verbose:
                print(f"Cleaning up after {self.identifier}")

            link_ops(result.model)

            cleanup(result.model, inplace=True)
            give_canonical_names(result.model, inplace=True)

            return ir.passes.PassResult(result.model, True)

        return result


# Dictionary of known metadata keys as claimed by Analysis passes: Used to keep
# track of a unique assignment of keys to passes
_metadata_keys = {}


class Analysis(Pass, ABC):
    """Base class for deriving analysis passes not modifying the model."""

    def __init__(self, config: Config = Config()):
        super().__init__(config)

        # Ensure each metadata_key is used by exactly one analysis pass, the
        # first one to register claims the key.
        if self.metadata_key in _metadata_keys:
            if (other := _metadata_keys[self.metadata_key]) != self.identifier:
                raise RuntimeError(
                    f"{self.identifier}: metadata_key '{self.metadata_key}' is"
                    f" already used by {other}"
                )

        _metadata_keys[self.metadata_key] = self.identifier

    @property
    def metadata_key(self):
        """Model serialized metadata key to store analysis results."""
        return self.__class__.__name__.lower()

    @property
    def in_place(self) -> bool:
        return True

    @property
    def changes_input(self) -> bool:
        return True

    @abstractmethod
    def analyze(self, model: ir.Model) -> Any:
        """Collect any analysis result from the model."""
        ...

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        # Log the analysis results to the non-serialized metadata store as is,
        # i.e., as any python object to be pickled at the end.
        if (result := self.analyze(model)) is None:
            return ir.passes.PassResult(model, False)

        analyzed_by(model, self, result)

        # Convert the results to YAML format for serialization as a serialized
        # string in the model metadata_props and printed to console.
        if isinstance(result, BaseModel):
            result = result.model_dump(exclude_defaults=True)

        # Render NumPy arrays as lists and do not generate aliases/references
        # for repeated YAML structures.
        def ndarray_representer(dumper: yaml.Dumper, array: np.ndarray):
            if isinstance(array := array.tolist(), list):
                return dumper.represent_list(array)
            return dumper.represent_data(array)

        yaml.add_representer(np.ndarray, ndarray_representer)

        class Dumper(yaml.Dumper):
            def ignore_aliases(self, data):
                return True

        result = yaml.dump(result, Dumper=Dumper, sort_keys=False)
        model.metadata_props[self.metadata_key] = result

        if self.config.logging.verbose:
            print(f"\n{result}")

        # Analysis passes never change the model (changing metadata annotations
        # are not considered as changing the model).
        return ir.passes.PassResult(model, False)


class Sequential(Pass, ABC):
    """Sequence of passes, optionally applied exhaustive.

    Attributes
    ----------
    passes : list
        List of unresolved passes, can be classes, modules or string identifiers
    exhaustive : bool = False
        Apply the sequence exhaustively until the model stops changing
    """

    passes: list
    exhaustive: bool = False

    @property
    def in_place(self) -> bool:
        return all(p.in_place for p in self.passes)

    @property
    def changes_input(self) -> bool:
        return any(p.changes_input for p in self.passes)

    def __init__(self, config: Config = Config()):
        """Initializes the sequence by resolving and configuring the passes."""
        super().__init__(config)

        # Resolve all passes (each identifier from the list might resolve to a
        # collection of passes) and pass on the configuration
        self.passes = [
            cls(config) for p in self.passes for cls in resolve_passes(p)
        ]

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        """Applies the sequence of passes to the model."""

        # Wrap the sequence in a new pass manager to run the sequence and always
        # run the sequence at least once
        passes = ir.passes.PassManager(self.passes)
        result = passes(model)
        modified = result.modified

        # If the composed pass is marked exhaustive, apply the sequence of
        # passes as long as there are changes to the model
        while self.exhaustive and result.modified:
            result = passes(result.model)
            modified = modified or result.modified

        return ir.passes.PassResult(result.model, modified)


class Configurable(Pass, ABC):
    """Base class for passes configurable via custom pydantic settings.

    Attributes
    ----------
    settings_key : str
        Settings key in global pass configuration.
    settings : type[BaseSettings]
        Settings type derived from pydantic BaseSettings.
    """

    settings_key: str
    settings: type[BaseSettings]

    def __init__(self, config: Config = Config()):
        super().__init__(config)

        # First try to load existing settings from the global configuration, if
        # the settings_key is present.
        settings = {}

        if hasattr(self.config, self.settings_key):
            settings = getattr(self.config, self.settings_key)

        # Update settings by running a pydantic CliApp and writing back into the
        # global configuration at the settings_key.
        settings = CliApp.run(self.settings, **settings)
        setattr(self.config, self.settings_key, settings)
