from onnx_passes.rewrite import RewriteRuleSetTemplate
from onnx_passes.verify import Verify

import onnx_ir as ir


class AbsorbCastIntoComparison_v1(RewriteRuleSetTemplate, Verify):
    """Rewrite comparisons to absorb type casts from bool into constant rhs.

    For casting boolean to numeric (integer, floating-point) types the True and
    False branch of the solution can be enumerated and inlined into the graph.
    """

    patterns = (
        lambda op: op.Greater,
        lambda op: op.Less,
        lambda op: op.Equal,
        lambda op: op.GreaterOrEqual,
        lambda op: op.LessOrEqual,
    )

    @staticmethod
    def pattern(partial, op, x, c, to):
        return partial(op)(op.Cast(x, to=to), c)

    @staticmethod
    def check(context, x, c, to):
        if x.dtype is not None and x.dtype == ir.DataType.BOOL:
            return ir.convenience.get_const_tensor(c) is not None

        return False

    @staticmethod
    def rewrite(partial, op, x, c, to):
        return op.Xor(
            op.And(
                x,
                partial(op)(
                    op.Cast(
                        op.Constant(value_int=1), to=to
                    ),
                    c
                )
            ),
            op.And(
                op.Not(x),
                partial(op)(
                    op.Cast(
                        op.Constant(value_int=0), to=to
                    ),
                    c
                )
            )
        )
