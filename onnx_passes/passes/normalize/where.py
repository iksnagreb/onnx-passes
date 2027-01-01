from onnx_passes.rewrite import RewriteRule
from onnx_passes.verify import Verify

import onnx_ir as ir


class RewriteBooleanWhereAsXor_v1(RewriteRule, Verify):
    """Rewrite Where with all boolean inputs as a boolean Xor expression."""

    @staticmethod
    def pattern(op, condition, x, y):
        return op.Where(condition, x, y)

    @staticmethod
    def check(op, condition, x, y):
        return x.dtype == y.dtype == ir.DataType.BOOL

    @staticmethod
    def rewrite(op, condition, x, y):
        return op.Xor(op.And(condition, x), op.And(op.Not(condition), y))


class RewriteWhereAsCast_v1(RewriteRule, Verify):
    """Rewrite Where selecting between two constant numeric options as Cast."""

    @staticmethod
    def pattern(op, condition, x, y):
        return op.Where(condition, x, y)

    @staticmethod
    def check(op, condition, x, y):
        if ir.convenience.get_const_tensor(x) is None:
            return False

        if ir.convenience.get_const_tensor(y) is None:
            return False

        if (dtype := x.dtype) is not None and y.dtype == dtype:
            return dtype.is_integer() or dtype.is_floating_point()

        return False

    @staticmethod
    def rewrite(op, condition, x, y):
        return op.Add(
            op.Mul(
                op.CastLike(
                    condition,
                    x
                ),
                op.Sub(
                    x,
                    y
                )
            ),
            y
        )
