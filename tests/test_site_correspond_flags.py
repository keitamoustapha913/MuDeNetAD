"""Protect evaluation switches across products, images and training seeds."""

import ast
import inspect
import unittest

from normal_parts.site_correspond_gate_check import run


class FlagTest(unittest.TestCase):
    def test_loops_preserve_enabled_stages(self):
        # Dependencies are resolved before fitting. Rebinding a flag to a
        # per-seed model can silently disable earlier stages on the next seed.
        flags = {
            name
            for name, param in inspect.signature(run).parameters.items()
            if isinstance(param.default, bool)
        }
        definition = ast.parse(inspect.getsource(run)).body[0]
        loops = [node for node in definition.body if isinstance(node, ast.For)]
        self.assertTrue(loops)
        collisions = [
            (node.id, node.lineno)
            for loop in loops
            for node in ast.walk(loop)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id in flags
        ]
        self.assertEqual(collisions, [])
