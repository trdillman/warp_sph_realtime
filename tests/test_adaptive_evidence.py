"""Failed comparison samples remain consumable by strict JSON readers."""
import ast
import json
import math
from pathlib import Path


def test_nonfinite_comparison_samples_are_preserved_as_null():
    script = Path(__file__).resolve().parents[1] / "evidence/adaptive-step-20261224/compare_steps.py"
    function = next(node for node in ast.parse(script.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "finite_record")
    scope = {"math": math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), scope)
    record = {"samples": [{"fastest": math.nan, "height": math.inf}, {"fastest": 3.0}], "blown_up": True}
    saved = json.dumps(scope["finite_record"](record), allow_nan=False)
    assert json.loads(saved) == {"samples": [{"fastest": None, "height": None}, {"fastest": 3.0}], "blown_up": True}
