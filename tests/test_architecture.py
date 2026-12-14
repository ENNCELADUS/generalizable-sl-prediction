"""Check production imports and checkpoint loads without importing the models."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = {"training", "eval", "experiments"}


def imports(node, package):
    if isinstance(node, ast.Import):
        yield from (alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        yield from (f"{base}.{alias.name}" for alias in node.names)


def test_data_and_model_do_not_import_higher_layers():
    errors = []
    for layer in ("data", "model"):
        for path in (ROOT / "src" / layer).rglob("*.py"):
            relative = path.relative_to(ROOT)
            package = ".".join(relative.parent.parts)
            for node in ast.walk(ast.parse(path.read_text())):
                for name in imports(node, package):
                    if name.startswith("src.") and name.split(".")[1] in FORBIDDEN:
                        errors.append(f"{relative}:{node.lineno} imports {name}")
    assert not errors, "\n".join(errors)


def test_partial_checkpoint_loads_are_validated():
    errors = []
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        validated = {
            call.args[0]
            for call in calls
            if path == ROOT / "src/model/tx1.py"
            and isinstance(call.func, ast.Name)
            and call.func.id == "validate_load_result"
            and len(call.args) == 1
        }
        for call in calls:
            if not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr != "load_state_dict" or call in validated:
                continue
            strict = [kw.value for kw in call.keywords if kw.arg == "strict"]
            for value in call.args[1:2] + strict:
                if not isinstance(value, ast.Constant) or value.value is not True:
                    errors.append(f"{path.relative_to(ROOT)}:{call.lineno}")
    assert not errors, "Unchecked checkpoint loads: " + ", ".join(errors)
