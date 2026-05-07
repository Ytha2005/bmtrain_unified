"""Scan for module-level (non-function/non-class-body) usage of
``bmt.<attr>`` or ``bmtrain.<attr>``, which would fail during the
backend's own initialisation phase (because ``bmtrain.<attr>`` is not yet
populated at that time).

Only flags references that are evaluated at *module-load time*: top-level
expressions and class-body statements that aren't methods.  Method bodies
and function bodies are intentionally skipped as they only execute later.
"""
import ast
import os
import sys

ROOT = "/home/test/test01/yangth/bmt-uni/bmtrain_unified/bmtrain/_backends"
ALIASES = {"bmt", "bmtrain"}


class TopLevelAttrCollector(ast.NodeVisitor):
    def __init__(self):
        self.hits = []

    def visit_FunctionDef(self, node):
        # Skip the body, but still descend into decorators / default args
        # which DO run at module load time.
        for d in node.decorator_list:
            self._scan(d, f"@decorator on {node.name}")
        for d in (node.args.defaults + node.args.kw_defaults):
            if d is not None:
                self._scan(d, f"default arg in {node.name}")

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for d in node.decorator_list:
            self._scan(d, f"@decorator on class {node.name}")
        for b in node.bases:
            self._scan(b, f"base of class {node.name}")
        for k in node.keywords:
            self._scan(k.value, f"class-kw on {node.name}")
        # Class body: only flag top-level statements that aren't FunctionDef.
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            self._scan(stmt, f"class-body of {node.name}")

    def generic_visit(self, node):
        # Top-level (module body) statements and their direct sub-expressions.
        ast.NodeVisitor.generic_visit(self, node)

    def _scan(self, node, ctx):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                if sub.value.id in ALIASES:
                    self.hits.append(
                        (ctx, sub.value.id, sub.attr, getattr(sub, "lineno", "?"))
                    )


def scan_file(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as e:
        return [("SYNTAX-ERROR", "", str(e), 0)]
    c = TopLevelAttrCollector()
    # iterate top-level statements directly so visit_FunctionDef/ClassDef
    # behave correctly
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            c.visit_FunctionDef(stmt)
        elif isinstance(stmt, ast.ClassDef):
            c.visit_ClassDef(stmt)
        else:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                    if sub.value.id in ALIASES:
                        c.hits.append(
                            ("module-top", sub.value.id, sub.attr, getattr(sub, "lineno", "?"))
                        )
    return c.hits


def main():
    total = 0
    for backend in sorted(os.listdir(ROOT)):
        bdir = os.path.join(ROOT, backend)
        if not os.path.isdir(bdir):
            continue
        for dirpath, _, files in os.walk(bdir):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                hits = scan_file(path)
                if hits:
                    rel = os.path.relpath(path, ROOT)
                    for ctx, mod, attr, lno in hits:
                        print(f"{rel}:{lno}\t[{ctx}]\t{mod}.{attr}")
                        total += 1
    print(f"---- TOTAL HITS: {total} ----")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
