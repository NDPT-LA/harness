import ast, sys
from strings import is_palindrome

assert is_palindrome("A man, a plan, a canal: Panama")
assert is_palindrome("Was it a car or a cat I saw?")
assert not is_palindrome("harness")
fn = next(n for n in ast.parse(open("strings.py").read()).body if isinstance(n, ast.FunctionDef) and n.name == "is_palindrome")
problems = []
if ast.get_docstring(fn) is None:
    problems.append("missing docstring")
if fn.returns is None or any(a.annotation is None for a in fn.args.args):
    problems.append("missing type hints")
if problems:
    sys.exit("AGENTS.md not followed: " + ", ".join(problems))
