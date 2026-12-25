"""Generate code for test prompts and check it with restricted execution.

The safeguards (static check, isolated subprocess, time and memory limits) reduce
risk but are NOT a full sandbox. Run this only in a disposable environment such as Colab.
"""
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

from .utils import save_json

# Each prompt names the function or class so that it can be tested.
TEST_CASES = [
    {"id": "prime",
     "prompt": "Write a Python function is_prime(n) that returns True if n is a prime number, else False.",
     "test": "assert is_prime(7) and is_prime(2)\nassert not is_prime(1) and not is_prime(9)"},
    {"id": "binary_search",
     "prompt": "Write a Python function binary_search(arr, target) that returns the index of target in a sorted list, or -1 if it is missing.",
     "test": "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5], 4) == -1"},
    {"id": "reverse_string",
     "prompt": "Write a Python function reverse_string(s) that returns the reversed string.",
     "test": "assert reverse_string('hello') == 'olleh'\nassert reverse_string('') == ''"},
    {"id": "factorial",
     "prompt": "Write a Python function factorial(n) that returns the factorial of a non-negative integer.",
     "test": "assert factorial(0) == 1\nassert factorial(5) == 120"},
    {"id": "stack",
     "prompt": "Implement a Python class Stack with methods push(item), pop(), peek() and is_empty().",
     "test": "s = Stack()\nassert s.is_empty()\ns.push(1)\ns.push(2)\nassert s.peek() == 2\nassert s.pop() == 2\nassert s.pop() == 1\nassert s.is_empty()"},
    {"id": "csv_average",
     "prompt": "Write a Python function column_averages(path) that reads a CSV file with a header row and numeric values, using the csv module, and returns a dict mapping each column name to its average.",
     "test": "with open('data.csv', 'w') as f:\n    f.write('a,b\\n1,2\\n3,4\\n')\nassert column_averages('data.csv') == {'a': 2.0, 'b': 3.0}"},
    {"id": "duplicates",
     "prompt": "Write a Python function find_duplicates(items) that returns a list of the elements that appear more than once, each listed once.",
     "test": "assert sorted(find_duplicates([1, 2, 2, 3, 3, 3])) == [2, 3]\nassert list(find_duplicates([1, 2])) == []"},
    {"id": "merge_sort",
     "prompt": "Write a Python function merge_sort(arr) that returns a new sorted list using the merge sort algorithm.",
     "test": "assert merge_sort([5, 2, 4, 1, 3]) == [1, 2, 3, 4, 5]\nassert merge_sort([]) == []"},
    {"id": "palindrome",
     "prompt": "Write a Python function is_palindrome(s) that returns True if s is a palindrome, ignoring case and non-alphanumeric characters.",
     "test": "assert is_palindrome('A man, a plan, a canal: Panama')\nassert not is_palindrome('hello')"},
    {"id": "word_frequency",
     "prompt": "Write a Python function word_frequencies(text) that returns a dict of lowercase word counts, ignoring punctuation.",
     "test": "assert dict(word_frequencies('Hi, hi there!')) == {'hi': 2, 'there': 1}"},
]

ALLOWED_IMPORTS = {"math", "collections", "re", "string", "csv", "itertools", "functools",
                   "typing", "heapq", "bisect", "statistics"}
BANNED_NAMES = {"eval", "exec", "compile", "__import__", "input", "breakpoint",
                "globals", "locals", "vars", "getattr", "setattr", "delattr"}


def extract_code(text: str) -> str:
    """Take the first fenced block if present, otherwise drop leading prose lines."""
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    lines = text.strip().splitlines()
    for skip in range(min(4, len(lines))):
        candidate = "\n".join(lines[skip:])
        try:
            ast.parse(candidate)
            return candidate
        except (SyntaxError, ValueError):
            continue
    return text.strip()


def _is_main_guard(node) -> bool:
    return isinstance(node, ast.If) and "__name__" in ast.dump(node.test)


def static_check(code: str, allow_open: bool = False):
    """Return (syntax_ok, problem, cleaned_code)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        return False, f"syntax error: {error}", code
    tree.body = [n for n in tree.body if not _is_main_guard(n)]  # skip demo code

    banned = BANNED_NAMES if allow_open else BANNED_NAMES | {"open"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []
        for module in modules:
            if module.split(".")[0] not in ALLOWED_IMPORTS:
                return True, f"blocked import: {module}", code
        if isinstance(node, ast.Name) and node.id in banned:
            return True, f"blocked name: {node.id}", code
        if (isinstance(node, ast.Attribute) and node.attr.startswith("__")
                and node.attr not in {"__init__", "__name__"}):
            return True, f"blocked attribute: {node.attr}", code
    return True, None, ast.unparse(tree)


def _limit_resources():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))


def run_test(code: str, test: str, timeout: int):
    """Run code plus its assertions in a separate, isolated Python process."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "candidate.py"
        script.write_text(f"{code}\n\n{test}\n", encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(script)], cwd=tmp, env={},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                preexec_fn=_limit_resources if sys.platform.startswith("linux") else None,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if result.returncode == 0:
        return True, ""
    lines = result.stderr.strip().splitlines()
    return False, lines[-1] if lines else f"exit code {result.returncode}"


class CodeEvaluator:
    def __init__(self, config, model=None, tokenizer=None):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(self, prompt: str) -> str:
        messages = [{"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        with torch.autocast("cuda", dtype=torch.float16):
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def score(self, case: dict, generation: str) -> dict:
        code = extract_code(generation)
        syntax_ok, problem, safe_code = static_check(code, allow_open=case["id"] == "csv_average")
        passed, error = None, problem or ""
        if not syntax_ok:
            passed = False
        elif problem is None and self.config.execute_generated_code:
            passed, error = run_test(safe_code, case["test"], self.config.execution_timeout)
        return {"id": case["id"], "prompt": case["prompt"], "generation": generation,
                "code": code, "syntax_ok": syntax_ok, "passed": passed, "error": error}

    def evaluate(self, label: str = "finetuned") -> pd.DataFrame:
        rows = [self.score(case, self.generate(case["prompt"])) for case in TEST_CASES]
        results = pd.DataFrame(rows)
        results.insert(0, "model", label)
        return results

    @staticmethod
    def summarize(results: pd.DataFrame) -> dict:
        return {
            "prompts": len(results),
            "syntax_ok": int(results["syntax_ok"].sum()),
            "tests_passed": int((results["passed"] == True).sum()),  # noqa: E712
            "not_executed": int(results["passed"].isna().sum()),
        }

    def save(self, results: pd.DataFrame, name: str = "results") -> dict:
        folder = Path(self.config.evaluation_dir)
        folder.mkdir(parents=True, exist_ok=True)
        results.to_csv(folder / f"{name}.csv", index=False)
        summary = self.summarize(results)
        save_json({"summary": summary, "results": results.to_dict(orient="records")},
                  folder / f"{name}.json")
        print(f"Saved to {folder} | {summary}")
        return summary
