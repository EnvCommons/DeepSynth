"""
DeepSynth — OpenReward environment for program synthesis from I/O examples.

Agents are given input-output examples of integer/list transformations and must
write a Python function that implements the transformation. Graded against hidden
test cases generated from the ground-truth DeepCoder DSL program.

Dataset: DeepCoder (Balog et al., ICLR 2017)
Reference: DeepSynth (Fijalkow et al., AAAI 2022) — https://deepsynth.labri.fr/
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
from pathlib import Path

from pydantic import BaseModel

from openreward.environments import Environment, JSONObject, Server, TextBlock, ToolOutput, tool


# --- Module-level data loading ---

if os.path.exists("/orwd_data"):
    _DATA_PATH = Path("/orwd_data/deepsynth_tasks.json")
else:
    _DATA_PATH = Path(__file__).parent / "deepsynth_tasks.json"

with open(_DATA_PATH) as _f:
    _all_records: list[dict] = json.load(_f)

# Build task specs (expose id, difficulty, examples — hide program and hidden_tests)
# and a lookup dict for full records
_train_tasks: list[JSONObject] = []
_test_tasks: list[JSONObject] = []
_records_by_id: dict[str, dict] = {}

for _record in _all_records:
    _task_spec: JSONObject = {
        "id": _record["id"],
        "difficulty": _record["difficulty"],
        "examples": _record["examples"],
    }
    _records_by_id[_record["id"]] = _record
    if _record["split"] == "train":
        _train_tasks.append(_task_spec)
    else:
        _test_tasks.append(_task_spec)


# --- Code execution with process-based isolation ---
# Agent-submitted Python code runs in a forked subprocess with restricted globals
# and a hard timeout. This prevents infinite loops, memory bombs, and escapes.

EXEC_TIMEOUT = 5.0  # seconds

_mp_ctx = multiprocessing.get_context("fork")


def _exec_worker(conn, code: str, test_cases: list[dict]) -> None:
    """Worker function that runs in a forked child process.

    Executes agent code with restricted builtins, then tests the `solve`
    function against each test case.
    """
    try:
        safe_builtins = {
            "abs": abs, "all": all, "any": any, "bool": bool,
            "dict": dict, "enumerate": enumerate, "filter": filter,
            "float": float, "int": int, "isinstance": isinstance,
            "len": len, "list": list, "map": map, "max": max,
            "min": min, "print": lambda *a, **kw: None,  # no-op print
            "range": range, "reversed": reversed,
            "round": round, "set": set, "sorted": sorted, "str": str,
            "sum": sum, "tuple": tuple, "type": type, "zip": zip,
            "True": True, "False": False, "None": None,
        }
        restricted_globals = {"__builtins__": safe_builtins}

        exec(compile(code, "<submission>", "exec"), restricted_globals)

        solve_fn = restricted_globals.get("solve")
        if solve_fn is None:
            conn.send({"error": "No 'solve' function defined in submitted code."})
            return

        results = []
        for tc in test_cases:
            try:
                actual = solve_fn(*tc["inputs"])
                results.append(actual == tc["output"])
            except Exception as e:
                results.append(False)

        conn.send({"results": results})
    except SyntaxError as e:
        conn.send({"error": f"Syntax error: {e}"})
    except Exception as e:
        conn.send({"error": f"Execution error: {str(e)[:500]}"})
    finally:
        conn.close()


def _run_code_sync(code: str, test_cases: list[dict]) -> dict:
    """Run agent code in a forked subprocess with a hard timeout."""
    parent_conn, child_conn = _mp_ctx.Pipe(duplex=False)

    proc = _mp_ctx.Process(
        target=_exec_worker,
        args=(child_conn, code, test_cases),
        daemon=True,
    )
    proc.start()
    child_conn.close()

    timed_out = not parent_conn.poll(timeout=EXEC_TIMEOUT)

    if timed_out:
        parent_conn.close()
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1)
        return {"error": f"Timeout after {EXEC_TIMEOUT:.0f}s — possible infinite loop."}

    try:
        result = parent_conn.recv()
    except (EOFError, OSError):
        result = None
    finally:
        parent_conn.close()
        proc.join(timeout=1)

    if result is None:
        return {"error": f"Process crashed (exit code {proc.exitcode})."}

    return result


async def _run_code(code: str, test_cases: list[dict]) -> dict:
    """Async wrapper: runs code in subprocess without blocking the event loop."""
    return await asyncio.to_thread(_run_code_sync, code, test_cases)


# --- Pydantic parameter models ---

class CheckCodeParams(BaseModel, extra="forbid"):
    code: str


class SubmitParams(BaseModel, extra="forbid"):
    code: str


# --- Environment class ---

class DeepSynth(Environment):
    """
    Environment for program synthesis from input-output examples.

    Agents see I/O examples of integer/list transformations and must write a
    Python function `solve` that implements the transformation. They can test
    their code against visible examples, then submit for grading against hidden
    test cases.
    """

    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}) -> None:
        super().__init__(task_spec)

        self.task_id: str = task_spec["id"]
        self.difficulty: int = task_spec["difficulty"]
        self.examples: list[dict] = task_spec["examples"]

        record = _records_by_id[self.task_id]
        self.hidden_tests: list[dict] = record["hidden_tests"]

        self.submitted = False

    @classmethod
    def list_splits(cls) -> list[str]:
        return ["train", "test"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        if split == "train":
            return _train_tasks
        if split == "test":
            return _test_tasks
        return []

    def get_prompt(self) -> list[TextBlock]:
        # Format examples as solve() calls
        example_lines = []
        for ex in self.examples:
            inputs = ex["inputs"]
            output = ex["output"]
            args_str = ", ".join(repr(inp) for inp in inputs)
            example_lines.append(f"solve({args_str}) => {repr(output)}")

        examples_block = "\n".join(example_lines)

        prompt = f"""You are given input-output examples of a function that operates on integers and integer lists. Your task is to write a Python function that implements the transformation.

## Examples

```
{examples_block}
```

## Instructions

Write a Python function `solve` that takes the input(s) as positional arguments and returns the output. Your function must generalize to any valid inputs, not just the examples shown above.

Notes:
- Inputs and outputs are integers or lists of integers.
- Integer division truncates toward zero (use `int(a / b)`, not `a // b`).
- Your code runs with a {EXEC_TIMEOUT:.0f}-second timeout and restricted builtins (no imports).

## Tools

1. **test(code)** — Test your code against the visible examples above. Returns pass/fail per example. You can use this to debug before submitting.
2. **submit(code)** — Submit for grading against hidden test cases. This is a **terminal action** — you get exactly one submission."""

        return [TextBlock(type="text", text=prompt)]

    @tool
    async def test(self, params: CheckCodeParams) -> ToolOutput:
        """Test your code against the visible I/O examples. Returns pass/fail for each example. Use this to debug before submitting."""
        result = await _run_code(params.code, self.examples)

        if "error" in result:
            output_text = f"Error: {result['error']}"
        else:
            results = result["results"]
            lines = []
            for i, (passed, ex) in enumerate(zip(results, self.examples)):
                args_str = ", ".join(repr(inp) for inp in ex["inputs"])
                status = "PASS" if passed else "FAIL"
                lines.append(f"  Example {i + 1}: {status}  solve({args_str}) => {repr(ex['output'])}")

            passed_count = sum(results)
            lines.insert(0, f"Results: {passed_count}/{len(results)} examples passed")
            output_text = "\n".join(lines)

        return ToolOutput(
            blocks=[TextBlock(type="text", text=output_text)],
            metadata={"result": result},
            reward=0.0,
            finished=False,
        )

    @tool
    async def submit(self, params: SubmitParams) -> ToolOutput:
        """Submit your final solution for grading against hidden test cases. This is a terminal action — you get exactly one submission."""
        if self.submitted:
            return ToolOutput(
                blocks=[TextBlock(type="text", text="Already submitted. Only one submission is allowed.")],
                metadata={"error": "already_submitted"},
                reward=0.0,
                finished=True,
            )

        self.submitted = True

        # Test against both visible examples and hidden test cases
        all_tests = self.examples + self.hidden_tests
        result = await _run_code(params.code, all_tests)

        if "error" in result:
            output_text = f"Submission failed: {result['error']}\n\nReward: 0.0"
            reward = 0.0
        else:
            results = result["results"]
            all_passed = all(results)
            reward = 1.0 if all_passed else 0.0

            passed_count = sum(results)
            total = len(results)
            n_visible = len(self.examples)
            n_hidden = len(self.hidden_tests)

            visible_passed = sum(results[:n_visible])
            hidden_passed = sum(results[n_visible:])

            lines = [
                f"Visible examples: {visible_passed}/{n_visible} passed",
                f"Hidden test cases: {hidden_passed}/{n_hidden} passed",
                f"",
                f"Reward: {reward:.1f}",
            ]
            output_text = "\n".join(lines)

        return ToolOutput(
            blocks=[TextBlock(type="text", text=output_text)],
            metadata={
                "reward": reward,
                "result": result,
            },
            reward=reward,
            finished=True,
        )


if __name__ == "__main__":
    Server([DeepSynth]).run()
