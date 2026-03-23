"""
Unit tests for the DeepSynth environment.

Tests cover:
- DSL interpreter (parsing, evaluation, edge cases)
- Environment structure (splits, task counts, stable ordering)
- submit tool (gold answers, wrong answers, double submit, timeout)
- test tool (visible example feedback)
"""

import pytest
from openreward.environments.types import JSONObject

from deepsynth import DeepSynth, SubmitParams, CheckCodeParams, _records_by_id
from dsl import evaluate_program, generate_test_cases, get_input_types


# ---------------------------------------------------------------------------
# DSL interpreter tests
# ---------------------------------------------------------------------------

class TestDSL:
    """Test the DeepCoder DSL interpreter against known programs."""

    def test_head(self):
        assert evaluate_program("LIST|HEAD,0", [[3, 1, 2]]) == 3

    def test_tail(self):
        assert evaluate_program("LIST|TAIL,0", [[3, 1, 2]]) == 2

    def test_head_empty(self):
        assert evaluate_program("LIST|HEAD,0", [[]]) is None

    def test_tail_empty(self):
        assert evaluate_program("LIST|TAIL,0", [[]]) is None

    def test_access(self):
        assert evaluate_program("INT|LIST|ACCESS,0,1", [2, [10, 20, 30]]) == 30

    def test_access_out_of_bounds(self):
        assert evaluate_program("INT|LIST|ACCESS,0,1", [5, [10, 20]]) is None

    def test_access_negative(self):
        # DeepCoder ACCESS only allows non-negative indices
        assert evaluate_program("INT|LIST|ACCESS,0,1", [-1, [10, 20]]) is None

    def test_minimum(self):
        assert evaluate_program("LIST|MINIMUM,0", [[5, 3, 8, 1]]) == 1

    def test_maximum(self):
        assert evaluate_program("LIST|MAXIMUM,0", [[5, 3, 8, 1]]) == 8

    def test_length(self):
        assert evaluate_program("LIST|LENGTH,0", [[1, 2, 3]]) == 3

    def test_sum(self):
        assert evaluate_program("LIST|SUM,0", [[1, 2, 3]]) == 6

    def test_count_even(self):
        assert evaluate_program("LIST|COUNT,EVEN,0", [[1, 2, 3, 4]]) == 2

    def test_count_odd(self):
        assert evaluate_program("LIST|COUNT,ODD,0", [[1, 2, 3, 4]]) == 2

    def test_count_positive(self):
        assert evaluate_program("LIST|COUNT,>0,0", [[-1, 0, 1, 2]]) == 2

    def test_count_negative(self):
        assert evaluate_program("LIST|COUNT,<0,0", [[-1, 0, 1, -2]]) == 2

    def test_take(self):
        assert evaluate_program("INT|LIST|TAKE,0,1", [3, [1, 2, 3, 4, 5]]) == [1, 2, 3]

    def test_drop(self):
        assert evaluate_program("INT|LIST|DROP,0,1", [2, [1, 2, 3, 4]]) == [3, 4]

    def test_sort(self):
        assert evaluate_program("LIST|SORT,0", [[3, 1, 2]]) == [1, 2, 3]

    def test_reverse(self):
        assert evaluate_program("LIST|REVERSE,0", [[1, 2, 3]]) == [3, 2, 1]

    def test_filter_positive(self):
        assert evaluate_program("LIST|FILTER,>0,0", [[-1, 2, -3, 4]]) == [2, 4]

    def test_filter_negative(self):
        assert evaluate_program("LIST|FILTER,<0,0", [[-1, 2, -3, 4]]) == [-1, -3]

    def test_filter_even(self):
        assert evaluate_program("LIST|FILTER,EVEN,0", [[1, 2, 3, 4]]) == [2, 4]

    def test_filter_odd(self):
        assert evaluate_program("LIST|FILTER,ODD,0", [[1, 2, 3, 4]]) == [1, 3]

    def test_map_plus1(self):
        assert evaluate_program("LIST|MAP,+1,0", [[1, 2, 3]]) == [2, 3, 4]

    def test_map_times2(self):
        assert evaluate_program("LIST|MAP,*2,0", [[1, 2, 3]]) == [2, 4, 6]

    def test_map_div2(self):
        # int(x/2) truncation toward zero
        assert evaluate_program("LIST|MAP,/2,0", [[3, -3]]) == [1, -1]

    def test_map_div2_vs_floordiv(self):
        # Verify int(x/2) != x//2 for negatives
        assert evaluate_program("LIST|MAP,/2,0", [[-3]]) == [-1]
        assert -3 // 2 == -2  # floor division differs

    def test_map_square(self):
        assert evaluate_program("LIST|MAP,**2,0", [[2, -3]]) == [4, 9]

    def test_map_negate(self):
        assert evaluate_program("LIST|MAP,*-1,0", [[1, -2, 3]]) == [-1, 2, -3]

    def test_zipwith_add(self):
        assert evaluate_program("LIST|LIST|ZIPWITH,+,0,1", [[1, 2], [3, 4]]) == [4, 6]

    def test_zipwith_min_length(self):
        # ZIPWITH truncates to shorter list
        assert evaluate_program("LIST|LIST|ZIPWITH,+,0,1", [[1, 2, 3], [10]]) == [11]

    def test_zipwith_min(self):
        assert evaluate_program("LIST|LIST|ZIPWITH,min,0,1", [[5, 1], [2, 3]]) == [2, 1]

    def test_scan1l_add(self):
        assert evaluate_program("LIST|SCAN1L,+,0", [[1, 2, 3, 4]]) == [1, 3, 6, 10]

    def test_scan1l_multiply(self):
        assert evaluate_program("LIST|SCAN1L,*,0", [[2, 3, 4]]) == [2, 6, 24]

    def test_scan1l_empty(self):
        assert evaluate_program("LIST|SCAN1L,+,0", [[]]) == []

    def test_scan1l_max(self):
        assert evaluate_program("LIST|SCAN1L,max,0", [[3, 1, 4, 1, 5]]) == [3, 3, 4, 4, 5]

    def test_multi_step(self):
        # MAP[+1] then SORT: [3,1,2] -> [4,2,3] -> [2,3,4]
        assert evaluate_program("LIST|MAP,+1,0|SORT,1", [[3, 1, 2]]) == [2, 3, 4]

    def test_self_zipwith(self):
        # ZIPWITH[*](list, list) = element-wise square
        assert evaluate_program("LIST|ZIPWITH,*,0,0", [[2, 3]]) == [4, 9]

    def test_input_types(self):
        assert get_input_types("LIST|MAP,+1,0") == ["LIST"]
        assert get_input_types("INT|LIST|TAKE,0,1") == ["INT", "LIST"]
        assert get_input_types("LIST|LIST|ZIPWITH,+,0,1") == ["LIST", "LIST"]
        assert get_input_types("LIST|LIST|LIST|ZIPWITH,+,0,1") == ["LIST", "LIST", "LIST"]

    def test_generate_test_cases(self):
        cases = generate_test_cases("LIST|MAP,+1,0", n=10, seed=42)
        assert len(cases) == 10
        for c in cases:
            assert "inputs" in c
            assert "output" in c
            # Verify correctness
            actual = evaluate_program("LIST|MAP,+1,0", c["inputs"])
            assert actual == c["output"]


# ---------------------------------------------------------------------------
# Environment structure tests
# ---------------------------------------------------------------------------

class TestStructure:
    def test_splits(self):
        assert DeepSynth.list_splits() == ["train", "test"]

    def test_test_count(self):
        tasks = DeepSynth.list_tasks("test")
        assert len(tasks) == 792

    def test_train_count(self):
        tasks = DeepSynth.list_tasks("train")
        assert len(tasks) == 1353

    def test_invalid_split(self):
        assert DeepSynth.list_tasks("nonexistent") == []

    def test_task_spec_fields(self):
        task = DeepSynth.list_tasks("test")[0]
        required = {"id", "difficulty", "examples"}
        assert required.issubset(set(task.keys()))
        # Hidden data should NOT be in the task spec
        assert "program" not in task
        assert "hidden_tests" not in task

    def test_all_difficulties_present(self):
        tasks = DeepSynth.list_tasks("test")
        difficulties = {t["difficulty"] for t in tasks}
        assert difficulties == {1, 2, 3, 4, 5}

    def test_stable_ordering(self):
        tasks_a = DeepSynth.list_tasks("test")
        tasks_b = DeepSynth.list_tasks("test")
        assert [t["id"] for t in tasks_a] == [t["id"] for t in tasks_b]

    def test_unique_ids(self):
        all_tasks = DeepSynth.list_tasks("test") + DeepSynth.list_tasks("train")
        ids = [t["id"] for t in all_tasks]
        assert len(ids) == len(set(ids))

    def test_examples_present(self):
        for task in DeepSynth.list_tasks("test")[:10]:
            assert len(task["examples"]) > 0
            for ex in task["examples"]:
                assert "inputs" in ex
                assert "output" in ex

    def test_hidden_tests_present(self):
        """Verify hidden tests exist in the full records."""
        for task in DeepSynth.list_tasks("test")[:10]:
            record = _records_by_id[task["id"]]
            assert len(record["hidden_tests"]) >= 5


# ---------------------------------------------------------------------------
# Gold answer tests (reward=1.0)
# ---------------------------------------------------------------------------

def _get_task_by_program(program: str) -> JSONObject | None:
    """Find a test task with the given ground-truth program."""
    for task_spec in DeepSynth.list_tasks("test"):
        record = _records_by_id[task_spec["id"]]
        if record["program"] == program:
            return task_spec
    return None


# Gold solutions: (program_str, python_code)
GOLD_SOLUTIONS = [
    # T=1: simple single-step programs
    (
        "LIST|MAP,*2,0",
        "def solve(l): return [x * 2 for x in l]",
    ),
    (
        "LIST|SORT,0",
        "def solve(l): return sorted(l)",
    ),
    (
        "LIST|REVERSE,0",
        "def solve(l): return list(reversed(l))",
    ),
    (
        "LIST|HEAD,0",
        "def solve(l): return l[0]",
    ),
    (
        "LIST|COUNT,EVEN,0",
        "def solve(l): return sum(1 for x in l if x % 2 == 0)",
    ),
    (
        "LIST|FILTER,>0,0",
        "def solve(l): return [x for x in l if x > 0]",
    ),
    (
        "LIST|MAP,/2,0",
        "def solve(l): return [int(x / 2) for x in l]",
    ),
    (
        "LIST|SCAN1L,-,0",
        "def solve(l):\n    r = [l[0]]\n    for x in l[1:]: r.append(r[-1] - x)\n    return r",
    ),
    # T=2: two-step programs
    (
        "LIST|MAP,*2,0|SCAN1L,max,1",
        "def solve(l):\n    d = [x * 2 for x in l]\n    r = [d[0]]\n    for x in d[1:]: r.append(max(r[-1], x))\n    return r",
    ),
    (
        "LIST|FILTER,>0,0|TAIL,1",
        "def solve(l):\n    f = [x for x in l if x > 0]\n    return f[-1] if f else None",
    ),
]


class TestGold:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("program,code", GOLD_SOLUTIONS)
    async def test_gold_answer(self, program: str, code: str):
        task_spec = _get_task_by_program(program)
        if task_spec is None:
            pytest.skip(f"No test task found for program: {program}")
        env = DeepSynth(task_spec=task_spec)
        result = await env.submit(SubmitParams(code=code))
        assert result.reward == 1.0, f"Expected reward=1.0 for {program}, got {result.reward}"
        assert result.finished is True


# ---------------------------------------------------------------------------
# Expected failure tests (reward=0.0)
# ---------------------------------------------------------------------------

class TestXFail:
    @pytest.mark.asyncio
    async def test_wrong_answer(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="def solve(*args): return None"))
        assert result.reward == 0.0
        assert result.finished is True

    @pytest.mark.asyncio
    async def test_constant_answer(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="def solve(*args): return 42"))
        assert result.reward == 0.0
        assert result.finished is True


# ---------------------------------------------------------------------------
# Submit tool mechanics
# ---------------------------------------------------------------------------

class TestSubmit:
    @pytest.mark.asyncio
    async def test_double_submit_rejected(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        await env.submit(SubmitParams(code="def solve(*args): return None"))
        result = await env.submit(SubmitParams(code="def solve(*args): return None"))
        assert result.reward == 0.0
        assert result.finished is True
        assert "already_submitted" in str(result.metadata.get("error", ""))

    @pytest.mark.asyncio
    async def test_syntax_error(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="def solve(: broken"))
        assert result.reward == 0.0
        assert result.finished is True

    @pytest.mark.asyncio
    async def test_no_solve_function(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="x = 42"))
        assert result.reward == 0.0
        assert result.finished is True

    @pytest.mark.asyncio
    async def test_timeout(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="def solve(*args):\n    while True: pass"))
        assert result.reward == 0.0
        assert result.finished is True

    @pytest.mark.asyncio
    async def test_submit_metadata_fields(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.submit(SubmitParams(code="def solve(*args): return None"))
        assert "reward" in result.metadata
        assert result.finished is True


# ---------------------------------------------------------------------------
# Test tool
# ---------------------------------------------------------------------------

class TestTestTool:
    @pytest.mark.asyncio
    async def test_correct_code(self):
        """Test tool should show pass/fail for visible examples."""
        task = _get_task_by_program("LIST|MAP,*2,0")
        if task is None:
            pytest.skip("No MAP*2 task")
        env = DeepSynth(task_spec=task)
        result = await env.test(CheckCodeParams(code="def solve(l): return [x * 2 for x in l]"))
        assert result.finished is False
        assert result.reward == 0.0  # test tool never gives reward
        assert "5/5" in result.blocks[0].text or "PASS" in result.blocks[0].text

    @pytest.mark.asyncio
    async def test_wrong_code(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        result = await env.test(CheckCodeParams(code="def solve(*args): return None"))
        assert result.finished is False
        assert "FAIL" in result.blocks[0].text

    @pytest.mark.asyncio
    async def test_prompt_exists(self):
        task = DeepSynth.list_tasks("test")[0]
        env = DeepSynth(task_spec=task)
        prompt = env.get_prompt()
        assert len(prompt) == 1
        assert "solve" in prompt[0].text
        assert "Examples" in prompt[0].text
        # Hidden tests should NOT be in the prompt
        assert "hidden" not in prompt[0].text.lower() or "hidden test" in prompt[0].text.lower()
