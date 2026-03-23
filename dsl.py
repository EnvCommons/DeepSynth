"""
DeepCoder DSL interpreter for the DeepSynth environment.

Parses pipe-delimited program strings, evaluates them on inputs,
and generates random test cases from ground-truth programs.

Reference: https://github.com/nathanael-fijalkow/DeepSynth (DSL/deepcoder.py)
"""

from __future__ import annotations

import random
from typing import Any

# ---------------------------------------------------------------------------
# Primitive semantics
# ---------------------------------------------------------------------------
# Division uses int(x / d) (truncation toward zero), NOT x // d (floor).
# These differ for negatives: int(-3/2) == -1, but -3//2 == -2.

def _safe_head(l: list) -> int | None:
    return l[0] if l else None

def _safe_last(l: list) -> int | None:
    return l[-1] if l else None

def _safe_access(i: int | None, l: list) -> int | None:
    # DeepCoder ACCESS only allows non-negative indices
    if i is None or i < 0 or i >= len(l):
        return None
    return l[i]

def _safe_minimum(l: list) -> int | None:
    return min(l) if l else None

def _safe_maximum(l: list) -> int | None:
    return max(l) if l else None

def _take(n: int | None, l: list) -> list | None:
    if n is None:
        return None
    return l[:n]

def _drop(n: int | None, l: list) -> list | None:
    if n is None:
        return None
    return l[n:]

def _scan1l(op):
    """Cumulative left scan: ys[0]=xs[0], ys[n]=op(ys[n-1], xs[n])."""
    def _scan(l: list) -> list:
        if not l:
            return []
        result = [l[0]]
        for x in l[1:]:
            result.append(op(result[-1], x))
        return result
    return _scan

def _zipwith(op):
    def _zw(l1: list, l2: list) -> list:
        return [op(a, b) for a, b in zip(l1, l2)]
    return _zw


# All primitive semantics.
# Arity encoding: 1-arg functions take a single value, 2-arg functions are curried.
# For the evaluator we store (arity, function).
PRIMITIVES: dict[str, tuple[int, Any]] = {
    # Accessors: list -> int
    "HEAD":    (1, _safe_head),
    "TAIL":    (1, _safe_last),  # Called TAIL in the dataset (returns last element)
    "ACCESS":  (2, _safe_access),       # int -> list -> int

    # Aggregators: list -> int
    "MINIMUM": (1, _safe_minimum),
    "MAXIMUM": (1, _safe_maximum),
    "LENGTH":  (1, len),
    "SUM":     (1, sum),

    # Counters: list -> int
    "COUNT[<0]":   (1, lambda l: sum(1 for x in l if x < 0)),
    "COUNT[>0]":   (1, lambda l: sum(1 for x in l if x > 0)),
    "COUNT[EVEN]": (1, lambda l: sum(1 for x in l if x % 2 == 0)),
    "COUNT[ODD]":  (1, lambda l: sum(1 for x in l if x % 2 == 1)),

    # Slicing: int -> list -> list
    "TAKE": (2, _take),
    "DROP": (2, _drop),

    # Reordering: list -> list
    "SORT":    (1, sorted),
    "REVERSE": (1, lambda l: list(reversed(l))),

    # Filtering: list -> list
    "FILTER[<0]":   (1, lambda l: [x for x in l if x < 0]),
    "FILTER[>0]":   (1, lambda l: [x for x in l if x > 0]),
    "FILTER[EVEN]": (1, lambda l: [x for x in l if x % 2 == 0]),
    "FILTER[ODD]":  (1, lambda l: [x for x in l if x % 2 == 1]),

    # Mapping: list -> list
    "MAP[+1]":  (1, lambda l: [x + 1 for x in l]),
    "MAP[-1]":  (1, lambda l: [x - 1 for x in l]),
    "MAP[*2]":  (1, lambda l: [x * 2 for x in l]),
    "MAP[/2]":  (1, lambda l: [int(x / 2) for x in l]),
    "MAP[*3]":  (1, lambda l: [x * 3 for x in l]),
    "MAP[/3]":  (1, lambda l: [int(x / 3) for x in l]),
    "MAP[*4]":  (1, lambda l: [x * 4 for x in l]),
    "MAP[/4]":  (1, lambda l: [int(x / 4) for x in l]),
    "MAP[**2]": (1, lambda l: [x ** 2 for x in l]),
    "MAP[*-1]": (1, lambda l: [-x for x in l]),

    # Binary: list -> list -> list
    "ZIPWITH[+]":   (2, _zipwith(lambda a, b: a + b)),
    "ZIPWITH[-]":   (2, _zipwith(lambda a, b: a - b)),
    "ZIPWITH[*]":   (2, _zipwith(lambda a, b: a * b)),
    "ZIPWITH[min]": (2, _zipwith(min)),
    "ZIPWITH[max]": (2, _zipwith(max)),

    # Scanning: list -> list
    "SCAN1L[+]":   (1, _scan1l(lambda a, b: a + b)),
    "SCAN1L[-]":   (1, _scan1l(lambda a, b: a - b)),
    "SCAN1L[*]":   (1, _scan1l(lambda a, b: a * b)),
    "SCAN1L[min]": (1, _scan1l(min)),
    "SCAN1L[max]": (1, _scan1l(max)),
}


# ---------------------------------------------------------------------------
# Program parsing and evaluation
# ---------------------------------------------------------------------------

def get_input_types(program_str: str) -> list[str]:
    """Extract input variable types from the program string.

    Returns e.g. ['LIST'] for a single-list-input program,
    or ['INT', 'LIST'] for a two-input program.
    """
    parts = program_str.split("|")
    types = []
    for part in parts:
        token = part.split(",")[0]
        if token == "LIST":
            types.append("LIST")
        elif token == "INT":
            types.append("INT")
        else:
            break  # First non-variable token = end of declarations
    return types


def _resolve_op_name(tokens: list[str]) -> tuple[str, list[int]]:
    """Resolve operation name and argument indices from comma-split tokens.

    Handles both simple ops ('HEAD,0') and parameterized ops ('MAP,+1,0')
    where the parameter is the bracket content.
    """
    name = tokens[0]
    rest = tokens[1:]

    # Check if the name with bracket notation exists directly
    # e.g. if the full token was already 'MAP[+1]' (shouldn't happen from split, but defensive)
    if name in PRIMITIVES:
        arg_indices = [int(x) for x in rest]
        return name, arg_indices

    # Parameterized: the param is the first element of rest, remaining are arg indices
    # e.g. tokens = ['MAP', '+1', '0'] -> name='MAP[+1]', args=[0]
    if rest:
        bracketed = f"{name}[{rest[0]}]"
        if bracketed in PRIMITIVES:
            arg_indices = [int(x) for x in rest[1:]]
            return bracketed, arg_indices

    raise ValueError(f"Unknown primitive: {name} (tokens: {tokens})")


def evaluate_program(program_str: str, inputs: list) -> Any:
    """Execute a DeepCoder DSL program on given inputs.

    Args:
        program_str: Pipe-delimited program string, e.g. 'LIST|MAP[+1],0|SORT,1'
        inputs: List of input values matching the program's input types.

    Returns:
        The program's output, or None if execution fails (e.g. HEAD on empty list).
    """
    parts = program_str.split("|")
    stack: list[Any] = []
    input_idx = 0

    for part in parts:
        tokens = part.split(",")
        first = tokens[0]

        if first == "LIST" or first == "INT":
            if input_idx >= len(inputs):
                return None
            stack.append(inputs[input_idx])
            input_idx += 1
        else:
            try:
                op_name, arg_indices = _resolve_op_name(tokens)
                arity, func = PRIMITIVES[op_name]

                args = [stack[i] for i in arg_indices]

                # Check for None propagation
                if any(a is None for a in args):
                    stack.append(None)
                    continue

                if arity == 1:
                    result = func(args[0])
                elif arity == 2:
                    result = func(args[0], args[1])
                else:
                    result = func(*args)

                stack.append(result)
            except (IndexError, TypeError, ValueError, ZeroDivisionError):
                return None

    return stack[-1] if stack else None


# ---------------------------------------------------------------------------
# Test case generation
# ---------------------------------------------------------------------------

def generate_random_input(
    input_type: str,
    rng: random.Random,
    int_range: tuple[int, int] = (-256, 255),
    max_list_len: int = 20,
) -> Any:
    """Generate a random input matching the given type."""
    if input_type == "INT":
        return rng.randint(*int_range)
    elif input_type == "LIST":
        length = rng.randint(1, max_list_len)
        return [rng.randint(*int_range) for _ in range(length)]
    else:
        raise ValueError(f"Unknown input type: {input_type}")


def generate_test_cases(
    program_str: str,
    n: int = 20,
    seed: int = 42,
    int_range: tuple[int, int] = (-50, 50),
    max_list_len: int = 10,
) -> list[dict]:
    """Generate hidden test cases using the ground truth program.

    Generates random inputs, runs the program, and keeps cases where
    the output is not None (i.e. the program doesn't fail).

    Uses conservative ranges (-50..50, lists up to length 10) to avoid
    extreme values from MAP[**2] or SCAN1L[*].
    """
    input_types = get_input_types(program_str)
    if not input_types:
        return []

    rng = random.Random(seed)
    cases = []
    attempts = 0
    max_attempts = n * 10  # Try up to 10x to get enough valid cases

    while len(cases) < n and attempts < max_attempts:
        attempts += 1
        inputs = [generate_random_input(t, rng, int_range, max_list_len) for t in input_types]
        output = evaluate_program(program_str, inputs)

        if output is not None:
            cases.append({"inputs": inputs, "output": output})

    return cases
