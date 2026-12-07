# Python and numpy for a Dart developer

Just enough to write tasks 2.3, 2.4 and 3.2 (and to read the rest of the project). Every idea comes with its Dart equivalent. The examples are similar to your tasks on purpose, but none of them is the solution.

Run the examples yourself as you read:
```bash
uv run python docs/learn/playground.py
```

---

## 0. Where your functions sit

```
question ──format_for_model──▶ "query: Где течёт Волга?" ──model──▶ raw vector (384 numbers)
                                                                        │
                                                                    normalize
                                                                        │
corpus matrix (10,000 × 384, normalized once, saved in .npy) ──search──▶ top-k positions → ids
```

- `format_for_model` (2.3) is string work: it puts the right prefix in front of the text.
- `normalize` and `search` (2.4) are vector math. You write them with numpy, the standard Python library for arrays of numbers.

Task 3.2 adds one step after both searches:
```
dense search ──▶ top 100 ids ──┐
                               ├──rrf──▶ one fused list of (id, score), best first
BM25 search ───▶ top 100 ids ──┘
```
`rrf` is plain Python: lists, a dict and a sort, with no numpy (sections 2.7–2.11).

---

## 1. Running Python in this project

| What | Command |
|---|---|
| Run a script | `uv run python docs/learn/playground.py` |
| Interactive shell (REPL) to try one line at a time | `uv run python`, then type at `>>>`; leave with `exit()` |
| Run one function from the shell | `uv run python -c "from app.dense import format_for_model; print(format_for_model('Где Волга?', 'query', 'e5-small'))"` |
| Run some tests | `uv run pytest tests/test_dense.py -k prefix -x` |
| Type check (like `dart analyze`) | `uv run mypy` |
| Lint (like `dart analyze` lints) | `uv run ruff check .` |

`uv run` runs the command inside the project's virtual environment, with the exact library versions from `uv.lock`. It's like `dart run` using `pubspec.lock`.

pytest flags: `-k prefix` runs only the tests whose name contains "prefix", `-x` stops at the first failure, `-q` prints less. In a failure, the lines starting with `E` show what was expected and what you returned.

Dart has no REPL; Python does, and it's the fastest way to learn numpy. Try every snippet below in it.

---

## 2. Python syntax next to Dart

### 2.1 Functions, types, blocks

```dart
// Dart
String greet(String name, int times) {
  if (times > 1) {
    return 'Hi, $name x$times';
  } else if (times == 1) {
    return 'Hi, $name';
  } else {
    throw ArgumentError('times must be >= 1');
  }
}
```

```python
# Python
def greet(name: str, times: int) -> str:
    if times > 1:
        return f"Hi, {name} x{times}"
    elif times == 1:
        return f"Hi, {name}"
    else:
        raise ValueError("times must be >= 1")
```

What's different:
- **Indentation is the block.** No `{}`. A line ending in `:` opens a block, and the indented lines (4 spaces) belong to it.
- `elif` instead of `else if`; `and` / `or` / `not` instead of `&&` / `||` / `!`; `True` / `False` / `None` instead of `true` / `false` / `null`.
- **f-strings** are Dart's `'$name'` / `'${expr}'`: `f"{name}"`, `f"{a + b}"`. The `f` in front is required; without it, the braces are printed literally.
- `raise` is `throw`. `ValueError` is the usual "bad argument" error, like Dart's `ArgumentError`. `NotImplementedError` is Dart's `UnimplementedError`, which is what your stubs raise.
- No `var` / `final` / semicolons: `x = 5`.
- Names use `snake_case`: `format_for_model`, not `formatForModel`.

### 2.2 Types are hints, checked by mypy

Python doesn't check types when the code runs. `greet(5, "x")` starts running and fails somewhere inside. **mypy** reads the hints and reports mistakes before you run anything, like `dart analyze`. In this project mypy must pass.

One trap that Dart would catch at compile time: **a function that ends without `return` returns `None`.** If you leave a branch without `return`, Python silently returns `None`, the test fails with `assert None == 'query: ...'`, and mypy says `Missing return statement`.

### 2.3 `Literal`: a set of allowed strings

```python
Role = Literal["query", "passage"]
def format_for_model(text: str, role: Role, model: ModelName) -> str: ...
```

`role` is a plain `str` at runtime: `"query"` or `"passage"`. mypy rejects any other string at the call site. Compare it like a normal string: `if role == "query":`. In Dart it's closest to an `enum Role { query, passage }`, except that the value is the string itself.

### 2.4 Dicts (Dart `Map`)

```dart
const dims = {'e5-small': 384, 'bge-m3': 1024};
dims['e5-small'];          // 384
dims['other'] ?? 0;        // 0
dims.containsKey('other'); // false
```

```python
dims = {"e5-small": 384, "bge-m3": 1024}
dims["e5-small"]           # 384
dims.get("other", 0)       # 0     (dims["other"] would raise KeyError)
"other" in dims            # False
```

### 2.5 Tuples (Dart records) and imports

```dart
(int, String) pair() => (1, 'a');
final (n, s) = pair();
```

```python
def pair() -> tuple[int, str]:
    return 1, "a"
n, s = pair()
```

Imports:
```dart
import 'package:semantic_search/app/ranking.dart' show topK;
```
```python
from app.ranking import top_k
```

### 2.6 List comprehension (Dart collection-for)

```dart
[for (final w in words) w.toUpperCase()]
```
```python
[w.upper() for w in words]
```

### 2.7 A loop with a counter: `enumerate`

```dart
// Dart 3: .indexed gives (index, element) records, starting at 0
for (final (i, name) in ['bge-m3', 'e5-small'].indexed) {
  print('${i + 1}. $name');
}
```

```python
for place, name in enumerate(["bge-m3", "e5-small"], start=1):
    print(f"{place}. {name}")
# 1. bge-m3
# 2. e5-small
```

`enumerate(xs)` gives `(index, element)` pairs, and the `for` unpacks each pair into two names (2.5). Without `start=` it counts from **0**, like Dart. Ranks in search start at **1**, so an off-by-one here changes every score.

### 2.8 Slicing a list: the first n items

```python
podium = ["Арман", "Дина", "Ержан", "Айгуль"]
podium[:3]      # ['Арман', 'Дина', 'Ержан']   the first 3
podium[1:3]     # ['Дина', 'Ержан']            from index 1 up to (not including) 3
podium[:10]     # all 4: no error when the list is shorter
```

Dart: `podium.take(3).toList()`. Note that Dart's `podium.sublist(0, 10)` **throws** when the list is shorter, while a Python slice just stops at the end. A slice is a new list; the original stays unchanged.

### 2.9 Building a dict step by step

Counting how many times each word appears across several sentences:

```dart
final counts = <String, int>{};
for (final sentence in sentences) {
  for (final w in sentence.split(' ')) {
    counts[w] = (counts[w] ?? 0) + 1;
  }
}
```

```python
counts: dict[str, int] = {}
for sentence in sentences:
    for w in sentence.split():
        counts[w] = counts.get(w, 0) + 1
```

- `counts.get(w, 0)` is Dart's `counts[w] ?? 0`: the value, or 0 if the key isn't there yet. `counts[w] += 1` on a key that isn't there yet raises `KeyError`.
- An empty dict needs its type written out, `counts: dict[str, int] = {}` (Dart `<String, int>{}`), or mypy says `Need type annotation for "counts"`.
- **A dict remembers insertion order**, just like Dart's default `{}` (a `LinkedHashMap`): keys come back in the order they were first added. Updating a key's value later doesn't move it.
- `counts.items()` gives `(key, value)` pairs, like Dart's `counts.entries`: `for word, n in counts.items():`.

### 2.10 Sorting with `key=`

```dart
// Dart: sorts in place, and the sort is NOT guaranteed to be stable
entries.sort((a, b) => b.value.compareTo(a.value));
```

```python
counts = {"река": 2, "кот": 3, "город": 2}
sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
# [('кот', 3), ('река', 2), ('город', 2)]
```

- `sorted(...)` returns a **new** list (`xs.sort()` sorts in place, like Dart's `sort`).
- `key=` is a function that gives the value to sort by. `lambda pair: pair[1]` is Dart's `(pair) => pair[1]`: a one-expression function with no name. Here `pair` is a `(word, count)` tuple, so `pair[1]` is the count.
- **Python's sort is stable**: items with equal keys keep the order they came in. Above, `река` and `город` both have 2, and `река` stays first because it came first in the dict. `reverse=True` keeps that too (it doesn't flip equal items), and so does sorting by a negated key, `key=lambda pair: -pair[1]`.
- **Trap:** sorting ascending and then reversing the list, `sorted(...)[::-1]` or `list(reversed(sorted(...)))`, flips equal items too. Then `город` comes before `река`.
- **Tuple keys** sort by the first item, then by the second on a tie, like chaining `compareTo` in Dart. `key=lambda pair: (-pair[1], pair[0])` means "count descending, then word alphabetically". You don't need it in 3.2 (stability gives the tie order there), but a later task breaks ties alphabetically.

### 2.11 Division and comparing floats

```python
1 / 4      # 0.25   `/` always gives a float, like Dart's `/`
7 // 2     # 3      integer division, Dart's `~/`
0.1 + 0.2 == 0.3   # False: floats are rounded, as in Dart
```

Tests compare floats with `pytest.approx` (Dart's `closeTo` matcher): `assert 0.1 + 0.2 == pytest.approx(0.3)` passes. It also works inside tuples and lists: `assert result == [("A", pytest.approx(0.5))]`.

---

## 3. numpy

```python
import numpy as np   # everyone writes `np`
```

### 3.1 The array

A numpy array (`np.ndarray`) is like Dart's `Float32List` (one typed block of numbers in memory) plus a **shape** that says how to read it as rows and columns.

```python
m = np.array([[1.0, 3.0],
              [2.0, 8.0]])
m.shape   # (2, 2)    2 rows, 2 columns
m.dtype   # float64   (Dart's double)
v = np.array([3.0, 4.0])
v.shape   # (2,)      a 1-D vector; the comma makes it a tuple of one number
```

In this project:
- the corpus **matrix** has shape `(10000, 384)`: row `i` is the vector of paragraph `i`
- a **query vector** has shape `(384,)`

Indexing: `m[0]` is row 0 (shape `(2,)`), `m[0, 1]` is one number (Dart `m[0][1]`), `m[:, 0]` is column 0, `m[:5]` is the first 5 rows.

### 3.2 Operations work on every element, with no loop

```python
m * 10        # [[10, 30], [20, 80]]
m ** 2        # [[1, 9], [4, 64]]     (** is power)
np.sqrt(m)    # square root of every element
```

In Dart you'd write two nested `for` loops. In numpy the loop runs inside C code, which is about 100× faster than a Python loop. **Rule of thumb: if you write `for` over a numpy array, there's usually a one-line numpy way.**

### 3.3 Reducing along an axis: `sum(axis=...)`

```python
m.sum()                         # 14.0       everything
m.sum(axis=1)                   # [4., 10.]  one number per ROW,    shape (2,)
m.sum(axis=0)                   # [3., 11.]  one number per COLUMN, shape (2,)
m.sum(axis=1, keepdims=True)    # [[4.], [10.]]                     shape (2, 1)
```

How to remember: `axis` is the dimension that disappears. `axis=1` collapses the columns, so one value per row is left.

`keepdims=True` keeps that dimension with size 1: shape `(2, 1)` instead of `(2,)`. That matters for the next part.

### 3.4 Broadcasting: an operation between different shapes

When shapes differ, numpy stretches the size-1 dimension to match:

```
m          shape (2, 2)       [[1, 3],      sums  shape (2, 1)   [[4],
                               [2, 8]]                            [10]]

m / sums   →  each ROW divided by its own number  →  [[0.25, 0.75],
                                                      [0.2,  0.8 ]]
```

This is "row-sum normalization": every row now adds up to 1. (Your task normalizes by **length**, not by sum, but it's the same kind of move.) In Dart:

```dart
List<List<double>> divideRowsBySum(List<List<double>> m) => [
  for (final row in m)
    [for (final x in row) x / row.reduce((a, b) => a + b)]
];
```

In numpy:
```python
m / m.sum(axis=1, keepdims=True)
```

**The trap `keepdims` prevents:** `m / m.sum(axis=1)` divides shape `(2, 2)` by shape `(2,)`. numpy lines a 1-D array up with the **last** dimension, the columns, so it divides each **column** by a row's sum. For a square matrix that gives silently wrong numbers. For other shapes you get `ValueError: operands could not be broadcast together with shapes (10000,384) (10000,)`. With `keepdims=True` the shape is `(n, 1)` and it lines up with the rows.

### 3.5 dtype: float32

Python and numpy default to 64-bit floats (Dart `double`). Embeddings are stored as **float32** (Dart `Float32List`): half the memory, and plenty of precision for vectors.

```python
x = np.array([1.0, 2.0])     # float64
y = x.astype(np.float32)     # a new float32 copy
y.dtype                      # float32
```

### 3.6 A new array vs changing the caller's array

```python
b = a / 2      # makes a NEW array; a is unchanged
a /= 2         # changes a IN PLACE; whoever passed you `a` sees it change
```

Like Dart: if a function receives a `List<double>` and does `xs[i] /= 2`, the caller's list changes. Functions in this project should return a new array and leave their input alone (one test checks this). So use the `b = a / ...` form.

### 3.7 Length of a vector: `np.linalg.norm`

The length (L2 norm) of a vector is `sqrt(x1² + x2² + …)`:

```python
np.linalg.norm(np.array([3.0, 4.0]))         # 5.0   (sqrt(9 + 16))
np.linalg.norm(m, axis=1)                    # the length of every row, shape (2,)
```

It takes the same `axis` and `keepdims` parameters as `sum`. (numpy prints a single result as `np.float64(5.0)`; it's just the number 5.0.)

### 3.8 Dot product and `@`

`@` is numpy's matrix-multiplication operator.

```python
a = np.array([1.0, 2.0, 2.0])
b = np.array([2.0, 1.0, 2.0])
a @ b                                  # 8.0  = 1·2 + 2·1 + 2·2   (a number)

M = np.array([[1.0, 2.0, 2.0],
              [2.0, 1.0, 2.0],
              [0.0, 0.0, 1.0]])
M @ b                                  # [8., 9., 2.]  one dot product per ROW, shape (3,)
```

Dart equivalent of `M @ b`:
```dart
[for (final row in M) [for (var j = 0; j < row.length; j++) row[j] * b[j]].reduce((x, y) => x + y)]
```

So `(10000, 384) @ (384,)` gives `(10000,)`: one score per paragraph, in corpus order.

### 3.9 Sorting: you already wrote it

`top_k(scores, k)` in [app/ranking.py](../../app/ranking.py) (your task 1.7) takes a 1-D array of scores and returns `(positions, scores)` for the best k, with the tie and `k` rules already done. Reuse it with an import instead of sorting again.

---

## 4. Errors you'll probably see

| Message | Meaning |
|---|---|
| `NotImplementedError: Student task 2.x` | the stub's `raise` line is still there |
| `assert None == 'query: ...'` / mypy `Missing return statement` | a path through your function has no `return` |
| `assert 'query:Где…' == 'query: Где…'` | compare character by character: a missing space |
| `operands could not be broadcast together with shapes (n,d) (n,)` | you need `keepdims=True` (3.4) |
| `AttributeError: 'list' object has no attribute 'shape'` | a Python list where a numpy array was expected: wrap it in `np.array(...)` |
| `assert dtype('float64') == dtype('float32')` | add `.astype(np.float32)` (3.5) |
| `KeyError: 'A'` | `d[key] += ...` on a key that isn't in the dict yet: use `d.get(key, 0.0)` (2.9) |
| mypy `Need type annotation for "scores"` | write the type of the empty dict: `scores: dict[str, float] = {}` (2.9) |
| a score is `1/60` where the test wants `1/61` | `enumerate` counted from 0: add `start=1` (2.7) |
| tied items come out in the wrong order | you reversed after sorting: use `reverse=True` or a negated key instead (2.10) |
