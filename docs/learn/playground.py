"""Runnable examples for docs/learn/python-numpy-for-dart.md. Change the numbers and rerun.

Run: uv run python docs/learn/playground.py
"""

import numpy as np


def show(label: str, value: object) -> None:
    print(f"{label:<40} {value!r}".replace("\n", "\n" + " " * 41))


print("== 2.1 f-strings and if/elif/else")


def greet(name: str, times: int) -> str:
    if times > 1:
        return f"Hi, {name} x{times}"
    elif times == 1:
        return f"Hi, {name}"
    else:
        raise ValueError("times must be >= 1")


show('greet("Арман", 3)', greet("Арман", 3))
try:
    greet("Арман", 0)
except ValueError as error:  # Dart: on ArgumentError catch (error)
    show('greet("Арман", 0) raises', error)

print("\n== 2.4 dicts")
dims = {"e5-small": 384, "bge-m3": 1024}
show('dims["bge-m3"]', dims["bge-m3"])
show('dims.get("other", 0)', dims.get("other", 0))

print("\n== 2.7 enumerate: a counter next to each element")
for place, name in enumerate(["bge-m3", "e5-small"], start=1):
    print(f"  {place}. {name}")
show("list(enumerate(['a', 'b']))  (from 0)", list(enumerate(["a", "b"])))

print("\n== 2.8 slicing a list")
podium = ["Арман", "Дина", "Ержан", "Айгуль"]
show("podium[:3]", podium[:3])
show("podium[1:3]", podium[1:3])
show("podium[:10]  (shorter list: no error)", podium[:10])

print("\n== 2.9 building a dict step by step")
sentences = ["кот спит", "река течёт", "кот и река", "город"]
counts: dict[str, int] = {}
for sentence in sentences:
    for w in sentence.split():
        counts[w] = counts.get(w, 0) + 1
show("counts  (keys in first-seen order)", counts)
show("list(counts.items())", list(counts.items()))

print("\n== 2.10 sorting with key=")
by_count = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
show("reverse=True  (ties keep their order)", by_count)
show("by negated count  (same result)", sorted(counts.items(), key=lambda pair: -pair[1]))
show("TRAP: ascending, then [::-1]", sorted(counts.items(), key=lambda pair: pair[1])[::-1])
show("tuple key: count desc, then word", sorted(counts.items(), key=lambda p: (-p[1], p[0])))

print("\n== 2.11 division and comparing floats")
show("1 / 4", 1 / 4)
show("7 // 2", 7 // 2)
show("0.1 + 0.2 == 0.3", 0.1 + 0.2 == 0.3)
show("abs((0.1 + 0.2) - 0.3) < 1e-9", abs((0.1 + 0.2) - 0.3) < 1e-9)

print("\n== 3.1 arrays and shapes")
m = np.array([[1.0, 3.0], [2.0, 8.0]])
v = np.array([3.0, 4.0])
show("m", m)
show("m.shape, m.dtype", (m.shape, m.dtype))
show("v.shape", v.shape)
show("m[0]  (row 0)", m[0])
show("m[:, 0]  (column 0)", m[:, 0])

print("\n== 3.2 element-wise, no loop")
show("m * 10", m * 10)
show("m ** 2", m**2)

print("\n== 3.3 reducing along an axis")
show("m.sum(axis=1)  (per row)", m.sum(axis=1))
show("m.sum(axis=0)  (per column)", m.sum(axis=0))
show("m.sum(axis=1, keepdims=True)", m.sum(axis=1, keepdims=True))
show("  ...its shape", m.sum(axis=1, keepdims=True).shape)

print("\n== 3.4 broadcasting: divide every row by its sum")
row_sums = m.sum(axis=1, keepdims=True)
divided = m / row_sums
show("m / row_sums", divided)
show("each row now sums to", divided.sum(axis=1))
show("TRAP: m / m.sum(axis=1)  (columns!)", m / m.sum(axis=1))

print("\n== 3.5 dtype")
show("m.astype(np.float32).dtype", m.astype(np.float32).dtype)

print("\n== 3.6 new array vs in place")
a = np.array([2.0, 4.0])
b = a / 2
show("after b = a / 2:  a", a)
a /= 2
show("after a /= 2:     a", a)

print("\n== 3.7 vector length")
show("np.linalg.norm([3, 4])", np.linalg.norm(v))
show("np.linalg.norm(m, axis=1)", np.linalg.norm(m, axis=1))

print("\n== 3.8 dot product and @")
a3 = np.array([1.0, 2.0, 2.0])
b3 = np.array([2.0, 1.0, 2.0])
M = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
show("a3 @ b3", a3 @ b3)
show("M @ b3  (one dot per row)", M @ b3)
show("cosine(a3, b3) = dot / (|a3|·|b3|)", a3 @ b3 / (np.linalg.norm(a3) * np.linalg.norm(b3)))

print("\n== 3.9 sorting positions by score (what top_k does inside)")
scores = np.array([0.2, 0.9, 0.5, 0.9])
show("scores", scores)
show('np.argsort(-scores, kind="stable")', np.argsort(-scores, kind="stable"))
