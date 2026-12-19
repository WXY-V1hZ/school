"""Paired black-box probes inside the isolated worker."""
from random import Random
from hashlib import sha256
from collections import Counter
from ga.tsp import invert


def swap(t, rng):
    i, j = rng.sample(range(len(t)), 2)
    a = list(t)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def insert(t, rng):
    i, j = rng.sample(range(len(t)), 2)
    a = list(t)
    a.insert(j, a.pop(i))
    return tuple(a)


def relocate(t, rng):
    n = len(t)
    i = rng.randrange(n)
    a = t[i:] + t[:i]
    k = rng.randint(1, 3)
    j = rng.randrange(k+1, n)
    return a[k:j] + a[:k] + a[j:]


def bridge(t, rng):
    a, b, c = sorted(rng.sample(range(1, len(t)), 3))
    return t[:a] + t[c:] + t[b:c] + t[a:b]


def shuffle(t, rng):
    a = list(t)
    rng.shuffle(a)
    return tuple(a)


REFERENCES = (invert, swap, insert, relocate, bridge, shuffle)


def edges(t):
    return {(min(i, j), max(i, j)) for i, j in zip(t, t[1:] + t[:1])}


def probe(fn):
    rng = Random(73291)
    hist = Counter()
    signature = sha256()
    for n in (16, 31, 64, 101):
        for _ in range(64):
            t = tuple(rng.sample(range(n), n))
            child = edges(fn(t, Random(rng.getrandbits(63))))
            removed = len(edges(t) - child)
            hist[f"{n}/{min(removed, 9)}"] += 1
            signature.update(str(sorted(child)).encode())
    return dict(signature=signature.hexdigest(), histogram=dict(hist))


def compare(result, references):
    h = result["histogram"]
    def distance(ref):
        other = ref["histogram"]
        return sum(abs(h.get(k, 0)-other.get(k, 0)) for k in h.keys() | other.keys()) / 512
    nearest = min(references, key=lambda k: distance(references[k]))
    exact = next((k for k, v in references.items() if v["signature"] == result["signature"]), None)
    return dict(nearest=nearest, distance=distance(references[nearest]), exact=exact)
