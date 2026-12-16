"""RULER reference matching and CrisisFACTS pooled-fact metrics."""

from collections import Counter
import re


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9-]+", text.lower()))


def token_f1(prediction, reference):
    p = normalize(prediction).split()
    r = normalize(reference).split()
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if not same:
        return 0.0
    precision = same / len(p)
    recall = same / len(r)
    return 2 * precision * recall / (precision + recall)


def lcs_length(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for j, other in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if token == other else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction, reference):
    p = normalize(prediction).split()
    r = normalize(reference).split()
    if not p or not r:
        return float(p == r)
    lcs = lcs_length(p, r)
    precision = lcs / len(p)
    recall = lcs / len(r)
    return 2 * precision * recall / (precision + recall) if lcs else 0.0


def ruler_score(task, prediction, outputs):
    pred = normalize(prediction)
    refs = [normalize(str(value)) for value in outputs]
    if task == "niah_multivalue" or task == "vt":
        return sum(float(ref in pred.split() or ref in pred) for ref in refs) / max(1, len(refs))
    return max(float(ref in pred) for ref in refs)


def crisis_score(prediction, references):
    joined = "\n".join(references)
    per_fact = [token_f1(prediction, ref) for ref in references]
    return {
        "rouge_l_f1": rouge_l_f1(prediction, joined),
        "reference_fact_token_f1": sum(per_fact) / max(1, len(per_fact)),
    }
