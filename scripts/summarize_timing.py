"""Print paired full-step and end-to-end speedups from an evaluation JSON file."""

import argparse
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    rows = [row for row in report["rows"] if row["status"] == "ok"]
    arms = {a: {r["round"]: r for r in rows if r["arm"] == a} for a in "ABCD"}
    print("baseline,test,rounds,step_speedup,total_speedup")
    for baseline, test in ("AB", "AC", "AD", "BD", "CD"):
        reference, method = arms[baseline], arms[test]
        common = sorted(reference.keys() & method.keys())
        values = []
        for metric in ("step_ms", "wall_s"):
            paired = [(reference[i][metric], method[i][metric]) for i in common]
            if paired and all(a is not None and b for a, b in paired):
                a, b = zip(*paired)
                values.append(f"{median(a) / median(b):.6f}")
            else:
                values.append("NA")
        print(",".join([baseline, test, " ".join(map(str, common)), *values]))


if __name__ == "__main__":
    main()
