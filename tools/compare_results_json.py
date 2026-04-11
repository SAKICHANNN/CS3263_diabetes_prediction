import argparse
import json
from math import isclose
from pathlib import Path


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _join_path(parts):
    return ".".join(parts)


def _normalise_list_for_compare(values):
    if not values:
        return values
    if not all(isinstance(item, dict) for item in values):
        return values
    for key in ("id", "name", "label", "case_id"):
        if all(key in item for item in values):
            return sorted(values, key=lambda item: str(item[key]))
    return values


def _compare_values(baseline, current, path_parts, report, float_eps):
    if isinstance(baseline, dict) and isinstance(current, dict):
        b_keys = set(baseline.keys())
        c_keys = set(current.keys())
        for key in sorted(b_keys - c_keys):
            report["removed"].append(path_parts + [key])
        for key in sorted(c_keys - b_keys):
            report["added"].append(path_parts + [key])
        for key in sorted(b_keys & c_keys):
            _compare_values(baseline[key], current[key], path_parts + [key], report, float_eps)
        return

    if isinstance(baseline, list) and isinstance(current, list):
        baseline = _normalise_list_for_compare(baseline)
        current = _normalise_list_for_compare(current)
        if len(baseline) != len(current):
            report["changed"].append(
                {
                    "path": _join_path(path_parts),
                    "baseline": f"list(len={len(baseline)})",
                    "current": f"list(len={len(current)})",
                }
            )
            return
        for idx, (b_item, c_item) in enumerate(zip(baseline, current)):
            _compare_values(b_item, c_item, path_parts + [str(idx)], report, float_eps)
        return

    if _is_number(baseline) and _is_number(current):
        if isclose(float(baseline), float(current), rel_tol=0.0, abs_tol=float_eps):
            report["same_count"] += 1
            return
    elif baseline == current:
        report["same_count"] += 1
        return

    report["changed"].append(
        {
            "path": _join_path(path_parts),
            "baseline": baseline,
            "current": current,
        }
    )


def compare_json_files(baseline_path, current_path, float_eps=1e-12):
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    current = json.loads(Path(current_path).read_text(encoding="utf-8"))
    report = {
        "baseline_file": str(Path(baseline_path)),
        "current_file": str(Path(current_path)),
        "added": [],
        "removed": [],
        "changed": [],
        "same_count": 0,
    }
    _compare_values(baseline, current, [], report, float_eps)
    report["changed_count"] = len(report["changed"])
    report["added_count"] = len(report["added"])
    report["removed_count"] = len(report["removed"])
    return report


def main():
    parser = argparse.ArgumentParser(description="Recursively compare two pipeline results JSON files.")
    parser.add_argument("--baseline", required=True, help="Baseline JSON file path.")
    parser.add_argument("--current", required=True, help="Current JSON file path.")
    parser.add_argument("--out", required=True, help="Output path for comparison report JSON.")
    parser.add_argument("--float-eps", type=float, default=1e-12, help="Absolute tolerance for numeric equality.")
    args = parser.parse_args()

    report = compare_json_files(args.baseline, args.current, float_eps=args.float_eps)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] diff report saved: {out_path} | "
        f"changed={report['changed_count']} added={report['added_count']} removed={report['removed_count']} same={report['same_count']}"
    )


if __name__ == "__main__":
    main()
