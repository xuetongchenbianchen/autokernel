"""Small strategy-owned state machine for operator drilldown planning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_STATE = Path("workspace/operator_drilldown_state.json")


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "records": [], "current": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {"schema_version": 1, "records": [], "current": None}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _next(path: Path) -> int:
    state = _load_state(path)
    current = state.get("current")
    if current:
        print(f"CONTINUE: {current}")
    else:
        print("NEXT: inspect_operator_drilldown_plan")
    _save_state(path, state)
    return 0


def _record(path: Path, kernel_file: str, metric: str, verdict: str, description: str) -> int:
    state = _load_state(path)
    records = state.setdefault("records", [])
    if not isinstance(records, list):
        records = []
        state["records"] = records
    records.append(
        {
            "kernel_file": kernel_file,
            "metric": metric,
            "verdict": verdict,
            "description": description,
        }
    )
    state["current"] = kernel_file if verdict != "keep" else None
    _save_state(path, state)
    print(f"RECORDED: {kernel_file} {verdict}")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("next")
    record = sub.add_parser("record")
    record.add_argument("kernel_file")
    record.add_argument("metric")
    record.add_argument("verdict")
    record.add_argument("description")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "next":
        return _next(args.state)
    if args.command == "record":
        return _record(args.state, args.kernel_file, args.metric, args.verdict, args.description)
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
