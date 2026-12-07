"""Scores a method on dev and writes its checked test predictions: `python colophon-hussein/run.py rules|learned`."""

import argparse
import json
import sys
import time
from pathlib import Path

import rules

from lorentz_toolkit.tasks import colophons

ROOT = Path(__file__).resolve().parent.parent
START = time.perf_counter()


def say(message: str) -> None:
    """Prints a progress line with the time since the start."""
    seconds = int(time.perf_counter() - START)
    print(f"[{seconds // 60}:{seconds % 60:02d}] {message}", flush=True)


def methods(name: str, folder: Path, dev: list) -> tuple:
    """The method for dev (fitted on train) and the one for test (fitted on train and dev)."""
    if name == "rules":
        return rules.find, rules.find
    import learned

    say("loading train's pages")
    train = colophons.load(folder, "train")
    say("learned model, fit 1 of 2: on train, for dev")
    on_train = learned.train(train, progress=lambda step: say("  " + step))
    say("learned model, fit 2 of 2: on train and dev, for test")
    on_train_and_dev = learned.train(train + dev, progress=lambda step: say("  " + step))
    return (lambda page: learned.find(page, on_train)), (lambda page: learned.find(page, on_train_and_dev))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["rules", "learned"])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "colophons", help="default: %(default)s")
    parser.add_argument("--output", type=Path, help="default: output/predictions_test_<method>.json")
    arguments = parser.parse_args()
    output = arguments.output or ROOT / "output" / f"predictions_test_{arguments.method}.json"

    say(f"{arguments.method}: loading dev and test from {arguments.data}")
    dev = colophons.load(arguments.data, "dev")
    test = colophons.load(arguments.data, "test")
    for_dev, for_test = methods(arguments.method, arguments.data, dev)

    say(f"dev: {len(dev)} pages")
    score = colophons.evaluate(colophons.predict(dev, for_dev), colophons.answers(arguments.data, "dev"))
    print(f"\ndev ({arguments.method}):", colophons.summary(score), "", sep="\n", flush=True)

    say(f"test: {len(test)} pages")
    predictions = colophons.predict(test, for_test)
    problems = colophons.check_submission(predictions, test)
    if problems:
        print("test's predictions can't be submitted:", *problems, sep="\n- ", flush=True)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(predictions), encoding="utf-8")
    say(f"done: {output} (not submitted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
