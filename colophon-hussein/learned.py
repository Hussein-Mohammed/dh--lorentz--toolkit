"""Learned model: score every line, then box the best run of consecutive lines."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import features
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from threadpoolctl import ThreadpoolController

from lorentz_toolkit.text import fold

ALPHA = 0.35  # length reward of the decoder: mean(score) x length^ALPHA
N_FOLDS = 5  # manuscript folds for the out-of-fold text scores
THREADS = 1  # one thread: steady on a busy computer, and the same results on any computer
_THREAD_POOLS = ThreadpoolController()


@dataclass
class Model:
    """The fitted text model and line scorer."""

    text_model: Pipeline
    scorer: HistGradientBoostingClassifier


def train(pages: list[dict[str, Any]], seed: int = 0, progress: Callable[[str], None] | None = None) -> Model:
    """Fits the model on annotated pages, with out-of-fold text scores for the line scorer."""
    say = progress or _quiet
    with _THREAD_POOLS.limit(limits=THREADS):
        pages = [page for page in pages if page["lines"]]
        folds = manuscript_folds([page["manuscript"] for page in pages], N_FOLDS, seed)
        text_scores = out_of_fold_text_scores(pages, folds, say)
        say("line features (28 numbers per line)")
        x = np.vstack([features.line_features(page, scores) for page, scores in zip(pages, text_scores, strict=True)])
        y = np.concatenate([line_labels(page) for page in pages])
        texts = [text for page in pages for text in page_texts(page)]
        say("final text model")
        text_model = fit_text_model(texts, y)
        say("line scorer (300 trees)")
        return Model(text_model=text_model, scorer=fit_scorer(x, y))


def _quiet(step: str) -> None:
    """No progress messages."""


def find(page: dict[str, Any], model: Model) -> list[dict[str, Any]]:
    """The page's colophon box, `[{"box": [x, y, w, h]}]`."""
    if not page["lines"]:
        return []
    first, last = best_run(line_scores(page, model))
    return [{"box": box_around(page["lines"][first : last + 1])}]


def line_scores(page: dict[str, Any], model: Model) -> np.ndarray:
    """Each line's probability of belonging to a colophon."""
    with _THREAD_POOLS.limit(limits=THREADS):
        text_scores = model.text_model.predict_proba(page_texts(page))[:, 1]
        return model.scorer.predict_proba(features.line_features(page, text_scores))[:, 1]


def best_run(scores: np.ndarray, alpha: float = ALPHA) -> tuple[int, int]:
    """First and last index of the run of consecutive lines with the highest mean(score) x length^alpha."""
    cumulative = np.concatenate([[0.0], np.cumsum(scores)])
    best, run = -np.inf, (0, 0)
    for length in range(1, len(scores) + 1):
        means = (cumulative[length:] - cumulative[:-length]) / length
        start = int(np.argmax(means))
        value = np.log(max(means[start], 1e-12)) + alpha * np.log(length)
        if value > best:
            best, run = value, (start, start + length - 1)
    return run


def box_around(lines: list[dict[str, Any]]) -> list[int | float]:
    """The tight box `[x, y, w, h]` around the lines' polygons (or baselines)."""
    points = np.array([point for line in lines for point in (line.get("polygon") or line["baseline"])], dtype=float)
    x0, y0 = points.min(0)
    x1, y1 = points.max(0)
    return [_number(x0), _number(y0), _number(max(x1 - x0, 1)), _number(max(y1 - y0, 1))]


def _number(value: float) -> int | float:
    """An int when the value is whole."""
    return int(value) if float(value).is_integer() else float(value)


def page_texts(page: dict[str, Any]) -> list[str]:
    """The lines' folded text."""
    return [fold(line["text"] or "") for line in page["lines"]]


def line_labels(page: dict[str, Any]) -> np.ndarray:
    """1 for lines in a colophon, else 0."""
    listed = {index for colophon in page["colophons"] for index in colophon["lines"]}
    return np.array([int(index in listed) for index in range(len(page["lines"]))])


def fit_text_model(texts: list[str], labels: np.ndarray) -> Pipeline:
    """Logistic regression on the TF-IDF of character 2-5-grams."""
    vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, lowercase=False)
    regression = LogisticRegression(C=3.0, solver="liblinear", max_iter=2000)
    return make_pipeline(vectoriser, regression).fit(texts, labels)


def out_of_fold_text_scores(
    pages: list[dict[str, Any]], folds: np.ndarray, progress: Callable[[str], None] | None = None
) -> list[np.ndarray]:
    """Each page's text scores from a text model fitted on the other folds."""
    say = progress or _quiet
    out: list[np.ndarray] = [np.empty(0)] * len(pages)
    parts = np.unique(folds)
    for number, k in enumerate(parts, start=1):
        say(f"text model {number} of {len(parts)}")
        rest = [page for page, f in zip(pages, folds, strict=True) if f != k]
        texts = [text for page in rest for text in page_texts(page)]
        model = fit_text_model(texts, np.concatenate([line_labels(page) for page in rest]))
        for i in np.where(folds == k)[0]:
            out[i] = model.predict_proba(page_texts(pages[i]))[:, 1]
    return out


def fit_scorer(x: np.ndarray, y: np.ndarray) -> HistGradientBoostingClassifier:
    """Gradient boosting: 300 trees of at most 31 leaves, learning rate 0.05."""
    booster = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=False, random_state=0
    )
    return booster.fit(x, y)


def manuscript_folds(manuscripts: list[str], n_folds: int, seed: int) -> np.ndarray:
    """Each page's fold, keeping a manuscript's pages together and the folds' sizes even."""
    sizes = Counter(manuscripts)
    names = np.array(sorted(sizes))
    names = names[np.random.RandomState(seed).permutation(len(names))]
    load = np.zeros(n_folds)
    fold_of = {}
    for name in sorted(names, key=lambda m: -sizes[m]):
        fold_of[name] = int(np.argmin(load))
        load[fold_of[name]] += sizes[name]
    return np.array([fold_of[m] for m in manuscripts])
