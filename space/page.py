"""The Space's pages: each task's leaderboard with its upload form, the leaderboards alone for the workshop's
website, and a submission's result. Everything a participant wrote is escaped."""

from datetime import datetime
from html import escape
from typing import Any

from lorentz_toolkit.runs import LEIDEN

STYLE = """
:root { color-scheme: light; --ink: #1f2328; --muted: #59636e; --line: #d1d9e0; --soft: #f6f8fa; --accent: #0b5cad; }
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: #fff; color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 1.5rem; margin: 0 0 0.25rem; }
h2 { font-size: 1.15rem; margin: 1.75rem 0 0.5rem; }
p { margin: 0.4rem 0; }
.muted { color: var(--muted); }
code { font-size: 0.9em; background: var(--soft); padding: 0 0.25em; border-radius: 3px; }
.board { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 5px 6px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
th { background: var(--soft); font-weight: 600; }
td.number, th.number { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.when, td.run { white-space: nowrap; }
td.description { min-width: 10em; overflow-wrap: anywhere; }
tr.baseline td { color: var(--muted); font-style: italic; }
form { display: grid; gap: 0.5rem; max-width: 34rem; margin: 0.75rem 0; padding: 0.75rem;
  border: 1px solid var(--line); border-radius: 6px; background: var(--soft); }
label { display: grid; gap: 0.15rem; font-weight: 600; }
label span { font-weight: 400; color: var(--muted); font-size: 0.9em; }
input[type=text] { font: inherit; padding: 4px 6px; border: 1px solid var(--line); border-radius: 4px; }
button { justify-self: start; font: inherit; padding: 4px 14px; border: 0; border-radius: 4px;
  background: var(--accent); color: #fff; cursor: pointer; }
pre { background: var(--soft); padding: 0.75rem; border-radius: 6px; white-space: pre-wrap; }
ul.problems li { margin: 0.2rem 0; }
a { color: var(--accent); }
main > section:first-child h2 { margin-top: 0; }
/* Narrow, as in the website's iframe: headers, run names and times wrap, so every column fits. */
@media (max-width: 720px) {
  body { padding: 8px; }
  th, td { padding: 4px; }
  th.number, td.when, td.run { white-space: normal; }
  td.description { min-width: 7em; }
}
"""


def index(boards: list[dict[str, Any]], closes: datetime | None, is_open: bool) -> str:
    """The main page: per task, its leaderboard and its upload form, and how to submit from the notebook."""
    sections = []
    for board in boards:
        task = escape(board["task"])
        how = (
            f"<p>Submit from the task's notebook, whose last cell sends test's predictions (<code>submit(predictions, "
            f'team="your team", task="{task}", description="what this run is")</code>), from the command line '
            f'(<code>dh--lorentz--toolkit submit {task} predictions.json --team "your team"</code>), or with this '
            "form:</p>"
            f"{_form(board['task'])}"
            if is_open
            else ""
        )
        sections.append(
            f'<section id="{task}"><h2>{escape(board["title"])} <span class="muted">({task})</span></h2>'
            f"{_table(board)}{how}</section>"
        )
    if not boards:
        sections.append("<p>No task is open yet.</p>")
    return _document(
        "Leaderboard",
        "<h1>Universal Access to Medieval Manuscripts: the leaderboard</h1>"
        '<p class="muted">Lorentz Center, Leiden, 7-11 December 2026.</p>'
        f"<p>{_closing(closes, is_open)} A team submits as often as it likes. Every run is scored on all of test "
        "with the toolkit's own metric, the one participants run on dev, and ranked by its headline score; ties go "
        "to the earlier run.</p>" + "".join(sections),
    )


def embed(boards: list[dict[str, Any]]) -> str:
    """The leaderboards alone, for the workshop's website."""
    sections = [f"<section><h2>{escape(board['title'])}</h2>{_table(board)}</section>" for board in boards]
    return _document("Leaderboard", "".join(sections) or "<p>No task is open yet.</p>")


def result(summary: str | None = None, problems: list[str] | None = None) -> str:
    """The page answering the upload form: the run's score, or why it was refused."""
    if problems:
        items = "".join(f"<li>{escape(problem)}</li>" for problem in problems)
        body = f'<h1>The submission was refused</h1><ul class="problems">{items}</ul>'
    else:
        body = f"<h1>Your run is on the leaderboard</h1><pre>{escape(summary or '')}</pre>"
    return _document("Submission", body + '<p><a href="./">Back to the leaderboard</a></p>')


def not_found(message: str) -> str:
    return _document("Not found", f'<p>{escape(message)}</p><p><a href="./">The leaderboard</a></p>')


def _document(title: str, body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>"
    )


def _table(board: dict[str, Any]) -> str:
    if not board["runs"]:
        return '<p class="muted">No runs yet.</p>'
    better = "higher" if board["higher_is_better"] else "lower"
    columns = [name.replace("_", " ").capitalize() for name in board["columns"]]
    head = (
        '<tr><th class="number">#</th><th>Team</th><th>Run</th><th>Description</th><th>Time (CET)</th>'
        f'<th class="number" title="{better} is better">{escape(board["headline"])}</th>'
        + "".join(f'<th class="number">{escape(column)}</th>' for column in columns)
        + "</tr>"
    )
    rows = []
    for run in board["runs"]:
        baseline = ' class="baseline"' if run["team"].casefold() == "baselines" else ""
        rows.append(
            f'<tr{baseline}><td class="number">{run["rank"]}</td><td>{escape(run["team"])}</td>'
            f'<td class="run">{escape(run["run"])}</td><td class="description">{escape(run["description"])}</td>'
            f'<td class="when">{_short_time(run["time"])}</td><td class="number">{_number(run["value"])}</td>'
            + "".join(f'<td class="number">{_number(run[name])}</td>' for name in board["columns"])
            + "</tr>"
        )
    return f'<div class="board"><table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def _form(task: str) -> str:
    return (
        '<form method="post" action="submit" enctype="multipart/form-data">'
        f'<input type="hidden" name="task" value="{escape(task)}">'
        '<label>Team <span>2 to 40 letters, digits, spaces, "-" or "_"</span>'
        '<input type="text" name="team" required minlength="2" maxlength="40"></label>'
        "<label>Description <span>optional: what this run is, in up to 200 characters</span>"
        '<input type="text" name="description" maxlength="200"></label>'
        "<label>Predictions <span>the JSON file the notebook writes for test</span>"
        '<input type="file" name="file" accept=".json,application/json" required></label>'
        "<button>Submit</button></form>"
    )


def closing_time(closes: datetime) -> str:
    """The closing time on Leiden's clock: `Friday 11 December 2026 at 23:59 CET`."""
    when = closes.astimezone(LEIDEN)
    return f"{when:%A} {when.day} {when:%B %Y} at {when:%H:%M} CET"


def _closing(closes: datetime | None, is_open: bool) -> str:
    if closes is None:
        return "Submissions are open."
    if is_open:
        return f"Submissions are open until {closing_time(closes)}."
    return f"Submissions closed on {closing_time(closes)}."


def _short_time(time: str) -> str:
    when = datetime.fromisoformat(time).astimezone(LEIDEN)
    return f"{when.day} {when:%b %H:%M}"


def _number(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else escape(str(value))
