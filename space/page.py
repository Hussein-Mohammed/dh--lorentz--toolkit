"""The Space's pages: the leaderboards in tabs, one per subtask, each with its task's upload form; the tabs alone for
the workshop's website; and a submission's result. Everything a participant wrote is escaped.

A tab's address is its leaderboard's id (`/#decorations-region`, `/embed#beginnings-linking`). A few lines of script
show one tab at a time; without them, the leaderboards follow one another, the tab bar linking to each."""

from collections.abc import Callable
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
nav.tabs { display: flex; flex-wrap: wrap; gap: 2px; margin: 1rem 0 0.75rem; border-bottom: 1px solid var(--line); }
nav.tabs a { padding: 6px 12px; margin-bottom: -1px; border: 1px solid transparent; border-bottom: 0;
  border-radius: 6px 6px 0 0; color: var(--muted); text-decoration: none; }
nav.tabs a:hover { color: var(--ink); }
nav.tabs a[aria-current] { color: var(--ink); font-weight: 600; background: #fff; border-color: var(--line); }
.tabbed section.tab > h2 { display: none; }
/* Narrow, as in the website's iframe: headers, run names and times wrap, so every column fits. */
@media (max-width: 720px) {
  body { padding: 8px; }
  th, td { padding: 4px; }
  th.number, td.when, td.run { white-space: normal; }
  td.description { min-width: 7em; }
  nav.tabs a { padding: 4px 8px; }
}
"""

# One tab open at a time: the one the address names, or the first; a click on a tab changes the address in place.
TABS = """
(function () {
  var links = Array.prototype.slice.call(document.querySelectorAll("nav.tabs a"));
  if (!links.length) return;
  function show(id) {
    if (!links.some(function (link) { return link.hash === "#" + id; })) id = links[0].hash.slice(1);
    links.forEach(function (link) {
      var open = link.hash === "#" + id;
      if (open) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
      document.getElementById(link.hash.slice(1)).hidden = !open;
    });
  }
  links.forEach(function (link) {
    link.addEventListener("click", function (event) {
      event.preventDefault();
      history.replaceState(null, "", link.hash);
      show(link.hash.slice(1));
    });
  });
  window.addEventListener("hashchange", function () { show(location.hash.slice(1)); });
  document.documentElement.classList.add("tabbed");
  show(location.hash.slice(1));
})();
"""


def index(tasks: list[dict[str, Any]], closes: datetime | None, is_open: bool) -> str:
    """The main page: a tab per leaderboard, each with its task's ways to submit and its upload form."""

    def how(task: dict[str, Any]) -> str:
        name = escape(task["task"])
        if not is_open:
            return ""
        return (
            f"<p>Submit from the task's notebook, whose last cell sends test's predictions (<code>submit(predictions, "
            f'team="your team", task="{name}", description="what this run is")</code>), from the command line '
            f'(<code>dh--lorentz--toolkit submit {name} predictions.json --team "your team"</code>), or with this '
            f"form:</p>{_form(task['task'])}"
        )

    return _document(
        "Leaderboard",
        "<h1>Universal Access to Medieval Manuscripts: the leaderboard</h1>"
        '<p class="muted">Lorentz Center, Leiden, 7-11 December 2026.</p>'
        f"<p>{_closing(closes, is_open)} A team submits as often as it likes. Every run is scored on all of test "
        "with the toolkit's own metric, the one participants run on dev, and ranked on each of its task's "
        "leaderboards; ties go to the earlier run.</p>" + _tabs(tasks, how),
    )


def embed(tasks: list[dict[str, Any]]) -> str:
    """The tabs alone, for the workshop's website."""
    return _document("Leaderboard", _tabs(tasks, lambda task: ""))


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


def _tabs(tasks: list[dict[str, Any]], after: Callable[[dict[str, Any]], str]) -> str:
    """The tab bar and a section per leaderboard, `after(task)` below each table; the script that shows one at a
    time."""
    boards = [(task, board) for task in tasks for board in task["leaderboards"]]
    if not boards:
        return "<p>No task is open yet.</p>"
    links = "".join(f'<a href="#{escape(board["id"])}">{escape(board["title"])}</a>' for _, board in boards)
    sections = []
    for task, board in boards:
        better = "higher" if board["higher_is_better"] else "lower"
        sections.append(
            f'<section id="{escape(board["id"])}" class="tab"><h2>{escape(board["title"])}</h2>'
            f'<p class="muted">Task <code>{escape(task["task"])}</code>: {escape(task["title"])}. Ranked by '
            f"{escape(board['label'])}, {better} is better.</p>{_table(board)}{after(task)}</section>"
        )
    return f'<nav class="tabs" aria-label="Leaderboards">{links}</nav>{"".join(sections)}<script>{TABS}</script>'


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
    head = (
        '<tr><th class="number">#</th><th>Team</th><th>Run</th><th>Description</th><th>Time (CET)</th>'
        f'<th class="number" title="{better} is better">{escape(board["label"])}</th>'
        + "".join(f'<th class="number">{escape(column["label"])}</th>' for column in board["columns"])
        + "</tr>"
    )
    rows = []
    for run in board["runs"]:
        baseline = ' class="baseline"' if run["team"].casefold() == "baselines" else ""
        rows.append(
            f'<tr{baseline}><td class="number">{run["rank"]}</td><td>{escape(run["team"])}</td>'
            f'<td class="run">{escape(run["run"])}</td><td class="description">{escape(run["description"])}</td>'
            f'<td class="when">{_short_time(run["time"])}</td><td class="number">{_number(run["value"])}</td>'
            + "".join(f'<td class="number">{_number(run[column["name"]])}</td>' for column in board["columns"])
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
