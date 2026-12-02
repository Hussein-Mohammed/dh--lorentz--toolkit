# dh--lorentz--toolkit

A toolkit for the workshop "Universal Access to Medieval Manuscripts" (7-11 December 2026, Lorentz Center, Leiden):
loading each task's data, drawing its pages, simple baselines, and the task's metric, the same that scores the
leaderboard.

## Install

With Python 3.10 or newer, from GitHub:

```
pip install git+https://github.com/NWO-Vidi-MsPhys/dh--lorentz--toolkit
```

In a notebook (in Colab, say), the same with `%pip install`. The one dependency is Pillow, 11.2 or newer. Where an
older Pillow is installed, it's upgraded, and the notebook may ask to restart its runtime.

For development, from a clone:

```
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

## The colophon task

Find the colophons: for every page, a box `{"box": [x, y, w, h]}` in the page image's pixels for each colophon on
it. A colophon is found when a box overlaps it by at least half (IoU ≥ 0.5), each box finding one colophon at most
and each colophon found once at most; methods are compared by F1 over all colophons. Boxes are compared as the
pixels they cover, edges included. A colophon running over columns has a box for each part, and a box overlapping
any one part by at least half finds it; a box around all its parts usually doesn't. Give one box per colophon: a
second box on another part of a colophon already found counts as a false positive. A page takes at most 20 boxes:
pages hold one to three colophons, and every extra box counts as a false positive.

With the task's folder unzipped as `colophons/`: load dev's pages, draw one with a baseline's boxes, run the
baseline on every page, score it on dev, and write the baseline's predictions for test.

```python
import json
from lorentz_toolkit.draw import draw
from lorentz_toolkit.tasks import colophons

dev = colophons.load("colophons", "dev")
draw(dev[0], regions=colophons.keywords(dev[0]))
predictions = colophons.predict(dev, colophons.keywords)
print(colophons.summary(colophons.evaluate(predictions, colophons.answers("colophons", "dev"))))
json.dump(colophons.predict(colophons.load("colophons", "test"), colophons.keywords), open("predictions.json", "w"))
```

`evaluate` gives a `Score`: its `value` (F1 at IoU 0.5), `higher_is_better`, and `diagnostics`: precision, recall,
F1 at IoU 0.25 and 0.75, the mean IoU per colophon, the counts, the scores by manuscript and the recall by each
visual feature. `check_submission(predictions, pages)` lists a submission's problems. The notebook
`notebooks/colophons.ipynb` goes through the same steps.

The two baselines:
- `last_lines`: a box around the page's last three lines, since colophons tend to close a text.
- `keywords`: a box around each run of consecutive lines holding a colophon word (`explicit`, `expliciunt`, `finit`,
  `finis`, `finitus`, `anno domini`, `amen`, `deo gracias`, `scripsit`, `scriptus`, `per manus`) as whole words, once
  the text is folded: lower case, the transcription's abbreviation marks as plain letters (`ſ` s, `ꝑ` `ꝓ` p, `ꝗ`
  `ꝙ` q, `ꝛ` r, `ꝰ` us, `ꝯ` con, `⁊` et), combining marks dropped. The last lines when no line holds one.

## Submitting

Test's predictions go to the workshop's leaderboard, https://glsch-lorentz-workshop-leaderboard.hf.space. Its scoring
service checks them as `check_submission` does, scores them against test's hidden answers with the same metric, puts
the run on the task's leaderboard and answers with its score:

```
from lorentz_toolkit.submit import submission_summary, submit

answer = submit(predictions, team="your team", task="colophons", description="Boxes around the last lines")
print(submission_summary(answer))
```

The team's name is yours to choose: 2 to 40 letters (of any alphabet), digits, spaces, `-` or `_`, the same team
whatever its case. Each run gets a name of its own, two words like `quiet-quill`, and its description, optional and up
to 200 characters, says on the leaderboard what the run is. A refused submission raises `SubmissionError`, whose
`problems` say why. A team may submit as often as it likes until Friday 11 December 2026 at 23:59 CET.

From the command line:

```
dh--lorentz--toolkit submit colophons predictions.json --team "your team" --description "Boxes around the last lines"
```

Without the toolkit, the leaderboard's page has an upload form for the predictions' JSON file, and any language can
post a submission to `/api/submit`: a JSON object with the task, the team, the description and the predictions. With
`curl` and `jq`:

```
jq -n --slurpfile p predictions.json '{task: "colophons", team: "your team", description: "Boxes around the last lines", predictions: $p[0]}' | curl -s -H "Content-Type: application/json" --data-binary @- https://glsch-lorentz-workshop-leaderboard.hf.space/api/submit
```

The answer is the JSON object `submit` returns. A refused submission is answered with status 422 (403 once submissions
have closed, 413 over 10 MB) and its `problems`. `/api/leaderboard/colophons` gives the task's leaderboard as JSON.

The service sleeps when no one uses it: the first submission after a while waits a minute or two while it starts.
`submit` tries again by itself; other clients should try again when the answer's status is 502, 503 or 504.

## The command line

```
dh--lorentz--toolkit validate colophons colophons
dh--lorentz--toolkit baseline colophons colophons --split dev --method keywords --output output/dev.json
dh--lorentz--toolkit evaluate colophons output/dev.json --folder colophons --json output/dev-score.json
```

`validate` checks a task's folder against the format the tasks share; `--answers <file>` checks the test answers
too. `evaluate` scores dev's predictions by default (`--split`), or test's against the answers (`--answers <file>`),
which only the organisers have. `submit` sends test's predictions to the leaderboard (see above).

## Tests

```
.venv/bin/pytest
```

## Licence

See [LICENSE](LICENSE).
