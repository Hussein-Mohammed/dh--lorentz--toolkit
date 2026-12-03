# dh--lorentz--toolkit

A toolkit for the workshop "Universal Access to Medieval Manuscripts" (7-11 December 2026, Lorentz Center, Leiden):
loading each task's data, drawing its pages, simple baselines, and the task's metric, the same that scores the
leaderboard.

## Preparations

Download the data from SURFdrive as described on the site: https://nwo-vidi-msphys.github.io/dh--lorentz--site/practical/#data

## Install

With Python 3.10 or newer, from GitHub:

```
pip install git+https://github.com/NWO-Vidi-MsPhys/dh--lorentz--toolkit
```

In a notebook (in Colab, say), the same with `%pip install`. The one dependency is Pillow, 9.0 or newer, which Colab
already has.

For development, from a clone:

```
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

## Task "Colophons"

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

## Task "Beginnings"

Find where texts begin, and identify them: for every page, a point `{"point": [x, y], "records": [id, ...]}` in the
page image's pixels where each text begins, with up to three ids of the task's inventory of texts
(`inventory.jsonl`), the best first, or none (`[]`) when the inventory doesn't hold the text. A point finds a beginning
when it lies inside one of its boxes, inside or on the polygon of one of its lines, or within 1% of the page's height
of either; each point finds one beginning at most and each beginning is found once at most, as many as can be.
Methods are compared by F1 over all beginnings. A point's link is its first id, right when it is one of the records of
the beginning the point found; links are compared by F1 too, with precision over the points given with ids and recall
over the beginnings whose text is in the inventory, and recall at three ids beside it. Each has its own leaderboard.
Ids are the inventory's numbers (`3716`, not `"3716"`). A page takes at most 20 points, and a point at most three ids.

With the task's folder unzipped as `beginnings/`: load dev's pages, draw one with a baseline's points, run the
baseline on every page, score it on dev, and write the baseline's predictions for test.

```python
import json
from lorentz_toolkit.draw import draw
from lorentz_toolkit.tasks import beginnings

dev = beginnings.load("beginnings", "dev")
incipits = beginnings.baselines("beginnings")["incipits"]
draw(dev[0], points=incipits(dev[0]))
predictions = beginnings.predict(dev, incipits)
print(beginnings.summary(beginnings.evaluate(predictions, beginnings.answers("beginnings", "dev"))))
json.dump(beginnings.predict(beginnings.load("beginnings", "test"), incipits), open("predictions.json", "w"))
```

`evaluate` gives a `Score`: its `value` (the beginnings' F1), `higher_is_better`, and `diagnostics`: the points'
precision, recall and counts, and the links' precision, recall, F1 (`links_f1`) and recall at three, with their
counts. `check_submission(predictions, pages, inventory=None)` lists a submission's problems, the ids checked against
the inventory's when it's given (`inventory`, or the pages as `answers` gives them). `inventory(folder)` gives the
inventory's records. The notebook `notebooks/beginnings.ipynb` goes through the same steps.

The two baselines:
- `rubrics`: a point at the start of each run of consecutive lines holding a rubric's word (`incipit`, `omelia`,
  `homilia`, `sermo`, `lectio`, `tractatus`, `epistola`, `prologus`, `vita`, `passio`) as whole words, once folded as
  the colophons' keywords are; without ids.
- `incipits`: a point where a line, read with the next, opens as one of the inventory's incipits does: their first 80
  characters, folded, with `v` as `u` and `j` as `i`, compared by the character trigrams they share (Dice's
  similarity, at least 0.4, chosen on dev); at the line's start, or the line above's when that one holds a rubric's
  word; linked to the three most similar records.

## Task "Decorations"

Find the described decorations: for every item, the description of a decoration, an answer `{"page": page_id, "box":
[x, y, w, h]}` naming the page of the item's manuscript the decoration is on, with a box around it in the page
image's pixels. The box may be left out. Methods are compared by the page accuracy, the share of the items whose page
is right, and by the region accuracy, the share whose page is right and whose box overlaps the decoration's by at
least half (IoU ≥ 0.5), boxes compared as the colophons' are. Each has its own leaderboard. An item without an answer
counts as wrong. A run that uses RKD's photos, an optional extra some items have, says so in its description.

With the task's folder unzipped as `decorations/`: load dev's items, draw an item's page with its decoration, run the
baseline on every item, score it on dev, and write the baseline's predictions for test.

```python
import json
from lorentz_toolkit.draw import draw
from lorentz_toolkit.tasks import decorations

dev = decorations.load("decorations", "dev")
item = dev[0]
draw(next(page for page in item["pages"] if page["id"] == item["page"]), truth=[item["box"]])
predictions = decorations.predict(dev, decorations.random_page)
print(decorations.summary(decorations.evaluate(predictions, decorations.answers("decorations", "dev"))))
test = decorations.load("decorations", "test")
json.dump(decorations.predict(test, decorations.random_page), open("predictions.json", "w"))
```

`load` gives each of dev's and test's items `pages`, its manuscript's pages in order, each with its image's path, and
train's images with their descriptions. `evaluate` gives a `Score`: its `value` (the page accuracy),
`higher_is_better`, and `diagnostics`: the region accuracy, the mean IoU on the right pages, a random page's expected
accuracy and the counts. `check_submission(predictions, items)` lists a submission's problems. The notebook
`notebooks/decorations.ipynb` goes through the same steps.

The baseline:
- `random`: a page of the item's manuscript drawn at random, the same for an item each time, with a box over its
  middle, a tenth of the page's width and height in from each side: a floor to beat.

## Submission

Predictions on `test` are submitted to the leaderboard: https://glsch-lorentz-workshop-leaderboard.hf.space
(also accessible through the [workshop's site](https://nwo-vidi-msphys.github.io/dh--lorentz--site/leaderboard/)).
The submission is automatically checked using `check_submission` and scored against test's hidden answers with the
metrics mentioned in the tasks' descriptions. If check and scoring succeed, the run's score appears on the leaderboard.

```
from lorentz_toolkit.submit import submission_summary, submit

answer = submit(predictions, team="your team", task="colophons", description="Boxes around the last lines")
print(submission_summary(answer))
```

By convention, teams are named after the tasks they work on unless another name is preferred.
Names must be from 2 to 40 characters and may contain only letters of any alphabet, digits, spaces, `-` or `_`.

Each run gets a name automatically; it may be accompanied by an optional description up to 200 characters. It can be
used to indicate on the leaderboard the method used by that run.

A refused submission raises `SubmissionError` with (hopefully) intuitive messages.
Teams can submit as often as they like. They are encouraged, however, not to abuse this opportunity by tuning their
approach against the hidden test. Submissions are open until the end of the workshop.

From the command line:

```
dh--lorentz--toolkit submit colophons predictions.json --team "your team" --description "Boxes around the last lines"
```

A JSON file with predictions can also be submitted through the form on the leaderboard page or by sending a POST
request to `/api/submit` with a JSON object with the task, the team, the description and the predictions.

With `curl` and `jq`:

```
jq -n --slurpfile p predictions.json '{task: "colophons", team: "your team", description: "Boxes around the last lines", predictions: $p[0]}' | curl -s -H "Content-Type: application/json" --data-binary @- https://glsch-lorentz-workshop-leaderboard.hf.space/api/submit
```

The answer is the JSON object `submit` returns. A refused submission is answered with status 422 (403 once submissions
have closed, 413 over 10 MB) and its `problems`. `/api/leaderboard/<task>` gives the task's leaderboards as JSON.

The service sleeps when not used. The first submission after a while waits a minute or two while it starts.
`submit` tries again by itself; other clients should try again when the answer's status is 502, 503 or 504.

## CLI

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
