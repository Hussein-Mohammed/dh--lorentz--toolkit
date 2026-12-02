---
title: Lorentz workshop leaderboard
emoji: 📜
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
license: mit
short_description: Leaderboards of the workshop on medieval manuscripts
---

# The leaderboard of "Universal Access to Medieval Manuscripts"

The scoring service of the workshop "Universal Access to Medieval Manuscripts" (7-11 December 2026, Lorentz Center,
Leiden). It scores each task's test predictions against the hidden answers with the metric of the workshop's
toolkit, the same code participants run on dev, and ranks every run on each of its task's leaderboards, one per
subtask, each in a tab: the colophons (`colophons`); where texts begin, and which texts they are (`beginnings`:
identification and linking); and the described decorations (`decorations`: location and region).

To submit, from a task's notebook or with the toolkit installed:

```python
from lorentz_toolkit.submit import submit, submission_summary

answer = submit(predictions, team="your team", task="colophons", description="what this run is")
print(submission_summary(answer))
```

or from the command line, `dh--lorentz--toolkit submit colophons predictions.json --team "your team"`, or with the
upload form on this page. A team submits as often as it likes until Friday 11 December 2026 at 23:59 CET.

The code is in the toolkit's repository, `space/`: https://github.com/NWO-Vidi-MsPhys/dh--lorentz--toolkit
