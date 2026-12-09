# Find the colophons: two methods

- `rules.py`: box the last run of lines with a colophon word plus 3 lines, else the last 3 lines.
- `learned.py`, `features.py`: score every line (text model and gradient boosting), then box the best run of lines.

With the data in `data/colophons/` and `pip install -r colophon-hussein/requirements.txt`:

```
python colophon-hussein/run.py rules
python colophon-hussein/run.py learned
```

Each run prints the dev score and writes the test predictions to `output/` (nothing is submitted).

Also: `handwriting-styles/` groups each page's lines by handwriting style and draws them in colour (see its README).
