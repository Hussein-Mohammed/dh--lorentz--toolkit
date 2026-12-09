# Handwriting styles of text lines

Groups each page's text lines by handwriting style and draws them in colour, to help spot colophons. Reads the
colophons task's `metadata.jsonl` (Kraken polygons) from `data/colophons/` at the repository root.

## Setup (once, from this folder)

1. Python 3.10+. Install [PyTorch](https://pytorch.org/get-started/locally/) (a GPU is strongly recommended), then
   `pip install -r requirements.txt`.
2. Download `student.pth` from https://doi.org/10.25592/uhhfdm.21961 and save it as `models/student.pth`
   (DINOv3 License).
3. `python check_setup.py --fetch-dinov3` (clones the DINOv3 code into `third_party/dinov3`; needs git), then
   `python check_setup.py` to check everything.

The fit state `states/colophons_train.pt` (codebook from the train pages) is included.

## Run

```
python -m hsi lines --metadata ../../data/colophons/dev/metadata.jsonl --out ../../output/handwriting-styles/dev
```

Open `output/handwriting-styles/dev/index.html`. The defaults give the reference results. `--limit 5` for a quick
try; `--help` for all options.

## Reading the overlays

* Colour = group of similar hands on the page: A green (most ink, usually the main text), B pink, C blue; x = like
  no group; hatched = too little ink (under 50 inked patch positions, about 7 characters).
* Darker = less like the rest of the page. Black badges 1-3 = the three lines least like the page.
* Tab = line index in the metadata (from 0) and group. Frames = colophon boxes (train, dev).
* Colours are per page. The model also sees ink colour and script size.

Outputs: `overlays/`, `index.html`, `lines.csv` (per line: group, scores), `pages.csv`, `summary.json` (on train
and dev: how well the scores separate colophon lines).

## Other commands

* `python -m hsi fit --fit-dir <images> --state <file>`: build another fit state.
* `python -m hsi slim-state --state <fit state> --out <file>`: keep only the codebook (how the included state was
  made).
* `python -m pytest`: unit tests (CPU, about 2 minutes).

## Licence

Code: AGPL-3.0 (`LICENSE`). Model weights: DINOv3 License.
