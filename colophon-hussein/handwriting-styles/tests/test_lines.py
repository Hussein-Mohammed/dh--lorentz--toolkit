"""The ``lines`` task: line descriptors, label maps, grouping and the command
end to end, on the stand-in model (CPU)."""

from __future__ import annotations

import csv
import json
import shutil

import lines_data
import numpy as np
import pytest
import torch
from hsi.cli import main

from conftest import common_args


def _rows(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def parts(fake_env, fitted_state):
    from hsi.model import StudentModel
    from hsi.state import FitState

    model = StudentModel.load(str(fake_env["ckpt"]), torch.device("cpu"), dinov3_repo=str(fake_env["repo"]))
    return model, FitState.load(fitted_state)


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    root = tmp_path_factory.mktemp("lines") / "dev"
    return lines_data.make_split(root, n_pages=2)


def _page(fake_env):
    from hsi.pages import load_rgb

    return load_rgb(sorted(fake_env["coll"].rglob("*.png"))[0], 224)


def _rect(x0, y0, x1, y1):
    return {"polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


# --------------------------------------------------------------------------
# descriptors
# --------------------------------------------------------------------------


def test_full_page_polygon_is_the_page_descriptor(fake_env, parts):
    from hsi.encoder import PageEncoder
    from hsi.lines import LineEncoder, label_map, page_units, vlad_from_sums

    model, st = parts
    img = _page(fake_env)
    H, W = img.shape[:2]
    v_page, _ = PageEncoder(model, st.codebook, st.settings, batch_size=32).encode_image(img)
    units, _ = page_units([_rect(0, 0, W, H)])
    lab, _ = label_map(units, H, W)
    enc = LineEncoder(model, st.codebook, st.settings, batch_size=32).encode(img, lab, 1)
    v_line = vlad_from_sums(enc["sums"], st.settings.power_gamma, intra=True)[0]
    assert np.abs(v_line - v_page).max() < 1e-5


def test_tokens_go_to_the_unit_of_their_patch_centre(fake_env, parts):
    """Kept tokens and their sums, computed independently window by window."""
    import cv2
    from hsi.lines import LineEncoder, label_map, page_units
    from hsi.pages import page_tensor, window_origins

    model, st = parts
    s = st.settings
    img = _page(fake_env)
    H, W = img.shape[:2]
    rects = [(10, 20, 300, 90), (40, 130, 260, 210)]
    units, _ = page_units([_rect(*r) for r in rects])
    lab, _ = label_map(units, H, W)
    enc = LineEncoder(model, st.codebook, s, batch_size=32).encode(img, lab, 2)

    page = page_tensor(img, s.input_mean, s.input_std, torch.device("cpu"))
    t, ps = s.tile_size, s.patch_size
    grid = t // ps
    polys = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32) for x0, y0, x1, y1 in rects]
    n = np.zeros(2, int)
    tsum = np.zeros((2, enc["token_sum"].shape[1]))
    for oy, ox in window_origins(H, W, t, s.overlap):
        tile = page[:, oy : oy + t, ox : ox + t][None]
        tok, _, ink = model.encode(tile, mean=s.input_mean, std=s.input_std, ink_window=s.ink_window, ink_k=s.ink_k)
        for p in range(grid * grid):
            cy, cx = oy + ps * (p // grid) + ps // 2, ox + ps * (p % grid) + ps // 2
            if float(ink[0, p]) < s.ink_threshold:
                continue
            for u, P in enumerate(polys):
                if cv2.pointPolygonTest(P, (float(cx), float(cy)), False) >= 0:
                    n[u] += 1
                    tsum[u] += torch.nn.functional.normalize(tok[0, p], dim=0).numpy()
                    break
    assert n.min() > 0
    assert enc["tokens"].tolist() == n.tolist()
    assert np.allclose(enc["token_sum"], tsum, atol=1e-4)


def test_pieces_of_a_page_add_up_to_it(fake_env, parts):
    from hsi.lines import LineEncoder, label_map, page_units

    model, st = parts
    img = _page(fake_env)
    H, W = img.shape[:2]
    le = LineEncoder(model, st.codebook, st.settings, batch_size=32)
    one, _ = page_units([_rect(0, 0, W, H)])
    two, _ = page_units([_rect(0, 0, W, H)], segment_width=W / 2)
    assert len(two) == 2
    a = le.encode(img, label_map(one, H, W)[0], 1)
    b = le.encode(img, label_map(two, H, W)[0], 2)
    assert b["tokens"].sum() == a["tokens"][0]
    assert np.array_equal(b["counts"].sum(0), a["counts"][0])
    assert np.allclose(b["sums"].sum(0), a["sums"][0], atol=1e-4)


def test_isolated_mode_only_changes_context(fake_env, parts):
    from hsi.lines import LineEncoder, label_map, page_units

    model, st = parts
    img = _page(fake_env)
    H, W = img.shape[:2]
    units, _ = page_units([_rect(10, 20, 300, 90), _rect(40, 130, 260, 210)])
    lab, _ = label_map(units, H, W)
    le = LineEncoder(model, st.codebook, st.settings, batch_size=32)
    a = le.encode(img, lab, 2)
    b = le.encode(img, lab, 2, isolated=True)
    assert a["positions_all"].tolist() == b["positions_all"].tolist()
    assert not np.allclose(a["token_sum"], b["token_sum"])


# --------------------------------------------------------------------------
# geometry and reading
# --------------------------------------------------------------------------


def test_overlapping_polygons_nearest_baseline_or_excluded():
    from hsi.lines import label_map, page_units

    lines = [
        {"polygon": [[0, 0], [100, 0], [100, 50], [0, 50]], "baseline": [[0, 30], [100, 30]]},
        {"polygon": [[0, 40], [100, 40], [100, 90], [0, 90]], "baseline": [[0, 75], [100, 75]]},
    ]
    units, _ = page_units(lines)
    lab, frac = label_map(units, 120, 120)
    assert (lab[40:51, :100] >= 0).all()
    assert (lab[41:50, :100][:, 0] == 0).all()  # nearer to baseline 30 than 75
    assert frac[0] > 0 and frac[1] > 0
    lab_x, _ = label_map(units, 120, 120, overlap="exclude")
    assert (lab_x[40:51, :101] == -1).all()
    assert (lab_x[0:40, :101] == 0).all() and (lab_x[51:91, :101] == 1).all()


def test_lines_without_polygon_are_reported():
    from hsi.lines import page_units

    units, skipped = page_units([{"text": "a"}, _rect(0, 0, 10, 10), {"polygon": [[1, 1], [1, 1], [1, 1]]}])
    assert [u.line for u in units] == [1]
    assert skipped[0] == "no polygon" and skipped[2] == "degenerate polygon"


def test_windows_reach_the_bottom_and_right_edges():
    from hsi.lines import prepare_page
    from hsi.pages import window_origins

    img = np.full((600, 640, 3), 200, np.uint8)
    prep = prepare_page(img, 1.0, 224, stride=56)
    o = window_origins(prep.shape[0], prep.shape[1], 224, 0.75)
    assert max(y for y, _ in o) + 224 >= 600 and max(x for _, x in o) + 224 >= 640
    assert (prep[:600, :640] == img).all()


def test_exif_orientation_is_ignored(tmp_path):
    from hsi.lines import load_rgb_raw
    from PIL import Image

    a = np.full((40, 80, 3), 255, np.uint8)
    a[:10, :10] = 0  # dark top-left corner as stored
    exif = Image.Exif()
    exif[0x0112] = 3  # rotate 180 on display
    f = tmp_path / "r.jpg"
    Image.fromarray(a).save(f, exif=exif.tobytes(), quality=95)
    b = load_rgb_raw(f)
    assert b.shape == a.shape
    assert b[:10, :10].mean() < 60 and b[-10:, -10:].mean() > 200


# --------------------------------------------------------------------------
# grouping, shades
# --------------------------------------------------------------------------


def _clusters(sizes, seed=0, spread=0.05):
    rng = np.random.default_rng(seed)
    X = []
    for i, n in enumerate(sizes):
        c = np.zeros(16)
        c[i] = 1.0
        X += [c + spread * rng.standard_normal(16) for _ in range(n)]
    X = np.array(X)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_grouping_splits_far_groups_and_ungroups_singletons():
    from hsi.lines import group_units

    X = _clusters([20, 3, 1])  # one hand dominates, as on a page
    g = group_units(X, mode="z", value=3.0, max_groups=3)
    assert g.grouped
    assert g.groups[:20].tolist() == [0] * 20
    assert g.groups[20:23].tolist() == [1] * 3
    assert g.groups[23] == -1
    assert np.isfinite(g.max_merge_z)


def test_grouping_limits_and_small_pages():
    from hsi.lines import group_units

    X = _clusters([4, 4, 4, 4])
    g = group_units(X, mode="distance", value=0.5, max_groups=2)
    assert set(g.groups.tolist()) == {0, 1}
    g = group_units(_clusters([3, 2]), mode="z", value=3.0, max_groups=3)
    assert not g.grouped and (g.groups == 0).all()
    g = group_units(_clusters([5, 5]), mode="k", value=2, max_groups=3)
    assert sorted(np.bincount(g.groups).tolist()) == [5, 5]


def test_grouping_splits_hands_of_similar_size():
    from hsi.lines import group_units

    for sizes in ([8, 6], [16, 16]):
        g = group_units(_clusters(sizes), mode="z", value=3.0, max_groups=3)
        assert sorted(np.bincount(g.groups).tolist()) == sorted(sizes)


def test_grouping_keeps_one_hand_whole():
    from hsi.lines import group_units

    for n in (14, 30):
        for seed in range(3):
            g = group_units(_clusters([n], seed=seed), mode="z", value=3.0, max_groups=3)
            assert (g.groups == 0).all()


def _page_with_odd_line(seed=14, n_main=20, n_second=3, sep=0.4, s=0.45, dim=256):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(dim)
    base /= np.linalg.norm(base)
    d = rng.standard_normal(dim)
    d -= d @ base * base
    d /= np.linalg.norm(d)
    second = base + sep * d

    def noise(k):
        return k * rng.standard_normal(dim) / np.sqrt(dim)

    X = (
        [base + noise(s) for _ in range(n_main)]
        + [second + noise(s) for _ in range(n_second)]
        + [base + noise(1.3 * s)]
    )  # one odd line of the main hand
    X = np.array(X)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_an_odd_line_merged_last_does_not_block_a_split():
    from hsi.lines import group_units

    g = group_units(_page_with_odd_line(), mode="z", value=3.0, max_groups=3)
    assert g.groups[:20].tolist() == [0] * 20
    assert g.groups[20:23].tolist() == [1] * 3
    assert g.groups[23] == 0  # joins the nearer group


def test_overlay_tints_ungrouped_lines_and_wraps_the_legend():
    from hsi.overlay import neutral_colour, render

    H, W = 400, 300
    img = np.full((H, W, 3), 230, np.uint8)
    lab = np.full((H, W), -1, np.int64)
    for k in range(6):
        lab[20 + 60 * k : 60 + 60 * k, 60:280] = k
    groups = [0, 0, 1, 2, -1, -2]
    out = render(
        img,
        lab,
        groups,
        [0, 1, 2, 3, 3, 0],
        ["0A", "1A", "2B", "3C", "4x", "5"],
        ranks=[0, 0, 0, 1, 2, 0],
        legend=["a legend line"],
        group_counts=[2, 1, 1],
        n_ungrouped=1,
        n_small=1,
    )
    band = out.shape[0] - H
    assert band > 26 * 4  # narrow page: legend rows wrap
    page = out[band:]
    x_pix = page[20 + 60 * 4 + 20, 200].astype(int)
    assert abs(x_pix[0] - x_pix[1]) <= 2 and x_pix[0] < 200  # grey, darker than paper
    assert neutral_colour(0)[0] > neutral_colour(3)[0]


def test_badges_avoid_tabs():
    from hsi.overlay import _badge

    img = np.full((100, 400, 3), 255, np.uint8)
    tab = (215, 30, 260, 70)  # the next piece's tab, right of x1
    _badge(img, "1", (20, 30, 210, 70), 40.0, 3, 0.8, 1, [tab])
    black = img.sum(axis=2) == 0
    assert black.any()
    assert not black[tab[1] : tab[3], tab[0] : tab[2]].any()
    img = np.full((100, 400, 3), 255, np.uint8)
    lab = np.full((100, 400), -1, np.int64)
    lab[30:70, 20:210], lab[30:70, 210:390] = 0, 1  # two pieces of one line
    _badge(img, "1", (20, 30, 210, 70), 40.0, 3, 0.8, 1, [(170, 35, 205, 65)], lab, 0)
    black = img.sum(axis=2) == 0
    assert black[:, 20:170].any() and not black[:, 210:].any()  # on its own piece


def test_shade_steps_and_tab_text():
    from hsi.overlay import hue_rgb, shade_of, text_ink_on

    assert [shade_of(z) for z in (0.5, -1.5, -2.5, -3.5, float("nan"))] == [0, 1, 2, 3, 0]
    assert text_ink_on(hue_rgb(0)) == (255, 255, 255)  # white on green
    assert text_ink_on((255, 255, 255)) != (255, 255, 255)


# --------------------------------------------------------------------------
# the command
# --------------------------------------------------------------------------


def _run(fake_env, state, meta, out, *extra):
    return main(["lines", "--metadata", str(meta), "--out", str(out), *extra] + common_args(fake_env, state))


def test_lines_command_end_to_end(fake_env, fitted_state, split, tmp_path, capsys):
    out = tmp_path / "o"
    assert _run(fake_env, fitted_state, split, out, "--min-positions", "20") == 0
    rows = _rows(out / "lines.csv")
    assert len(rows) == 24  # 2 pages x 12 lines
    assert {r["status"] for r in rows} <= {"grouped", "ungrouped", "too little ink"}
    assert sum(r["colophon"] != "" for r in rows) == 4
    assert all(r["shade"] in ("typical", "somewhat unlike", "unlike", "very unlike") for r in rows if r["z_page"])
    assert len(_rows(out / "pages.csv")) == 2
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["measures"]["colophons"] == 2
    assert s["fits"]["shade_z_cuts"] == [-1.0, -2.0, -3.0]
    assert len(list((out / "overlays").glob("*.jpg"))) == 2
    assert len(list((out / "thumbs").glob("*.jpg"))) == 2
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "<figure" in page and 'data-band="0.' in page and 'id="vorig"' in page
    assert not (out / "failed_pages.csv").exists()

    capsys.readouterr()
    assert _run(fake_env, fitted_state, split, out, "--min-positions", "20") == 0
    assert "[cache] 2 of 2 pages cached" in capsys.readouterr().out
    assert _rows(out / "lines.csv") == rows


@pytest.mark.parametrize(
    "extra",
    [
        ["--segment-width", "200"],
        ["--gray"],
        ["--aggregate", "mean"],
        ["--aggregate", "vlad-global", "--pca", "state"],
        ["--n-clusters", "2", "--overlap", "exclude"],
        ["--distance-threshold", "0.5", "--mark", "0"],
        ["--no-overlays"],
    ],
)
def test_lines_command_options(fake_env, fitted_state, split, tmp_path, extra):
    out = tmp_path / "o"
    assert _run(fake_env, fitted_state, split, out, "--min-positions", "20", *extra) == 0
    rows = _rows(out / "lines.csv")
    assert len(rows) >= 24
    assert (out / "overlays").is_dir() != ("--no-overlays" in extra)


def test_lines_command_isolated(fake_env, fitted_state, split, tmp_path):
    out = tmp_path / "o"
    assert _run(fake_env, fitted_state, split, out, "--context", "isolated", "--limit", "1", "--no-overlays") == 0
    assert len(_rows(out / "lines.csv")) == 12


def test_lines_command_failed_pages(fake_env, fitted_state, split, tmp_path):
    root = tmp_path / "bad"
    shutil.copytree(split.parent, root)
    recs = [json.loads(x) for x in (root / "metadata.jsonl").read_text().splitlines()]
    recs[0]["width"] += 1  # size mismatch
    recs[1]["lines"][0].pop("polygon")  # a line without polygon
    extra = dict(recs[1], id="gone", file_name="images/gone.jpg")
    (root / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs + [extra]))
    out = tmp_path / "o"
    assert _run(fake_env, fitted_state, root / "metadata.jsonl", out) == 0
    failed = _rows(out / "failed_pages.csv")
    assert len(failed) == 2
    assert any("record says" in r["error"] for r in failed)
    assert any("not found" in r["error"] for r in failed)
    rows = [r for r in _rows(out / "lines.csv") if r["page"] == recs[1]["id"]]
    assert rows[0]["status"] == "no polygon"


def test_lines_command_rejects_two_cut_rules(fake_env, fitted_state, split, tmp_path):
    with pytest.raises(SystemExit):
        _run(fake_env, fitted_state, split, tmp_path / "o", "--split-z", "2", "--n-clusters", "2")


def test_lines_command_rejects_more_groups_than_colours(fake_env, fitted_state, split, tmp_path):
    with pytest.raises(SystemExit):
        _run(fake_env, fitted_state, split, tmp_path / "o", "--max-groups", "7")
