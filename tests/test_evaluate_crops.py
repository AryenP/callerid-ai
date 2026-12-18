"""N-crop evaluations must never be read as the single-window numbers the service produces."""

import pandas as pd

from callerid.evaluate import tag_crops
from callerid.report.paper import lookup


def test_tag_crops_marks_breakdown_rows():
    rows = [{"subset": "full_mc3"}, {"subset": "codec"}, {"subset": "phone_group"}, {"subset": "attack"}]
    assert [r["subset"] for r in tag_crops(rows, 3)] == ["full_mc3", "codec_mc3", "phone_group_mc3", "attack_mc3"]


def test_tag_crops_leaves_single_window_rows():
    rows = [{"subset": "full"}, {"subset": "codec"}]
    assert tag_crops(rows, 1) == rows


def test_paper_lookup_ignores_crop_breakdown_rows():
    base = {"run": "r", "eval_set": "asv5_eval", "condition": "C08-C11", "metric": "eer", "attack": "pooled"}
    df = pd.DataFrame(
        [{**base, "subset": "phone_group", "value": 0.083}, {**base, "subset": "phone_group_mc3", "value": 0.069}]
    )
    assert lookup(df, "r", "asv5_eval", "C08-C11", "eer").value == 0.083
