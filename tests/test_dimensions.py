"""Unit tests for dimensions.py, using real Dimensions values from the Met data."""

import math

import pandas as pd
import pytest

from dimensions import _to_number, extract_dimensions, parse_dimensions


def measured(value: str) -> dict:
    """Parsed result without NaN entries, values rounded."""
    return {
        key: round(number, 3) if isinstance(number, float) else number
        for key, number in parse_dimensions(value).items()
        if not (isinstance(number, float) and math.isnan(number))
    }


@pytest.mark.parametrize(
    "token, expected",
    [("11", 11.0), ("3.8", 3.8), ("15/16", 0.9375), ("4 5/16", 4.3125)],
)
def test_to_number(token, expected):
    assert _to_number(token) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text, expected",
    [
        # shared unit at the end; inch conversion in brackets ignored
        ("H. 11 × W. 3.8 × D. 2 cm (4 5/16 × 1 1/2 × 13/16 in.)",
         {"dim_height_cm": 11.0, "dim_width_cm": 3.8, "dim_depth_cm": 2.0}),
        # one unit per label, lower-case, "x" instead of "×"
        ("h. 5 cm (1 15/16 in); w. 3 cm (1 3/16 in)",
         {"dim_height_cm": 5.0, "dim_width_cm": 3.0}),
        ("H. 6 x W. 4 cm", {"dim_height_cm": 6.0, "dim_width_cm": 4.0}),
        ("Diam. of rim 7 cm (2 3/4 in.)", {"dim_diameter_cm": 7.0}),
        ("H. 7 × Th. 1.3 cm", {"dim_height_cm": 7.0, "dim_thickness_cm": 1.3}),
        ("Greatest length 515 cm (202 3/4 in)", {"dim_length_cm": 515.0}),
        # unit conversion
        ("L. 4.46 m (175 9/16 in)", {"dim_length_cm": 446.0}),
        ("w. 3 mm", {"dim_width_cm": 0.3}),
        ("H. 0.183m", {"dim_height_cm": 18.3}),       # no space before unit
        # regression tests for bugs found while checking extreme values
        ("l. 36.8 c m (14 1/2 in)", {"dim_length_cm": 36.8}),   # not 36.8 m
        ("Diam. .25 m", {"dim_diameter_cm": 25.0}),            # not 25 m
        ("H. 41.3 × W.167 cm", {"dim_height_cm": 41.3, "dim_width_cm": 167.0}),
        # decimal comma
        ("d. 1,5 cm", {"dim_depth_cm": 1.5}),
        # ranges become their midpoint
        ("L. 2 to 3 cm", {"dim_length_cm": 2.5}),
        ("H. 7 cm (2 3/4 in.) to 8.5 cm (3 3/8 in.)", {"dim_height_cm": 7.75}),
        ("L. 7 mm to 9 mm", {"dim_length_cm": 0.8}),
        # inch first, metric in brackets: labels move to the metric values
        ("H. 16 15/16 × W. 4 in. (43 × 10.2 cm)", {"dim_height_cm": 43.0, "dim_width_cm": 10.2}),
        # accession number in brackets is not a measurement
        ("Bottom (2012.508): L. 12.9 cm", {"dim_length_cm": 12.9}),
    ],
)
def test_parse_labelled(text, expected):
    result = measured(text)
    assert result["dim_parse_status"] == "parsed"
    assert {k: v for k, v in result.items() if k.startswith("dim_") and k.endswith("_cm")
            and k != "dim_max_cm"} == expected


def test_frame_and_mount_are_ignored():
    text = ("Unframed: H. 45.3 × W. 7.8 cm (17 13/16 × 3 1/16 in.); "
            "Framed: H. 50.5 × W. 82 × D. 7.8 cm, 39.3 kg (19 7/8 × 32 5/16 in., 86.6 lb.)")
    result = measured(text)
    assert result["dim_height_cm"] == 45.3 and "dim_depth_cm" not in result
    assert "weight_g" not in result
    assert measured("H. 30 × W. 26 cm; with mount: 14.7 kg (32.4 lb.)").get("weight_g") is None


def test_frame_only_is_no_measurement():
    assert measured("Frame: H. 28 × W. 38 cm (11 × 14 15/16 in.)")["dim_parse_status"] == "no_measurement"


def test_scale_ratio_is_not_a_size():
    result = measured("facsimile: h. 48 cm (18 7/8 in); w. 68.5 cm, scale 1:1, framed: h. 51,4 cm")
    assert result["dim_height_cm"] == 48.0 and result["dim_width_cm"] == 68.5
    assert result["dim_max_cm"] == 68.5


def test_weight():
    result = measured("H. 19.6 × W. 15 × D. 10.6 cm, 5.4 kg (7 11/16 in., 12 lb.)")
    assert result["weight_g"] == 5400.0
    assert result["dim_max_cm"] == 19.6
    assert measured("Weight: 3,740 lbs.")["weight_g"] == pytest.approx(3740 * 453.592)


def test_first_occurrence_and_repeat_flag():
    result = measured("Board: H. 6.8 cm; W. 10.1 cm; Jackal pins: H. 7 cm")
    assert result["dim_height_cm"] == 6.8
    assert result["dim_has_repeated_label"] is True


@pytest.mark.parametrize(
    "text, status, max_cm",
    [
        ("11 × 3 × 2 cm", "unlabeled_only", 11.0),
        ("16 15/16 in. (43 cm)", "unlabeled_only", 43.0),
        ("11 x 3 x 2", "unlabeled_only", 11.0),     # numbers only: cm assumed
        ("8.5 / 3.5 x 16 x 3", "unlabeled_only", 16.0),
        ("see 30.8.66", "no_measurement", None),     # words: never assumed
        ("N.A.", "no_measurement", None),
        ("various", "no_measurement", None),
    ],
)
def test_statuses(text, status, max_cm):
    result = measured(text)
    assert result["dim_parse_status"] == status
    assert result.get("dim_max_cm") == max_cm


@pytest.mark.parametrize("value", [None, math.nan, "", "   "])
def test_missing(value):
    result = parse_dimensions(value)
    assert result["dim_parse_status"] == "missing"
    assert math.isnan(result["dim_height_cm"])        # missing, never 0


def test_extract_dimensions_aligned():
    column = pd.Series(["H. 5 cm", None, "H. 5 cm"], index=[7, 8, 9])
    result = extract_dimensions(column)
    assert result.index.tolist() == [7, 8, 9]
    assert result["dim_height_cm"].isna().tolist() == [False, True, False]


def test_unit_assumption_is_flagged():
    assert parse_dimensions("6 x 5.8 x 4.3")["dim_unit_assumed"] is True
    assert parse_dimensions("H. 6 cm")["dim_unit_assumed"] is False
    assert parse_dimensions("see 30.8.66")["dim_unit_assumed"] is False
    assert parse_dimensions(None)["dim_unit_assumed"] is False
