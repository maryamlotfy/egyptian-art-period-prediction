"""Tests for acquisition.py (Task 4.5)."""

import pandas as pd
import pytest

from acquisition import acquisition_method, acquisition_methods, excavator, excavators


@pytest.mark.parametrize("credit_line, method", [
    ("Rogers Fund, 1917", "fund"),
    ("Rogers Fund and Edward S. Harkness Gift, 1922", "fund"),
    ("Harris Brisbane Dick Fund, 1957", "fund"),
    ("Funds from various donors, 1886", "fund"),
    ("Gift of Helen Miller Gould, 1910", "gift"),
    # the leading phrase decides: a gift *from* a fund is a gift
    ("Gift of Egypt Exploration Fund, 1907", "gift"),
    ("Anonymous Gift, 1931", "gift"),
    ("Lila Acheson Wallace Gift, 1988", "gift"),
    ("Purchase, Edward S. Harkness Gift, 1926", "purchase"),
    ("Purchase, Rogers Fund and Henry Walters Gift, 1916", "purchase"),
    ("The Cesnola Collection, Purchased by subscription, 1874-76", "purchase"),
    ("Bequest of Nanette B. Kelekian, 2020", "bequest"),
    ("Theodore M. Davis Collection, Bequest of Theodore M. Davis, 1915", "bequest"),
    ("Museum Accession", "museum_accession"),
    ("Given to the United States by Egypt in 1965", "other"),
])
def test_acquisition_method(credit_line, method):
    assert acquisition_method(credit_line) == method


@pytest.mark.parametrize("missing", [None, float("nan"), "", "  "])
def test_missing_credit_line_is_na(missing):
    assert acquisition_method(missing) is pd.NA


@pytest.mark.parametrize("excavation, name", [
    ("MMA excavations, 1920", "MMA"),
    ("MMA excavations", "MMA"),
    ("EEF excavations 1896–97", "EEF"),
    ("EEF excavaions 1898-1899", "EEF"),             # misspelt in the data
    ("Carnarvon/Carter, 1906–1911", "Carnarvon/Carter"),
    ("MMA 1922–1923", "MMA"),
    ("BSA-ERA 1908 excavations", "BSA-ERA"),
    ("Davis/Quibell & Weigall excavations", "Davis/Quibell & Weigall"),
    ("Firth, Egyptian Antiquities Service", "Firth"),
])
def test_excavator(excavation, name):
    assert excavator(excavation) == name


@pytest.mark.parametrize("missing", [None, float("nan"), "", "1914"])
def test_missing_excavator_is_na(missing):
    assert excavator(missing) is pd.NA


def test_no_year_or_donor_left():
    """The derived values never keep a year or a donor name."""
    methods = acquisition_methods(pd.Series(["Gift of Helen Miller Gould, 1910"]))
    names = excavators(pd.Series(["Petrie/Carter excavations, 1912"]))
    assert methods.tolist() == ["gift"]
    assert names.tolist() == ["Petrie/Carter"]
