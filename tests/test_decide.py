from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.decide import profit_curve, choose, action_list


def test_known_demand_means_prep_exactly_that():
    best = choose(profit_curve(np.full(1000, 230)))
    assert best.prep == 230


def test_uncertain_demand_preps_above_the_median():
    # price 9, cost 3: running out costs more than a leftover, so the best amount sits above the middle
    demand = np.random.default_rng(0).normal(230, 30, 5000)
    assert choose(profit_curve(demand)).prep > 230


def test_action_list_has_at_least_two_cooks():
    assert action_list(50)["Cooks on shift"] == 2
