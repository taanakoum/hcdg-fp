"""The frozen configuration matches the inner results and the code, and carries nothing about any tool's outcome."""

import json

from scripts import freeze, predict_outer
from scripts.run_robustness import chosen
from wp10_hcdg import train

CONFIG = json.loads(freeze.TARGET.read_text(encoding="utf-8"))


def test_configuration_is_what_the_inner_results_say():
    assert CONFIG == freeze.build()


def test_every_fold_can_be_rebuilt_from_it():
    for fold, (first, clock) in chosen().items():
        c, heads, life = predict_outer.model(CONFIG, fold)
        assert c == clock and heads[0] == first
        assert hash(tuple(heads)) and (life is None or life.sources == (("force_abs", 0),))
        assert all(train._family(h) in ("surface", "tool") for h in heads)


def test_no_tool_is_named():
    text = json.dumps(CONFIG)
    assert "nonastreda" not in text and "endpoint" not in text
