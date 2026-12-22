"""The v11 recipe: centre-and-spread outputs on the short annealed schedule. The network must stay
team-order symmetric, a saved checkpoint must reload exactly, and older variants must be untouched."""
import numpy as np
import pytest
import torch
from torch import nn

from cfbpred import ci_retrain, player_sequence_train as T
from cfbpred import player_full_history_net as N
from cfbpred.architecture_research_net import ResearchCore, use_gaussian_heads
from cfbpred.player_sequence_production import FULL_CONTEXT_VARIANTS, SUPPORTED
from test_architecture_research_net import scalar_cols

V10, V11 = "full_context_v5a_fcs", "full_context_v5a_fcs_gauss"


class Pre(nn.Module):
    """The real TabM core with a stand-in roster branch."""
    auxiliary = False
    roster_head_weight, learning_rate, weight_decay = 0.5, .002, .0003

    def __init__(self):
        super().__init__()
        self.core = ResearchCore(8, 3, scalar_cols(), architecture="tabm")
        self.core.hist.empty_is_zero = True      # as ResearchPlayerTower sets it; else a -1e4 mask value reaches the body
        self.roster_head = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 115))


def model(gaussian=True, seed=0):
    torch.manual_seed(seed)
    pre = Pre()
    m = nn.Module(); m.pre = pre
    if gaussian:
        use_gaussian_heads(m)
    def pregame(b):
        x = b["scalars"]
        pre.roster_margin_logits = pre.roster_head(x[:, :2])
        z = torch.zeros(len(x), 14, 7); o = torch.zeros(len(x), 14, dtype=torch.long)
        return pre.core(x, b["h"], b["a"], b["c"], b["c"], z, o, z, o, b["g"], b["g"])
    m.pregame = pregame
    return m


def data(n=600, seed=0):
    r = np.random.default_rng(seed)
    x = torch.tensor(r.normal(size=(n, 8)), dtype=torch.float32)
    margin = (9 * (x[:, 0] - x[:, 1]) + torch.tensor(r.normal(0, 6, n), dtype=torch.float32)).round()
    return dict(x=x, h=torch.tensor(r.integers(1, 8, n)), a=torch.tensor(r.integers(1, 8, n)), G_margin=margin,
                G_total=torch.tensor(r.normal(53, 12, n), dtype=torch.float32).round(), G_season=np.full(n, 2020),
                G_labeled=np.ones(n, bool), G_fbs_inv=r.random(n) < .7)


@pytest.fixture(autouse=True)
def _batches(monkeypatch):
    monkeypatch.setattr(T, "game_batch", lambda d, j, device: dict(
        scalars=d["x"][j], h=d["h"][j], a=d["a"][j], c=torch.zeros(len(j), dtype=torch.long), g=torch.ones(len(j))))


def fitted(schedule=dict(batch=128, max_lr=2e-3, epochs=3), gaussian=True, **kw):
    d, m = data(), model(gaussian)
    np.random.seed(0)
    return d, m, T.fit(m, d, torch.device("cpu"), np.arange(600), np.arange(0), fixed_epochs=3, micro_batch_size=64,
                       fcs_share=1.0, schedule=schedule, **kw)


def test_outputs_reverse_with_the_team_order_and_are_one_smooth_shape():
    m = model().eval(); d = data(6)
    b = T.game_batch(d, torch.arange(6), None)
    with torch.no_grad():
        _, pm, pt = m.pregame(b)
        _, rm, rt = m.pregame(dict(b, scalars=m.pre.core.swap_scalars(b["scalars"]), h=b["a"], a=b["h"]))
    assert pm.shape == (6, 115) and pt.shape == (6, 103)
    assert torch.allclose(pm.softmax(-1), rm.softmax(-1).flip(-1), atol=1e-6)
    assert torch.allclose(pt.softmax(-1), rt.softmax(-1), atol=1e-6)
    for p in pm.softmax(-1):                                # a single peak, before the shape is learned
        p = p[p > 1e-9]
        assert ((p[1:] > p[:-1]).int().diff() != 0).sum() <= 1


def test_the_schedule_learns_and_the_checkpoint_reloads_exactly():
    d, m, h = fitted()
    assert h[-1]["game_loss"] < h[0]["game_loss"] and m.pre.selected_epochs == 3
    pm, pt = T.predict(m, d, np.arange(50), torch.device("cpu"))
    other = model(seed=9); other.pre.load_state_dict(m.pre.state_dict())
    qm, qt = T.predict(other, d, np.arange(50), torch.device("cpu"))
    assert torch.equal(pm, qm) and torch.equal(pt, qt)
    with pytest.raises(RuntimeError):                       # a v10 network cannot take v11 weights, or the reverse
        model(gaussian=False).pre.load_state_dict(m.pre.state_dict())


def test_the_epoch_budget_cannot_drift_from_the_schedule():
    with pytest.raises(ValueError, match="fixed epoch count"):
        fitted(schedule=dict(batch=128, max_lr=2e-3, epochs=4))


def test_v11_shares_v10_inputs_and_v10_keeps_its_recipe():
    assert N.SCALAR_EXTRAS_BY_VARIANT[V11] == N.SCALAR_EXTRAS_BY_VARIANT[V10]
    assert N.FCS_SHARE_BY_VARIANT[V11] == N.FCS_SHARE_BY_VARIANT[V10] == 1.0
    for group in (N.HEAD_VARIANTS, N.POOL_AVAILABLE_VARIANTS, N.CONTEXT_VARIANTS, FULL_CONTEXT_VARIANTS):
        assert V10 in group and V11 in group
    assert ("player_full_context_v1", V11) in SUPPORTED
    assert V10 not in N.GAUSS_VARIANTS and V10 not in N.SCHEDULE_BY_VARIANT
    assert ci_retrain.fit_settings(V10)["fixed_epochs"] == 14
    assert ci_retrain.fit_settings(V11)["fixed_epochs"] == 10
    from cfbpred.accuracy_arms import ARMS
    assert {k: ARMS["gauss512"][k] for k in ("batch", "max_lr", "epochs")} == N.SCHEDULE_BY_VARIANT[V11]
