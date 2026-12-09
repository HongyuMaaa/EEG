"""Fast checks for fold construction (no leakage, full coverage) and both baseline models.

Run: python -m pytest -q tests
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aved.data import SESSIONS, SUBJECTS, Dataset, _neighbour_labels, make_folds  # noqa: E402
from aved.models.dcpm import DCPM  # noqa: E402
from aved.models.eegnet import EEGNet  # noqa: E402


def fake_dataset(n_per_session=10, C=4, T=8) -> Dataset:
    subj = np.repeat(SUBJECTS, 6 * n_per_session)
    sess = np.tile(np.repeat(SESSIONS, n_per_session), len(SUBJECTS))
    n = len(subj)
    y = np.arange(n) % 2
    return Dataset(np.zeros((n, C, T), np.float32), y, subj, sess, np.arange(n), y, y, [], 200.0, np.zeros(T))


@pytest.mark.parametrize("protocol, n_folds", [("within", 168), ("pooled", 6), ("loso", 28)])
def test_folds_disjoint_and_cover_all_trials(protocol, n_folds):
    ds = fake_dataset()
    folds = make_folds(protocol)
    assert len(folds) == n_folds
    tested = np.zeros(len(ds), int)
    for f in folds:
        tr, va, te = f.masks(ds)
        assert tr.any() and va.any() and te.any()
        assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
        # no test subject-session (within/pooled) or test subject (loso) appears in train or validation
        test_units = set(zip(ds.subject[te], ds.session[te])) if protocol != "loso" else set(ds.subject[te])
        for m in (tr, va):
            units = set(zip(ds.subject[m], ds.session[m])) if protocol != "loso" else set(ds.subject[m])
            assert not units & test_units
        tested += te
    assert (tested == 1).all(), "every trial must be tested exactly once"


def test_within_split_sizes():
    ds = fake_dataset()
    tr, va, te = make_folds("within", [3], [2])[0].masks(ds)
    assert set(ds.session[tr]) == {1, 4, 5, 6} and set(ds.session[va]) == {3} and set(ds.session[te]) == {2}
    assert set(ds.subject[tr | va | te]) == {3}


def test_neighbour_labels_respect_character_runs():
    y = np.arange(60) % 2
    prev_y, next_y = _neighbour_labels(y)
    assert prev_y[0] == -1 and prev_y[30] == -1 and next_y[29] == -1 and next_y[59] == -1
    assert prev_y[1] == y[0] and next_y[28] == y[29]


def test_eegnet_shapes_and_max_norm():
    model = EEGNet(21, 58)
    assert model(torch.zeros(5, 21, 58)).shape == (5, 2)
    with torch.no_grad():
        model.classifier.weight.mul_(100)
        model.spatial.weight.mul_(100)
    model.apply_max_norm()
    assert model.classifier.weight.norm(dim=1).max() <= 0.25 + 1e-6
    assert torch.linalg.vector_norm(model.spatial.weight, dim=(1, 2, 3)).max() <= 1.0 + 1e-6


@pytest.mark.parametrize("context", [False, True])
def test_dcpm_learns_lateralised_pattern(context):
    rng = np.random.default_rng(0)
    n, C, T = 400, 6, 40
    y = rng.integers(0, 2, n)
    t = np.linspace(0, 1, T)
    pattern = np.outer([1, 1, 1, -1, -1, -1], np.sin(2 * np.pi * 3 * t))
    X = rng.normal(size=(n, C, T)) * 3 + np.where(y[:, None, None] == 1, pattern, -pattern)
    prev_y, next_y = rng.integers(0, 2, n), rng.integers(0, 2, n)
    clf = DCPM(2, context).fit(X[:300], y[:300], prev_y[:300], next_y[:300])
    assert (clf.predict(X[300:]) == y[300:]).mean() > 0.9


def test_group_bank_loo_excludes_self_and_averages_correctly():
    from aved.train_red import GroupBank
    rng = np.random.default_rng(0)
    group = np.array([5, 5, 5, 7, 7, 9])                     # group 9 has a single member
    X = torch.as_tensor(rng.normal(size=(6, 2, 3)), dtype=torch.float32)
    bank = GroupBank(group, torch.device("cpu"))
    loo, valid = bank.loo_targets(X)
    assert valid.tolist() == [True, True, True, True, True, False]
    assert torch.allclose(loo[0], (X[1] + X[2]) / 2) and torch.allclose(loo[3], X[4])
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    avg, ya = bank.sample_averages(X, y, [2], torch.Generator().manual_seed(0))
    assert avg.shape == (2, 2, 3) and ya.tolist() == [0, 1]   # single-member group skipped
    assert torch.allclose(avg[1], (X[3] + X[4]) / 2)         # k capped at group size 2


def test_red_student_shapes():
    from aved.models.red import REDStudent
    logits, recon = REDStudent(21, 58)(torch.zeros(4, 21, 58))
    assert logits.shape == (4, 2) and recon.shape == (4, 21, 58)


def test_apply_overrides_parses_yaml_and_rejects_typos():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_baseline import apply_overrides
    cfg = {"loss": {"tau": 2.0}, "teacher": {"k_set": [2, 3, 6]}}
    apply_overrides(cfg, ["loss.tau=4", "teacher.k_set=[1, 2]", "teacher.train=false"])
    assert cfg == {"loss": {"tau": 4}, "teacher": {"k_set": [1, 2], "train": False}}
    with pytest.raises(SystemExit):
        apply_overrides(cfg, ["loss.taus=1"])
    with pytest.raises(SystemExit):
        apply_overrides(cfg, ["los.tau=1"])


def test_aligned_targets_recover_shift_and_exclude_self():
    from aved.alignment import aligned_loo_targets, shift_edge
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 58)
    erp = np.outer(np.ones(4), np.exp(-((t - 0.5) / 0.05) ** 2))         # (C=4, T=58) peaked template
    true = np.array([-2, 0, 2, 1, -1, 0])
    X = np.stack([shift_edge(erp, s) for s in true]) + 0.01 * rng.normal(size=(6, 4, 58))
    group = np.zeros(6, dtype=int)
    tgt, valid, mean_shift = aligned_loo_targets(X, group, max_shift=3, iters=3)
    assert valid.all() and mean_shift > 0.5
    # aligned target is sharper than the plain leave-one-out average
    plain = (X.sum(0) - X[0]) / 5
    assert tgt[0].max() > plain.max()
    # target of trial 0 does not depend on trial 0
    X2 = X.copy(); X2[0] = rng.normal(size=(4, 58))
    assert np.allclose(aligned_loo_targets(X2, group, 3, 3)[0][0], tgt[0])


def test_adaptation_controls_run_and_balance():
    from aved.adapt import adapt
    from aved.models.red import REDStudent
    torch.manual_seed(0)
    model = REDStudent(21, 58).eval()
    X = torch.randn(60, 21, 58)
    groups = np.repeat(np.array([100000 + 1000 * s + k for s in (1, 2) for k in range(5)]), 6)   # 2 sessions
    cfg = {"epochs": 1, "lr": 1e-3, "batch_size": 16, "lambda_n2n": 1.0, "gpl_threshold": 0.6, "gpl_bal_quantile": 0.3}
    bal = adapt(model, "balance", X, groups, None, cfg, 0)
    with torch.no_grad():
        logits = bal(X)[0]
    assert abs((logits.argmax(1) == 1).float().mean().item() - 0.5) <= 0.05
    for m in ("gpl_bal", "gpl_bal_single"):
        adapt(model, m, X, groups, None, cfg, 0)


CH21 = ['P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO5', 'PO3', 'POZ', 'PO4', 'PO6', 'PO8',
        'CB1', 'O1', 'OZ', 'O2', 'CB2']


def test_lrmoe_mirror_equivariance_and_invariant_routing():
    from aved.models.lrmoe import LRMoE, VARIANTS, mirror_index
    torch.manual_seed(0)
    m = mirror_index(CH21)
    assert sorted(m) == list(range(21)) and all(m[m[i]] == i for i in range(21))
    assert m[CH21.index('POZ')] == CH21.index('POZ') and m[CH21.index('PO7')] == CH21.index('PO8')
    x = torch.randn(8, 21, 58)
    xm = x[:, m]
    anti = LRMoE(CH21, 58, 200.0, [("anti", d) for d in (-4, 0, 4)], "physio").eval()
    lo, g = anti(x)
    lo_m, g_m = anti(xm)
    assert torch.allclose(lo_m, -lo, atol=1e-5)              # mirrored trial -> opposite decision
    assert torch.allclose(g_m, g, atol=1e-5)                 # physiological routing is mirror-invariant
    for name, v in VARIANTS.items():
        model = LRMoE(CH21, 58, 200.0, v["experts"], v["router"]).eval()
        out, gates = model(x)
        assert out.shape == (8, 2) and gates.shape == (8, len(v["experts"]))


def test_oracle_routing_subject_selection():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pandas as pd
    from run_oracle_routing import K_NEIGHBOURS, choose_subjects
    rng = np.random.default_rng(0)
    desc = pd.DataFrame({"mirror_corr": np.linspace(-0.5, 0.9, 28), "lat_latency": rng.uniform(0.15, 0.3, 28),
                         "anti_ratio": rng.normal(1.5, 0.5, 28)}, index=range(1, 29))
    own = choose_subjects("phen_split", 28, desc, rng)            # subject 28 has the highest mirror_corr
    wrong = choose_subjects("wrong_split", 28, desc, rng)
    assert 28 not in own and set(own).isdisjoint(wrong) and len(own) + len(wrong) == 27
    assert min(desc.mirror_corr[own]) > max(desc.mirror_corr[wrong])
    rand = choose_subjects("rand_split", 28, desc, np.random.default_rng(1))
    assert len(rand) == len(own) and 28 not in rand
    knn = choose_subjects("phen_knn", 5, desc, rng)
    assert len(knn) == K_NEIGHBOURS and 5 not in knn
    assert len(choose_subjects("phen_cond", 5, desc, rng)) == 27


def test_rcr_consistency_rewards_repetition_agreement():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_rcr import consistency
    groups = np.repeat(np.arange(10), 6)                   # 10 groups of 6 repetitions, one session
    sessions = np.ones(60, dtype=int)
    lab = np.repeat([0, 1] * 5, 6)
    consistent = np.where(lab == 1, 0.8, 0.2)              # every repetition agrees with its group
    assert consistency(consistent, groups, sessions) == 1.0
    rng = np.random.default_rng(0)
    noisy = rng.uniform(0, 1, 60)                          # unrelated to the group structure
    assert consistency(noisy, groups, sessions) < 0.8


def test_limit_gpu_memory_accepts_device_without_index():
    from unittest import mock
    from aved.train import limit_gpu_memory
    limit_gpu_memory(torch.device("cpu"), 1.0)                        # no-op on CPU
    props = mock.Mock(total_memory=12 * 1024 ** 3)
    for dev, expected_index in ((torch.device("cuda"), 0), (torch.device("cuda:1"), 1)):
        with mock.patch("torch.cuda.current_device", return_value=0), \
             mock.patch("torch.cuda.get_device_properties", return_value=props), \
             mock.patch("torch.cuda.set_per_process_memory_fraction") as setter:
            limit_gpu_memory(dev, 1.5)
        fraction, index = setter.call_args.args
        assert abs(fraction - 0.125) < 1e-9 and index == expected_index
        assert isinstance(index, int)                              # torch rejects torch.device("cuda") here


def test_init_state_is_epoch_zero_candidate():
    """With --init pretrain, zero fine-tuning epochs must return exactly the pretrained model (EEGNet and RED)."""
    from aved.data import Fold
    from aved.train import train_eegnet
    from aved.train_red import train_red
    rng = np.random.default_rng(0)
    n = 6 * 40
    sess = np.repeat(SESSIONS, 40)
    y = np.tile(np.repeat([0, 1], 20), 6).astype(np.int64)
    group = 100000 + sess * 1000 + np.tile(np.arange(40) // 4, 6)          # groups of 4 same-label repetitions
    ds = Dataset(rng.standard_normal((n, 21, 58)).astype(np.float32), y, np.ones(n, int), sess, np.arange(n),
                 y, y, CH21, 200.0, np.zeros(58), group)
    fold = Fold("within", "sub01_test1", (1,), 1, (1,), 2, (1,), (3, 4, 5, 6))
    model_cfg = {"F1": 8, "D": 2}
    init = EEGNet(21, 58, **model_cfg).state_dict()
    tcfg = {"dropout": 0.5, "batch_size": 32, "lr": 1e-3, "max_epochs": 0, "patience": 5}
    out = train_eegnet(fold, ds, model_cfg, tcfg, torch.device("cpu"), 0, log=lambda *a: None, init_state=init)
    assert out["info"]["best_epoch"] == 0 and "init_test_acc" in out["info"]
    assert all(torch.equal(out["checkpoint"]["state_dict"][k], v) for k, v in init.items())
    cfg = {"model": model_cfg, "training": tcfg,
           "teacher": {"k_set": [1], "draws_per_epoch": 1, "val_k": 1, "max_epochs": 0, "patience": 5},
           "loss": {"lambda_n2n": 1.0, "beta_lateral": 1.0, "lambda_critic": 0.5, "lambda_kd": 1.0, "tau": 2.0}}
    variant = {"n2n": True, "critic": True, "kd_naive": False, "target": "group_loo"}
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = train_red(fold, ds, cfg, variant, torch.device("cpu"), 0, Path(d) / "t.pt", log=lambda *a: None,
                        init_state=init)
    st = out["checkpoint"]["state_dict"]
    assert out["info"]["best_epoch"] == 0
    assert all(torch.equal(st[f"eegnet.{k}"], v) for k, v in init.items())


def test_limit_train_sessions_nested_and_disjoint():
    from aved.data import limit_train_sessions
    for f in make_folds("within", [1]):
        prev = set()
        for n in (1, 2, 3, 4):
            g = limit_train_sessions(f, n)
            assert len(g.train_sessions) == n and set(g.train_sessions) <= set(f.train_sessions)
            assert g.test_session not in g.train_sessions and g.val_session not in g.train_sessions
            assert prev <= set(g.train_sessions)               # nested
            assert (g.test_session, g.val_session, g.name) == (f.test_session, f.val_session, f.name)
            prev = set(g.train_sessions)
        assert limit_train_sessions(f, 4).train_sessions == f.train_sessions


def test_ivrm_preserves_noise_variance_and_excludes_both_inputs_from_target():
    import math
    from aved.train_red import GroupBank, sample_ivrm_batch
    rng = np.random.default_rng(0)
    # 10 groups of 4 trials + 1 group of 2 trials
    group = np.concatenate([np.repeat(np.arange(10), 4), np.array([10, 10])])
    X = torch.as_tensor(rng.standard_normal((len(group), 3, 10)), dtype=torch.float32)
    bank = GroupBank(group, torch.device("cpu"))
    b = torch.arange(len(group))
    x_mix, t_out, valid = sample_ivrm_batch(X, bank, b, torch.Generator().manual_seed(0),
                                            p_mix=1.0, theta_max=math.pi / 4)
    assert valid.all()
    # Group of size 2 falls back to unmixed trial + LOO target
    assert torch.allclose(x_mix[-2], X[-2]) and torch.allclose(t_out[-2], X[-1])
    # Mixed trials from size-4 groups have Leave-Two-Out targets independent of x_i:
    # perturbing X[0] changes x_mix[0] (since cos(theta) > 0) but must NOT change t_out[0]
    X2 = X.clone()
    X2[0] += 100.0
    x_mix2, t_out2, _ = sample_ivrm_batch(X2, bank, b, torch.Generator().manual_seed(0),
                                          p_mix=1.0, theta_max=math.pi / 4)
    assert not torch.allclose(x_mix2[0], x_mix[0])
    assert torch.allclose(t_out2[0], t_out[0], atol=1e-5)


def test_train_red_cvcd_runs_single_eegnet_without_test_leakage():
    import tempfile
    from aved.data import Fold
    from aved.train_red import train_red_cvcd
    rng = np.random.default_rng(0)
    n = 6 * 36
    sess = np.repeat(SESSIONS, 36)
    y = np.tile(np.repeat([0, 1], 18), 6).astype(np.int64)
    group = 100000 + sess * 1000 + np.tile(np.repeat(np.arange(6), 6), 6)
    ds = Dataset(rng.standard_normal((n, 21, 58)).astype(np.float32), y, np.ones(n, int), sess, np.arange(n),
                 y, y, CH21, 200.0, np.zeros(58), group)
    fold = Fold("within", "sub01_test1", (1,), 1, (1,), 2, (1,), (3, 4, 5, 6))
    cfg = {
        "model": {"F1": 8, "D": 2, "pool2": 2},
        "training": {"dropout": 0.5, "batch_size": 32, "lr": 1e-3, "max_epochs": 2, "patience": 5},
        "loss": {"lambda_n2n": 1.0, "beta_lateral": 1.0, "lambda_critic": 0.5, "lambda_kd": 1.0, "tau": 2.0},
    }
    variant = {"n2n": True, "critic": True, "kd_naive": False, "target": "group_loo", "cvcd": True, "ivrm": True}
    with tempfile.TemporaryDirectory() as d:
        out = train_red_cvcd(fold, ds, cfg, variant, torch.device("cpu"), 0, Path(d) / "t.pt", log=lambda *a: None)
    assert out["test_mask"].sum() == 36
    assert out["score"].shape == (36,) and "ens_test_acc" in out["info"]
    assert out["checkpoint"]["model_cfg"]["pool2"] == 2


def test_ea_and_sym_ea_preserve_car_whiten_and_commute_with_mirror():
    from aved.ea import apply_ea, ea_whitener, sym_channel_stats, sym_ea_whitener
    from aved.models.lrmoe import mirror_index
    rng = np.random.default_rng(42)
    X = rng.standard_normal((120, 21, 58)).astype(np.float32)
    # Induce strong asymmetric channel scaling and spatial correlation, then apply CAR
    scales = np.linspace(0.5, 4.0, 21, dtype=np.float32)
    A_mix = rng.standard_normal((21, 21)).astype(np.float32)
    X = np.einsum("cd,ndt->nct", A_mix, X * scales[None, :, None])
    X = X - X.mean(axis=1, keepdims=True)                      # CAR: 1^T X = 0

    W, mu = ea_whitener(X, reg=0.0)
    Xw = apply_ea(X, W, mu)
    # 1. CAR preserved
    assert np.allclose(Xw.mean(axis=1), 0.0, atol=1e-4)
    # 2. Active 20-D CAR subspace eigenvalues == 1.0, 1 null mode ~ 0.0
    Xc = Xw.astype(np.float64) - Xw.mean(axis=(0, 2), keepdims=True)
    cov = np.einsum("nct,ndt->cd", Xc, Xc) / (Xc.shape[0] * Xc.shape[2])
    evals = np.sort(np.linalg.eigvalsh(cov))
    assert abs(evals[0]) < 1e-5
    assert np.allclose(evals[1:], 1.0, atol=1e-3)

    # 3. SymEA commutes identically with hemispheric mirror M: W_sym(M X) == M(W_sym X)
    m = mirror_index(CH21)
    Ws, mus = sym_ea_whitener(X, CH21, reg=0.01)
    lhs = apply_ea(X[:, m], Ws, mus)
    rhs = apply_ea(X, Ws, mus)[:, m]
    assert np.allclose(lhs, rhs, atol=1e-5)

    # 4. sym_channel_stats gives identical std for homologous mirror pairs
    mu_s, sd_s = sym_channel_stats(X, CH21)
    assert np.allclose(sd_s, sd_s[m], atol=1e-6) and np.allclose(mu_s, mu_s[m], atol=1e-6)


def test_fpd_clean_red_and_fpd_cvcd_run_cleanly():
    import tempfile
    from aved.data import Fold
    from aved.train_red import train_red, train_red_cvcd
    rng = np.random.default_rng(7)
    n = 6 * 36
    sess = np.repeat(SESSIONS, 36)
    y = np.tile(np.repeat([0, 1], 18), 6).astype(np.int64)
    group = 100000 + sess * 1000 + np.tile(np.repeat(np.arange(6), 6), 6)
    ds = Dataset(rng.standard_normal((n, 21, 58)).astype(np.float32), y, np.ones(n, int), sess, np.arange(n),
                 y, y, CH21, 200.0, np.zeros(58), group)
    fold = Fold("within", "sub01_test1", (1,), 1, (1,), 2, (1,), (3, 4, 5, 6))
    cfg = {
        "model": {"F1": 8, "D": 2, "pool2": 2},
        "training": {"dropout": 0.5, "batch_size": 32, "lr": 1e-3, "max_epochs": 2, "patience": 5},
        "teacher": {"k_set": [1], "draws_per_epoch": 2, "val_k": 1, "max_epochs": 2, "patience": 5},
        "loss": {"lambda_n2n": 1.0, "beta_lateral": 1.0, "lambda_critic": 0.5, "lambda_kd": 1.0, "tau": 2.0},
    }
    with tempfile.TemporaryDirectory() as d:
        t_path = Path(d) / "t.pt"
        for var in (
            {"n2n": False, "critic": False, "kd_naive": False, "fpd": True, "target": "group_loo"},
            {"n2n": True, "critic": True, "kd_naive": False, "clean_red": True, "target": "group_loo"},
        ):
            out = train_red(fold, ds, cfg, var, torch.device("cpu"), 0, t_path, log=lambda *a: None)
            assert out["score"].shape == (36,)
        var_cv = {"n2n": False, "critic": False, "kd_naive": False, "fpd": True, "cvcd": True, "target": "group_loo"}
        out_cv = train_red_cvcd(fold, ds, cfg, var_cv, torch.device("cpu"), 0, t_path, log=lambda *a: None)
        assert out_cv["score"].shape == (36,) and "ens_test_acc" in out_cv["info"]


def test_ch2_calibrated_consistency_and_milrmoe():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_ch2_verify import MILRMoE, calibrated_consistency
    groups = np.repeat(np.arange(10), 6)
    sessions = np.ones(60, dtype=int)
    lab = np.repeat([0, 1] * 5, 6)
    # Shifted probabilities [0.60, 0.90]: old (prob > 0.5) gives 0.50, calibrated_consistency must give 1.0!
    shifted = np.where(lab == 1, 0.90, 0.60)
    cons_cal, score_cal = calibrated_consistency(shifted, groups, sessions)
    assert cons_cal == 1.0 and score_cal > 0.95
    model = MILRMoE(CH21, 58, 200.0, pool2=2).eval()
    x = torch.randn(6, 21, 58)
    lo, g, _ = model(x)
    assert lo.shape == (6, 2) and g.shape == (6, 6)


def test_batched_eegnet_matches_independent_experts_and_external_baselines_run():
    from aved.models.baselines_ext import BatchedEEGNet, EEGConformer, ShallowConvNet, XdawnTSLR
    torch.manual_seed(0)
    M = 3
    nets = [EEGNet(21, 58, pool2=2, dropout=0.0) for _ in range(M)]
    bnet = BatchedEEGNet(M, 21, 58, pool2=2, dropout=0.0)
    bnet.load_from_experts(nets)

    # Distinct batches per expert: zero cross-talk in train() AND eval()
    x = torch.randn(8, M, 21, 58)
    for train_mode in (True, False):
        bnet.train(train_mode)
        for n in nets:
            n.train(train_mode)
        out_b = bnet(x)
        out_s = torch.stack([nets[m](x[:, m]) for m in range(M)], dim=0)
        assert torch.allclose(out_b, out_s, atol=1e-5)

    # Extracted experts reproduce exact predictions
    bnet.apply_max_norm()
    for m in range(M):
        ext = bnet.extract_expert(m)
        bnet.eval()
        assert torch.allclose(ext(x[:, m]), bnet(x)[m], atol=1e-5)

    # ShallowConvNet, EEGConformer, and XdawnTSLR shapes & clean taps
    xs = torch.randn(6, 21, 58)
    scn = ShallowConvNet(21, 58)
    assert scn(xs).shape == (6, 2)
    scn.apply_max_norm()

    conf = EEGConformer(21, 58)
    _, h1_c, f2_c, feat = conf.encode_with_clean(xs)
    h1_det, f2_det, lo_det = conf.encode_deterministic(xs)
    assert conf(xs).shape == (6, 2) and lo_det.shape == (6, 2)
    assert h1_c.shape == h1_det.shape and f2_c.shape == f2_det.shape
    conf.apply_max_norm()

    rng = np.random.default_rng(1)
    X_np = rng.standard_normal((48, 21, 58)).astype(np.float32)
    y_np = np.tile([0, 1], 24)
    xd = XdawnTSLR(nfilter=2, c_grid=(0.1, 1.0)).fit_with_val(X_np[:32], y_np[:32], X_np[32:], y_np[32:])
    p1 = xd.predict_proba1(X_np[32:])
    assert p1.shape == (16,) and np.all((p1 >= 0.0) & (p1 <= 1.0))


def test_defense_bimodal_threshold_and_multiple_testing():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_defense_diagnostics import bh_fdr, holm_bonferroni
    from run_defense_patches import _bimodal_threshold, prior_free_group_score

    # 70:30 class-imbalanced bimodal mixture with +1.5 baseline domain shift
    rng = np.random.default_rng(7)
    z0 = rng.normal(-1.0 + 1.5, 0.25, size=30)
    z1 = rng.normal(+1.0 + 1.5, 0.25, size=70)
    z = torch.as_tensor(np.concatenate([z0, z1]), dtype=torch.float32)
    t_val = float(_bimodal_threshold(z).item())
    # Must recover the true shift +1.5 (unlike median which shifts up into the 70% majority mode!)
    assert abs(t_val - 1.5) < 0.15
    assert float(z.median().item()) > 2.0

    # Prior-free routing score must reward consistent group predictions even under 70:30 imbalance & shift
    g = np.repeat(np.arange(10), 6)
    s = np.ones(60, dtype=int)
    lab_g = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])  # 70:30 imbalanced
    p_shift = np.where(np.repeat(lab_g, 6) == 1, 0.92, 0.62)  # shifted > 0.5 for BOTH classes!
    assert prior_free_group_score(p_shift, g, s) > 0.95

    # Holm-Bonferroni & BH-FDR monotonicity and exact analytical values
    ps = [0.001, 0.04, 0.03, 0.20]
    hp = holm_bonferroni(ps)
    fq = bh_fdr(ps)
    assert abs(hp[0] - 0.004) < 1e-12 and abs(hp[2] - 0.09) < 1e-12 and abs(hp[1] - 0.09) < 1e-12
    assert abs(fq[0] - 0.004) < 1e-12 and all(fq[i] <= hp[i] + 1e-12 for i in range(4))




