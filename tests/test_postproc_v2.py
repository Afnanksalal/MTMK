"""TDD unit tests for gap-aware sequence HMM post-processing and strictly positive DeferralV2."""

from __future__ import annotations

import numpy as np

from mtmk import metrics
from mtmk import postproc_v2 as ppv2


def test_regression_deferral_v2_stays_positive_and_monotone_in_obs_frac():
    # High uncertainty: logstd = +2.0 (logvar = +4.0, std = exp(2) = 7.39 > 1.0)
    # In naive (-logstd) * obs_frac^lam, lower obs_frac would invert order upward toward 0!
    defer = ppv2.DeferralV2(kind="reg", lambda_cov=0.30, target_slots=(0, 1))
    lstd = np.full((3, 4), 2.0, dtype=np.float32)
    obs = np.array([1.0, 0.5, 0.1], dtype=np.float32)

    s = defer.score(lstd, obs)
    assert (s > 0.0).all()
    assert s[0] > s[1] > s[2]

    # Lower uncertainty (smaller logstd) strictly increases confidence score at equal coverage
    lstd_sharp = np.full((3, 4), -0.5, dtype=np.float32)
    s_sharp = defer.score(lstd_sharp, obs)
    assert (s_sharp > s).all()


def test_seq_postprocessor_improves_noisy_markov_sequence_and_preserves_shuffled_order():
    rng = np.random.RandomState(42)
    K = 4
    # Persistent sleep-like Markov chain (90% self-transition)
    A_true = np.full((K, K), 0.10 / (K - 1))
    np.fill_diagonal(A_true, 0.90)

    def sim_records(n_rec: int, T: int, prefix: str):
        recs, starts, ys, probs = [], [], [], []
        for r in range(n_rec):
            s = rng.randint(0, K)
            for t in range(T):
                if t > 0:
                    s = rng.choice(K, p=A_true[s])
                # Introduce a 3-step timestamp gap in the middle of each record
                ts = float(t * 300 if t < T // 2 else (t + 2) * 300)
                logits = rng.randn(K) * 1.15
                logits[s] += 1.35
                e = np.exp(logits - logits.max())
                p = e / e.sum()
                recs.append(f"{prefix}_{r}")
                starts.append(ts)
                ys.append(s)
                probs.append(p)
        return (
            np.array(recs, dtype=object),
            np.array(starts, dtype=np.float64),
            np.array(ys, dtype=np.int64),
            np.stack(probs).astype(np.float32),
        )

    tr_r, tr_s, tr_y, _ = sim_records(25, 40, "tr")
    va_r, va_s, va_y, va_p = sim_records(10, 40, "va")
    te_r, te_s, te_y, te_p = sim_records(15, 40, "te")

    defer = ppv2.fit_deferral_v2("cls", va_p, None, np.ones(len(va_y), np.float32), va_y, np.zeros(0, int))
    hmm = ppv2.SeqPostProcessor.fit(
        tr_r, tr_s, tr_y, K, 300.0, va_r, va_s, va_p, np.ones(len(va_y), np.float32), va_y, defer
    )

    # Shuffle test array rows across records and timestamps to verify exact index restoration
    perm = rng.permutation(len(te_y))
    inv = np.argsort(perm)

    p_causal_shuf = hmm.filter_causal(te_r[perm], te_s[perm], te_p[perm])
    p_fb_shuf = hmm.smooth_fb(te_r[perm], te_s[perm], te_p[perm])

    p_causal = hmm.filter_causal(te_r, te_s, te_p)
    p_fb = hmm.smooth_fb(te_r, te_s, te_p)

    assert np.allclose(p_causal_shuf[inv], p_causal, atol=1e-6)
    assert np.allclose(p_fb_shuf[inv], p_fb, atol=1e-6)
    assert np.allclose(p_causal.sum(1), 1.0, atol=1e-5)
    assert np.allclose(p_fb.sum(1), 1.0, atol=1e-5)

    acc_raw = float((te_p.argmax(1) == te_y).mean())
    acc_causal = float((p_causal.argmax(1) == te_y).mean())
    acc_fb = float((p_fb.argmax(1) == te_y).mean())
    assert acc_causal > acc_raw + 0.03
    assert acc_fb >= acc_causal

    obs_te = np.ones(len(te_y), np.float32)
    aurc_raw = metrics.aurc(defer.score(te_p, obs_te), (te_p.argmax(1) != te_y).astype(float))
    aurc_fb = metrics.aurc(defer.score(p_fb, obs_te), (p_fb.argmax(1) != te_y).astype(float))
    assert aurc_fb < aurc_raw


def test_seq_postprocessor_handles_single_window_records():
    hmm = ppv2.SeqPostProcessor(
        transition=np.eye(3, dtype=np.float64),
        prior=np.full(3, 1.0 / 3.0, dtype=np.float64),
        step_dt=300.0,
        gamma=1.0,
        beta=0.5,
    )
    recs = np.array(["a", "b"], dtype=object)
    starts = np.array([0.0, 100.0], dtype=np.float64)
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], dtype=np.float32)
    c_out = hmm.filter_causal(recs, starts, probs)
    fb_out = hmm.smooth_fb(recs, starts, probs)
    assert c_out.shape == (2, 3) and fb_out.shape == (2, 3)
    assert np.allclose(c_out.sum(1), 1.0) and np.allclose(fb_out.sum(1), 1.0)
