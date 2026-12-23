import numpy as np
import pandas as pd

from mbt import dataset, international


def _rows(effect, members=30, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(members):
        base = rng.normal(0.5, 0.3)          # members differ a lot in their own level
        for intl in (0, 1):
            for _ in range(3):
                fwci = max(0.0, np.expm1(base + effect * intl + rng.normal(0, 0.05)))
                rows.append({"member": f"m{m}", "international": intl, "fwci": fwci,
                             "top10": bool(intl)})
    return pd.DataFrame(rows)


def test_within_member_recovers_a_planted_difference():
    r = international.within_member(_rows(0.3), n_boot=500)
    assert r["members"] == 30 and r["works"] == 180
    assert abs(r["fixed_effects_diff_log1p_fwci"] - 0.3) < 0.05
    low, high = r["fixed_effects_ci95"]
    assert low < 0.3 < high and low > 0
    assert r["members_international_higher_pct"] == 100.0 and r["wilcoxon_p"] < 0.001
    assert r["top10_share_pct_within"] == {"international": 100.0, "domestic": 0.0}


def test_within_member_null_and_eligibility():
    r = international.within_member(_rows(0.0), n_boot=500)
    low, high = r["fixed_effects_ci95"]
    assert low < 0 < high
    df = _rows(0.3, members=5)
    one_sided = df[~((df["member"] == "m0") & (df["international"] == 1))]
    r = international.within_member(one_sided, n_boot=100)
    assert r["members"] == 4 and r["members_with_any_both"] == 4
    assert international.within_member(df.iloc[:0], n_boot=10)["members"] == 0
    # Step 171: no domestic work has a top-10% flag: no within-member top-10% comparison (it raised a KeyError).
    no_dom = df.assign(top10=[t if i else None for t, i in zip(df["top10"], df["international"])])
    assert "top10_share_pct_within" not in international.within_member(no_dom, n_boot=10)


def test_within_member_is_seeded():
    df = _rows(0.2)
    assert international.within_member(df, n_boot=300) == international.within_member(df, n_boot=300)


def test_run_reports_within_member(synthetic, tmp_path):
    summary = international.run(dataset.load(*synthetic), tmp_path / "international")
    assert "within_member" in summary and summary["within_member"]["members"] == 0
