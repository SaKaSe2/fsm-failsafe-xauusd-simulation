# Multi-seed (K=30) and multi-period (M=8) stability tests with Wilcoxon analysis (Table 7)

import os
import time
import importlib.util
import numpy as np
import pandas as pd
from scipy import stats


SCENARIOS = [
    ("S1 (Baseline)", False, False),
    ("S2 (Throttling Only)", True, False),
    ("S3 (Circuit Breaker Only)", False, True),
    ("S4 (Proposed Framework)", True, True),
]


def load_experiment_module():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    exp_path = os.path.join(script_dir, "01_run_risk_mitigation_experiment.py")
    spec = importlib.util.spec_from_file_location("risk_mitigation_exp", exp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wilson_ci_95(successes: int, total: int) -> tuple:
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = float(stats.norm.ppf(0.975))
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half_width = (z * np.sqrt((p * (1.0 - p)) / total + (z ** 2) / (4.0 * (total ** 2)))) / denom
    low = max(0.0, (center - half_width) * 100.0)
    high = min(100.0, (center + half_width) * 100.0)
    return round(p * 100.0, 2), round(low, 2), round(high, 2)


def count_non_overlapping_opps(df_block: pd.DataFrame, hold_min: float = 25.0) -> int:
    timestamps = df_block["Timestamp"].tolist()
    busy_until = None
    delta = pd.Timedelta(minutes=hold_min)
    cnt = 0
    for t in timestamps:
        if busy_until is None or t >= busy_until:
            cnt += 1
            busy_until = t + delta
    return cnt


def run_multi_seed_full(exp, df: pd.DataFrame, seeds: list) -> tuple:
    # Full stream across K=30 Common Random Number seeds
    raw_rows = []
    n = len(df)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        entry_slips = rng.uniform(0.0, exp.ENTRY_SLIPPAGE_MAX, size=n)
        exit_slips = rng.uniform(0.0, exp.EXIT_SLIPPAGE_MAX, size=n)
        for sc_name, th, cb in SCENARIOS:
            m, _ = exp.simulate_scenario(df, entry_slips, exit_slips, th, cb, sc_name)
            cap_pres = round((m["Final_Balance_USD"] / exp.INITIAL_CAPITAL) * 100.0, 2)
            raw_rows.append({
                "Seed": seed,
                "Scenario": sc_name,
                "Executed_Trades": m["Executed_Trades"],
                "Win_Rate_Pct": m["Win_Rate_Pct"],
                "Final_Balance_USD": m["Final_Balance_USD"],
                "Capital_Preserved_Pct": cap_pres,
                "MBD_Pct": m["MBD_Pct"],
                "MED_Pct": m["MED_Pct"],
                "PF": m["Profit_Factor"],
                "RF": m["Recovery_Factor"],
                "Halt_Signal_Index": m["Halt_Signal_Index"],
                "Hard_Halt_Triggered": int(m["Halt_Signal_Index"] >= 0),
                "ASR_Pct": m["Survival_Rate_Pct"],
                "Survived": int(m["Survival_Rate_Pct"] >= 100.0),
            })

    raw_df = pd.DataFrame(raw_rows)
    summary_rows = []
    for sc_name, _, _ in SCENARIOS:
        sub = raw_df[raw_df["Scenario"] == sc_name]
        succ = int(sub["Survived"].sum())
        tot = len(sub)
        asr_pct, ci_low, ci_high = wilson_ci_95(succ, tot)
        summary_rows.append({
            "Scenario": sc_name,
            "K_Seeds": tot,
            "MED_Mean": round(float(sub["MED_Pct"].mean()), 2),
            "MED_Std": round(float(sub["MED_Pct"].std(ddof=1)), 2),
            "MED_Min": round(float(sub["MED_Pct"].min()), 2),
            "MED_Max": round(float(sub["MED_Pct"].max()), 2),
            "CapPres_Mean": round(float(sub["Capital_Preserved_Pct"].mean()), 2),
            "CapPres_Std": round(float(sub["Capital_Preserved_Pct"].std(ddof=1)), 2),
            "CapPres_Min": round(float(sub["Capital_Preserved_Pct"].min()), 2),
            "CapPres_Max": round(float(sub["Capital_Preserved_Pct"].max()), 2),
            "Exec_Mean": round(float(sub["Executed_Trades"].mean()), 2),
            "Exec_Std": round(float(sub["Executed_Trades"].std(ddof=1)), 2),
            "Exec_Min": int(sub["Executed_Trades"].min()),
            "Exec_Max": int(sub["Executed_Trades"].max()),
            "PF_Mean": round(float(sub["PF"].mean()), 2),
            "PF_Std": round(float(sub["PF"].std(ddof=1)), 2),
            "PF_Min": round(float(sub["PF"].min()), 2),
            "PF_Max": round(float(sub["PF"].max()), 2),
            "Hard_Halt_Seeds": int(sub["Hard_Halt_Triggered"].sum()),
            "ASR_Mean_Pct": asr_pct,
            "ASR_Wilson95_Low": ci_low,
            "ASR_Wilson95_High": ci_high,
        })

    return raw_df, pd.DataFrame(summary_rows)


def run_multi_period_blocks(exp, df: pd.DataFrame, m_blocks: int, seeds: list) -> tuple:
    # M=8 non-overlapping chronological blocks (seed=42 and 30 seeds/block)
    idx_splits = np.array_split(np.arange(len(df)), m_blocks)

    block_meta = []
    runs_seed42 = []
    runs_k30 = []

    for b_idx, idxs in enumerate(idx_splits, start=1):
        df_b = df.iloc[idxs].reset_index(drop=True)
        n_b = len(df_b)
        n_opps = count_non_overlapping_opps(df_b, exp.DEFAULT_HOLD_MINUTES)
        start_ts = df_b["Timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M")
        end_ts = df_b["Timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M")
        block_meta.append({
            "Block": b_idx,
            "Start_UTC": start_ts,
            "End_UTC": end_ts,
            "Signals": n_b,
            "Opportunities_25m": n_opps,
        })

        rng42 = np.random.default_rng(exp.DEFAULT_SEED)
        e42 = rng42.uniform(0.0, exp.ENTRY_SLIPPAGE_MAX, size=n_b)
        x42 = rng42.uniform(0.0, exp.EXIT_SLIPPAGE_MAX, size=n_b)
        for sc_name, th, cb in SCENARIOS:
            m, _ = exp.simulate_scenario(df_b, e42, x42, th, cb, sc_name)
            runs_seed42.append({
                "Block": b_idx,
                "Seed": exp.DEFAULT_SEED,
                "Scenario": sc_name,
                "Executed_Trades": m["Executed_Trades"],
                "Win_Rate_Pct": m["Win_Rate_Pct"],
                "Capital_Preserved_Pct": round((m["Final_Balance_USD"] / exp.INITIAL_CAPITAL) * 100.0, 2),
                "MBD_Pct": m["MBD_Pct"],
                "MED_Pct": m["MED_Pct"],
                "PF": m["Profit_Factor"],
                "RF": m["Recovery_Factor"],
                "Halt_Signal_Index": m["Halt_Signal_Index"],
                "Hard_Halt_Triggered": int(m["Halt_Signal_Index"] >= 0),
                "ASR_Pct": m["Survival_Rate_Pct"],
                "Survived": int(m["Survival_Rate_Pct"] >= 100.0),
            })

        for seed in seeds:
            rng = np.random.default_rng(seed)
            e_s = rng.uniform(0.0, exp.ENTRY_SLIPPAGE_MAX, size=n_b)
            x_s = rng.uniform(0.0, exp.EXIT_SLIPPAGE_MAX, size=n_b)
            for sc_name, th, cb in SCENARIOS:
                m, _ = exp.simulate_scenario(df_b, e_s, x_s, th, cb, sc_name)
                runs_k30.append({
                    "Block": b_idx,
                    "Seed": seed,
                    "Scenario": sc_name,
                    "Executed_Trades": m["Executed_Trades"],
                    "Win_Rate_Pct": m["Win_Rate_Pct"],
                    "Capital_Preserved_Pct": round((m["Final_Balance_USD"] / exp.INITIAL_CAPITAL) * 100.0, 2),
                    "MBD_Pct": m["MBD_Pct"],
                    "MED_Pct": m["MED_Pct"],
                    "PF": m["Profit_Factor"],
                    "RF": m["Recovery_Factor"],
                    "Halt_Signal_Index": m["Halt_Signal_Index"],
                    "Hard_Halt_Triggered": int(m["Halt_Signal_Index"] >= 0),
                    "ASR_Pct": m["Survival_Rate_Pct"],
                    "Survived": int(m["Survival_Rate_Pct"] >= 100.0),
                })

    df_meta = pd.DataFrame(block_meta)
    df_42 = pd.DataFrame(runs_seed42)
    df_30 = pd.DataFrame(runs_k30)

    block_means_30 = (
        df_30.groupby(["Block", "Scenario"], as_index=False)
        .agg(
            Exec_Mean=("Executed_Trades", "mean"),
            CapPres_Mean=("Capital_Preserved_Pct", "mean"),
            MED_Mean=("MED_Pct", "mean"),
            PF_Mean=("PF", "mean"),
            Hard_Halt_Rate=("Hard_Halt_Triggered", "mean"),
            ASR_Block_Pct=("ASR_Pct", "mean"),
            Survived_Runs=("Survived", "sum"),
        )
    )

    mp_summary_rows = []
    for sc_name, _, _ in SCENARIOS:
        sub_bm = block_means_30[block_means_30["Scenario"] == sc_name]
        sub_42 = df_42[df_42["Scenario"] == sc_name]
        sub_all = df_30[df_30["Scenario"] == sc_name]

        asr_8_pct, ci8_low, ci8_high = wilson_ci_95(int(sub_42["Survived"].sum()), len(sub_42))
        asr_240_pct, ci240_low, ci240_high = wilson_ci_95(int(sub_all["Survived"].sum()), len(sub_all))

        mp_summary_rows.append({
            "Scenario": sc_name,
            "Blocks_M": m_blocks,
            "Total_Runs": len(sub_all),
            "MED_Mean_8Blk": round(float(sub_bm["MED_Mean"].mean()), 2),
            "MED_Std_8Blk": round(float(sub_bm["MED_Mean"].std(ddof=1)), 2),
            "MED_Mean_Seed42": round(float(sub_42["MED_Pct"].mean()), 2),
            "MED_Std_Seed42": round(float(sub_42["MED_Pct"].std(ddof=1)), 2),
            "CapPres_Mean_8Blk": round(float(sub_bm["CapPres_Mean"].mean()), 2),
            "CapPres_Std_8Blk": round(float(sub_bm["CapPres_Mean"].std(ddof=1)), 2),
            "CapPres_Mean_Seed42": round(float(sub_42["Capital_Preserved_Pct"].mean()), 2),
            "Exec_Mean_8Blk": round(float(sub_bm["Exec_Mean"].mean()), 2),
            "Exec_Std_8Blk": round(float(sub_bm["Exec_Mean"].std(ddof=1)), 2),
            "PF_Mean_8Blk": round(float(sub_bm["PF_Mean"].mean()), 2),
            "PF_Std_8Blk": round(float(sub_bm["PF_Mean"].std(ddof=1)), 2),
            "Hard_Halt_Blocks_Seed42": int(sub_42["Hard_Halt_Triggered"].sum()),
            "Hard_Halt_Runs_240": int(sub_all["Hard_Halt_Triggered"].sum()),
            "ASR_Seed42_8Blk_Pct": asr_8_pct,
            "ASR_W95_8Blk_Low": ci8_low,
            "ASR_W95_8Blk_High": ci8_high,
            "ASR_240Runs_Pct": asr_240_pct,
            "ASR_W95_240_Low": ci240_low,
            "ASR_W95_240_High": ci240_high,
        })

    comparisons = [
        ("S4 vs S1", "S4 (Proposed Framework)", "S1 (Baseline)", "MED", "MED_Mean", "MED_Pct"),
        ("S4 vs S1", "S4 (Proposed Framework)", "S1 (Baseline)", "Capital Preserved (%)", "CapPres_Mean", "Capital_Preserved_Pct"),
        ("S4 vs S2", "S4 (Proposed Framework)", "S2 (Throttling Only)", "MED", "MED_Mean", "MED_Pct"),
        ("S4 vs S2", "S4 (Proposed Framework)", "S2 (Throttling Only)", "Capital Preserved (%)", "CapPres_Mean", "Capital_Preserved_Pct"),
        ("S4 vs S3", "S4 (Proposed Framework)", "S3 (Circuit Breaker Only)", "Executed Trades", "Exec_Mean", "Executed_Trades"),
        ("S4 vs S3", "S4 (Proposed Framework)", "S3 (Circuit Breaker Only)", "Capital Preserved (%)", "CapPres_Mean", "Capital_Preserved_Pct"),
        ("S4 vs S3", "S4 (Proposed Framework)", "S3 (Circuit Breaker Only)", "MED", "MED_Mean", "MED_Pct"),
    ]

    wilcoxon_rows = []
    for comp_lbl, sc_a, sc_b, metric_lbl, col_bm, col_42 in comparisons:
        a_bm = block_means_30[block_means_30["Scenario"] == sc_a].sort_values("Block")[col_bm].to_numpy()
        b_bm = block_means_30[block_means_30["Scenario"] == sc_b].sort_values("Block")[col_bm].to_numpy()
        diff_bm = a_bm - b_bm
        if np.all(diff_bm == 0):
            stat_bm, p_bm = np.nan, 1.0
        else:
            res_bm = stats.wilcoxon(a_bm, b_bm, alternative="two-sided", zero_method="wilcox")
            stat_bm, p_bm = float(res_bm.statistic), float(res_bm.pvalue)

        a_42 = df_42[df_42["Scenario"] == sc_a].sort_values("Block")[col_42].to_numpy()
        b_42 = df_42[df_42["Scenario"] == sc_b].sort_values("Block")[col_42].to_numpy()
        diff_42 = a_42 - b_42
        if np.all(diff_42 == 0):
            stat_42, p_42 = np.nan, 1.0
        else:
            res_42 = stats.wilcoxon(a_42, b_42, alternative="two-sided", zero_method="wilcox")
            stat_42, p_42 = float(res_42.statistic), float(res_42.pvalue)

        wilcoxon_rows.append({
            "Comparison": comp_lbl,
            "Metric": metric_lbl,
            "S4_BlockMean": round(float(a_bm.mean()), 2),
            "Other_BlockMean": round(float(b_bm.mean()), 2),
            "Median_Diff_8Blk": round(float(np.median(diff_bm)), 2),
            "Wilcoxon_W_8BlkMeans": stat_bm,
            "p_value_8BlkMeans": round(p_bm, 6),
            "Significant_p005": p_bm < 0.05,
            "Wilcoxon_W_Seed42": stat_42,
            "p_value_Seed42": round(p_42, 6),
        })

    return df_meta, df_42, block_means_30, pd.DataFrame(mp_summary_rows), pd.DataFrame(wilcoxon_rows)


def main():
    t0 = time.time()
    exp = load_experiment_module()
    cfg = exp.CONFIG
    stab_cfg = cfg["stability"]

    data_dir = exp.resolve_data_dir()
    results_dir = exp.resolve_results_dir()
    dataset_path = os.path.join(data_dir, cfg["dataset"]["filename"])
    df = exp.load_dataset(dataset_path)

    seeds = list(range(int(stab_cfg["seed_start"]), int(stab_cfg["seed_end"]) + 1))
    num_blocks = int(stab_cfg["num_blocks"])

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1200)

    print(f"\nMulti-seed test ({len(seeds)} seeds)...")
    _, ms_sum = run_multi_seed_full(exp, df, seeds)
    print(ms_sum.to_string(index=False))

    print(f"\nMulti-period test ({num_blocks} blocks, {len(seeds)} seeds/block)...")
    df_meta, df_42, bm_30, mp_sum, wx_df = run_multi_period_blocks(exp, df, num_blocks, seeds)
    print("\nBlock windows:")
    print(df_meta.to_string(index=False))

    print("\nMulti-period summary:")
    print(mp_sum.to_string(index=False))

    print("\nWilcoxon signed-rank tests (two-sided):")
    print(wx_df.to_string(index=False))

    merged_blk = bm_30.merge(
        df_42[["Block", "Scenario", "Executed_Trades", "Capital_Preserved_Pct", "MED_Pct", "Hard_Halt_Triggered", "ASR_Pct"]],
        on=["Block", "Scenario"],
    )

    ms_sum.to_csv(os.path.join(results_dir, "table_7a_multiseed_summary.csv"), index=False)
    mp_sum.to_csv(os.path.join(results_dir, "table_7b_multiperiod_summary.csv"), index=False)
    merged_blk.merge(df_meta, on="Block").to_csv(os.path.join(results_dir, "table_7c_multiperiod_block_details.csv"), index=False)
    wx_df.to_csv(os.path.join(results_dir, "table_7d_wilcoxon_tests.csv"), index=False)

    print(f"\nFinished in {time.time() - t0:.2f}s. Saved CSVs to {results_dir}")


if __name__ == "__main__":
    main()
