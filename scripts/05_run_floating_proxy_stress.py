# Intra-trade floating equity proxy stress test (Section 4.3)

import os
import importlib.util
import numpy as np
import pandas as pd


def load_experiment_module():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    exp_path = os.path.join(script_dir, "01_run_risk_mitigation_experiment.py")
    spec = importlib.util.spec_from_file_location("risk_mitigation_exp", exp_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_proxy_case(exp, df, entry_slips, exit_slips, sc_name, th, cb, mae_pct, overshoot_pct, label):
    m, _ = exp.simulate_scenario(
        df,
        entry_slips,
        exit_slips,
        enable_throttling=th,
        enable_circuit_breaker=cb,
        scenario_name=label,
        mae_win_pct=mae_pct,
        overshoot_loss_pct=overshoot_pct,
    )
    ddr_exact = round(m["MED_Pct"] / m["MBD_Pct"], 4) if m["MBD_Pct"] > 0 else 1.0
    return {
        "Scenario": sc_name,
        "Proxy_Case": label,
        "Win_MAE_Pct": int(round(mae_pct * 100)),
        "Loss_Overshoot_Pct": int(round(overshoot_pct * 100)),
        "Executed_Trades": m["Executed_Trades"],
        "Final_Balance_USD": m["Final_Balance_USD"],
        "MBD_Pct": m["MBD_Pct"],
        "MED_Pct": m["MED_Pct"],
        "MED_Absolute_USD": m["MED_Absolute_USD"],
        "DDR_Ratio": m["DDR_Ratio"],
        "DDR_Approx_4dp": ddr_exact,
        "Recovery_Factor": m["Recovery_Factor"],
        "Halt_Signal_Index": m["Halt_Signal_Index"],
        "ASR_Pct": m["Survival_Rate_Pct"],
    }


def main():
    exp = load_experiment_module()
    cfg = exp.CONFIG
    prox_cfg = cfg["floating_proxy"]

    data_dir = exp.resolve_data_dir()
    results_dir = exp.resolve_results_dir()
    dataset_path = os.path.join(data_dir, cfg["dataset"]["filename"])

    df = exp.load_dataset(dataset_path)
    rng = np.random.default_rng(exp.DEFAULT_SEED)
    entry_slips = rng.uniform(0.0, exp.ENTRY_SLIPPAGE_MAX, size=len(df))
    exit_slips = rng.uniform(0.0, exp.EXIT_SLIPPAGE_MAX, size=len(df))

    cases = prox_cfg["stress_cases"]
    s4_rows = [
        run_proxy_case(exp, df, entry_slips, exit_slips, "S4", True, True, c["win_mae_ratio"], c["loss_overshoot_ratio"], c["label"])
        for c in cases
    ]

    base_case = cases[1]
    extreme_case = cases[-1]
    all_sc_rows = []
    for sc_name, th, cb in [
        ("S1", False, False),
        ("S2", True, False),
        ("S3", False, True),
        ("S4", True, True),
    ]:
        all_sc_rows.append(run_proxy_case(exp, df, entry_slips, exit_slips, sc_name, th, cb, base_case["win_mae_ratio"], base_case["loss_overshoot_ratio"], base_case["label"]))
        all_sc_rows.append(run_proxy_case(exp, df, entry_slips, exit_slips, sc_name, th, cb, extreme_case["win_mae_ratio"], extreme_case["loss_overshoot_ratio"], extreme_case["label"]))

    df_s4 = pd.DataFrame(s4_rows)
    df_all = pd.DataFrame(all_sc_rows)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1200)
    print("\nS4 floating proxy stress check:")
    print(df_s4.to_string(index=False))

    print("\nAll scenarios (baseline vs extreme stress):")
    print(df_all.to_string(index=False))

    out_path = os.path.join(results_dir, "floating_proxy_stress_results.csv")
    df_all.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
