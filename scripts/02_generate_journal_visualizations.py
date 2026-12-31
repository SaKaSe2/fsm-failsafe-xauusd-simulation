# Generate 300 DPI figures (Fig. 2 and Fig. 4-8) from simulation outputs

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#e0e0e0'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7

COLOR_S1 = '#d32f2f'
COLOR_S2 = '#f57c00'
COLOR_S3 = '#7b1fa2'
COLOR_S4 = '#1976d2'
SCENARIO_COLORS = [COLOR_S1, COLOR_S2, COLOR_S3, COLOR_S4]
SCENARIO_LABELS = ['S1\n(Baseline)', 'S2\n(Throttling)', 'S3\n(Circuit\nBreaker)', 'S4\n(Proposed)']


def resolve_dirs():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(repo_root, "results")

    summary_path = os.path.join(results_dir, "table_4_factorial_results.csv")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            "results/table_4_factorial_results.csv not found. Run scripts/01_run_risk_mitigation_experiment.py first."
        )

    traj_path = os.path.join(results_dir, "equity_trajectories_S1_to_S4.csv")
    if not os.path.exists(traj_path):
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

    figures_dir = os.path.join(repo_root, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    return summary_path, traj_path, figures_dir


def generate_fig2_throttling_function(vis_dir):
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=300)

    dd_range = np.linspace(0, 18, 900)
    multiplier = np.where(
        dd_range <= 5.0, 1.0,
        np.where(dd_range <= 10.0, 0.50,
                 np.where(dd_range < 15.0, 0.25, 0.0))
    )

    ax.step(dd_range, multiplier, where='post', color='#0d47a1', lw=2.4,
            label='Risk Multiplier ($Risk_{adj} / Risk_{base}$)')

    ax.axvspan(0, 5, color='#e8f5e9', alpha=0.6, label=r'Normal Zone ($d(t) \leq 5\%$)')
    ax.axvspan(5, 10, color='#fff9c4', alpha=0.6, label=r'Tier 1 Throttling ($5\% < d(t) \leq 10\%$)')
    ax.axvspan(10, 15, color='#ffe0b2', alpha=0.6, label=r'Tier 2 Throttling ($10\% < d(t) < 15\%$)')
    ax.axvspan(15, 18, color='#ffcdd2', alpha=0.7, label=r'Hard Halt ($d(t) \geq 15\%$, Risk = 0)')

    ax.axvline(5.0, color='#2e7d32', linestyle='--', lw=1.2)
    ax.axvline(10.0, color='#ef6c00', linestyle='--', lw=1.2)
    ax.axvline(15.0, color='#c62828', linestyle='-', lw=1.8)

    ax.text(2.5, 0.88, '100% Risk\n(Normal Lot)', ha='center', fontsize=8.5, fontweight='bold', color='#1b5e20')
    ax.text(7.5, 0.56, '50% Cut\n(Half Risk)', ha='center', fontsize=8.5, fontweight='bold', color='#e65100')
    ax.text(12.5, 0.31, '75% Cut\n(Quarter Risk)', ha='center', fontsize=8.5, fontweight='bold', color='#b71c1c')
    ax.text(16.5, 0.45, 'Emergency\nHard Halt\n(0% Risk)', ha='center', va='center', fontsize=8.0, fontweight='bold', color='#b71c1c')

    ax.set_xlabel('Current Drawdown Percentage $d(t)$ (%)', fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Position Sizing Risk Multiplier', fontsize=9.5, fontweight='bold')
    ax.set_xlim(0, 18)
    ax.set_ylim(-0.03, 1.15)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 18])
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=7.0, framealpha=0.9)

    out_path = os.path.join(vis_dir, "Fig2_Throttling_Step_Function.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def generate_fig4_winrate_profitfactor(df_s, vis_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=300)

    wr_min = max(0, np.floor(df_s['Win_Rate_Pct'].min() - 6))
    wr_max = min(100, np.ceil(df_s['Win_Rate_Pct'].max() + 6))

    rects1 = ax1.bar(SCENARIO_LABELS, df_s['Win_Rate_Pct'], color=SCENARIO_COLORS, width=0.52, edgecolor='#333333', lw=0.8)
    ax1.set_ylabel('Win Rate (%)', fontsize=9.5, fontweight='bold')
    ax1.set_ylim(wr_min, wr_max)
    ax1.tick_params(axis='x', labelsize=8.5)
    ax1.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax1.axhline(50.0, color='gray', linestyle=':', lw=1.0, label='50% Threshold')
    ax1.legend(loc='upper left', fontsize=8.0)

    for r in rects1:
        h = r.get_height()
        ax1.annotate(f'{h:.2f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    pf_min = max(0.0, np.floor((df_s['Profit_Factor'].min() - 0.15) * 10) / 10)
    pf_max = max(1.18, np.ceil((df_s['Profit_Factor'].max() + 0.18) * 10) / 10)
    rects2 = ax2.bar(SCENARIO_LABELS, df_s['Profit_Factor'], color=SCENARIO_COLORS, width=0.52, edgecolor='#333333', lw=0.8)
    ax2.set_ylabel('Profit Factor (PF)', fontsize=9.5, fontweight='bold')
    ax2.set_ylim(pf_min, pf_max)
    ax2.tick_params(axis='x', labelsize=8.5)
    ax2.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax2.axhline(1.0, color='#b71c1c', linestyle='--', lw=1.2, label='1.0 Breakeven Benchmark')
    ax2.legend(loc='upper right', fontsize=8.0)

    for r in rects2:
        h = r.get_height()
        ax2.annotate(f'{h:.2f}', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    out_path = os.path.join(vis_dir, "Fig4_Factorial_WinRate_ProfitFactor.png")
    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def generate_fig5_equity_trajectory(df_t, df_s, vis_dir):
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)

    n_total = len(df_t)
    trades = np.arange(n_total)

    s1_row = df_s[df_s['Scenario'].str.contains('S1')].iloc[0]
    s2_row = df_s[df_s['Scenario'].str.contains('S2')].iloc[0]
    s3_row = df_s[df_s['Scenario'].str.contains('S3')].iloc[0]
    s4_row = df_s[df_s['Scenario'].str.contains('S4')].iloc[0]

    s3_halt_idx = int(s3_row['Halt_Signal_Index']) if 'Halt_Signal_Index' in s3_row else -1
    s4_halt_idx = int(s4_row['Halt_Signal_Index']) if 'Halt_Signal_Index' in s4_row else -1

    s1_lbl = (f"S1: Baseline (Stop-Out at 80% DD, {int(s1_row['Executed_Trades']):,} Trades)"
              if float(s1_row['Survival_Rate_Pct']) == 0.0
              else 'S1: Baseline (Static 1% Risk, No Protection)')
    s2_lbl = f"S2: Drawdown Throttling Only ({int(s2_row['Executed_Trades']):,} Trades)"
    s3_lbl = (f"S3: Circuit Breaker Only (Halted at Signal #{s3_halt_idx:,}, "
              f"{int(s3_row['Executed_Trades']):,} Trades)"
              if s3_halt_idx >= 0 else "S3: Circuit Breaker Only")
    s4_lbl = (f"S4: Proposed Framework (Halted at Signal #{s4_halt_idx:,}, "
              f"{int(s4_row['Executed_Trades']):,} Trades)"
              if s4_halt_idx >= 0 else "S4: Proposed Integrated Framework (No Halt)")

    ax.plot(trades, df_t['S1_Equity'], label=s1_lbl, color=COLOR_S1, lw=1.4)
    ax.plot(trades, df_t['S2_Equity'], label=s2_lbl, color=COLOR_S2, lw=1.4)
    ax.plot(trades, df_t['S3_Equity'], label=s3_lbl, color=COLOR_S3, lw=1.5, linestyle='--')
    ax.plot(trades, df_t['S4_Equity'], label=s4_lbl, color=COLOR_S4, lw=1.9)

    if s3_halt_idx >= 0:
        ax.scatter([s3_halt_idx], [df_t['S3_Equity'].iloc[s3_halt_idx]], color=COLOR_S3, marker='x', s=65, zorder=6)
    if s4_halt_idx >= 0:
        ax.scatter([s4_halt_idx], [df_t['S4_Equity'].iloc[s4_halt_idx]], color=COLOR_S4, marker='x', s=70, zorder=6)

    eq_min = float(df_t[['S1_Equity', 'S2_Equity', 'S3_Equity', 'S4_Equity']].min().min())
    eq_max = float(df_t[['S1_Equity', 'S2_Equity', 'S3_Equity', 'S4_Equity']].max().max())
    use_log = (eq_max / max(eq_min, 1.0)) > 20.0

    ax.set_xlabel(f'Historical Sequential Signal Index ($N$ = {n_total:,})', fontsize=9.5, fontweight='bold')
    if use_log:
        ax.set_ylabel('Portfolio Equity (USD, Log Scale)', fontsize=9.5, fontweight='bold')
        ax.set_yscale('log')
        ax.set_ylim(eq_min * 0.7, eq_max * 4.0)
        legend_loc = 'upper left'
    else:
        ax.axhline(10000.0, color='#616161', linestyle=':', lw=1.0, label='Initial Capital ($10,000)')
        ax.axhline(2000.0, color='#b71c1c', linestyle=':', lw=1.0, label='80% Stop-Out Boundary ($2,000)')
        ax.set_ylabel('Portfolio Equity (USD)', fontsize=9.5, fontweight='bold')
        ax.set_ylim(1000.0, max(11200.0, eq_max * 1.12))
        legend_loc = 'center right'

    ax.set_xlim(0, n_total)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc=legend_loc, fontsize=7.5, framealpha=0.94, ncol=1, bbox_to_anchor=(0.99, 0.34) if not use_log else None)

    out_path = os.path.join(vis_dir, "Fig5_Equity_Trajectory_Comparison.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def generate_fig6_underwater_drawdown(df_t, df_s, vis_dir):
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    n_total = len(df_t)
    trades = np.arange(n_total)

    s1_row = df_s[df_s['Scenario'].str.contains('S1')].iloc[0]
    s2_row = df_s[df_s['Scenario'].str.contains('S2')].iloc[0]
    s3_row = df_s[df_s['Scenario'].str.contains('S3')].iloc[0]
    s4_row = df_s[df_s['Scenario'].str.contains('S4')].iloc[0]

    s3_halt_idx = int(s3_row['Halt_Signal_Index']) if 'Halt_Signal_Index' in s3_row else -1
    s4_halt_idx = int(s4_row['Halt_Signal_Index']) if 'Halt_Signal_Index' in s4_row else -1

    s3_lbl = (f"S3 Circuit Breaker (Halted #{s3_halt_idx:,}, MED: {s3_row['MED_Pct']:.2f}%)"
              if s3_halt_idx >= 0 else f"S3 Circuit Breaker (MED: {s3_row['MED_Pct']:.2f}%)")
    s4_lbl = (f"S4 Proposed Framework (Halted #{s4_halt_idx:,}, MED: {s4_row['MED_Pct']:.2f}%)"
              if s4_halt_idx >= 0 else f"S4 Proposed Framework (Peak MED: {s4_row['MED_Pct']:.2f}%)")

    ax.plot(trades, df_t['S1_Drawdown'], label=f"S1 Baseline (Stop-Out MED: {s1_row['MED_Pct']:.2f}%)", color=COLOR_S1, lw=1.1, alpha=0.85)
    ax.plot(trades, df_t['S2_Drawdown'], label=f"S2 Throttling (Peak MED: {s2_row['MED_Pct']:.2f}%)", color=COLOR_S2, lw=1.2, alpha=0.90)
    ax.plot(trades, df_t['S3_Drawdown'], label=s3_lbl, color=COLOR_S3, lw=1.3, linestyle='--')
    ax.plot(trades, df_t['S4_Drawdown'], label=s4_lbl, color=COLOR_S4, lw=1.6)

    if s3_halt_idx >= 0:
        ax.scatter([s3_halt_idx], [df_t['S3_Drawdown'].iloc[s3_halt_idx]], color=COLOR_S3, marker='x', s=55, zorder=6)
    if s4_halt_idx >= 0:
        ax.scatter([s4_halt_idx], [df_t['S4_Drawdown'].iloc[s4_halt_idx]], color=COLOR_S4, marker='x', s=65, zorder=6)

    ax.axhline(15.0, color='#b71c1c', linestyle='--', lw=1.2, label='15% Tier 3 Hard Halt Limit')
    ax.axhline(80.0, color='#424242', linestyle=':', lw=1.2, label='80% Stop-Out Ruin Limit')
    ax.set_xlabel(f'Historical Sequential Signal Index ($N$ = {n_total:,})', fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Drawdown (%)', fontsize=9.5, fontweight='bold')
    ax.set_xlim(0, n_total)
    y_max = max(105, np.ceil(df_s['MED_Pct'].max() + 24))
    ax.set_ylim(-2, y_max)
    ax.invert_yaxis()
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right', fontsize=7.4, framealpha=0.92, ncol=2)

    out_path = os.path.join(vis_dir, "Fig6_Underwater_Drawdown_Profile.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def generate_fig7_drawdown_dichotomy(df_s, vis_dir):
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=300)

    x = np.arange(len(SCENARIO_LABELS))
    width = 0.35

    rects1 = ax.bar(x - width/2, df_s['MED_Pct'], width, label='MED (Maximum Equity Drawdown %)', color='#e53935', edgecolor='#333333', lw=0.7)
    rects2 = ax.bar(x + width/2, df_s['MBD_Pct'], width, label='MBD (Maximum Balance Drawdown %)', color='#1e88e5', edgecolor='#333333', lw=0.7)

    ax.set_ylabel('Drawdown Percentage (%)', fontsize=9.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS, fontsize=8.5)
    ax.set_ylim(0, max(112, np.ceil(df_s['MED_Pct'].max() + 16)))
    ax.axhline(15.0, color='black', linestyle=':', lw=1.2, label='15% Safety Ceiling')
    ax.legend(loc='upper right', fontsize=8.0)
    ax.grid(True, linestyle=':', alpha=0.5, axis='y')

    for r in rects1:
        h = r.get_height()
        ax.annotate(f'{h:.2f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.8, fontweight='bold')
    for i, r in enumerate(rects2):
        h = r.get_height()
        ddr = df_s['DDR_Ratio'].iloc[i]
        ax.annotate(f'{h:.2f}%\n(DDR: {ddr:.2f})', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.3)

    out_path = os.path.join(vis_dir, "Fig7_Drawdown_Dichotomy_Comparison.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def generate_fig8_recovery_factor(df_s, vis_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=300)

    cap_pres = (df_s['Final_Balance_USD'] / 10000.0) * 100.0
    rects1 = ax1.bar(SCENARIO_LABELS, cap_pres, color=SCENARIO_COLORS, width=0.52, edgecolor='#333333', lw=0.8)
    ax1.set_ylabel('Capital Preserved (% of Initial Capital)', fontsize=9.5, fontweight='bold')
    ax1.set_ylim(0, max(108, np.ceil(cap_pres.max() * 1.15)))
    ax1.tick_params(axis='x', labelsize=8.5)
    ax1.axhline(85.0, color='#1b5e20', linestyle='--', lw=1.1, label='85% Target Floor (15% Max DD)')
    ax1.axhline(20.0, color='#b71c1c', linestyle=':', lw=1.1, label='20% Stop-Out Boundary')
    ax1.legend(loc='upper left', fontsize=7.6)
    ax1.grid(True, linestyle=':', alpha=0.6, axis='y')

    for r in rects1:
        h = r.get_height()
        ax1.annotate(f'{h:.2f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    rf_vals = df_s['Recovery_Factor']
    rects2 = ax2.bar(SCENARIO_LABELS, rf_vals, color=SCENARIO_COLORS, width=0.52, edgecolor='#333333', lw=0.8)
    ax2.set_ylabel('Recovery Factor (Net Profit / Absolute MED)', fontsize=9.5, fontweight='bold')
    ax2.axhline(0.0, color='#333333', lw=0.9)
    ax2.tick_params(axis='x', labelsize=8.5)
    ax2.grid(True, linestyle=':', alpha=0.6, axis='y')

    if rf_vals.min() < 0:
        ax2.set_ylim(min(-1.25, rf_vals.min() * 1.25), max(0.25, rf_vals.max() * 1.25))
    else:
        ax2.set_ylim(0, max(12.2, np.ceil(rf_vals.max() * 1.16)))

    for r in rects2:
        h = r.get_height()
        if h >= 0:
            ax2.annotate(f'{h:.2f}x', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        else:
            ax2.annotate(f'{h:.2f}x', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, -11),
                         textcoords="offset points", ha='center', va='top', fontsize=8.5, fontweight='bold')

    out_path = os.path.join(vis_dir, "Fig8_Recovery_Factor_Efficiency.png")
    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {os.path.basename(out_path)}")


def main():
    summary_path, traj_path, figures_dir = resolve_dirs()
    df_s = pd.read_csv(summary_path)
    df_t = pd.read_csv(traj_path)

    generate_fig2_throttling_function(figures_dir)
    generate_fig4_winrate_profitfactor(df_s, figures_dir)
    generate_fig5_equity_trajectory(df_t, df_s, figures_dir)
    generate_fig6_underwater_drawdown(df_t, df_s, figures_dir)
    generate_fig7_drawdown_dichotomy(df_s, figures_dir)
    generate_fig8_recovery_factor(df_s, figures_dir)

    print(f"Figures saved to {figures_dir}")


if __name__ == '__main__':
    main()
