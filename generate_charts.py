#!/usr/bin/env python3
"""
Generate pure black-and-white publication charts from results.json.
Works identically on Windows and Linux via pathlib.Path(__file__).
Strips Matplotlib Software PNG tags for clean figure exports.

Author / Maintainer:
  M7md3b & University AI Course Project Team (see REFERENCES.md).

Credits:
  - Matplotlib Development Team (founded by John D. Hunter)
  - NumPy Developers & Pillow (PIL) Contributors
  - Empirical study design grounded in DeNero & Klein (2010), Knuth & Moore
    (1975), Sturtevant (2008), Rohlfshagen et al. (2018), and Russell & Norvig (2020).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / 'charts'
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Liberation Serif', 'DejaVu Serif', 'Times New Roman']
plt.rcParams['axes.edgecolor'] = '#000000'
plt.rcParams['axes.linewidth'] = 0.8

with (BASE_DIR / 'results.json').open(encoding='utf-8') as f:
    data = json.load(f)


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#000000', labelsize=8.5)
    ax.yaxis.grid(True, linestyle=':', linewidth=0.6, color='#bbbbbb')
    ax.set_axisbelow(True)


def make_fig2():
    exp1 = data['exp1_fixed_depth']
    d4_sc = data['exp1_smallClassic_depth4']
    mini = [r for r in exp1 if r['maze'] == 'miniClassic']
    small = [r for r in exp1 if r['maze'] == 'smallClassic']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3), dpi=300)
    fig.patch.set_facecolor('white')

    depths_m = [f"Depth {r['depth']}" for r in mini]
    x = np.arange(len(depths_m))
    w = 0.26
    mm_m = [r['minimax_avg_nodes'] for r in mini]
    ab_m = [r['ab_default_avg_nodes'] for r in mini]
    ao_m = [r['ab_ordered_avg_nodes'] for r in mini]

    b1 = ax1.bar(x - w, mm_m, w, label='Standard Minimax', color='#222222', edgecolor='#000000', lw=0.8)
    b2 = ax1.bar(x,     ab_m, w, label='Alpha-Beta (Default)', color='#cccccc', edgecolor='#000000', lw=0.8, hatch='///')
    b3 = ax1.bar(x + w, ao_m, w, label='Alpha-Beta (Ordered)', color='#ffffff', edgecolor='#000000', lw=0.8, hatch='...')

    ax1.set_yscale('log')
    ax1.set_title('miniClassic (1 Ghost)', fontsize=9.5, fontweight='bold', color='#000000', pad=8)
    ax1.set_ylabel('Avg. Nodes Expanded (log scale)', fontsize=8.5, color='#000000')
    ax1.set_xticks(x)
    ax1.set_xticklabels(depths_m)
    ax1.set_ylim(10, max(mm_m) * 4.5)
    style_ax(ax1)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.15, f'{int(round(h))}',
                     ha='center', va='bottom', fontsize=7.2, color='#000000')

    depths_s = ['Depth 2', 'Depth 3', 'Depth 4']
    x2 = np.arange(len(depths_s))
    mm_s = [small[0]['minimax_avg_nodes'], small[1]['minimax_avg_nodes'], d4_sc['minimax_nodes']]
    ab_s = [small[0]['ab_default_avg_nodes'], small[1]['ab_default_avg_nodes'], d4_sc['ab_default_nodes']]
    ao_s = [small[0]['ab_ordered_avg_nodes'], small[1]['ab_ordered_avg_nodes'], d4_sc['ab_ordered_nodes']]

    c1 = ax2.bar(x2 - w, mm_s, w, label='Standard Minimax', color='#222222', edgecolor='#000000', lw=0.8)
    c2 = ax2.bar(x2,     ab_s, w, label='Alpha-Beta (Default)', color='#cccccc', edgecolor='#000000', lw=0.8, hatch='///')
    c3 = ax2.bar(x2 + w, ao_s, w, label='Alpha-Beta (Ordered)', color='#ffffff', edgecolor='#000000', lw=0.8, hatch='...')

    ax2.set_yscale('log')
    ax2.set_title('smallClassic (2 Ghosts)', fontsize=9.5, fontweight='bold', color='#000000', pad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(depths_s)
    ax2.set_ylim(30, max(mm_s) * 4.5)
    style_ax(ax2)
    for bars in [c1, c2, c3]:
        for bar in bars:
            h = bar.get_height()
            lbl = f'{int(round(h)):,}' if h >= 1000 else f'{int(round(h))}'
            ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.15, lbl,
                     ha='center', va='bottom', fontsize=7.0, color='#000000')

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = CHARTS_DIR / 'fig2_nodes_by_depth.png'
    plt.savefig(out, dpi=300, facecolor='white', bbox_inches='tight', metadata={'Software': None})
    plt.close(fig)
    print(f'Saved {out}')


def make_fig3():
    exp2 = data['exp2_time_budget_100ms']
    mazes = ['smallClassic', 'mediumClassic']
    agents = [('minimax', 'Standard Minimax', '#222222', None),
              ('alphabeta', 'Alpha-Beta (Default)', '#cccccc', '///'),
              ('alphabeta_ordered', 'Alpha-Beta (Ordered)', '#ffffff', '...')]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3), dpi=300)
    fig.patch.set_facecolor('white')

    x = np.arange(len(mazes))
    w = 0.25

    for idx, (ak, lbl, col, hatch) in enumerate(agents):
        depths = [next(r['avg_depth'] for r in exp2 if r['maze'] == m and r['agent'] == ak) for m in mazes]
        scores = [next(r['avg_score'] for r in exp2 if r['maze'] == m and r['agent'] == ak) for m in mazes]
        offset = (idx - 1) * w

        b1 = ax1.bar(x + offset, depths, w, label=lbl, color=col, edgecolor='#000000', lw=0.8, hatch=hatch)
        for bar in b1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f'{h:.2f}',
                     ha='center', va='bottom', fontsize=7.6, color='#000000')

        b2 = ax2.bar(x + offset, scores, w, color=col, edgecolor='#000000', lw=0.8, hatch=hatch)
        for bar in b2:
            h = bar.get_height()
            va = 'bottom' if h >= 0 else 'top'
            dy = 15 if h >= 0 else -18
            ax2.text(bar.get_x() + bar.get_width() / 2, h + dy, f'{h:.0f}',
                     ha='center', va=va, fontsize=7.6, color='#000000')

    ax1.set_title('Average Completed Depth (100 ms Limit)', fontsize=9.2, fontweight='bold', color='#000000', pad=8)
    ax1.set_ylabel('Plies Completed per Move', fontsize=8.5, color='#000000')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['smallClassic (2 Ghosts)', 'mediumClassic (2 Ghosts)'])
    ax1.set_ylim(0, max(r['avg_depth'] for r in exp2) + 1.1)
    style_ax(ax1)

    ax2.set_title('Average Game Score (100 ms Limit)', fontsize=9.2, fontweight='bold', color='#000000', pad=8)
    ax2.set_ylabel('Average Final Score', fontsize=8.5, color='#000000')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['smallClassic (2 Ghosts)', 'mediumClassic (2 Ghosts)'])
    min_s = min(r['avg_score'] for r in exp2)
    max_s = max(r['avg_score'] for r in exp2)
    ax2.set_ylim(min(0, min_s - 120), max_s + 130)
    ax2.axhline(0, color='#000000', lw=0.7)
    style_ax(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = CHARTS_DIR / 'fig3_time_budget_100ms.png'
    plt.savefig(out, dpi=300, facecolor='white', bbox_inches='tight', metadata={'Software': None})
    plt.close(fig)
    print(f'Saved {out}')


def make_fig4():
    exp3 = data['exp3_ghost_policies']
    configs = [('minimax', 2, 'Minimax (d=2)', '#222222', None),
               ('alphabeta_ordered', 2, 'Alpha-Beta (d=2)', '#cccccc', '///'),
               ('alphabeta_ordered', 3, 'Alpha-Beta (d=3)', '#ffffff', '...')]
    policies = ['chasing', 'random']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=300)
    fig.patch.set_facecolor('white')

    x = np.arange(len(policies))
    w = 0.25

    for idx, (ak, d, lbl, col, hatch) in enumerate(configs):
        wins = [next(r['win_rate_pct'] for r in exp3 if r['ghost_policy'] == p and r['agent'] == ak and r['depth'] == d) for p in policies]
        scores = [next(r['avg_score'] for r in exp3 if r['ghost_policy'] == p and r['agent'] == ak and r['depth'] == d) for p in policies]
        offset = (idx - 1) * w

        b1 = ax1.bar(x + offset, wins, w, label=lbl, color=col, edgecolor='#000000', lw=0.8, hatch=hatch)
        for bar in b1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f'{h:.0f}%',
                     ha='center', va='bottom', fontsize=7.6, color='#000000')

        b2 = ax2.bar(x + offset, scores, w, color=col, edgecolor='#000000', lw=0.8, hatch=hatch)
        for bar in b2:
            h = bar.get_height()
            va = 'bottom' if h >= 0 else 'top'
            dy = 15 if h >= 0 else -18
            ax2.text(bar.get_x() + bar.get_width() / 2, h + dy, f'{h:.0f}',
                     ha='center', va=va, fontsize=7.6, color='#000000')

    ax1.set_title('Win Rate by Ghost Policy (smallClassic)', fontsize=9.2, fontweight='bold', color='#000000', pad=8)
    ax1.set_ylabel('Win Rate (%)', fontsize=8.5, color='#000000')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Chasing Ghosts', 'Random Ghosts'])
    ax1.set_ylim(0, 115)
    style_ax(ax1)

    ax2.set_title('Average Score by Ghost Policy (smallClassic)', fontsize=9.2, fontweight='bold', color='#000000', pad=8)
    ax2.set_ylabel('Average Score', fontsize=8.5, color='#000000')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Chasing Ghosts', 'Random Ghosts'])
    min_s = min(r['avg_score'] for r in exp3)
    max_s = max(r['avg_score'] for r in exp3)
    ax2.set_ylim(min(0, min_s - 120), max_s + 130)
    ax2.axhline(0, color='#000000', lw=0.7)
    style_ax(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = CHARTS_DIR / 'fig4_ghost_types.png'
    plt.savefig(out, dpi=300, facecolor='white', bbox_inches='tight', metadata={'Software': None})
    plt.close(fig)
    print(f'Saved {out}')


if __name__ == '__main__':
    make_fig2()
    make_fig3()
    make_fig4()
