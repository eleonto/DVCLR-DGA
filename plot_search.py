"""从 run_dvclr_search.py 保存的 results.json 直接绘图（不重新训练）。"""

import argparse
import json
from pathlib import Path

import numpy as np

import run_dga as dga
from run_dvclr_search import DATASETS, METHODS, SPEC, best, plot_tau_grid
from paper_plots import configure_font, plt

configure_font()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results.json'))
    parser.add_argument('--output', type=Path, default=Path('results/figures'))
    args = parser.parse_args()
    rows = json.loads(args.input.read_text(encoding='utf-8-sig'))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # 图例顺序（按参考图：PLKNN → PRODEN → VALEN → CAVL → PiCO → POP → CroSEL → CEL → ViPLL）
    legend_order = ['PLKNN-DVCLR', 'PRODEN-DVCLR', 'VALEN-DVCLR', 'CAVL-DVCLR',
                    'PiCO-DVCLR', 'POP-DVCLR', 'CroSEL-DVCLR', 'CEL-DVCLR', 'ViPLL-DVCLR']

    # 1) k 折线图（九方法，左右两个子图对应两个数据集，标出各方法最优点）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for dataset, ax in zip(DATASETS, axes):
        all_y = [r['macro_f1'] for r in rows if r['parameter'] == 'k' and r['dataset'] == dataset]
        y_lo, y_hi = min(all_y), max(all_y)
        for method, name in METHODS.items():
            series = sorted((r for r in rows if r['parameter'] == 'k' and r['dataset'] == dataset
                              and r['method'] == method), key=lambda r: r['value'])
            if not series:
                continue
            line, = ax.plot([r['value'] for r in series], [r['macro_f1'] for r in series],
                            label=name, marker='o', ms=3, lw=1.2)
            point = best(series)
            x, y = point['value'], point['macro_f1']
            ax.scatter(x, y, color=line.get_color(), marker='*', s=110, zorder=3)
            above = y < (y_lo + y_hi) / 2
            ax.annotate(f'{x}', (x, y), xytext=(0, 9 if above else -13),
                        textcoords='offset points', ha='center', fontsize=7,
                        color=line.get_color(), fontweight='bold')
        ax.set(xlabel='Number of neighbors k', ylabel='Macro-F1 (%)', title=dataset)
        ax.set_xlim(0.5, 30.5)
        ax.set_ylim(y_lo - (y_hi - y_lo) * .22, y_hi + (y_hi - y_lo) * .30)
        ax.grid(alpha=.3)
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(l) for l in legend_order if l in labels]
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  ncol=3, fontsize=8, loc='best')
    fig.savefig(out / 'k_nine_methods.png', dpi=300)
    plt.close(fig)

    # 2) F 折线图（九个方法，左右两个子图对应两个数据集，标出各方法最优点）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for dataset, ax in zip(DATASETS, axes):
        all_y = [r['macro_f1'] for r in rows if r['parameter'] == 'F' and r['dataset'] == dataset]
        y_lo, y_hi = min(all_y), max(all_y)
        for method, name in METHODS.items():
            series = sorted((r for r in rows if r['parameter'] == 'F' and r['dataset'] == dataset
                              and r['method'] == method), key=lambda r: r['value'])
            line, = ax.plot([r['value'] for r in series], [r['macro_f1'] for r in series],
                            label=name, marker='o', ms=3, lw=1.2)
            point = best(series)
            x, y = point['value'], point['macro_f1']
            ax.scatter(x, y, color=line.get_color(), marker='*', s=110, zorder=3)
            above = y < (y_lo + y_hi) / 2
            ax.annotate(f'{x}', (x, y), xytext=(0, 9 if above else -13),
                        textcoords='offset points', ha='center', fontsize=7,
                        color=line.get_color(), fontweight='bold')
        ax.set(xlabel='Number of internal folds F', ylabel='Macro-F1 (%)', title=dataset)
        ax.set_xlim(0.5, 30.5)
        ax.set_ylim(y_lo - (y_hi - y_lo) * .22, y_hi + (y_hi - y_lo) * .30)
        ax.grid(alpha=.3)
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(l) for l in legend_order if l in labels]
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  ncol=3, fontsize=8, loc='best')
    fig.savefig(out / 'F_nine_methods.png', dpi=300)
    plt.close(fig)

    # 3) tau_anchor 10×10 混淆矩阵拼图（九个方法各一张，DGA-U）
    for dataset in SPEC['tau_anchor']['datasets']:
        for method in SPEC['tau_anchor']['methods']:
            plot_tau_grid(rows, dataset, method,
                          out / f"tau_anchor_{dataset}_{METHODS[method]}.png")

    print(f'图已保存至 {out}')


if __name__ == '__main__':
    main()
