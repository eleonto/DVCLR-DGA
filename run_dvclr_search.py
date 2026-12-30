"""在 DGA-U 和 DGA-P 上逐一搜索 DVCLR 的 k、F 和伪锚点类别阈值。"""

import argparse
import hashlib
import json
from pathlib import Path

import run_dga as dga
import numpy as np
import torch
from tqdm import tqdm

from partial_label_learning.methods.dvclr_recovery import recover_candidates
from run_paper import DATASETS, ROOT, digest, train, write_csv, write_json

METHODS = dict(zip(
    ('vi-pll', 'cel-2025', 'crosel-2024', 'pop-2023', 'pico-2022', 'cavl-2021',
     'valen-2021', 'proden-2020', 'pl-knn-2005'),
    ('ViPLL-DVCLR', 'CEL-DVCLR', 'CroSEL-DVCLR', 'POP-DVCLR', 'PiCO-DVCLR',
     'CAVL-DVCLR', 'VALEN-DVCLR', 'PRODEN-DVCLR', 'PLKNN-DVCLR'),
))
SWEEPS = {'k': range(1, 31), 'F': range(1, 31), 'tau_anchor': [i / 100 for i in range(1, 101)]}
# 每个参数的实验范围：数据集 × 方法
SPEC = {
    'k': dict(datasets=('DGA-U', 'DGA-P'), methods=tuple(METHODS)),
    'F': dict(datasets=('DGA-U', 'DGA-P'), methods=tuple(METHODS)),
    'tau_anchor': dict(datasets=('DGA-U',), methods=tuple(METHODS)),
}
FIXED = dict(k=20, n_folds=5, tau_anchor=.7, alpha=.8,
             tau_support_rel=0., tau_margin_rel=0., tau_vol=.005, max_add=2)


def best(rows):
    return max(rows, key=lambda r: (r['macro_f1'], r['accuracy'], -r['value']))


def plot(out, rows):
    from paper_plots import configure_font, plt

    configure_font()
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)
    # k 折线图（九方法，左右两个子图对应两个数据集，标出各方法最优点）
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
        ax.legend(ncol=3, fontsize=8, loc='best')
    fig.savefig(folder / 'k_nine_methods.png', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for dataset, ax in zip(DATASETS, axes):
        for method, name in METHODS.items():
            series = [r for r in rows if r['parameter'] == 'F' and r['dataset'] == dataset and r['method'] == method]
            ax.plot([r['value'] for r in series], [r['macro_f1'] for r in series], label=name)
        ax.set(xlabel='Number of internal folds F', ylabel='Validation Macro-F1 (%)', title=dataset)
        ax.legend(ncol=3, fontsize=8)
    fig.savefig(folder / 'F_nine_methods.png', dpi=300)
    plt.close(fig)

    for dataset in SPEC['tau_anchor']['datasets']:
        for method in SPEC['tau_anchor']['methods']:
            plot_tau_grid(rows, dataset, method,
                          folder / f"tau_anchor_{dataset}_{METHODS[method]}.png")


def plot_tau_grid(rows, dataset, method, path):
    """10×10 热力图：横轴/纵轴为 tau_anchor 范围，格子里写 Macro-F1 精度。"""
    from paper_plots import configure_font, plt

    configure_font()
    series = [r for r in rows if r['parameter'] == 'tau_anchor' and r['dataset'] == dataset
              and r['method'] == method]
    # 100 个值按 10×10 排列
    values = [i / 100 for i in range(1, 101)]
    f1_map = {r['value']: r['accuracy'] for r in series}
    # 10×10 矩阵：行 = 大区间（0.01–0.10 到 0.91–1.00），列 = 小区间步长
    grid = np.zeros((10, 10))
    for idx, v in enumerate(values):
        row = idx // 10   # 0–9
        col = idx % 10    # 0–9
        grid[row, col] = f1_map.get(v, np.nan)

    v_lo = np.nanmin(grid)
    v_hi = np.nanmax(grid)
    best_val = values[int(np.nanargmax(grid))]
    best_f1 = v_hi

    fig, ax = plt.subplots(figsize=(10, 9), layout='constrained')
    im = ax.imshow(grid, cmap='GnBu', vmin=v_lo, vmax=v_hi, aspect='auto')
    # 每个格子写精度
    best_idx = int(np.nanargmax(grid))
    best_r, best_c = best_idx // 10, best_idx % 10
    for r in range(10):
        for c in range(10):
            v = grid[r, c]
            if np.isnan(v):
                continue
            color = 'white' if v > (v_lo + v_hi) / 2 else 'black'
            ax.text(c, r, f'{v:.2f}', ha='center', va='center',
                    fontsize=10, color=color, fontweight='bold' if (r, c) == (best_r, best_c) else 'normal')
    # 最优格子加黄色虚线框
    ax.add_patch(plt.Rectangle((best_c - .5, best_r - .5), 1, 1,
                               fill=False, edgecolor='yellow', linewidth=3,
                               linestyle='--', zorder=5))
    # 轴标签：10 个大区间
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    # 显示每个格子的具体 tau 值
    x_labels = [f'{(i*10+1)/100:.2f}' for i in range(10)]   # 每列起始值
    y_labels = [f'{i/10:.1f}' for i in range(1, 11)]         # 每行起始值
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(r'$\tau_s$', fontsize=18)
    ax.set_ylabel(r'$\tau_s$', fontsize=18)
    ax.set_title(f'{dataset} {METHODS[method]} Accuracy (%)\n'
                 f'Best Accuracy = {best_f1:.2f}% at $\\tau_s$ = {best_val:.2f}')
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/dvclr_search'))
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--epochs', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trust-existing', action='store_true',
                        help='输出目录已有无配置的结果文件时直接续跑（跳过配置一致性检查）')
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error('epochs 必须为正整数，seed 必须在 uint32 范围内')

    plans = [dict(parameter=parameter, dataset=dataset, value=value, method=method)
             for parameter, values in SWEEPS.items()
             for dataset in SPEC[parameter]['datasets']
             for value in values
             for method in SPEC[parameter]['methods']]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config_file, raw = out / 'config.json', out / 'results.json'
    inputs = [args.data_root / folder / f'{prefix}_{phase}.csv'
              for alias in DATASETS.values() for _, folder, prefix in [dga.resolve_split(alias)]
              for phase in ('train', 'val')]
    sources = [Path(__file__).resolve(), ROOT / 'run_dga.py', ROOT / 'run_paper.py',
               *sorted((ROOT / 'models').glob('*.py')), *sorted((ROOT / 'partial_label_learning').rglob('*.py'))]
    config = dict(seed=args.seed, epochs=args.epochs, evaluation='validation, final epoch',
                  device='cuda:0' if torch.cuda.is_available() else 'cpu',
                  fixed=FIXED, classes=dga.CLASS_NAMES, numpy=np.__version__, torch=torch.__version__,
                  inputs={str(path): digest(path) for path in inputs},
                  sources={path.relative_to(ROOT).as_posix(): digest(path) for path in sources})
    if config_file.exists():
        if json.loads(config_file.read_text(encoding='utf-8')) != config:
            parser.error('输出目录配置不一致，请指定一个新的 --output')
    else:
        if raw.exists() and not args.trust_existing:
            parser.error('发现无配置的结果文件；确认是同一实验后加 --trust-existing 续跑')
        write_json(config_file, config)
    write_csv(out / 'runlist.csv', plans)
    rows = json.loads(raw.read_text(encoding='utf-8-sig')) if raw.exists() else []
    completed = {(r['parameter'], r['dataset'], r['value'], r['method']) for r in rows}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    data = {}
    for dataset, alias in DATASETS.items():
        _, folder, prefix = dga.resolve_split(alias)
        root = args.data_root / folder
        x, original, _ = dga.load_dga_split(root / f'{prefix}_train.csv')
        val, _, truth = dga.load_dga_split(root / f'{prefix}_val.csv')
        minimum = x.min(axis=0)
        scale = np.maximum(x.max(axis=0) - minimum, 1e-10)
        data[dataset] = x, original, ((x - minimum) / scale).astype(np.float32), ((val - minimum) / scale).astype(np.float32), truth

    pending_count = sum(1 for job in plans
                        if (job['parameter'], job['dataset'], job['value'], job['method']) not in completed)
    print(f'共 {len(plans)} 项；已保存 {len(completed)} 项；待跑 {pending_count} 项。', flush=True)

    pbar = tqdm(total=len(plans), initial=len(completed), desc='DVCLR search',
                unit='job', dynamic_ncols=True)
    previous = None
    for job in plans:
        parameter, dataset, value, method = (job[k] for k in ('parameter', 'dataset', 'value', 'method'))
        group = parameter, dataset, value
        if (*group, method) in completed:
            pbar.update(1)
            continue
        pbar.set_description(f'{dataset} {METHODS[method]} {parameter}={value}')
        x, original, x_train, val, truth = data[dataset]
        if group != previous:
            params = dict(FIXED)
            params['n_folds' if parameter == 'F' else parameter] = value
            candidates = recover_candidates(x, original, seed=args.seed, **params)
            fingerprint = hashlib.sha256(candidates.astype(np.uint8).tobytes()).hexdigest()
            additions = int(np.count_nonzero(candidates > original))
            previous = group
        metrics = train(method, args.seed, args.epochs, x_train, candidates, val, truth)
        row = dict(job, seed=args.seed, epochs=args.epochs, candidate_sha256=fingerprint,
                   added_labels=additions, **metrics)
        rows.append(row)
        write_json(raw, rows)
        pbar.set_postfix(acc=f"{row['accuracy']:.2f}", f1=f"{row['macro_f1']:.2f}",
                         refresh=False)
        pbar.update(1)

    pbar.close()
    rows.sort(key=lambda r: (r['parameter'], r['dataset'], r['value'], r['method']))
    write_csv(out / 'results.csv', rows)
    groups = {}
    for row in rows:
        groups.setdefault((row['parameter'], row['dataset'], row['method']), []).append(row)
    write_csv(out / 'best.csv', [best(series) for series in groups.values()])
    plot(out, rows)
    print(f'全部结果与图已保存至 {out}', flush=True)


if __name__ == '__main__':
    main()
