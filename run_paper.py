"""Run DVCLR-DGA paper Sections 3.5–3.7 in order; see README.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

import run_dga as dga
import numpy as np
import scipy
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tqdm import tqdm

from partial_label_learning.methods.dvclr_recovery import (
    paper_augment, paper_features, paper_support,
)

ROOT = Path(__file__).resolve().parent
DATASETS = {'DGA-U': 'upll', 'DGA-P': 'pll'}
METHODS = {name: (cls, lmbd, prior) for name, cls, lmbd, prior in dga.ALGO_REGISTRY
           if name != 'pl-knn-dvclr'}
METHOD_NAMES = list(METHODS)  # 稳定迭代顺序
VARIANTS = ('baseline', 'concentration', 'composition', 'no_mask', 'no_gate', 'full')
SWEEPS = {'k': (5, 10, 15, 20, 30), 'F': (2, 3, 5, 10), 'tau_s': (.4, .5, .6, .7, .8)}
CLASSES = np.arange(len(dga.CLASS_NAMES))


def build_plan(sections, datasets, seeds):
    for section in sections:
        for dataset in datasets:
            for seed in seeds:
                base = dict(section=section, dataset=dataset, seed=seed)
                if section == '3.5':
                    yield dict(base, kind='quality', method='DVCLR', variant='full', split='train')
                    for method in METHOD_NAMES:
                        for variant in ('baseline', 'full'):
                            yield dict(base, kind='classification', method=method,
                                       variant=variant, split='test')
                elif section == '3.6':
                    for variant in VARIANTS:
                        yield dict(base, kind='classification', method='vi-pll', variant=variant, split='test')
                else:
                    for parameter, values in SWEEPS.items():
                        methods = ('vi-pll',) if parameter == 'F' else METHOD_NAMES
                        for method in methods:
                            for value in values:
                                yield dict(base, kind='classification', method=method, variant='full',
                                           split='val', parameter=parameter, value=value)


def quality(original, recovered, truth):
    rows = np.arange(len(truth))
    missing = ~original[rows, truth].astype(bool)
    missing_after = ~recovered[rows, truth].astype(bool)
    additions = recovered > original
    correct_mask = additions[rows, truth]
    correct = int(correct_mask.sum())
    added = int(additions.sum())
    class_quality = []
    for index, name in enumerate(dga.CLASS_NAMES):
        in_class = truth == index
        n_missing = int((missing & in_class).sum())
        n_added = int(additions[:, index].sum())
        n_correct = int((correct_mask & in_class).sum())
        class_quality.append(dict(label=name, missing=n_missing, added=n_added, correct_added=n_correct,
                                  rr=100 * n_correct / n_missing if n_missing else None,
                                  precision=100 * n_correct / n_added if n_added else None))
    return dict(nr_before=100 * float(missing.mean()), nr_after=100 * float(missing_after.mean()),
                rr=100 * correct / int(missing.sum()) if missing.any() else None,
                precision=100 * correct / added if added else None,
                size_before=float(original.sum(axis=1).mean()),
                size_after=float(recovered.sum(axis=1).mean()), added=added, correct_added=correct,
                train_rows=len(truth), missing_before=int(missing.sum()), missing_after=int(missing_after.sum()),
                class_quality=class_quality)


def train(method, seed, epochs, x, candidates, target, truth):
    dga._seed_everything(seed)
    cls, lmbd, prior = METHODS[method]
    device = torch.device('cuda:0' if method != 'pl-knn-2005' and torch.cuda.is_available() else 'cpu')
    print(f'  计算设备：{device}', flush=True)
    model = dga.create_model(dga.get_model_arch(cls.__name__.lower()), len(CLASSES), x.shape[1:]).to(device)
    classifier = cls(rng=np.random.default_rng(seed), model=model, device=device,
                     debug=False, lmbd=lmbd, prior=prior)
    classifier.num_epoch = epochs
    if method == 'pl-knn-2005':
        print('  正在拟合 PL-KNN（非迭代方法）', flush=True)
        classifier.fit(x.copy(), candidates.astype(np.float32, copy=True))
    else:
        with tqdm(total=epochs, desc=f'  {method}', unit='epoch', file=sys.stdout,
                  ascii=True, mininterval=1 if sys.stdout.isatty() else 15) as bar:
            classifier.register_epoch_callback(lambda epoch, _: bar.update(epoch + 1 - bar.n))
            classifier.fit(x.copy(), candidates.astype(np.float32, copy=True))
    print('  正在评估', flush=True)
    pred = classifier.predict(target.copy()).pred
    return dict(device=str(device), accuracy=100 * float(accuracy_score(truth, pred)),
                macro_f1=100 * float(f1_score(truth, pred, labels=CLASSES, average='macro', zero_division=0)),
                confusion=confusion_matrix(truth, pred, labels=CLASSES).tolist())


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: 'NA' if v is None else json.dumps(v) if isinstance(v, list) else v
                             for k, v in row.items()})


def export_plot_data(folder, section, rows):
    folder.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    if section == '3.5':
        quality_rows = [r for r in rows if 'class_quality' in r]
        per_class = [dict(dataset=row['dataset'], seed=row['seed'], **record)
                     for row in quality_rows for record in row['class_quality']]
        write_csv(folder / 'quality_by_seed_and_class.csv', per_class)
        for row in quality_rows:
            groups[(row['dataset'], 'Overall')].append(row)
        for row in per_class:
            groups[(row['dataset'], row['label'])].append(row)
        keys = ('dataset', 'label')
        metrics = ('rr', 'precision', 'size_before', 'size_after')
    else:
        keys = ('dataset', 'method', 'variant', 'split')
        if section == '3.7':
            keys += ('parameter', 'value')
        for row in rows:
            groups[tuple(row[key] for key in keys)].append(row)
        metrics = ('accuracy', 'macro_f1')

    summary = []
    matrices = []
    for group, entries in groups.items():
        common = dict(zip(keys, group), n_runs=len(entries))
        for metric in metrics:
            if metric not in entries[0]:
                continue
            values = [row[metric] for row in entries if row[metric] is not None]
            summary.append(dict(common, metric=metric, n_defined=len(values),
                                mean=mean(values) if values else None,
                                std=stdev(values) if len(values) > 1 else None))
        if common.get('parameter') == 'F':
            from paper_plots import confusion_rates

            counts, rates = confusion_rates(entries)
            for i, actual in enumerate(dga.CLASS_NAMES):
                for j, predicted in enumerate(dga.CLASS_NAMES):
                    rate = rates[i, j]
                    matrices.append(dict(common, true_class=actual, predicted_class=predicted,
                                         mean_count=float(counts[i, j]),
                                         row_pct=float(rate) if np.isfinite(rate) else None))
    write_csv(folder / 'summary.csv', summary)
    if matrices:
        write_csv(folder / 'confusion.csv', matrices)


def load_data(root, dataset):
    _, folder, prefix = dga.resolve_split(DATASETS[dataset])
    data = dga.load_dga_dataset(root, folder, prefix)
    with (root / folder / f'{prefix}_train.csv').open(encoding='utf-8-sig', newline='') as handle:
        rules = []
        for row in csv.DictReader(handle):
            votes = []
            for rule in ('IRM', 'DTM', 'DPM'):
                label = row[rule].strip()
                votes.append(-1 if label in ('', 'no-code', 'DT', 'S') else dga.CLASS_TO_INDEX[label])
            rules.append(votes)
    data['rules'] = np.array(rules, dtype=np.int64)
    data['w_train'], data['w_val'], data['w_test'] = (w.astype(np.float32) for w in paper_features(
        data['x_train'], data['x_val'], data['x_test']))
    return data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--section', type=str, default='all',
                   help='all 或逗号分隔的 3.5,3.6,3.7')
    p.add_argument('--dataset', choices=('both', *DATASETS), default='both')
    p.add_argument('--data-root', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('results/paper_3000'))
    p.add_argument('--epochs', type=int, default=3000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62, 72, 82])
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.threads < 1 or len(set(args.seeds)) != len(args.seeds) or any(
        not 0 <= seed < 2**32 for seed in args.seeds
    ):
        p.error('epochs and threads must be positive; seeds must be unique uint32 values')
    if args.section == 'all':
        sections = ('3.5', '3.6', '3.7')
    else:
        sections = tuple(s.strip() for s in args.section.split(',') if s.strip())
    datasets = tuple(DATASETS) if args.dataset == 'both' else (args.dataset,)
    plan = [dict(job, job_id=i) for i, job in enumerate(build_plan(sections, datasets, args.seeds), 1)]
    sources = [Path(__file__), Path(dga.__file__), ROOT / 'paper_plots.py', *sorted((ROOT / 'models').glob('*.py')),
               *sorted((ROOT / 'partial_label_learning').rglob('*.py'))]
    input_hashes = {}
    for dataset in datasets:
        _, folder, prefix = dga.resolve_split(DATASETS[dataset])
        for phase in ('train', 'val', 'test'):
            path = Path(folder) / f'{prefix}_{phase}.csv'
            input_hashes[path.as_posix()] = digest(args.data_root / path)
    config = dict(sections=list(sections), datasets=list(datasets), seeds=args.seeds, epochs=args.epochs,
                  threads=args.threads, device='cuda:0' if torch.cuda.is_available() else 'cpu',
                  evaluation='fixed final epoch; seven-class macro-F1',
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, sklearn=sklearn.__version__,
                  recovery=dict(k=9, folds=17, tau_s=.43, restart=.2, anchor=.8, volume=.05, margin=.2, max_add=1),
                  sources={path.relative_to(ROOT).as_posix(): digest(path) for path in sources}, input_hashes=input_hashes)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / 'config.json'
    if config_file.exists() and json.loads(config_file.read_text(encoding='utf-8')) != config:
        p.error('output contains a different run; use a new --output (including after source edits)')
    write_json(config_file, config)
    write_csv(out / 'runlist.csv', plan)
    print(f'{len(plan)} jobs: ' + ', '.join(f'{s}: {sum(j["section"] == s for j in plan)}' for s in sections), flush=True)
    if args.plan_only:
        return

    from paper_plots import configure_font, render

    configure_font()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print('正在加载数据并构建双视图特征……', flush=True)
    data_by_name = {name: load_data(args.data_root, name) for name in datasets}

    @lru_cache(maxsize=128)
    def support(dataset, seed, variant, k, folds):
        data = data_by_name[dataset]
        return paper_support(data['x_train'], data['rules'], seed=seed, variant=variant, k=k, folds=folds)

    for section in sections:
        folder = out / section
        folder.mkdir(exist_ok=True)
        raw = folder / 'results.json'
        done = json.loads(raw.read_text(encoding='utf-8')) if raw.exists() else []
        pending = {row['job_id']: row for row in done}
        for job in plan:
            if job['section'] != section or job['job_id'] in pending:
                continue
            dataset, seed, variant = (job[k] for k in ('dataset', 'seed', 'variant'))
            data = data_by_name[dataset]
            params = {job['parameter']: job['value']} if 'parameter' in job else {}
            label = (f"[{job['job_id']}/{len(plan)}] {section} {dataset} seed={seed} "
                     f"{job['method']} {variant} {params}")
            print(f'{label} 开始：准备候选标签', flush=True)
            original = data['y_cand_train']
            candidates = original
            if variant != 'baseline':
                scores = support(dataset, seed, 'full' if variant == 'no_gate' else variant,
                                 params.get('k', 9), params.get('F', 17))
                candidates = paper_augment(original, scores, variant=variant, tau_s=params.get('tau_s', .43))
            fingerprint = hashlib.sha256(candidates.astype(np.uint8).tobytes()).hexdigest()
            row = dict(job, candidate_sha256=fingerprint)
            if job['kind'] == 'quality':
                row.update(quality(original, candidates, data['y_true_train']))
            else:
                method, split = job['method'], job['split']
                row.update(train(method, seed, args.epochs, data['w_train'], candidates,
                                 data[f'w_{split}'], data[f'y_true_{split}']))
            done.append(row)
            write_json(raw, done)
            print(f'{label} 完成：结果已保存', flush=True)
        print(f'第 {section} 节正在导出结果和图表……', flush=True)
        write_csv(folder / 'results.csv', done)
        export_plot_data(out / 'plot_data' / section, section, done)
        figures = folder / 'figures' if section != '3.6' else folder
        figures.mkdir(exist_ok=True)
        render(figures, section, done, METHOD_NAMES)

    # 导出论文格式的表3（对比）和表4（消融）
    export_paper_tables(out)


def export_paper_tables(out: path.Path):
    """导出论文表3（对比实验）和表4（消融实验）的CSV。"""
    import statistics as st

    def agg(values):
        if not values:
            return ''
        m = st.mean(values)
        s = st.stdev(values) if len(values) > 1 else 0.0
        return f'{m:.2f} (±{s:.2f})'

    # ---- 表3：9基线 × 2数据集 × (baseline/DVCLR) ----
    sec35 = out / '3.5' / 'results.json'
    if sec35.exists():
        rows35 = json.loads(sec35.read_text(encoding='utf-8'))
        # 收集每个 (method, dataset, variant) 的 acc / f1
        from collections import defaultdict
        acc = defaultdict(list)
        f1 = defaultdict(list)
        size_before = {}
        size_after = {}
        for r in rows35:
            key = (r.get('method', ''), r.get('dataset', ''), r.get('variant', ''))
            if r.get('kind') == 'classification' and 'accuracy' in r:
                acc[key].append(r['accuracy'])
                f1[key].append(r['macro_f1'])
            if 'size_before' in r:
                size_before[(r['dataset'], r['variant'])] = r['size_before']
                size_after[(r['dataset'], r['variant'])] = r['size_after']

        table3 = []
        for method, name in zip(METHODS, METHOD_NAMES):
            for variant, vlabel in [('baseline', 'Original'), ('full', 'DVCLR-DGA')]:
                row = {'Method': name, 'Setting': vlabel}
                for ds in DATASETS:
                    k = (method, ds, variant)
                    row[f'{ds} Acc(%)'] = agg(acc[k])
                    row[f'{ds} F1(%)'] = agg(f1[k])
                table3.append(row)
        # 候选集平均大小单独存一个小表
        size_rows = []
        for ds in DATASETS:
            for variant, vlabel in [('baseline', 'before'), ('full', 'after')]:
                sb = size_before.get((ds, variant), '')
                sa = size_after.get((ds, variant), '')
                size_rows.append({'dataset': ds, 'stage': vlabel,
                                  'avg_candidate_size': f'{sb:.3f}' if isinstance(sb, float) else sb})
        write_csv(out / 'table3_comparison.csv', table3)
        write_csv(out / 'table3_candidate_size.csv', size_rows)
        print(f'表3已导出: {out / "table3_comparison.csv"}', flush=True)

    # ---- 表4：6消融变体 × 2数据集 ----
    sec36 = out / '3.6' / 'results.json'
    if sec36.exists():
        rows36 = json.loads(sec36.read_text(encoding='utf-8'))
        from collections import defaultdict
        acc = defaultdict(list)
        f1 = defaultdict(list)
        variant_label = {
            'baseline': 'ViPLL baseline', 'concentration': 'Conc. only',
            'composition': 'Comp. only', 'no_mask': 'w/o fold masking',
            'no_gate': 'w/o cross-view gate', 'full': 'Full DVCLR',
        }
        for r in rows36:
            key = (r.get('variant', ''), r.get('dataset', ''))
            if 'test_acc' in r:
                acc[key].append(r['test_acc'] * 100)
                f1[key].append(r['test_macro_f1'] * 100)

        table4 = []
        for variant in ['baseline', 'concentration', 'composition', 'no_mask', 'no_gate', 'full']:
            row = {'Variant': variant_label.get(variant, variant)}
            for ds in DATASETS:
                k = (variant, ds)
                row[f'{ds} Acc(%)'] = agg(acc[k])
                row[f'{ds} F1(%)'] = agg(f1[k])
            table4.append(row)
        write_csv(out / 'table4_ablation.csv', table4)
        print(f'表4已导出: {out / "table4_ablation.csv"}', flush=True)


if __name__ == '__main__':
    main()
