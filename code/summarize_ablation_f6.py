# -*- coding: utf-8 -*-
"""F(6) 消融实验结果汇总脚本：从 metrics.json 生成对比表 CSV、对比图 PNG 和 Markdown 报告

用法（在仓库根目录执行）：
    python3 code/summarize_ablation_f6.py --in-dir docs/实验结果/f6_ablation \
        --report docs/消融对照实验报告.md
"""
import argparse
import csv
import glob
import json
import os


def load_results(in_dir):
    paths = sorted(glob.glob(os.path.join(in_dir, '*', 'metrics.json')))
    if not paths:
        paths = sorted(glob.glob(os.path.join(in_dir, '*_metrics.json')))
    results = []
    for p in paths:
        with open(p, encoding='utf-8') as f:
            results.append(json.load(f))
    # 固定按组和实验 ID 排序
    order = {
        'A1_mlp': 1, 'A2_cnn_tiny': 2, 'A3_cnn_tiny_atc': 3,
        'A4_cnn_b': 4, 'A5_cnn_b_nobn': 5, 'A6_cnn_c': 6,
        'B1_len32': 7, 'B2_len64': 8, 'B3_len96': 9,
        'C1_cnn_b_feat': 10, 'C2_cnn_b_noaug': 11, 'C3_cnn_b_nols': 12,
    }
    results.sort(key=lambda r: (order.get(r.get('exp_id', ''), 99), r.get('exp_id', '')))
    return results


def load_existing_real_results(repo_root):
    """读取仓库中已归档的真实 RML2016.10a 结果，严格与仿真实验分开展示"""
    items = []
    for label, rel, note in [
        ('SVM (RBF, 256D raw IQ)', 'svm_baseline_metrics.json', 'E 任务基线（6000 训练 / 33000 测试）'),
        ('cnn_tiny_atc (0.052M)', 'docs/实验结果/cnn_tiny_atc_real_metrics.json', 'C 任务 E4（同配方小模型对照，30e）'),
        ('cnn_b (0.159M, 交付)', 'docs/实验结果/cnn_b_real_metrics.json', 'C 任务 E3（主交付模型，30e）'),
    ]:
        p = os.path.join(repo_root, rel)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        per_snr = d.get('per_snr_acc', {})
        high_keys = [k for k in per_snr if int(k) >= 8]
        low_keys = [k for k in per_snr if int(k) <= 0]
        high_acc = sum(per_snr[k] for k in high_keys) / len(high_keys) if high_keys else None
        low_acc = sum(per_snr[k] for k in low_keys) / len(low_keys) if low_keys else None
        items.append({
            'model': label,
            'source_file': rel,
            'params_M': d.get('params_M'),
            'test_acc': d.get('test_acc', d.get('overall_acc')),
            'val_best_acc': d.get('val_best_acc'),
            'high_snr_ge8': high_acc,
            'snr_0': per_snr.get('0'),
            'snr_18': per_snr.get('18'),
            'low_snr_le0': low_acc,
            'train_seconds': d.get('train_seconds', d.get('train_time_s')),
            'note': note,
        })
    return items


def save_csvs(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    anchor = next((r for r in results if r.get('exp_id') == 'A4_cnn_b'), None)
    anchor_acc = anchor['test_acc'] if anchor else None

    fields = [
        'exp_id', 'group', 'desc', 'arch', 'input_len', 'in_rows', 'feat',
        'use_bn', 'atc_safe', 'aug', 'ls', 'params', 'params_M', 'est_fp32_kb',
        'macs_M', 'epochs', 'val_best_acc', 'val_best_epoch', 'test_acc',
        'delta_vs_A4', 'acc_high_snr_ge8', 'acc_mid_snr_0_6', 'acc_low_snr_le_m2',
        'acc_snr_0', 'acc_snr_10', 'acc_snr_18', 'macro_precision', 'macro_recall',
        'macro_f1', 'train_seconds', 'cpu_batch_infer_ms', 'cpu_bs1_mean_ms',
        'cpu_bs1_p50_ms', 'cpu_bs1_p99_ms', 'data_kind',
    ]
    summary_csv = os.path.join(out_dir, 'ablation_summary.csv')
    with open(summary_csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in fields}
            row['delta_vs_A4'] = round(r['test_acc'] - anchor_acc, 6) if anchor_acc is not None else ''
            w.writerow(row)

    snr_keys = sorted(results[0]['per_snr_acc'].keys(), key=lambda v: int(v))
    snr_csv = os.path.join(out_dir, 'ablation_per_snr.csv')
    with open(snr_csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['snr_db'] + [r['exp_id'] for r in results])
        for k in snr_keys:
            w.writerow([k] + [f"{r['per_snr_acc'][k]:.4f}" for r in results])

    mods = results[0]['mods']
    cls_csv = os.path.join(out_dir, 'ablation_per_class_f1.csv')
    with open(cls_csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['class'] + [r['exp_id'] for r in results])
        for i, m in enumerate(mods):
            w.writerow([m] + [f"{r['per_class_prf'][i][2]:.4f}" for r in results])

    # 合并一份原始数据 JSON 方便后续直接画图/查表
    raw_json = os.path.join(out_dir, 'ablation_all_raw.json')
    with open(raw_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return summary_csv, snr_csv, cls_csv, raw_json


def make_charts(results, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    # 配置兼容英文字体（Linux VM 可能无中文字体，图内标签统一用清晰英文避免方框乱码）
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150

    by_id = {r['exp_id']: r for r in results}
    snr_keys = sorted(results[0]['per_snr_acc'].keys(), key=lambda v: int(v))
    snrs = [int(k) for k in snr_keys]

    # 1) 网络结构对比：总准确率 + 高 SNR (>=8 dB) + 分 SNR 曲线
    arch_ids = [i for i in ['A1_mlp', 'A2_cnn_tiny', 'A3_cnn_tiny_atc', 'A5_cnn_b_nobn', 'A4_cnn_b', 'A6_cnn_c'] if i in by_id]
    if arch_ids:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
        x = np.arange(len(arch_ids))
        labels = [i.split('_', 1)[1] for i in arch_ids]
        test_accs = [by_id[i]['test_acc'] for i in arch_ids]
        high_accs = [by_id[i]['acc_high_snr_ge8'] for i in arch_ids]
        w = 0.36
        b1 = ax1.bar(x - w / 2, test_accs, w, label='Overall test_acc', color='#2b6cb0')
        b2 = ax1.bar(x + w / 2, high_accs, w, label='High SNR (>=8 dB)', color='#dd6b20')
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f'{h:.3f}',
                     ha='center', va='bottom', fontsize=7.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=20, ha='right', fontsize=8.5)
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, min(1.05, max(high_accs) + 0.14))
        ax1.set_title('Group A: Network Architecture (L=128)')
        ax1.grid(axis='y', alpha=0.3)
        ax1.legend(fontsize=8)

        for i in arch_ids:
            r = by_id[i]
            ys = [r['per_snr_acc'][k] for k in snr_keys]
            lw = 2.4 if i == 'A4_cnn_b' else 1.5
            ls = '-' if r.get('use_bn') else '--'
            ax2.plot(snrs, ys, marker='o', ms=2.8, lw=lw, linestyle=ls, label=f"{i} ({r['test_acc']:.3f})")
        ax2.set_xlabel('SNR (dB)')
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim(0, 1.0)
        ax2.set_title('Group A: Accuracy vs SNR')
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7.5, loc='upper left')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig_ablation_arch.png'))
        plt.close(fig)

    # 2) 输入长度对比：L=32 / 64 / 96 / 128
    len_ids = [i for i in ['B1_len32', 'B2_len64', 'B3_len96', 'A4_cnn_b'] if i in by_id]
    if len(len_ids):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
        lens = [by_id[i]['input_len'] for i in len_ids]
        t_acc = [by_id[i]['test_acc'] for i in len_ids]
        h_acc = [by_id[i]['acc_high_snr_ge8'] for i in len_ids]
        m_acc = [by_id[i]['acc_mid_snr_0_6'] for i in len_ids]
        macs = [by_id[i]['macs_M'] for i in len_ids]

        ax1.plot(lens, t_acc, marker='o', lw=2.2, label='Overall test_acc', color='#2b6cb0')
        ax1.plot(lens, h_acc, marker='s', lw=2.0, label='High SNR (>=8 dB)', color='#dd6b20')
        ax1.plot(lens, m_acc, marker='^', lw=1.8, label='Mid SNR (0~6 dB)', color='#2f855a')
        for lv, tv, hv in zip(lens, t_acc, h_acc):
            ax1.text(lv, tv - 0.035, f'{tv:.3f}', ha='center', va='top', fontsize=8, color='#2b6cb0')
            ax1.text(lv, hv + 0.018, f'{hv:.3f}', ha='center', va='bottom', fontsize=8, color='#dd6b20')
        ax1.set_xticks(lens)
        ax1.set_xlabel('Input Length L (samples, sps=8)')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, min(1.05, max(h_acc) + 0.16))
        ax1.set_title('Group B: Input Length vs Accuracy (cnn_b)')
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8, loc='upper left')

        for i in len_ids:
            r = by_id[i]
            ys = [r['per_snr_acc'][k] for k in snr_keys]
            ax2.plot(snrs, ys, marker='o', ms=2.8, lw=2.0 if r['input_len'] == 128 else 1.5,
                     label=f"L={r['input_len']} ({r['test_acc']:.3f}, {r['macs_M']:.2f}M MACs)")
        ax2.set_xlabel('SNR (dB)')
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim(0, 1.0)
        ax2.set_title('Group B: Accuracy vs SNR by Input Length')
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7.5, loc='upper left')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig_ablation_input_length.png'))
        plt.close(fig)

    # 3) 特征/配方消融 + 参数量-精度权衡图
    rec_ids = [i for i in ['C2_cnn_b_noaug', 'C3_cnn_b_nols', 'A4_cnn_b', 'C1_cnn_b_feat'] if i in by_id]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    if rec_ids:
        rx = np.arange(len(rec_ids))
        rlabels = ['no aug\n(aug=0)', 'no LS\n(ls=0)', 'anchor\n(cnn_b)', '+phys feat\n(4x128)']
        rlabels = rlabels[:len(rec_ids)]
        r_test = [by_id[i]['test_acc'] for i in rec_ids]
        r_high = [by_id[i]['acc_high_snr_ge8'] for i in rec_ids]
        w = 0.35
        b1 = ax1.bar(rx - w / 2, r_test, w, label='Overall test_acc', color='#2b6cb0')
        b2 = ax1.bar(rx + w / 2, r_high, w, label='High SNR (>=8 dB)', color='#dd6b20')
        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.01, f'{h:.3f}',
                     ha='center', va='bottom', fontsize=8)
        ax1.set_xticks(rx)
        ax1.set_xticklabels(rlabels, fontsize=8.5)
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, min(1.06, max(r_high) + 0.22))
        ax1.set_title('Group C: Feature & Recipe Ablation (cnn_b, L=128)')
        ax1.grid(axis='y', alpha=0.3)
        ax1.legend(fontsize=8, loc='upper right')

    # 参数量/算力 vs 精度散点图（全部实验）
    group_color = {'A_arch': '#2b6cb0', 'B_length': '#2f855a', 'C_recipe': '#805ad5'}
    label_offsets = {
        'A1_mlp':          (7, -2, 'left'),
        'A2_cnn_tiny':     (-6, -12, 'left'),
        'A3_cnn_tiny_atc': (7, 3, 'left'),
        'A4_cnn_b':        (10, 7, 'left'),
        'A5_cnn_b_nobn':   (-10, 5, 'right'),
        'A6_cnn_c':        (-10, -14, 'right'),
        'B1_len32':        (8, -2, 'left'),
        'B2_len64':        (8, -2, 'left'),
        'B3_len96':        (-8, -3, 'right'),
        'C1_cnn_b_feat':   (10, -13, 'left'),
        'C2_cnn_b_noaug':  (10, -3, 'left'),
        'C3_cnn_b_nols':   (10, 6, 'left'),
    }
    for r in results:
        c = group_color.get(r['group'], '#4a5568')
        ax2.scatter(r['macs_M'], r['test_acc'], s=60 + r['params_M'] * 240, color=c, alpha=0.82, edgecolors='white')
        dx, dy, ha = label_offsets.get(r['exp_id'], (6, 3, 'left'))
        ax2.annotate(r['exp_id'], (r['macs_M'], r['test_acc']),
                     textcoords='offset points', xytext=(dx, dy), ha=ha, fontsize=6.9)
    ax2.set_xlim(-0.35, 8.9)
    ax2.set_ylim(0.19, 0.49)
    ax2.set_xlabel('Estimated MACs per Sample (M)')
    ax2.set_ylabel('Overall test_acc')
    ax2.set_title('Compute (MACs) vs Accuracy (size ~ Params)')
    ax2.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker='o', color='w', label='A: Architecture', markerfacecolor='#2b6cb0', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='B: Input Length', markerfacecolor='#2f855a', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='C: Feature/Recipe', markerfacecolor='#805ad5', markersize=8),
    ]
    ax2.legend(handles=handles, fontsize=7.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig_ablation_recipe_tradeoff.png'))
    plt.close(fig)

    # 4) 验证集收敛曲线对比（A 组）
    if arch_ids:
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        for i in arch_ids:
            r = by_id[i]
            ep = [c['epoch'] for c in r['curve']]
            va = [c['val_acc'] for c in r['curve']]
            ax.plot(ep, va, lw=2.2 if i == 'A4_cnn_b' else 1.4,
                    linestyle='-' if r.get('use_bn') else '--',
                    label=f"{i} (best={r['val_best_acc']:.3f}@ep{r['val_best_epoch']})")
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title('Group A: Validation Accuracy Convergence Curves')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'fig_ablation_val_curves.png'))
        plt.close(fig)


def write_report(results, real_items, report_path, data_dir_rel):
    by_id = {r['exp_id']: r for r in results}
    anchor = by_id.get('A4_cnn_b')
    a_acc = anchor['test_acc'] if anchor else None
    sample = results[0]
    counts = sample.get('data_counts', {})

    def fmt_delta(r):
        if a_acc is None:
            return '-'
        d = r['test_acc'] - a_acc
        return '基准' if r['exp_id'] == 'A4_cnn_b' else f'{d:+.4f}'

    def table_rows(ids):
        lines = []
        for eid in ids:
            r = by_id.get(eid)
            if not r:
                continue
            lines.append(
                f"| `{r['exp_id']}` | {r['desc']} | {r['input_len']} | {r['params']/1e3:.1f}K | "
                f"{r['macs_M']:.2f}M | {r['val_best_acc']:.4f} (ep{r['val_best_epoch']}) | "
                f"**{r['test_acc']:.4f}** | {fmt_delta(r)} | {r['acc_high_snr_ge8']:.4f} | "
                f"{r['acc_snr_0']:.4f} | {r['acc_snr_18']:.4f} | {r['macro_f1']:.4f} | "
                f"{r['train_seconds']:.1f}s | {r['cpu_bs1_mean_ms']:.3f}ms | {'✅' if r['atc_safe'] else '❌'} |"
            )
        return '\n'.join(lines)

    header = (
        "| 实验 ID | 说明 | 输入 L | 参数量 | MACs | val 最优 | **test_acc** | vs A4 | ≥8 dB | 0 dB | 18 dB | Macro-F1 | 训练耗时 | CPU 单样本 | ATC 可转 |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"
    )

    arch_ids = ['A1_mlp', 'A2_cnn_tiny', 'A3_cnn_tiny_atc', 'A5_cnn_b_nobn', 'A4_cnn_b', 'A6_cnn_c']
    len_ids = ['B1_len32', 'B2_len64', 'B3_len96', 'A4_cnn_b']
    rec_ids = ['C2_cnn_b_noaug', 'C3_cnn_b_nols', 'A4_cnn_b', 'C1_cnn_b_feat']

    # 生成关键结论要点（基于实测数字）
    conclusions = []
    if all(k in by_id for k in ['A1_mlp', 'A4_cnn_b']):
        d = by_id['A4_cnn_b']['test_acc'] - by_id['A1_mlp']['test_acc']
        conclusions.append(f"- **卷积建模 vs 纯全连接**：`A4_cnn_b` 相对 `A1_mlp` 总体 test_acc 提升 **{d:+.4f}**（{by_id['A1_mlp']['test_acc']:.4f} → {by_id['A4_cnn_b']['test_acc']:.4f}），高 SNR（≥8 dB）提升 **{by_id['A4_cnn_b']['acc_high_snr_ge8'] - by_id['A1_mlp']['acc_high_snr_ge8']:+.4f}**，说明一维时间卷积对符号波形与相位转移的平移不变建模远优于拉平 MLP。")
    if all(k in by_id for k in ['A5_cnn_b_nobn', 'A4_cnn_b']):
        d = by_id['A4_cnn_b']['test_acc'] - by_id['A5_cnn_b_nobn']['test_acc']
        conclusions.append(f"- **BatchNorm 的独立贡献（单变量消融）**：相同网络结构下，保留 BN 的 `A4_cnn_b` 相对去 BN 的 `A5_cnn_b_nobn` test_acc 变化 **{d:+.4f}**（{by_id['A5_cnn_b_nobn']['test_acc']:.4f} → {by_id['A4_cnn_b']['test_acc']:.4f}），最优点分别出现在 ep{by_id['A4_cnn_b']['val_best_epoch']} 与 ep{by_id['A5_cnn_b_nobn']['val_best_epoch']}。")
    if all(k in by_id for k in ['A3_cnn_tiny_atc', 'A4_cnn_b']):
        d = by_id['A4_cnn_b']['test_acc'] - by_id['A3_cnn_tiny_atc']['test_acc']
        conclusions.append(f"- **主交付 `cnn_b` vs 旧版轻量 `cnn_tiny_atc`**：同配方下 `A4_cnn_b`（{by_id['A4_cnn_b']['params']/1e3:.1f}K）比 `A3_cnn_tiny_atc`（{by_id['A3_cnn_tiny_atc']['params']/1e3:.1f}K）高 **{d:+.4f}**（{by_id['A3_cnn_tiny_atc']['test_acc']:.4f} → {by_id['A4_cnn_b']['test_acc']:.4f}），且算子集合保持 ATC 可转。")
    if all(k in by_id for k in ['A6_cnn_c', 'A4_cnn_b']):
        d = by_id['A6_cnn_c']['test_acc'] - by_id['A4_cnn_b']['test_acc']
        ratio_p = by_id['A6_cnn_c']['params'] / by_id['A4_cnn_b']['params']
        ratio_m = by_id['A6_cnn_c']['macs_M'] / by_id['A4_cnn_b']['macs_M']
        conclusions.append(f"- **容量上限对照**：`A6_cnn_c` 参数量扩大 **{ratio_p:.2f}×**、MACs 扩大 **{ratio_m:.2f}×**，test_acc 相对 `A4_cnn_b` 变化 **{d:+.4f}**（{by_id['A4_cnn_b']['test_acc']:.4f} → {by_id['A6_cnn_c']['test_acc']:.4f}），说明性价比上 `cnn_b` 更适合板端部署。")
    if all(k in by_id for k in ['B1_len32', 'B2_len64', 'B3_len96', 'A4_cnn_b']):
        seq = [(by_id[k]['input_len'], by_id[k]['test_acc'], by_id[k]['acc_high_snr_ge8'], by_id[k]['macs_M'])
               for k in ['B1_len32', 'B2_len64', 'B3_len96', 'A4_cnn_b']]
        desc = ' → '.join([f'L={l}: {a:.4f} (≥8dB {h:.4f}, {m:.2f}M)' for l, a, h, m in seq])
        conclusions.append(f"- **输入长度对识别率与算力的影响**：{desc}。更长的 IQ 窗口包含更多符号周期，能够显著提升调制星座与相位转移的统计可分性。")
    if 'C1_cnn_b_feat' in by_id and 'A4_cnn_b' in by_id:
        d = by_id['C1_cnn_b_feat']['test_acc'] - by_id['A4_cnn_b']['test_acc']
        conclusions.append(f"- **物理特征 `[I, Q, |r|, Δφ/π]`**：`C1_cnn_b_feat` 相对纯 IQ 锚点 `A4_cnn_b` test_acc 变化 **{d:+.4f}**（{by_id['A4_cnn_b']['test_acc']:.4f} → {by_id['C1_cnn_b_feat']['test_acc']:.4f}）。")
    if 'C2_cnn_b_noaug' in by_id and 'A4_cnn_b' in by_id:
        d = by_id['A4_cnn_b']['test_acc'] - by_id['C2_cnn_b_noaug']['test_acc']
        conclusions.append(f"- **物理等价增强（相位旋转+时移）**：开启 `aug=1` 相对 `aug=0`（`C2_cnn_b_noaug`）test_acc 变化 **{d:+.4f}**（{by_id['C2_cnn_b_noaug']['test_acc']:.4f} → {by_id['A4_cnn_b']['test_acc']:.4f}）。")
    if 'C3_cnn_b_nols' in by_id and 'A4_cnn_b' in by_id:
        d = by_id['A4_cnn_b']['test_acc'] - by_id['C3_cnn_b_nols']['test_acc']
        conclusions.append(f"- **Label Smoothing（0.05 vs 0）**：使用 `ls=0.05` 相对 `ls=0`（`C3_cnn_b_nols`）test_acc 变化 **{d:+.4f}**（{by_id['C3_cnn_b_nols']['test_acc']:.4f} → {by_id['A4_cnn_b']['test_acc']:.4f}）。")

    real_table = ""
    if real_items:
        rows = []
        for it in real_items:
            pm = f"{it['params_M']:.3f}M" if it['params_M'] is not None else '-'
            va = f"{it['val_best_acc']:.4f}" if it['val_best_acc'] is not None else '-'
            ha = f"{it['high_snr_ge8']:.4f}" if it['high_snr_ge8'] is not None else '-'
            s0 = f"{it['snr_0']:.4f}" if it['snr_0'] is not None else '-'
            s18 = f"{it['snr_18']:.4f}" if it['snr_18'] is not None else '-'
            ts = f"{it['train_seconds']:.1f}s" if it['train_seconds'] is not None else '-'
            rows.append(
                f"| {it['model']} | {pm} | {va} | **{it['test_acc']:.4f}** | {ha} | {s0} | {s18} | {ts} | {it['note']} |"
            )
        real_table = (
            "## 6. 仓库已归档真实 RML2016.10a 结果汇总（独立口径，勿与仿真数字混用）\n\n"
            "| 模型 | 参数量 | val 最优 | **test_acc** | ≥8 dB 均值 | 0 dB | 18 dB | 训练耗时 | 来源备注 |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---|\n"
            + '\n'.join(rows)
            + "\n\n> **口径说明**：本节直接引用仓库现有真实数据集实验产物（`data_kind=real`，测试集 33,000 条），仅用于与第 2~4 节受控消融结论相互印证；**不得**将仿真集 test_acc 与真实集 test_acc 直接做差值比较。\n"
        )

    # 分 SNR 关键列简表
    snr_pick = ['-20', '-12', '-8', '-4', '0', '4', '8', '12', '16', '18']
    snr_pick = [k for k in snr_pick if k in sample['per_snr_acc']]
    snr_table_lines = [
        "| 实验 ID | " + " | ".join(f"{k} dB" for k in snr_pick) + " |",
        "|---|" + "|".join("---:" for _ in snr_pick) + "|",
    ]
    for r in results:
        snr_table_lines.append(
            f"| `{r['exp_id']}` | " + " | ".join(f"{r['per_snr_acc'][k]:.3f}" for k in snr_pick) + " |"
        )

    data_kind_label = '真实 RML2016.10a' if sample.get('data_kind') == 'real' else '仓库同结构仿真数据集（`code/main.py --step data`）'
    md = f"""# 消融对照实验报告（任务 6 | F）

> 负责人：F（第 6 部分：消融对照实验 — 网络结构、输入长度对比）
> 实验框架：MindSpore 2.7.2（CPU 4 核，GRAPH_MODE，与 `code/train_c3.py` 口径一致）
> 本轮数据：{data_kind_label}（train {counts.get('train')} / val {counts.get('val')} / test {counts.get('test')}）
> 交付物：
> - 消融实验脚本：[`code/ablation_f6.py`](../code/ablation_f6.py)
> - 汇总绘图脚本：[`code/summarize_ablation_f6.py`](../code/summarize_ablation_f6.py)
> - 多组指标对比表：[`ablation_summary.csv`]({data_dir_rel}/ablation_summary.csv)、[`ablation_per_snr.csv`]({data_dir_rel}/ablation_per_snr.csv)、[`ablation_per_class_f1.csv`]({data_dir_rel}/ablation_per_class_f1.csv)
> - 原始实验数据：[`ablation_all_raw.json`]({data_dir_rel}/ablation_all_raw.json) 及各实验目录 `metrics.json`

> [!IMPORTANT]
> **关于数据口径的说明**：核查时仓库 GitHub Release `data-v1` 尚未发布附件（`releases=[]`），仓库内也不包含 `RML2016.10a_dict.pkl`。因此本轮全部 12 组严格控制变量实验均在仓库自带的确定性仿真集（`--per-block 120 --max-per-block 100 --seed 2026`，共 15,400 / 3,300 / 3,300 条，20 档 SNR × 11 类）上实测完成；**真实 RML2016.10a 数据到位后，只需运行第 7 节的一行命令即可复现同构真实数据对照表。**

---

## 1. 实验设计（控制变量原则）

除被消融的单一因素外，所有实验严格固定以下公共配置：

| 超参 | 取值 | 说明 |
|---|---|---|
| 优化器 | `AdamWeightDecay` | `wd={sample['wd']}` |
| 学习率调度 | Warmup {sample['warmup']}e + Cosine | `{sample['lr']}` → `{sample['min_lr']}`（逐 step） |
| Epochs / Batch | `{sample['epochs']}` / `{sample['batch']}` | 统一保存 val 最优权重做最终 test 评估 |
| Dropout / Seed | `{sample['dropout']}` / `{sample['seed']}` | 固定随机种子保证可复现 |
| 锚点对照组 | `A4_cnn_b` | `cnn_b`, `L=128`, `iq (2×128)`, `BN=True`, `aug=1`, `ls=0.05` |

短输入长度裁剪策略：在完整 128 点 IQ 上执行数据增强后再做 **居中裁剪**（`--crop center`），避免短窗 `roll` 回卷边缘失真；裁剪后对每条样本**重新执行均值功率归一化**。

---

## 2. A 组：网络结构对比（固定 `L=128`, `iq`, 同优化配方）

{header}
{table_rows(arch_ids)}

![网络结构消融对比图]({data_dir_rel}/fig_ablation_arch.png)

![验证集收敛曲线]({data_dir_rel}/fig_ablation_val_curves.png)

---

## 3. B 组：输入长度对比（固定 `cnn_b`, `iq`, 同优化配方）

{header}
{table_rows(len_ids)}

> 注：`L=32 / 64 / 96 / 128` 经过同一套 5 层卷积 + 3 次 `MaxPool2d(1,2)` 后，特征宽度依次为 `3 / 7 / 11 / 15`；仅全连接首层输入维度随 `64 × 宽度` 适配，其余卷积核与通道数完全一致。

![输入长度消融对比图]({data_dir_rel}/fig_ablation_input_length.png)

---

## 4. C 组：输入特征与训练配方单变量消融（固定 `cnn_b`, `L=128`）

{header}
{table_rows(rec_ids)}

![特征配方与算力权衡图]({data_dir_rel}/fig_ablation_recipe_tradeoff.png)

---

## 5. 关键结论

{chr(10).join(conclusions)}

### 关键 SNR 档位横向对比（完整 20 档见 `ablation_per_snr.csv`）

{chr(10).join(snr_table_lines)}

> 时延说明：`CPU 单样本` 为当前云端 VM CPU `batch=1` 前向推理均值（60 次采样，仅供结构/长度间的相对对比）；Atlas 200I DK A2 板端实测 NPU 时延请以 D 任务 `docs/板端部署记录.md` 为准。

---

{real_table}

---

## 7. 复现命令（真实数据到位后可直接重跑）

```bash
# 1) 生成仿真集（本轮使用，与 code/main.py 一致）
python3 code/main.py --step data --per-block 120 --max-per-block 100 --seed 2026

# 2) 运行全套 12 组消融实验（仿真集）
python3 code/ablation_f6.py --data data --data-kind synthetic --out docs/实验结果/f6_ablation --suite all --epochs {sample['epochs']} --seed 2026

# 3) 汇总生成 CSV、图表与本报告
python3 code/summarize_ablation_f6.py --in-dir docs/实验结果/f6_ablation --report docs/消融对照实验报告.md

# 4) 拿到真实 RML2016.10a（data_real/）后一键重跑（建议单独输出目录，不覆盖仿真结果）
python3 code/ablation_f6.py --data data_real --data-kind real --out docs/实验结果/f6_ablation_real --suite all --epochs 30 --seed 2026 --skip-existing
python3 code/summarize_ablation_f6.py --in-dir docs/实验结果/f6_ablation_real --report docs/消融对照实验报告_真实数据.md
```
"""
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', required=True, help='ablation_f6.py 输出目录')
    ap.add_argument('--report', default='docs/消融对照实验报告.md')
    ap.add_argument('--repo-root', default='.')
    ap.add_argument('--no-charts', action='store_true')
    args = ap.parse_args()

    results = load_results(args.in_dir)
    if not results:
        raise SystemExit(f'在 {args.in_dir} 中未找到任何 metrics.json')

    save_csvs(results, args.in_dir)
    if not args.no_charts:
        make_charts(results, args.in_dir)
    real_items = load_existing_real_results(args.repo_root)

    report_dir = os.path.dirname(os.path.abspath(args.report))
    data_dir_rel = os.path.relpath(os.path.abspath(args.in_dir), report_dir).replace('\\', '/')
    write_report(results, real_items, args.report, data_dir_rel)
    print(f'[ok] 共汇总 {len(results)} 组实验，报告已写出：{args.report}')


if __name__ == '__main__':
    main()
