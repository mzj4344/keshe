# -*- coding: utf-8 -*-
"""G 任务增补脚本：把真实 RML2016.10a 测试集（33,000 条，Release data-v1）上的
cnn_b 量化评估结果（docs/实验结果/quant_eval_real_cnn_b.json）整理成表与图。

由 quant_eval_g7.py 的真实口径运行产出：
    python code/quant_eval_g7.py --data <真实数据目录> --models cnn_b \
        --out out/g7_quant_eval_real --qmodels out/quant_models_real
    cp out/g7_quant_eval_real/quant_eval_g7.json docs/实验结果/quant_eval_real_cnn_b.json
    python code/analyze_real_g7.py

输出（仓库根目录）：
    表9_真实集量化对比_cnn_b.csv
    表10_真实集分SNR准确率_量化.csv
    表11_真实集分类别F1_量化.csv
    表12_真实集校准集敏感性.csv
    tables_real_md.md
    fig8_真实集量化_精度-体积-时延.png
    fig9_真实集分SNR_FP32_FP16_INT8.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'docs' / '实验结果' / 'quant_eval_real_cnn_b.json'

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 160
plt.rcParams['savefig.dpi'] = 160

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
SNRS = list(range(-20, 20, 2))
ORDER = [
    ('fp32', 'FP32'),
    ('fp16', 'FP16'),
    ('int8_static_qdq_minmax', 'INT8 静态 QDQ（per-ch）'),
    ('int8_static_qop_minmax', 'INT8 静态 QOp（per-ch）'),
    ('int8_static_qdq_pertensor', 'INT8 静态 QDQ（per-tensor）'),
    ('int8_dynamic', 'INT8 动态'),
]
COLORS = {'fp32': '#5D6D7E', 'fp16': '#2E86DE', 'int8_static_qdq_minmax': '#27AE60',
          'int8_static_qop_minmax': '#8E44AD', 'int8_static_qdq_pertensor': '#16A085',
          'int8_dynamic': '#E67E22'}


def main():
    d = json.load(open(SRC, encoding='utf-8'))
    v = d['models']['cnn_b']['variants']
    n = 33000

    # 表9：总表
    rows = []
    for key, label in ORDER:
        r = v[key]
        if key == 'fp32':
            rows.append({'方案': label, '大小(KB)': r['size_kb'], '体积减小': '—',
                         '总体 acc': round(r['test_acc'], 4), 'Δ(pp)': '—',
                         '≥8 dB': round(r['high_snr_acc'], 4),
                         '0 dB': round(r['per_snr_acc']['0'], 4),
                         '18 dB': round(r['per_snr_acc']['18'], 4),
                         'Macro-F1': round(r['macro_f1'], 4),
                         '翻转(/33000)': 0, '一致率': '—', 'McNemar p': '—',
                         'P50(ms)': round(r['latency_ms']['p50'], 4),
                         '吞吐(/s)': r['throughput_sps'], '体积比vsFP32': 1.0})
        else:
            rows.append({'方案': label, '大小(KB)': r['size_kb'],
                         '体积减小': f"{r['size_reduction_pct']}%",
                         '总体 acc': round(r['test_acc'], 4), 'Δ(pp)': r['acc_delta_pp'],
                         '≥8 dB': round(r['high_snr_acc'], 4),
                         '0 dB': round(r['per_snr_acc']['0'], 4),
                         '18 dB': round(r['per_snr_acc']['18'], 4),
                         'Macro-F1': round(r['macro_f1'], 4),
                         '翻转(/33000)': r['n_flip'],
                         '一致率': f"{r['agree_with_fp32']*100:.2f}%",
                         'McNemar p': round(r['mcnemar_p'], 3),
                         'P50(ms)': round(r['latency_ms']['p50'], 4),
                         '吞吐(/s)': r['throughput_sps'],
                         '体积比vsFP32': r['size_ratio_vs_fp32']})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / '表9_真实集量化对比_cnn_b.csv', index=False, encoding='utf-8-sig')

    # 表10：分 SNR
    rows = []
    for s in SNRS:
        row = {'SNR(dB)': s}
        for key, label in [('fp32', 'FP32'), ('fp16', 'FP16'),
                           ('int8_static_qdq_minmax', 'INT8静态QDQ'),
                           ('int8_dynamic', 'INT8动态')]:
            row[label] = round(v[key]['per_snr_acc'][str(s)], 4)
        row['FP16−FP32(pp)'] = round((row['FP16'] - row['FP32']) * 100, 2)
        row['INT8静态−FP32(pp)'] = round((row['INT8静态QDQ'] - row['FP32']) * 100, 2)
        rows.append(row)
    df_snr = pd.DataFrame(rows)
    df_snr.to_csv(ROOT / '表10_真实集分SNR准确率_量化.csv', index=False, encoding='utf-8-sig')

    # 表11：分类别 F1
    rows = []
    for c in MODS:
        a = v['fp32']['per_class'][c]['f1']
        b = v['fp16']['per_class'][c]['f1']
        q = v['int8_static_qdq_minmax']['per_class'][c]['f1']
        rows.append({'类别': c, 'FP32 F1': round(a, 4), 'FP16 F1': round(b, 4),
                     'INT8静态QDQ F1': round(q, 4),
                     'FP16−FP32(pp)': round((b - a) * 100, 2),
                     'INT8静态−FP32(pp)': round((q - a) * 100, 2)})
    df_cls = pd.DataFrame(rows)
    df_cls.to_csv(ROOT / '表11_真实集分类别F1_量化.csv', index=False, encoding='utf-8-sig')

    # 表12：校准集敏感性
    df_cal = pd.DataFrame([{'每格标定数 k': r['k_per_cell'], '标定总数': r['calib_n'],
                            'acc': round(r['test_acc'], 4), 'Δ(pp)': r['acc_delta_pp'],
                            '≥8 dB': round(r['high_snr_acc'], 4), '翻转数': r['n_flip']}
                           for r in d['models']['cnn_b']['calib_sensitivity']])
    df_cal.to_csv(ROOT / '表12_真实集校准集敏感性.csv', index=False, encoding='utf-8-sig')

    # Markdown 片段
    def md(df_):
        head = '| ' + ' | '.join(map(str, df_.columns)) + ' |'
        sep = '|' + '|'.join(['---'] * len(df_.columns)) + '|'
        body = ['| ' + ' | '.join(map(str, r)) + ' |' for r in df_.itertuples(index=False)]
        return '\n'.join([head, sep] + body)

    with open(ROOT / 'tables_real_md.md', 'w', encoding='utf-8') as f:
        f.write('## 表9 真实集量化对比（cnn_b，RML2016.10a test 33,000 条）\n\n')
        f.write(md(df) + '\n\n')
        f.write('> 注：INT8 静态 QDQ Entropy 与 MinMax 结果逐项相同（翻转 720、acc 0.608970），合并为一行；'
                '标定集取真实训练集 154,000 条中每 (调制,SNR) 格 5 条 = 1,100 条；'
                '时延为 CPU 单线程 batch=1、warmup 30 + 计时 400 次、含 run 调用开销，'
                '吞吐为逐条循环 33,000 条折算。\n\n')
        f.write('## 表10 真实集分 SNR 准确率（量化前后）\n\n')
        f.write(md(df_snr) + '\n\n')
        f.write('## 表11 真实集分类别 F1（量化前后）\n\n')
        f.write(md(df_cls) + '\n\n')
        f.write('## 表12 真实集校准集规模敏感性（MinMax QDQ per-channel）\n\n')
        f.write(md(df_cal) + '\n')

    # 图8：精度-体积-时延权衡（真实集）
    short = {'fp32': 'FP32', 'fp16': 'FP16', 'int8_static_qdq_minmax': 'INT8静态QDQ',
             'int8_static_qop_minmax': 'INT8静态QOp', 'int8_static_qdq_pertensor': 'INT8 per-tensor',
             'int8_dynamic': 'INT8动态'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    xs = list(range(len(ORDER)))
    sizes = [v[k]['size_kb'] for k, _ in ORDER]
    ax.bar(xs, sizes, color=[COLORS[k] for k, _ in ORDER], width=0.62)
    for i, (k, _) in enumerate(ORDER):
        r = v[k]
        ax.text(i, sizes[i] + 12, f"{sizes[i]:.1f} KB\nacc {r['test_acc']:.4f}",
                ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[k] for k, _ in ORDER], rotation=18, ha='right', fontsize=8)
    ax.set_ylabel('ONNX 文件大小 (KB)')
    ax.set_title('(a) 体积：FP16 减半，INT8 约 1/4；精度均不降')
    ax.set_ylim(0, max(sizes) * 1.24)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    p50s = [v[k]['latency_ms']['p50'] for k, _ in ORDER]
    base = p50s[0]
    ax.bar(xs, p50s, color=[COLORS[k] for k, _ in ORDER], width=0.62)
    for i, p in enumerate(p50s):
        tag = '基准' if i == 0 else f'{(p / base - 1) * 100:+.0f}%'
        ax.text(i, p + max(p50s) * 0.02, f'{p:.3f} ms\n({tag})',
                ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[k] for k, _ in ORDER], rotation=18, ha='right', fontsize=8)
    ax.set_ylabel('CPU 单线程单样本时延 P50 (ms)')
    ax.set_title('(b) 时延：INT8 静态 +55%，动态慢约 10 倍')
    ax.set_ylim(0, max(p50s) * 1.30)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig8_真实集量化_精度-体积-时延.png')
    plt.close(fig)

    # 图9：分 SNR 曲线（真实集）
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for key, label, ls in [('fp32', 'FP32', '-'), ('fp16', 'FP16', '--'),
                           ('int8_static_qdq_minmax', 'INT8 静态 QDQ', '-.'),
                           ('int8_dynamic', 'INT8 动态', ':')]:
        ys = [v[key]['per_snr_acc'][str(s)] * 100 for s in SNRS]
        ax.plot(SNRS, ys, marker='o', ms=3.5, ls=ls, color=COLORS[key], label=label)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('准确率 (%)')
    ax.set_title('真实测试集（33,000 条）cnn_b 量化前后分 SNR 准确率（四条曲线基本重合）')
    ax.set_xticks(SNRS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig9_真实集分SNR_FP32_FP16_INT8.png')
    plt.close(fig)

    print('已写出 表9~表12、tables_real_md.md、fig8/fig9')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
