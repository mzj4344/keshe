#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立 ONNX -> OM 转换脚本（ATC），第 4 部分交付物之一。

main.py 的训练流程末尾已内置调用 atc；本脚本把它拆出来，拿到新的 ONNX 后
不需要重新训练也能单独转 OM，并把 ATC 命令、耗时、输入输出大小、md5
落盘成记录，方便写进「板端部署记录」。

用法（需在带 atc 的 CANN 环境，例如云上 ModelArts；先 source set_env.sh）：
    python3 code/convert_om.py                                  # 默认转 out/cnn_tiny_atc/net.onnx
    python3 code/convert_om.py --onnx out/cnn_tiny_atc/net.onnx --out out/cnn_tiny_atc/net_om
    python3 code/convert_om.py --onnx ... --soc-version Ascend310B4
    python3 code/convert_om.py --onnx ... --dry-run              # 只打印命令，不执行

产物：
    <out>.om（默认与 onnx 同目录 net_om.om）
    <log-dir>/convert_<name>.json    转换元数据（命令/耗时/大小/md5）
    <log-dir>/convert_<name>_atc.log  atc 原始输出
转换成功后把 OM 拷到 models/<arch>/net_om.om 并在 models/README.md 记 md5。
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_info(path):
    return {'path': path, 'size_bytes': os.path.getsize(path),
            'size_kb': round(os.path.getsize(path) / 1024.0, 1), 'md5': md5sum(path)}


def atc_version():
    # 1) 少数 CANN 版本支持 atc --version
    try:
        r = subprocess.run(['atc', '--version'], capture_output=True, text=True, timeout=15)
        txt = (r.stdout or r.stderr or '').strip()
        if r.returncode == 0 and txt and 'unknown' not in txt.lower():
            return txt.splitlines()[0]
    except Exception:
        pass
    # 2) 大多数 CANN 8.x 的 atc 不认 --version（报 unknown command line flag），
    #    回退读 toolkit 版本文件；都没有就记 unknown，不影响转换本身
    for p in ('/usr/local/Ascend/ascend-toolkit/latest/version.cfg',
              '/usr/local/Ascend/ascend-toolkit/latest/tools/version.cfg',
              '/usr/local/Ascend/ascend-toolkit/latest/fwkacllib/version.cfg'):
        try:
            if os.path.isfile(p):
                lines = [x.strip() for x in open(p, encoding='utf-8', errors='ignore') if x.strip()]
                if lines:
                    return 'CANN ' + lines[0] + ' (from %s)' % p
        except Exception:
            pass
    home = os.environ.get('ASCEND_TOOLKIT_HOME') or os.environ.get('ASCEND_OPP_PATH') or ''
    return ('CANN @ ' + home) if home else 'unknown'


def main():
    ap = argparse.ArgumentParser(description='ONNX -> OM via ATC（独立转换脚本）')
    ap.add_argument('--onnx', default='out/cnn_tiny_atc/net.onnx', help='输入 ONNX 路径')
    ap.add_argument('--out', default='', help='输出前缀（默认与 onnx 同目录的 net_om，生成 net_om.om）')
    ap.add_argument('--soc-version', default='Ascend310B4', help='目标 SoC（Atlas 200I DK A2 为 Ascend310B4）')
    ap.add_argument('--input-format', default='NCHW', help='模型输入格式')
    ap.add_argument('--output-type', default='FP32', help='输出数据类型')
    ap.add_argument('--precision-mode', default='allow_fp32_to_fp16', help='精度模式')
    ap.add_argument('--log-dir', default='docs/实验结果', help='转换记录 JSON / atc 日志目录')
    ap.add_argument('--name', default='', help='记录用的名字（默认取 onnx 所在目录名，否则 onnx 文件名）')
    ap.add_argument('--timeout', type=int, default=600, help='atc 超时秒数')
    ap.add_argument('--dry-run', action='store_true', help='只打印 atc 命令，不执行')
    args = ap.parse_args()

    onnx_path = args.onnx
    out_prefix = args.out or os.path.join(os.path.dirname(onnx_path) or '.', 'net_om')
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(onnx_path))) or 'model'

    # 命令里统一用正斜杠（Windows 下 --dry-run 也好看，CANN 环境是 Linux 不受影响）
    cmd = ['atc',
           '--model=' + onnx_path.replace('\\', '/'),
           '--framework=5',                     # 5 = ONNX；MindIR 直转会报 E10041，不要走
           '--output=' + out_prefix.replace('\\', '/'),
           '--soc_version=' + args.soc_version,
           '--input_format=' + args.input_format,
           '--output_type=' + args.output_type,
           '--precision_mode=' + args.precision_mode,
           '--log=error']
    print('[cmd] ' + ' '.join(cmd))
    if args.dry_run:
        print('[dry-run] 未执行；请在有 atc 的 CANN 环境（先 source set_env.sh）里去掉 --dry-run 重跑')
        return 0

    if not os.path.isfile(onnx_path):
        print('[error] 找不到 ONNX：%s（先在云侧 --step train 导出，或从 out/ 取）' % onnx_path)
        return 2
    if shutil.which('atc') is None:
        print('[error] 当前环境没有 atc。先执行：')
        print('        source /usr/local/Ascend/ascend-toolkit/set_env.sh')
        print('        再重跑本脚本；或到 CANN 环境的云主机上运行。')
        return 2

    os.makedirs(args.log_dir, exist_ok=True)
    onnx_info = file_info(onnx_path)
    om_path = out_prefix + '.om'
    if os.path.exists(om_path):
        os.remove(om_path)                   # 避免旧 OM 冒充本次转换结果

    print('[run] 开始转换 %s  (%.1f KB, soc=%s)' % (onnx_path, onnx_info['size_kb'], args.soc_version))
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, cwd='.')
        rc, stdout, stderr = r.returncode, r.stdout or '', r.stderr or ''
    except subprocess.TimeoutExpired:
        rc, stdout, stderr = -1, '', 'atc 超时（%ds）' % args.timeout
    elapsed = time.time() - t0

    atc_log = os.path.join(args.log_dir, 'convert_%s_atc.log' % name)
    with open(atc_log, 'w', encoding='utf-8') as f:
        f.write('$ ' + ' '.join(cmd) + '\n\n')
        f.write('[stdout]\n' + stdout + '\n[stderr]\n' + stderr + '\n')

    ok = os.path.isfile(om_path)
    meta = {
        'name': name,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'host': os.uname().nodename if hasattr(os, 'uname') else os.environ.get('COMPUTERNAME', ''),
        'atc_version': atc_version(),
        'soc_version': args.soc_version,
        'framework': 'ONNX (framework=5)',
        'input_format': args.input_format,
        'output_type': args.output_type,
        'precision_mode': args.precision_mode,
        'command': ' '.join(cmd),
        'onnx': onnx_info,
        'om': file_info(om_path) if ok else None,
        'elapsed_s': round(elapsed, 1),
        'returncode': rc,
        'status': 'ok' if ok else 'failed',
        'atc_log': atc_log,
    }
    meta_path = os.path.join(args.log_dir, 'convert_%s.json' % name)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if ok:
        print('[ok] OM: %s  %.1f KB  md5=%s  用时 %.1fs' %
              (om_path, meta['om']['size_kb'], meta['om']['md5'], elapsed))
        print('[ok] 记录: %s' % meta_path)
        arch = os.path.basename(os.path.dirname(os.path.abspath(out_prefix))) or name
        print('[tip] 作为上板主用 OM 时放到 models/%s/net_om.om，并在 models/README.md 更新 md5' % arch)
        return 0
    print('[error] atc 转换失败（rc=%s，%.1fs），最后 1200 字符输出：' % (rc, elapsed))
    print((stderr or stdout)[-1200:])
    print('[error] 日志: %s' % atc_log)
    return 1


if __name__ == '__main__':
    sys.exit(main())
