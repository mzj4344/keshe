# 无线信号调制识别（课程设计 方案二）

第 7 组

要做的事：接收机在不知道对方用什么调制的情况下，自己把调制方式认出来（BPSK/QPSK/16QAM…）。
数据用 RadioML2016.10a，模型训完要能放到 Atlas 200I DK A2 上跑，看板端精度和单次时延能不能接受。

## 现在到哪一步

- 云侧链路已通：仿真数据 → 30 epoch 训练 → ONNX → OM，两个可部署 OM：
  cnn_tiny_atc 216 KB（主用，test_acc 0.2955）、cnn_atc 688 KB（备用）
- 板端（第 4 部分牵头）已跑通（2026-12-24，7041）：在板 3300 条测试集 acc 0.2691、+18 dB 0.4303、
  单次推理时延 mean 0.192 ms / P50 0.191 / P99 0.218、吞吐 4785.8 样本/s。
  之前 507033 的根因是 CANN 环境选错（驱动 25.5.0 用 `/dev/svm0`，要 `source /usr/local/Ascend/cann-9.1.0/set_env.sh`，
  旧的 `ascend-toolkit` 7.0.RC1 会报 507033），不是驱动坏。详见 `docs/板端部署记录.md`
- 真实的 RML2016.10a 还没拿到，先用同结构仿真数据把链路跑通

## 目录

```
code/
  main.py            一个文件：生成/切分数据、训练评估、导 ONNX、atc 转 OM、SVM 基线
  convert_om.py      独立 ONNX -> OM 转换脚本（带转换记录）
  infer_pyacl.py     板端推理，测精度和时延
  board_check.sh     板端环境自检（设备节点 / 驱动 / CANN / pyACL）
models/              板端 OM 模型（白名单入库，见 models/README.md）
docs/实验结果/        各组实验的 metrics 和曲线、转换记录
docs/板端部署记录.md  第 4 部分：转换、板端推理、排错与录制计划
docs/真实数据说明.md  真实 RML2016.10a 测试分片（Release data-v1）下载、校验与用法
notebooks/           实验记录.ipynb
code/check_real_data.py  校验真实测试分片（形状/类别/SNR/功率归一化/sha256）
data/  out/          数据和产物，不进仓库（真实 test 分片 34MB 放 Release `data-v1`）
```

## 怎么跑

```bash
# 真实测试集（RML2016.10a test 33000 条）：GitHub Release `data-v1` 的 4 个附件，
# 下载到任意目录后校验：python code/check_real_data.py --data data_real --sha256
# （详见 docs/真实数据说明.md）

# 数据：没有真实 pkl 时先生成仿真数据再切分；拿到真实 pkl 就加 --pkl 路径
python code/main.py --step data
python code/main.py --step data --pkl RML2016.10a_dict.pkl

# 训练（训练完自动导 ONNX、调 atc 转 OM，上板用 cnn_tiny_atc）
python code/main.py --step train --arch cnn_tiny_atc --epochs 30

# SVM 基线（手工特征，用来跟 CNN 对比）
python code/main.py --step svm

# 只转 OM（云侧 CANN 环境；不重训，从已有 ONNX 直接转）
python3 code/convert_om.py --onnx out/cnn_tiny_atc/net.onnx --soc-version Ascend310B4

# 板端环境自检（Atlas 200I DK A2，普通账号可跑；会逐个试候选 CANN 环境）
bash code/board_check.sh

# 板端推理（7041 上先 source 与驱动 25.5.0 配套的 CANN；旧 ascend-toolkit 会报 507033）
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python3 code/infer_pyacl.py --model out/cnn_tiny_atc/net_om.om --data data --runs 200 --demo 10
```

## 说明

- 数据集 640 MB、切出来的 npy 也有几十 MB，都没进仓库，要用自己下或者问组里要。
- 远程开发板是第 7 组那台（7041），入口和账号看课程通知，不写在仓库里。
- `--arch` 现在有这几个：`cnn_shallow`（论文结构，转 OM 失败）、
  `cnn_atc`（转 OM 备用）、`cnn_tiny_atc`（上板主用）、`cnn_tiny` / `mlp`（对比用）。
