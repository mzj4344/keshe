# 无线信号调制识别（课程设计 方案二）

第 7 组

要做的事：接收机在不知道对方用什么调制的情况下，自己把调制方式认出来（BPSK/QPSK/16QAM…）。
数据用 RadioML2016.10a，模型训完要能放到 Atlas 200I DK A2 上跑，看板端精度和单次时延能不能接受。

## 现在到哪一步

- 云侧链路已通：仿真数据 → 30 epoch 训练 → ONNX → OM，两个可部署 OM：
  cnn_tiny_atc 216 KB（主用，test_acc 0.2955）、cnn_atc 688 KB（备用）
- 板端推理还没跑，板子没上电
- 真实的 RML2016.10a 还没拿到，先用同结构仿真数据把链路跑通

## 目录

```
code/
  main.py            一个文件：生成/切分数据、训练评估、导 ONNX、atc 转 OM、SVM 基线
  infer_pyacl.py     板端推理，测精度和时延
docs/实验结果/        各组实验的 metrics 和曲线
notebooks/           实验记录.ipynb
data/  out/          数据和产物，不进仓库
```

## 怎么跑

```bash
# 数据：没有真实 pkl 时先生成仿真数据再切分；拿到真实 pkl 就加 --pkl 路径
python code/main.py --step data
python code/main.py --step data --pkl RML2016.10a_dict.pkl

# 训练（训练完自动导 ONNX、调 atc 转 OM，上板用 cnn_tiny_atc）
python code/main.py --step train --arch cnn_tiny_atc --epochs 30

# SVM 基线（手工特征，用来跟 CNN 对比）
python code/main.py --step svm

# 板端推理（Atlas 200I DK A2 上）
python3 code/infer_pyacl.py --model out/cnn_tiny_atc/net_om.om --data data --runs 200 --demo 10
```

## 说明

- 数据集 640 MB、切出来的 npy 也有几十 MB，都没进仓库，要用自己下或者问组里要。
- 远程开发板是第 7 组那台（7041），入口和账号看课程通知，不写在仓库里。
- `--arch` 现在有这几个：`cnn_shallow`（论文结构，转 OM 失败）、
  `cnn_atc`（转 OM 备用）、`cnn_tiny_atc`（上板主用）、`cnn_tiny` / `mlp`（对比用）。
