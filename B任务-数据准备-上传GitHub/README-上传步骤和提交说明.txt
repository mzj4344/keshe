# B任务 - 数据准备 上传说明

> 本文件夹是【任务 B：数据准备】的交付物，负责数据切分 + 数据来源说明。

## 一、本文件夹里有什么

| 文件 | 作用 |
|---|---|
| `prepare_data.py` | RML2016.10a 数据切分脚本（不依赖 MindSpore，可复现） |
| `B任务-数据说明文档.docx` | 数据来源、规模、划分方式的说明文档 |
| `distribution.csv` | 22 万条样本的分布统计表 |

## 二、上传到 GitHub 的位置

| 文件 | 放到仓库哪个目录 |
|---|---|
| `prepare_data.py` | `code/` 目录 |
| `B任务-数据说明文档.docx` | `docs/` 目录（或根目录） |
| `distribution.csv` | `docs/实验结果/` 或 `data/` 目录 |

## 三、上传步骤（GitHub 网页拖拽）

1. 打开仓库：https://github.com/mzj4344/keshe
2. 点 **Add file → Upload files**
3. 把这 3 个文件拖进上传框
4. 在 "Commit changes" 填写下面的提交说明
5. 点 **Commit changes** 完成

## 四、提交说明（复制粘贴）

```
B任务：新增数据切分脚本与数据说明文档

- 新增 prepare_data.py：RML2016.10a 数据切分脚本（不依赖 MindSpore，可复现）
- 新增数据说明文档：数据来源、规模（22万条）、划分方式（7:1.5:1.5）
- 新增样本分布统计表 distribution.csv
- 数据已从仿真切换为真实 RML2016.10a，切分结果与 main.py load_split 完全对齐
```

## 五、重要提醒

- **不要上传** npy 大文件（220MB）和 zip（198MB），它们通过群文件/网盘传递
- 上传前确认你有仓库写权限（owner 或成员）
- 切分好的数据压缩包 `RML2016.10a_prepared_data.zip` 已单独交给 C（负责训练），C 解压后放 `data/` 目录直接训练即可
