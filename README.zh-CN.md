# Arithmetic CAPTCHA Recognizer

[English](README.md) | 简体中文

一个轻量的数学算式验证码识别项目，用于自动识别 BJTU 教务系统登录验证码。支持 PyTorch 训练、ONNX 导出与推理、数据标注和模型一致性验证。

## 功能

- 识别数字及 `+`、`-`、`x`、`=`
- 输入图片尺寸：`130 × 42`
- 最长识别 6 个字符
- 自动按图片内容去重并划分训练集、验证集和测试集
- 支持 PyTorch 与 ONNX Runtime
- 附带 300 张示例图片和预训练模型
- 提供 GUI 标注工具和错误样本归档

## 项目结构

```text
├─ data/
│  ├─ samples/             已标注示例图片
│  └─ hard/                困难样本和待校正图片
├─ models/                 PyTorch 和 ONNX 模型
├─ src/captcha_recognizer/ 核心代码
├─ tests/                  单元测试
├─ pyproject.toml          项目及依赖配置
└─ LICENSE                 MIT License
```

## 安装

需要 Python 3.10 或更高版本。在项目根目录执行：

```powershell
pip install -e ".[train]"
```

## 使用

```powershell
# 识别图片
captcha-predict "data/samples/10+1=_3d1724fc631f35c6df9111bf37e9fb93082f71c6.png"

# 训练并导出 ONNX
captcha-train --epochs 30 --batch-size 32

# 验证 PyTorch 与 ONNX 模型
captcha-verify

# 校正验证发现的错误图片
captcha-label data/hard
```

验证发现的错误图片会自动放入 `data/hard`。

## 数据格式

已标注图片使用以下文件名：

```text
真实算式_唯一ID.png
```

例如：

```text
8+9=_abc123.png
10-7=_def456.png
6x8=_789abc.png
```

模型识别错误、等待人工校正的图片使用以下格式：

```text
模型预测__W__唯一ID.png
```

带 `__W__` 的图片不会参与训练，使用标注工具校正后才会进入数据集。

## 模型

模型采用固定长度的多头 CNN：

```text
输入 [N, 3, 42, 130]
→ 4 层 Conv + BatchNorm + ReLU + MaxPool
→ 128 维全连接特征
→ 6 个字符分类头
→ 输出 [N, 6, 15]
```

字符表：

```text
0123456789+-x=_
```

仓库中的 ONNX 模型使用 Opset 18。预训练模型在内部独立测试集上的结果：

- PyTorch 整式准确率：99.7442%（780/782）
- ONNX 整式准确率：99.7442%（780/782）
- 两个后端预测一致率：100%

仓库只附带 300 张示例图片，因此无法仅依靠公开示例精确复现预训练权重。面对不同字体、背景、噪声或排版时，准确率也可能下降。
