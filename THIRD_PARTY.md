# 使用范围和第三方来源

SilentInput Lab 提供源码与校验方法。请在下载模型前核实自己的用途是否符合上游条件。未确认时可以先阅读实现并运行不加载模型的测试。项目自有代码的授权不涵盖外部模型、依赖、数据和词典。

| 资源 | 使用方式和限制 |
|---|---|
| [CNVSRC 2025 VSR](https://github.com/liu12366262626/CNVSRC2025/tree/e5c4454016ba4eef9e586e77dd58e8981bb5c3e1/VSR) | 本地实现兼容该模型结构和字符编号。上游 [VSR 许可](https://github.com/liu12366262626/CNVSRC2025/blob/e5c4454016ba4eef9e586e77dd58e8981bb5c3e1/VSR/LICENSE)标有 Pingchuan Ma 版权及个人研究、对比研究等条件。外部字典和权重不入包。 |
| [ReflectionL 视觉权重](https://huggingface.co/ReflectionL/CNVSRC2025Baseline) 和 [ModelScope 镜像](https://www.modelscope.cn/models/PaintedVeil/CNVSRC2025Baseline) | 视觉研究所需。未核到独立的权重再分发和商业授权，下载可用不等于有权使用、改编或转发。请向相应权利人核实自己的用途。 |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | 可选。模型卡列 Apache-2.0。仅给同片画面的整句候选打分，不续写。 |
| [阿里巴巴集团 FunASR CT-Punc](https://huggingface.co/funasr/ct-punc) | 可选的标点位置模型，模型卡列 Apache-2.0。另查看 [FunASR 模型协议](https://github.com/modelscope/FunASR/blob/e615e7dc0ad7efd15f6bf841b86ccf259d6aa1d6/MODEL_LICENSE)。压缩后的参数只保存在自己电脑。 |
| [Rime 袖珍简化字拼音](https://github.com/rime/rime-pinyin-simp/tree/615f87326eb3a03bc529c1e0c63b2f6bd30fa456) | 仅在本机构建输入法时读取，按照 [Apache-2.0](https://github.com/rime/rime-pinyin-simp/blob/615f87326eb3a03bc529c1e0c63b2f6bd30fa456/LICENSE)保留原作者文件与许可。没有内置 librime。 |

Python 依赖和版本见 [pyproject.toml](ml-engine/pyproject.toml) 和 [uv.lock](ml-engine/uv.lock)，分别遵循各自许可。Apple SDK 与开发者签名由使用者自行配置。包中不含应用二进制、视频、录制、个人参数、第三方训练语料或由受限数据训练的适配权重。默认安装不会请求数据集访问权限。
