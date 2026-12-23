# SilentInput · 无声输入法

**用口型在 Mac 上输入普通话。** 对着 iPhone 无声说话，Mac 在本地识别，把文字直接写到光标处。全程不开麦克风。

<kbd>右 Option ⌥</kbd> 开始 → 无声说话 → <kbd>右 Option ⌥</kbd> 停止，文字上屏

[安装方式](#安装方式) · [使用方式](#使用方式) · [个人微调](#个人微调) · [实测效果](#实测效果) · [识别原理](#识别原理) · [参考与致谢](#参考与致谢)

**需要一台运行 macOS 14 或更高版本的 Mac，以及一部支持 TrueDepth 的 iPhone（iOS 17 起）。**

视频里我用的是经过个人校准的版本。这里的 **SilentInput Lab** 是研究原型，包含 Mac 输入法、iPhone 采集端、本地识别引擎和微调工具。装好就能试，不用先录训练素材，实际效果可能和演示差很多。

换个人、换台手机，说一句从没练过的话，它还能认出多少？只靠我一个人反复录、反复练，很难回答这个问题。这也是我想开源的原因。

## 安装方式

### 方式一　让 AI Agent 帮你安装

**把下面这段话和仓库网址一起发给你的 AI Agent。** 请选择能在 Mac 上执行命令的 Agent。已经下载源码的话，直接用它打开项目文件夹，粘贴这段话就行。

```text
请帮我在这台 Mac 和我的 iPhone 上安装 SilentInput Lab。

1. 打开当前项目，或从我提供的仓库网址下载源码。阅读 README.md 和
   THIRD_PARTY.md，检查设备、Xcode、uv 和磁盘空间，帮我准备依赖。
2. 提醒我确认第三方模型的使用条件。确认后，在含 prepare.sh 的目录执行
   ./prepare.sh --full && ./mac-input/install.sh
   然后帮我在系统设置里添加 SilentInput Lab 输入法。
3. 打开 ios-sensor/SilentSensor.xcodeproj，帮我把 SilentSensor
   编译并安装到我的 iPhone。需要我登录、选择签名团队、信任设备或授权时，
   请告诉我具体点哪里，等我操作后继续。
4. 带我测试拼音和手机扫码，再用右 Option 试一次无声输入，确认文字能
   出现在光标处。告诉我哪些步骤已验证。不要上传录制、个人数据或签名材料。
```

Apple 账户登录、设备信任和系统授权需要本人操作。装好后跳到[使用方式](#使用方式)，无需重复手动安装。

### 方式二　手动安装

#### 第一步　准备设备和源码

- **Mac**　推荐 Apple Silicon，预留数 GB 空间。安装并打开一次 [Xcode](https://developer.apple.com/xcode/)，按提示装好 iOS 开发组件。再安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，已有 Homebrew 可运行 `brew install uv`。
- **iPhone**　使用支持 TrueDepth 和 ARKit 面部追踪的真机，准备一根能传数据的连接线。
- **源码**　在仓库页面点 [Code → Download ZIP](https://docs.github.com/zh/repositories/working-with-files/using-files/downloading-source-code-archives)，解压到长期保留、不会同步到云盘的文件夹。找到里面有 `prepare.sh`、`mac-input` 和 `ios-sensor` 的目录。

#### 第二步　在 Mac 上安装输入法

1. 打开「终端」，输入 `cd` 和一个空格，把包含 `prepare.sh` 的文件夹拖进终端，按回车。
2. 确认[第三方模型使用条件](THIRD_PARTY.md)适用于你的用途后，复制下面一行到终端并按回车。等待模型和词典下载、校验、编译及安装完成。

```bash
./prepare.sh --full && ./mac-input/install.sh
```

3. 打开 **系统设置 → 键盘 → 文字输入 → 编辑 → ＋**，在「简体中文」下选择 **SilentInput Lab**，点「添加」。[Apple 输入法设置说明](https://support.apple.com/zh-cn/guide/mac-help/mchlp1406/mac)

**检查 Mac 端**　从菜单栏切到 SilentInput Lab。在普通输入框里打 `nihao`，按空格能选出「你好」，说明键盘已经可用。请保留源码文件夹，输入法会从这里启动识别引擎。

#### 第三步　在 iPhone 上安装 SilentSensor

1. 用数据线连接 iPhone 和 Mac，在手机上点「信任」。在 Xcode 的设置里登录自己的 Apple 账户。
2. 双击项目里的 `ios-sensor/SilentSensor.xcodeproj`。点左侧蓝色工程图标，选择 **TARGETS → SilentSensor → Signing & Capabilities**。
3. 勾选 **Automatically manage signing**，在 **Team** 选择自己的团队。把 **Bundle Identifier** 改成独有的标识，例如把 `com.yourname.SilentSensor` 里的 `yourname` 换成自己的英文名和数字。
4. 在 Xcode 顶部选中你的 iPhone，按 <kbd>⌘</kbd> + <kbd>R</kbd> 运行。按提示启用[开发者模式](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device)，首次使用时允许相机和本地网络访问。

**检查 iPhone 端**　打开 **SilentSensor**，看到「无声采集」页面和「扫码连接 Mac」按钮，安装就完成了。

<details>
<summary>其他安装选项和卸载方法</summary>

- 如果拿到的是附带 `SHA256SUMS` 的源码包，可以在首次修改前运行 `shasum -a 256 -c SHA256SUMS` 核对文件。
- 只跑基础测试可在项目根目录执行 `./prepare.sh --test`。这会准备 Python 3.12 和依赖，不安装输入法，不需要手机或人脸数据。缺少权重时会跳过相应测试。
- 只想看视觉模型的表现，首次安装可把 `--full` 换成 `--visual`，跳过可选的整句评分和标点模型下载。已有模型会保留。`./prepare.sh --check` 可用现有资源自检并重新构建。
- 切回原输入源即可停用。卸载时断开手机，退出输入法，在系统设置移除输入源，再移走 `~/Library/Input Methods/SilentInputLab.app`。安装脚本不会覆盖不同的已装版本。项目 `data/` 下的录制、词库和个人模型由你自行保管或删除。

</details>

## 使用方式

Mac 和 iPhone 连上同一个可信 Wi-Fi。打开手机上的 **SilentSensor**，保持在前台，让前置相机能看清正脸和嘴。传输未加密，请勿使用公共网络。

1. **切换输入法。** 点一下你想打字的位置，把 Mac 输入法切到 **SilentInput Lab**。
2. **按一下右 Option 开始。** 轻按并松开空格键右边的 <kbd>Option ⌥</kbd>。等黑色胶囊显示「无声输入中」，对着手机无声说话。
   - **如果出现二维码**，在手机上点「扫码连接 Mac」，扫码后点「连接并开启预览」。等黑色胶囊出现再开始说。连接期间只需扫一次。
3. **再按一下右 Option 结束。** 光标留在原处，识别结果会一次写入。下一句重复第 2、3 步。

第一次建议试一句短话。长段目前可能偏离原意，发出前请检查人名、数字和否定词。

| 想做什么 | 怎么操作 |
| --- | --- |
| 改错字 | 选中错字，打拼音，按空格选词。例如选中「公圆」，输入 `gongyuan` 改成「公园」 |
| 切换中英文键盘 | 单独轻按左或右 Shift。无声识别目前只支持普通话 |
| 取消本次输入 | 按 Esc |
| 改快捷键、管理常用词 | 点 Mac 菜单栏「无声」→「设置」 |
| 关闭相机 | 在手机上点「断开并关闭相机」 |

<details>
<summary>找不到输入法、没有黑色胶囊或没有上屏时怎么办？</summary>

- **列表里找不到 SilentInput Lab**　先确认终端里的安装命令成功完成。如果列表还没有刷新，注销并重新登录 Mac。
- **右 Option 没反应**　先确认当前输入源能打出中文拼音候选。点一下普通文本框，取消选区和未完成的组字。也可以在菜单栏「无声 → 连接 iPhone…」先完成配对，再回到输入框按右 Option。
- **扫码后没有开始**　确认手机和电脑在同一可信私网，手机允许本地网络访问。如果菜单栏显示「iPhone 已连接」但没出现胶囊，回到原输入框再轻按一次右 Option。
- **按停后没有上屏**　输入期间避免切换窗口或移动光标。密码框等安全输入区域可能拒绝写入。
- **一段时间后手机应用打不开**　如果使用 [Apple 个人团队签名](https://developer.apple.com/help/account/basics/about-your-developer-account/)，描述文件到期后需要用 Xcode 重新安装。

</details>

## 个人微调

**可选。** 你可以录几句无声短句，让模型学习你说话时嘴部深度和面部网格（Mesh）的变化。只训练一小组个人参数，通用视觉模型保持不变。微调后的准确率可能升高，也可能降低。

### 第一步　用 iPhone 录自己的训练句

1. 如果手机正连着 Mac，先点「断开并关闭相机」。然后点「开始预览」，向下找到「本机样本」。
2. 点「仅录到本机」，无声说一句话，点「停止录制」。每个文件只录一句，最长 15 秒。
3. 点「导出样本」，用隔空投送传到自己的 Mac。把收到的 `SilentInput.si02` 改名为 `take01.si02`。确认文件已保存，再删除手机里的这条样本，继续录下一句，依次命名为 `take02.si02`、`take03.si02`。

### 第二步　把录制文件和对应文字放在一起

把录制文件放进项目的 `data/enrollment/` 文件夹，没有就新建。用纯文本编辑器创建 `data/enrollment/fit.json`。如果你录了两句，按下面的格式填入文件名和实际说出的文字。

```json
{
  "purpose": "personal-training",
  "takes": [
    {"file": "take01.si02", "text": "明天上午有空吗"},
    {"file": "take02.si02", "text": "我们下午三点见面"}
  ]
}
```

**每多录一句，就在这个文件夹里放入一个文件，在 `takes` 里加一条记录。** `file` 和文件名要完全一致，`text` 只填汉字，不加标点。支持 1–64 句，每句 1–64 字。留作测试的新句请单独保存。

### 第三步　训练并启用

在包含 `prepare.sh` 的项目文件夹打开终端，执行下面一行。

```bash
(cd ml-engine && uv run --locked --offline python calibrate.py --fit --activate)
```

看到 `Local calibration active at next launch.` 后，按[使用方式](#使用方式)重新连接手机，新连接会加载个人参数。

- **继续添加数据**　按第二步补充文件和标注。先把旧的 `data/private/motion-v1.safetensors` 移到其他本地目录备份，再执行训练命令。每次按整份清单重新训练，程序不会覆盖旧文件。
- **恢复通用模型**　移走 `data/private/motion-v1.safetensors`，断开并重新连接手机即可。

<details>
<summary>可选 · 用另外一天的新句检查微调效果</summary>

想先试一条录制，可在项目根目录运行 `(cd ml-engine && uv run --locked --offline python check.py --clip ../data/enrollment/take01.si02)`。这只检查流程，不能用训练句衡量新句的准确率。

在 `data/holdout/` 放入从未参与训练的无声新句，另建同目录的 `score.json`。标注规则与训练集相同。

```json
{"purpose":"evaluation-only","takes":[{"file":"new01.si02","text":"我到了以后给你发消息"}]}
```

在项目根目录执行下面一行。脚本使用 `fit.json` 临时训练，比较通用模型、个人微调、单路传感器和时序打乱的结果，不读写正在使用的个人参数。

```bash
(cd ml-engine && uv run --locked --offline python -I ../research/compare.py --with-training)
```

在[比较工具](research/compare.py)的汇总中，对比 `standard` 和 `full` 的汉字错误率 `error_percent.han`（越低越好）与整句全对条数 `exact`（越高越好）。`top3` 和 `pool` 统计前三和全部候选中包含原句的条数。拒识计入分母。评测素材只用于打分，不回流训练或用来选择模型。

</details>

## 实测效果

以下是 **Lab 版** 在单人真实无声素材上的开发结果。跨用户无声识别还没有验证。

同一个人分三次录了 36 句，共 561 字。每次留出一场的 12 句做对照，个人校准只用另外两场的 24 句。三场轮换，统计未经手改的首选。这里用的是训练补录，不能当作独立盲测。

| 配置 | 汉字错误率 ↓ | 首选整句全对 | 候选中有完整原句 | 推断耗时 P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 只看嘴部画面 | 46.88% | 0 / 36 | 1 / 36 | 227 / 297 ms |
| 画面 + 本地整句评分 | 47.42% | 1 / 36 | 1 / 36 | 267 / 352 ms |
| 再加个人深度和面部网格校准 | 46.35% | 1 / 36 | 1 / 36 | 276 / 368 ms |

汉字错误率按替换、漏字和多字的总数除以原文总字数计算。整句全对只比较汉字，不计标点。

- **整句评分多选对了 1 句，字错数却从 263 增至 266。** 其余 35 句的完整原文都没进入候选。语言模型只能在已有候选里选，没法补回缺失的说法。
- **在整句评分基础上加三维校准，少错了 6 个字。** 分开看三次录制，分别少错 8 字、持平、多错 2 字。把深度帧的顺序打乱后，结果反而更好。目前还无法证明模型稳定利用了深度的运动时序。

表中三组均无拒识。耗时只计模型推断和排序。另做的 6 次本机回放，从按停到引擎响应为 180–587 ms，未覆盖真实无线传输和应用上屏耗时。

[完整实验记录](RESULTS.md)还列出了拼音、声母、韵母错误率，前三候选覆盖率和各项三维对照。另有 27 位说话人的公开视频测试。拍摄时他们正常发声，口型可能和真正无声说话时不同，因此单独报告。

## 识别原理

「公园」和「公元」读音相同。只看这两个字的口型，很难分清说的是哪一个。放到「去公园散步」里就容易多了。SilentInput 先从画面里找出多种可能的说法，再用整句信息判断哪一种更合理。

| 环节 | 做了什么 | 源码 |
| --- | --- | --- |
| iPhone 采集 | 用 ARKit 跟踪面部，分别取嘴部灰度图、下半脸彩图、TrueDepth 实测深度和面部网格（Mesh） | [相机](ios-sensor/Sources/Capture/TrueDepthManager.swift) · [传输协议](shared-protocol/protocol_spec.md) |
| 视觉识别 | 默认用对齐的嘴部灰度序列。基于 CNVSRC 2025 视觉模型，从多个取景范围搜索，每段最多保留 24 个整句候选 | [识别器](ml-engine/reader.py) · [候选搜索](ml-engine/proposal.py) |
| 个人校准，可选 | 冻结视觉模型，在时序编码前，用深度和网格的运动信息逐帧修正图像特征。缺失的通道不参与修正 | [几何特征](ml-engine/geometry.py) · [训练](ml-engine/motion_profile.py) |
| 上下文与标点，可选 | 在长度允许时用 Qwen3-0.6B-Base 对本段已有候选做一次批量评分。不会自由续写或重写整段。用 FunASR CT-Punc 辅助断句 | [评分](ml-engine/causal_rank.py) · [标点](docs/punctuation.md) |
| Mac 输入法 | 边输入边计算已收到的画面，停止后合并各段，通过 macOS 当前输入会话提交文字 | [引擎](ml-engine/ime_prepared.py) · [快捷键](mac-input/Sources/RightOption.swift) · [上屏](mac-input/Sources/Delivery.swift) |

## 数据和隐私

- 识别在 Mac 上完成，不调用云端识别服务。手机待机时不传画面。开始输入后，包含面部图像和三维信息的数据通过未加密的 WebSocket 发往配对的 Mac。请只在可信私网使用。
- 普通输入不保存录制。「从日常改字中学习」默认关闭，打开后只在能核实刚写入范围时学习局部改字，更新本机短词偏好。不会记录全局按键或自动训练口型模型。
- 请勿公开 `data/`、私人原句、输入框截图、录制、配对码、签名或个人参数。

## 许可

本项目自有源码与文档按 [Apache-2.0](LICENSE) 授权，见 [NOTICE](NOTICE)。第三方模型、字典、依赖和数据遵守[各自的使用条件](THIRD_PARTY.md)。仓库不包含第三方模型权重、研究语料、个人训练成果或预签名应用。视觉权重的再分发和商用权限尚未确认。

## 参考与致谢

感谢以下开源项目的维护者、论文作者和数据集贡献者。

**输入法用到的项目**

- [CNVSRC 2025](https://github.com/liu12366262626/CNVSRC2025) 提供了中文视觉语音识别基线。SilentInput 使用其字符表和预训练模型。
- [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) 用于给候选句打分，[FunASR CT-Punc](https://huggingface.co/funasr/ct-punc) 用于补标点。
- [Rime 袖珍简化字拼音](https://github.com/rime/rime-pinyin-simp) 提供键盘拼音词典。当前版本没有集成完整的 librime 引擎。

**研究中参考的论文和数据**

- [Chinese-LiPS](https://arxiv.org/abs/2504.15066) 提供多人中文发声视频。我们只用画面做视觉识别对照。
- [PMMTalk](https://arxiv.org/abs/2312.02781) 和 [3D-CAVFA](https://github.com/tianshunhan/PMMTalk#3d-cavfa-dataset) 帮助我们研究说话时的三维面部运动。
- [VALLR-Pin](https://arxiv.org/abs/2512.20032) 提出了用拼音辅助中文唇语识别的方法，为我们研究同音字和候选纠错提供了参考。

安装和个人微调都不需要上述研究数据集。
