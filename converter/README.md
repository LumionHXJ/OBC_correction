# 国学大师释文转镜原UID工具

这个工具用于将国学大师的释文转换为镜原UID，通过三个阶段的匹配来丰富已知的映射规则。

## 文件结构

```
convertor/
├── base_converter.py                # 公共加载与基础方法
├── converter.py                     # 第一阶段转换程序
├── converter_stage2.py              # 第二阶段转换程序
├── converter_final.py               # 第三阶段转换程序（breakdown推理）
└── README.md                        # 本说明文件

data/国学大师/                       # 国学大师数据目录
├── 国学大师释文（过滤）.csv        # 过滤后的释文数据
├── 国学大师词典.json               # 分词器词典
├── 国学大师映射结果.json           # 已知映射规则
├── 国学大师第一阶段映射结果.json    # 第一阶段输出映射
├── 国学大师第一阶段接受的token.csv   # 第一阶段已接受token
├── 国学大师第一阶段剩余的token.csv   # 第一阶段剩余token
├── 国学大师第二阶段映射结果.json    # 第二阶段输出映射
├── 国学大师第二阶段共现详情.json    # 第二阶段共现详情
└── 国学大师第二阶段coverage.csv      # 第二阶段coverage分析
```

## 使用方法

### 运行第一阶段

```bash
cd /data/huxingjian/workspace/OBC_correction
python convertor/converter.py
```

### 运行第二阶段

```bash
python convertor/converter_stage2.py
```

### 运行第三阶段（Final Stage - breakdown推理）

```bash
python convertor/converter_final.py
```

## 工作流程

### 1. 数据加载

- 加载国学大师释文（CSV格式）
- 加载镜原label数据（JSON格式，通过LabelReader）
- 加载分词器和词典
- 加载已知的映射规则

### 2. 第一阶段：基于投票的匹配

- 对每个拓片的所有句子进行匹配
- 使用已知映射计算句子匹配分数
- 对匹配上的句子，提取未知token和uid的对应关系进行投票
- 根据投票结果确定新的映射

### 3. 第二阶段：基于共现的匹配

- 读取第一阶段输出的映射结果作为输入映射
- 统计未匹配token和uid的共现情况
- 根据共现频率确定新的映射

### 3. 第三阶段：基于 breakdown 的推理

- 对所有在词典中但未映射的 token 进行 breakdown 分解
- 使用已知映射 token 的 breakdown 建立部分-UID 的反向索引
- 对于未映射 token，查找其 breakdown 部分对应的 UID
- 如果 breakdown 部分唯一匹配某个 UID，则建立映射
- 持续多轮迭代，直到没有新映射产生
- 生成候选映射供人工审查（匹配度 > 0.3）

### 4. 结果保存

- 第一阶段保存 `topvote + coverage > 0` 的完整映射结果
- 第二阶段将新增的映射与第一阶段输入映射合并，保存到输出文件
- 第三阶段保存 breakdown 推理结果和候选映射

## 输入文件

### 第一阶段
- 国学大师释文：`data/国学大师/国学大师释文（过滤）.csv`
- 镜原label数据：`data/label_proc.json`
- 分词器词典：`data/国学大师/国学大师词典.json`
- 已知映射：`data/国学大师/国学大师映射结果.json`

### 第二阶段
- 国学大师释文：`data/国学大师/国学大师释文（过滤）.csv`
- 镜原label数据：`data/label_proc.json`
- 分词器词典：`data/国学大师/国学大师词典.json`
- 第一阶段输出映射：`data/国学大师/国学大师第一阶段topvote_coverage_gt_0.json`

## 输出文件

- 第一阶段映射：`data/国学大师/国学大师第一阶段topvote_coverage_gt_0.json`
- 第一阶段人工复核文件：`data/国学大师/国学大师第一阶段topvote_coverage_eq_0.json`
- 第二阶段映射：`data/国学大师/国学大师第二阶段映射结果.json`
- 第三阶段映射：`data/国学大师/国学大师第三阶段映射结果.json`
- 第三阶段候选：`data/国学大师/国学大师第三阶段候选.json`

## 注意事项

- 原始映射文件（`data/国学大师/国学大师映射结果.json`）不会被修改
- 第二阶段默认读取第一阶段输出作为输入映射
- 每个阶段都有详细的日志输出
