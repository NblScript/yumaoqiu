# 基于视觉姿态比对的体育技术动作智能评价系统

以羽毛球正手击高远球、正手发高远球为示范的第一版原型（v0.1）。
两部手机拍下一次击球的慢动作视频，系统会做以下几件事：

1. 识别人体关键点；
2. 把动作分成准备、引拍、挥拍加速、击球、随挥五个阶段；
3. 逐项计算技术指标，对照技术标准打分，并指出"哪个阶段、哪个部位、错在哪一帧"；
4. 生成学生本人的"理想自我"示范；
5. 把结果存入个人技能档案，用运动技能追踪模型估计各技能点的掌握程度，推荐下一步该练什么。

> ⚠️ 当前技术标准（`peskill/standards/*.yaml`）中的阈值和权重都是**初始假设**，必须由指导教师审定，
> 并用标准动作数据与专家评分数据校准后，才能用于正式评价。演示班级与"合成示例"使用的是程序生成的数据，
> 只用来演示软件功能，不能作为任何实验结论。

## 功能与完成情况

| 模块 | 对应创新点 | 状态（v0.2） |
| --- | --- | --- |
| 人体关键点识别（MediaPipe，33 点） | 1 | ✅ 已实现（首次运行自动下载模型） |
| 击球检测与五阶段分期 | 1 | ✅ 规则方法；数据积累后可换成时序模型 |
| 无击球识别、一段视频多次击球自动切分、多次击球一致性（稳定问题） | 1 / 3 | ✅ v0.2 新增 |
| 拍摄质量检查（帧率、识别率、出画、遮挡、人物大小、机位）与指标可信度 | 1 | ✅ v0.2 新增 |
| 慢动作导出帧率自动识别、持拍手纠错、左右肢体标反修正 | 1 | ✅ v0.2 新增 |
| 13 项技术指标与区间评分、证据帧 | 1 | ✅ 已实现 |
| 双机位（侧面 + 身后）融合 | 1 | ✅ 已实现 |
| 球拍关键点 → 前臂旋内 | 1 | 🔌 已接入分析流程：配置 `PESKILL_RACKET_MODEL` 即生效；权重需用 RacketVision 等数据训练（见 `docs/训练球拍关键点模型.md`） |
| 羽毛球轨迹 → 落点深度 | 1 | ✅ 上传 TrackNet 轨迹 CSV + 场地 4 个角点即自动算落点；TrackNet 推理本身需另行运行；也可手动输入 |
| 从标准动作数据学习合理区间（含区分度 AUC） | 1 / 验证 | ✅ v0.2 新增：`peskill build-standard` |
| 与标准动作的轨迹差异（DTW 重心平均模板） | 1 | ✅ v0.2 新增：模板由 `build-standard` 生成，放入标准库后自动启用 |
| 证据约束的大模型反馈 | 1 | 🔌 提供只基于证据的提示词构造，默认不调用任何模型 |
| "理想自我"示范生成 | 2 | ✅ 骨架级运动学修正（保持骨长与节奏）；后续可换成生成模型 |
| 运动技能追踪（BKT + 遗忘） | 3 | ✅ 掌握度估计、下次表现预测、练习推荐、参数拟合 |
| 个人技能档案与成长曲线 | 3 | ✅ SQLite |
| 教师端：班级总览、高频错误、复核改分 | 3 | ✅ 已实现 |
| 专家评分校准与可信度检验（ICC、按学生分组交叉验证） | 验证 | ✅ 已实现 |
| MultiSenseBadminton 公开数据集接入 | 验证 | 🔌 标注读取与批量评估脚本；视频时间对齐需下载数据后核对 |
| 独立后端服务（REST API + 后台任务队列） | 平台 | ✅ v0.2 新增，见下文“后端 API” |
| 教师复核分回流校准权重（人机协同） | 3 / 验证 | ✅ v0.2 新增：复核 ≥10 条即可校准并一键启用 |

## 快速开始

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py          # 打开 Web 界面
```

命令行：

```bash
pip install -e .
peskill analyze side.mp4 --back back.mp4 --hand right --out out/   # 分析一次击球
peskill analyze side.mp4 --student S001                            # 同时存入个人档案
peskill profile S001                                                # 查看技能档案与练习推荐
peskill demo                                                        # 生成演示班级数据
peskill icc ratings.csv --columns rater_1,rater_2,rater_3           # 教师评分一致性
peskill calibrate features.csv                                      # 用专家评分校准权重
peskill build-standard 标准动作/ --novice 初学者/                     # 用数据生成合理区间与标准动作模板
pytest                                                              # 运行测试
```

`analyze` 会输出 `report.json`、`report.txt`、`ideal_self.mp4`（我的动作 vs 理想的我）、`overlay.mp4`（原视频叠加骨架与问题提示）
和 `keyframe_*.jpg`（问题画面截图）。手机慢动作视频如果被导出成 30 帧/秒的文件，加 `--capture-fps 240` 告诉系统真实拍摄帧率。

## 网页前端（v0.3）

```bash
pip install -e ".[api]"
peskill serve --port 8000        # 浏览器打开 http://localhost:8000
```

后端服务同时提供网页：左侧栏是新建测评、学生档案、班级总览、技术标准和最近测评；首页把侧面视频拖进输入框，
选好动作、持拍手、拍摄帧率和学生即可分析，进度实时显示，完成后以对话形式给出诊断报告（总分、最需要改的地方、
问题画面、“理想的你”对比视频、动作分期、全部指标、教师复核）。代码在 `peskill/webapp/`，纯 HTML/CSS/JS，无需构建。
Streamlit 界面（`streamlit_app.py`）保留，仍可部署到 Streamlit Cloud。

## 后端 API

前端（网页、小程序、App）都通过这套接口调用分析能力；Streamlit 界面只是其中一个演示前端。

```bash
pip install -e ".[api]"
peskill serve --port 8000          # 或：uvicorn peskill.api.app:app --port 8000
```

启动后打开 `http://localhost:8000/docs` 可以直接在网页上试每个接口。视频分析是异步的：先提交，拿到任务号，再查进度。

```bash
# 1. 提交（side 必填，back 可选；也可以上传客户端提取好的 .npz 关键点）
curl -F side=@side.mp4 -F student_id=S001 -F student_name=张三 -F class_name=体育1班 \
     -F capture_fps=240 http://localhost:8000/api/analyses
# → {"job_id": "4aeac2603633", "status": "queued", ...}

# 可选：羽毛球轨迹（TrackNet 输出的 CSV）+ 轨迹画面中对方半场 4 个角点 → 自动算落点深度
#   -F shuttle_track=@track.csv -F 'court_corners=[[网左x,y],[网右x,y],[底线右x,y],[底线左x,y]]'

# 2. 查进度（status: queued → running → done / failed，progress 0~1，message 是当前步骤）
curl http://localhost:8000/api/jobs/4aeac2603633

# 3. 取结果（报告 JSON + 视频、截图地址）
curl http://localhost:8000/api/analyses/1
```

| 接口 | 说明 |
| --- | --- |
| `GET /api/health` | 服务状态、姿态模型是否就绪、排队任务数 |
| `GET /api/standards`、`GET /api/standards/{stroke}` | 技术标准库（指标、区间、权重、错误与练习） |
| `POST /api/analyses` → `GET /api/jobs/{id}` | 提交分析、查询进度 |
| `GET /api/analyses/{id}`、`/text`、`/media/{文件名}` | 报告、文字版报告、示范视频与问题截图 |
| `POST /api/analyses/{id}/reviews` | 教师复核改分 |
| `POST/GET /api/students`、`/students/{id}/sessions`、`/students/{id}/profile` | 学生档案、历次测评、掌握度与练习推荐 |
| `GET /api/classes`、`/classes/{班级}/summary` | 班级总览、进步幅度、高频错误、待复核数 |
| `POST /api/validation/icc`、`POST /api/validation/calibrate` | 教师评分一致性、用专家评分 CSV 校准权重 |
| `GET /api/validation/reviews` | 用系统里已有的教师复核分校准权重（按学生分组交叉验证） |
| `PUT/DELETE /api/standards/{stroke}/weights` | 启用 / 撤销校准后的权重，之后的分析自动使用 |
| `POST /api/demo/populate` | 生成演示班级（合成数据） |

环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PESKILL_DATA_DIR` | `data` | 数据库、上传文件、分析结果的存放目录 |
| `PESKILL_POSE_MODEL` | `full` | 姿态模型：`lite` / `full` / `heavy`，或 `.task` 文件路径 |
| `PESKILL_WORKERS` | `1` | 同时处理的分析任务数（每个任务占一个 CPU 核） |
| `PESKILL_MAX_UPLOAD_MB` | `200` | 单个上传文件大小上限 |
| `PESKILL_API_TOKEN` | 无 | 设置后，除健康检查外的接口都要带 `Authorization: Bearer <令牌>` |
| `PESKILL_CORS_ORIGINS` | `*` | 允许跨域访问的前端地址，逗号分隔 |
| `PESKILL_ENABLE_DEMO` | `1` | 设为 `0` 关闭演示数据接口 |
| `PESKILL_RACKET_MODEL` | 无 | 球拍关键点模型权重路径（YOLO-Pose），配置后测量前臂旋内；需 `pip install ".[racket]"` |

Docker：`docker build -f Dockerfile.api -t peskill-api . && docker run -p 8000:8000 -v $(pwd)/data:/app/data peskill-api`。
服务重启时，未完成的任务会重新排队，中断的任务标记为失败。

## 部署到公网（供团队测试）

**方式一：Streamlit Community Cloud（免费，推荐）**

1. 用 GitHub 账号登录 https://share.streamlit.io；
2. 点击 Create app，选择本仓库、`main` 分支，主文件填 `streamlit_app.py`；
3. 在 Advanced settings 里把 Python 版本选为 3.11 或 3.12；
4. 点击 Deploy。`requirements.txt` 和 `packages.txt`（ffmpeg、中文字体等系统依赖）会被自动安装。

免费版的计算资源有限：一段 240 帧/秒、3 秒左右的视频，分析可能需要几十秒到一两分钟。
另外，平台重启后会清空上传的数据和档案，所以只适合演示和小范围测试。

**方式二：Docker（学校服务器或云主机）**

```bash
docker build -t peskill .
docker run -p 8501:8501 -v $(pwd)/data:/app/data peskill
```

**隐私提醒**：测试视频包含人脸和身体影像。部署到公网前，要确认所有受试者已签知情同意书，必要时给应用加访问密码。

## 真实视频的处理流程

1. **识别关键点**：MediaPipe 逐帧识别 33 个关键点，并按时间连续性修正左右肢体标反的帧；
2. **找击球**：按挥拍幅度、手腕路程、击球位置（高远球在头顶上方、发高远球在腰下）判断有没有击球。
   站着不动、走动、动作类型选错都会被拒绝，并给出原因和拍摄建议（任务状态 `failed`，`error_code` 为 `NO_STROKE`）；
   一段视频里有多次击球时自动切分、逐次分析，报告展示总分居中的一次，并列出半数以上击球都出现的“稳定问题”；
3. **帧率**：文件帧率 ≤60 且挥拍速度远低于正常水平时，判断为慢动作导出（例如 240 帧拍摄、30 帧保存），
   自动按 120 或 240 帧/秒分析并提示；填写了拍摄帧率则以填写的为准。30 帧/秒的普通视频不评时间类指标；
4. **持拍手**：所选持拍手没有挥拍、另一只手在挥拍时，自动改用另一只手并提示；
5. **可信度**：每个指标按相关关键点中最看不清的那个点打分（0~1），太低的不评分，偏低的标注“可信度较低”，
   并在排序时往后放；报告最上方列出拍摄质量问题（`report.quality`）。

## 用数据生成技术标准

现有阈值是初稿。拿到标准动作视频（教师示范、高水平运动员，或公开数据集中评级高的片段）后：

```bash
peskill build-standard 标准动作/ --novice 初学者/ --capture-fps 240 --out out/standards
```

- 每段视频可含多次击球，自动切分；可信度低的测量值不参与；
- 合理区间取标准动作的 P5～P95，宽度不小于原容差，不越过物理范围（如肘角不超过 180°）；
  “发力顺序是否正确”这类定义性指标不从数据学习；
- 提供初学者数据时，给出每个指标的**区分度 AUC**（0.5 = 无法区分，1 = 完全区分），并对比新旧标准下两组的平均分；
- 同时生成**标准动作模板** `<动作>_template.npz`（DTW 重心平均），用于“挥拍轨迹与标准动作的差异”指标；
- 输出新的 YAML（每个指标附样本数、分位数、AUC、原区间）和原始测量值 CSV，**不会覆盖现有标准**。
  指导教师审定后，把 YAML 和模板复制到 `peskill/standards/` 即启用。

## 拍摄协议（一期）

- 两部手机分别放在三脚架上：一台在持拍手一侧的正侧面，一台在身后；
- 全身和球拍完整入画，背景尽量简洁；
- 用慢动作拍摄，帧率 ≥120 帧/秒，最好 240 帧/秒；
- 每段视频可以包含一次或连续几次完整击球（系统自动切分），两次击球之间最好有短暂停顿；
- 记录持拍手、身高、水平等级等信息。

在"动作诊断 → 合成示例"里把帧率调到 30，可以直观看到低帧率下击球瞬间判断变差。

慢动作视频通过微信等转发后常被转成 30 帧/秒，系统会自动识别；最好在上传时直接填写真实拍摄帧率。

## 数据计划

- **公开数据（先行）**：用 MultiSenseBadminton（正手高远球 + 教练水平评级 + 落点）开发和初步验证评分模型，
  RacketVision 训练球拍关键点模型，TrackNet 相关数据训练羽毛球追踪模型。使用前请确认各数据集的许可证，并在成果中注明出处。
- **自建数据（补录）**：发高远球、按本团队标准打分的学生样本（3 名以上教师独立评分）、
  一个班一学期的追踪数据，以及对照教学实验数据。

## 目录结构

```
peskill/
  core/pose.py            关键点序列数据结构（MediaPipe 33 点）
  perception/             姿态提取、球拍关键点、场地标定与落点
  analysis/               预处理、运动学、击球检测与切分、拍摄质量、分期、指标、DTW、评分、校准
  standards/*.yaml        技术标准库（指标、合理区间、权重、错误、练习方法）
  feedback/               诊断报告、理想自我生成、视频渲染、大模型提示词
  tracking/               运动技能追踪（BKT）与个人档案
  storage/db.py           SQLite 档案（学生、测评、指标、复核、任务）
  service.py              一次完整分析：关键点 → 评分 → 理想自我 → 视频与截图
  api/                    后端服务（FastAPI）与后台任务队列
  datasets/multisense.py  公开数据集接入
  data/                   合成数据与演示数据
streamlit_app.py          Web 界面（学生端、成长档案、教师端、可信度、标准库）
tests/                    测试
```

## 新增运动项目

参照 `peskill/standards/forehand_clear.yaml`，为新项目写一份 YAML（阶段、指标、合理区间、权重、错误与练习方法）。
已有的指标函数可以直接复用，缺少的在 `peskill/analysis/metrics.py` 中用 `@metric("名称")` 注册即可。

## 开源组件

MediaPipe（Apache-2.0）、OpenCV、NumPy、SciPy、pandas、Streamlit。
"理想自我"的思路参考了 ExpertEdit（Somayazulu & Grauman, 2026）关于"观看接近完美的自己能促进技能习得"的研究；
技能追踪参考了 Corbett & Anderson（1994）提出的贝叶斯知识追踪。
