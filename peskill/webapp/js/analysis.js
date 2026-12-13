// 新建测评（输入框）、分析进度、诊断报告
import { api, upload, mediaSrc, ApiError } from "./api.js";
import { phaseTimeline, strokeBars } from "./charts.js";
import {
  h, icon, ICONS, popover, closePop, menuItem, toast, modal, closeModal, greeting,
  fmtSize, fmtScore, fmtValue, fmtDay, STATUS_CLASS, errorBox,
} from "./ui.js";

const VIDEO_ACCEPT = ".mp4,.mov,.m4v,.avi,.mkv,.webm,.npz,video/*";
const HAND = { right: "右手持拍", left: "左手持拍" };

// 输入框状态在切换页面后保留，点“新建测评”时清空
const draft = { side: null, back: null, stroke: "forehand_clear", hand: "right", fps: null, student: null };
export function resetDraft() { Object.assign(draft, { side: null, back: null, fps: null, student: null }); }
export function presetStudent(st) { draft.student = st; }

let pending = null;           // 正在上传的提交，交给进度页显示
let standardsCache = null;
async function standards() {
  if (!standardsCache) standardsCache = await api("/api/standards").catch(() => [{ stroke: "forehand_clear", name: "正手高远球" }]);
  return standardsCache;
}
const strokeName = (list, k) => (list.find((x) => x.stroke === k) || {}).name || k;

// ======================================================================
// 首页
// ======================================================================
export async function homeView(root, ctx) {
  const list = await standards();
  const fileInput = h("input", { type: "file", accept: VIDEO_ACCEPT, class: "hidden" });
  const backInput = h("input", { type: "file", accept: VIDEO_ACCEPT, class: "hidden" });
  const files = h("div", { class: "files" });
  const drop = h("div", { class: "drop", role: "button", tabindex: "0", "aria-label": "选择侧面视频" },
    h("span", { class: "drop-icon", html: ICONS.film }),
    h("span", { class: "drop-text" }, "把侧面拍的挥拍视频拖到这里，或点击选择文件"));
  const tools = h("div", { class: "tools" });
  const send = h("button", { class: "send", type: "button", "aria-label": "开始分析", html: ICONS.arrowUp });
  const composer = h("div", { class: "composer" }, drop, files, tools, fileInput, backInput);

  function renderFiles() {
    drop.classList.toggle("hidden", !!draft.side);
    files.classList.toggle("hidden", !draft.side);
    files.replaceChildren();
    if (!draft.side) return;
    files.append(chip(draft.side, "侧面机位", () => { draft.side = null; draft.back = null; renderFiles(); }));
    if (draft.back) files.append(chip(draft.back, "身后机位", () => { draft.back = null; renderFiles(); }));
    else files.append(h("button", { class: "add-back", type: "button", onclick: () => backInput.click() }, icon("plus"), "加一段身后机位视频（可选）"));
    send.disabled = !draft.side;
  }
  function chip(f, label, onRemove) {
    return h("div", { class: "file-chip" }, icon("film"),
      h("div", {}, h("div", { class: "fc-name", title: f.name }, f.name), h("div", { class: "fc-sub" }, `${label}，${fmtSize(f.size)}`)),
      h("button", { class: "x", type: "button", "aria-label": `移除${label}视频`, onclick: onRemove, html: ICONS.x }));
  }

  function renderTools() {
    const sn = strokeName(list, draft.stroke);
    const st = draft.student;
    tools.replaceChildren(
      tool("sparkle", "动作", sn, openStroke),
      tool("hand", null, HAND[draft.hand], openHand),
      tool("gauge", "帧率", draft.fps ? `${draft.fps} 帧/秒` : "自动判断", openFps),
      tool("user", null, st ? (st.name || st.id) : "不记入档案", openStudent),
      send);
    send.disabled = !draft.side;
  }
  function tool(ic, k, v, fn) {
    const b = h("button", { class: "tool", type: "button", "aria-haspopup": "menu" }, icon(ic), k ? `${k}` : null, h("b", {}, v), icon("chevron"));
    b.addEventListener("click", () => fn(b));
    return b;
  }
  function choose(fn) { return () => { fn(); closePop(); renderTools(); }; }
  function openStroke(b) {
    popover(b, h("div", {}, h("div", { class: "pop-title" }, "选择动作"),
      list.map((x) => menuItem({ label: x.name, sub: x.calibrated ? "已用复核数据校准权重" : null, on: x.stroke === draft.stroke, onClick: choose(() => { draft.stroke = x.stroke; }) }))));
  }
  function openHand(b) {
    popover(b, h("div", {}, Object.entries(HAND).map(([k, v]) =>
      menuItem({ label: v, on: draft.hand === k, onClick: choose(() => { draft.hand = k; }) }))));
  }
  function openFps(b) {
    const custom = h("input", { class: "input", type: "number", min: "30", max: "2000", step: "1", placeholder: "其他帧率，如 960" });
    const pop = popover(b, h("div", {},
      h("div", { class: "pop-title" }, "拍摄帧率"),
      menuItem({ label: "自动判断", sub: "慢动作被导出成 30 帧时，系统会自动识别", on: !draft.fps, onClick: choose(() => { draft.fps = null; }) }),
      [120, 240].map((f) => menuItem({ label: `${f} 帧/秒`, sub: f === 240 ? "多数手机的慢动作" : null, on: draft.fps === f, onClick: choose(() => { draft.fps = f; }) })),
      h("div", { class: "pop-sep" }),
      h("div", { class: "pop-form" }, custom,
        h("button", { class: "btn", type: "button", onclick: choose(() => { const v = Number(custom.value); if (v >= 30) draft.fps = v; }) }, "使用这个帧率"))));
    if (pop && [120, 240].indexOf(draft.fps) < 0 && draft.fps) custom.value = draft.fps;
  }
  async function openStudent(b) {
    const q = h("input", { class: "input", placeholder: "搜索姓名或学号" });
    const results = h("div", {});
    const id = h("input", { class: "input", placeholder: "学号（必填）" });
    const name = h("input", { class: "input", placeholder: "姓名" });
    const cls = h("input", { class: "input", placeholder: "班级" });
    const pop = popover(b, h("div", { style: { width: "300px" } },
      h("div", { class: "pop-form" }, q), results,
      h("div", { class: "pop-sep" }),
      menuItem({ label: "不记入档案", sub: "只看这一次的分析", on: !draft.student, onClick: choose(() => { draft.student = null; }) }),
      h("div", { class: "pop-sep" }),
      h("div", { class: "pop-title" }, "新学生"),
      h("div", { class: "pop-form" }, id, name, cls,
        h("button", { class: "btn", type: "button", onclick: () => {
          if (!id.value.trim()) { id.focus(); return; }
          draft.student = { id: id.value.trim(), name: name.value.trim(), class_name: cls.value.trim() };
          closePop(); renderTools();
        } }, "记入这名学生"))));
    if (!pop) return;
    let all = [];
    try { all = await api("/api/students"); } catch { /* 没有权限或服务不可用时只显示新建 */ }
    const draw = () => {
      const k = q.value.trim();
      const hits = all.filter((s) => !k || (s.name || "").includes(k) || s.id.includes(k) || (s.class_name || "").includes(k)).slice(0, 6);
      results.replaceChildren(...hits.map((s) => menuItem({
        label: s.name || s.id, sub: [s.id, s.class_name].filter(Boolean).join("，"),
        on: draft.student && draft.student.id === s.id,
        onClick: choose(() => { draft.student = { id: s.id, name: s.name, class_name: s.class_name }; draft.hand = s.handedness || draft.hand; }),
      })));
    };
    q.addEventListener("input", draw);
    draw();
    q.focus();
  }

  function take(f, which) {
    if (!f) return;
    if (!/\.(mp4|mov|m4v|avi|mkv|webm|npz)$/i.test(f.name)) { toast("请选择视频文件（mp4、mov 等）"); return; }
    draft[which] = f;
    renderFiles(); renderTools();
  }
  drop.addEventListener("click", () => fileInput.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  fileInput.addEventListener("change", () => take(fileInput.files[0], "side"));
  backInput.addEventListener("change", () => take(backInput.files[0], "back"));
  composer.addEventListener("dragover", (e) => { e.preventDefault(); composer.classList.add("drag"); });
  composer.addEventListener("dragleave", () => composer.classList.remove("drag"));
  composer.addEventListener("drop", (e) => {
    e.preventDefault(); composer.classList.remove("drag");
    const fs = [...e.dataTransfer.files];
    if (!draft.side) take(fs[0], "side"); else take(fs[0], "back");
    if (fs[1] && !draft.back) take(fs[1], "back");
  });
  send.addEventListener("click", () => submit(list));

  root.replaceChildren(h("div", { class: "home" }, h("div", { class: "home-inner" },
    h("div", { class: "greet" }, h("span", { class: "brand-mark", html: ICONS.mark }), h("h1", {}, `${greeting()}，今天看哪一拍？`)),
    composer,
    h("p", { class: "composer-note" }, "侧面机位、全身入画、120 帧以上慢动作效果最好。视频只用于本次分析和学生档案。"),
    h("div", { class: "suggest" },
      h("button", { type: "button", onclick: () => trySample(ctx) }, icon("sparkle"), "用示例动作体验一次"),
      h("button", { type: "button", onclick: shootingGuide }, icon("camera"), "怎么拍视频"),
      h("button", { type: "button", onclick: () => { location.hash = "#/class"; } }, icon("chart"), "看班级总览")))));
  renderFiles(); renderTools();
}

function submit(list) {
  if (!draft.side) return;
  const fd = new FormData();
  fd.append("side", draft.side);
  if (draft.back) fd.append("back", draft.back);
  fd.append("stroke", draft.stroke);
  fd.append("handedness", draft.hand);
  if (draft.fps) fd.append("capture_fps", String(draft.fps));
  if (draft.student) {
    fd.append("student_id", draft.student.id);
    if (draft.student.name) fd.append("student_name", draft.student.name);
    if (draft.student.class_name) fd.append("class_name", draft.student.class_name);
  }
  pending = {
    you: { side: { name: draft.side.name, size: draft.side.size }, back: draft.back ? { name: draft.back.name, size: draft.back.size } : null,
      stroke_name: strokeName(list, draft.stroke), hand: draft.hand, fps: draft.fps, student: draft.student },
    progress: 0, jobId: null, error: null, listeners: new Set(),
  };
  const p = pending;
  const emit = () => p.listeners.forEach((fn) => fn());
  upload("/api/analyses", fd, (f) => { p.progress = f; emit(); })
    .then((r) => { p.jobId = r.job_id; emit(); window.dispatchEvent(new Event("peskill:jobs")); })
    .catch((e) => { p.error = e; emit(); });
  resetDraft();
  location.hash = "#/job/new";
}

async function trySample(ctx) {
  try {
    const r = await api("/api/demo/sample", { method: "POST", json: {} });
    pending = { you: { sample: true, flaws: r.flaws, stroke_name: "正手高远球", hand: "right" }, progress: 1, jobId: r.job_id, listeners: new Set() };
    window.dispatchEvent(new Event("peskill:jobs"));
    location.hash = "#/job/new";
  } catch (e) { toast(e.message); }
  void ctx;
}

export function shootingGuide() {
  modal("怎么拍视频", h("div", { class: "prose" },
    h("ul", {},
      h("li", {}, "手机横放在三脚架上，放在持拍手一侧的正侧面，距离 4 到 6 米，高度约 1.2 米。"),
      h("li", {}, "举拍时的球拍和双脚都要在画面里，背景尽量简单，不要逆光。"),
      h("li", {}, "用 120 或 240 帧/秒慢动作拍，一段视频里可以连续击球 3 到 5 次，每次之间停两三秒。"),
      h("li", {}, "传文件请用数据线、网盘或隔空投送，不要用微信发送，微信会把慢动作压成 30 帧。"),
      h("li", {}, "拍摄前请出镜同学签署知情同意书。")),
    h("p", { class: "muted" }, "身后机位可选：放在球员正后方 3 到 5 米，两台手机同时开始录。")),
    [h("button", { class: "btn primary", type: "button", onclick: closeModal }, "知道了")]);
}

// ======================================================================
// 分析进度
// ======================================================================
export function jobView(root, ctx, jobId) {
  let p = null;
  if (jobId === "new") {
    if (!pending) { location.hash = "#/"; return; }
    p = pending;
  } else {
    p = { you: null, progress: 1, jobId, listeners: new Set() };
  }
  const you = h("div", { class: "you" });
  const body = h("div", { class: "reply-body" });
  const thread = h("div", { class: "thread" }, you, h("div", { class: "reply" }, h("span", { class: "brand-mark", html: ICONS.mark }), body));
  root.replaceChildren(h("div", { class: "page" }, thread));
  if (p.you) you.replaceChildren(youBubble(p.you));

  const steps = [];            // {text, done}
  let timer = null, stopped = false, lastMsg = null;
  const stepsEl = h("div", { class: "steps" });
  const bar = h("div", { class: "bar" }, h("i", { style: { width: "0%" } }));
  body.replaceChildren(stepsEl, bar);

  function setStep(text) {
    if (text === lastMsg || !text) return;
    steps.forEach((s) => { s.done = true; });
    steps.push({ text, done: false });
    lastMsg = text;
  }
  function draw(frac) {
    stepsEl.replaceChildren(...steps.map((s) => h("div", { class: `step${s.done ? " done" : ""}` },
      s.done ? icon("check") : h("span", { class: "spin" }), s.text)));
    bar.firstChild.style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
  }

  function onPending() {
    if (p.error) { fail({ error: p.error.message, error_code: "UPLOAD" }); return; }
    if (!p.jobId) {
      const pct = Math.round(p.progress * 100);
      if (steps.length && !steps[steps.length - 1].done && steps[steps.length - 1].text.startsWith("上传视频")) steps[steps.length - 1].text = `上传视频 ${pct}%`;
      else setStep(`上传视频 ${pct}%`);
      lastMsg = null;
      draw(p.progress * 0.15);
      return;
    }
    if (!timer && !stopped) { history.replaceState(null, "", `#/job/${p.jobId}`); poll(); }
  }
  async function poll() {
    if (stopped) return;
    let j;
    try { j = await api(`/api/jobs/${p.jobId}`); }
    catch (e) {
      if (e instanceof ApiError && e.status === 404) { fail({ error: "找不到这个分析任务，可能服务已重启并清理了记录。" }); return; }
      timer = setTimeout(poll, 2000); return;
    }
    if (!p.you) {
      p.you = { sample: j.sample, side: j.side_name ? { name: j.side_name } : null, stroke_name: (await standards().then((l) => strokeName(l, j.stroke)).catch(() => null)),
        student: j.student_name || j.student_id ? { name: j.student_name, id: j.student_id } : null };
      you.replaceChildren(youBubble(p.you));
    }
    if (j.status === "queued") setStep("排队等待分析");
    else if (j.message) setStep(j.message);
    if (j.status === "done") {
      steps.forEach((s) => { s.done = true; }); draw(1);
      window.dispatchEvent(new Event("peskill:jobs"));
      const data = await api(`/api/analyses/${j.session_id}`);
      history.replaceState(null, "", `#/a/${j.session_id}`);
      ctx.setActive(`#/a/${j.session_id}`);
      if (pending === p) pending = null;
      you.replaceChildren(youBubble(youFromReport(data)));
      body.replaceChildren(...renderReport(data, ctx));
      return;
    }
    if (j.status === "failed") { fail(j); return; }
    draw(0.15 + 0.85 * (j.progress || 0));
    timer = setTimeout(poll, 900);
  }
  function fail(j) {
    stopped = true;
    window.dispatchEvent(new Event("peskill:jobs"));
    if (pending === p) pending = null;
    const noStroke = j.error_code === "NO_STROKE";
    body.replaceChildren(
      h("h2", { style: { marginTop: "0" } }, noStroke ? "这段视频里没有找到可以分析的击球" : "这次没能完成分析"),
      h("div", { class: "notice bad" }, icon("alert"), h("span", {}, j.error || "未知错误")),
      h("div", { class: "actions" },
        h("a", { class: "btn primary", href: "#/" }, "重新选择视频"),
        h("button", { class: "btn", type: "button", onclick: shootingGuide }, icon("camera"), "看拍摄要求")));
  }

  p.listeners.add(onPending);
  onPending();
  return () => { stopped = true; clearTimeout(timer); p.listeners.delete(onPending); };
}

function youFromReport(data) {
  const inp = data.report.input || {};
  return {
    side: inp.side_name || inp.side ? { name: inp.side_name || inp.side } : null,
    back: inp.back_name || inp.back ? { name: inp.back_name || inp.back } : null,
    stroke_name: data.report.stroke_name, hand: inp.handedness, fps: inp.capture_fps,
    fpsAssumed: inp.capture_fps_assumed, sample: inp.sample,
    student: data.student_id ? { id: data.student_id, name: data.student_name } : null, day: data.day,
  };
}

function youBubble(y) {
  const chips = [];
  if (y.sample) chips.push(h("div", { class: "file-chip" }, icon("sparkle"),
    h("div", {}, h("div", { class: "fc-name" }, "示例动作（合成数据）"), h("div", { class: "fc-sub" }, "不是真人视频，用来体验分析流程"))));
  if (y.side && !y.sample) chips.push(h("div", { class: "file-chip" }, icon("film"),
    h("div", {}, h("div", { class: "fc-name", title: y.side.name }, y.side.name), h("div", { class: "fc-sub" }, y.side.size ? `侧面机位，${fmtSize(y.side.size)}` : "侧面机位"))));
  if (y.back) chips.push(h("div", { class: "file-chip" }, icon("film"),
    h("div", {}, h("div", { class: "fc-name", title: y.back.name }, y.back.name), h("div", { class: "fc-sub" }, "身后机位"))));
  const meta = [y.stroke_name, y.hand ? HAND[y.hand] : null,
    y.fps ? `${Math.round(y.fps)} 帧/秒${y.fpsAssumed ? "（推测）" : ""}` : null,
    y.student ? (y.student.name || y.student.id) : null, y.day ? fmtDay(y.day) : null].filter(Boolean);
  return h("div", { class: "you-bubble" }, chips, meta.length ? h("div", { class: "you-meta" }, meta.map((m) => h("span", { class: "pill" }, m))) : null);
}

// ======================================================================
// 报告
// ======================================================================
export async function reportView(root, ctx, sid) {
  root.replaceChildren(h("div", { class: "page" }, h("div", { class: "steps" }, h("div", { class: "step" }, h("span", { class: "spin" }), "正在打开报告"))));
  let data;
  try { data = await api(`/api/analyses/${sid}`); }
  catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }
  root.replaceChildren(h("div", { class: "page" }, h("div", { class: "thread" },
    h("div", { class: "you" }, youBubble(youFromReport(data))),
    h("div", { class: "reply" }, h("span", { class: "brand-mark", html: ICONS.mark }), h("div", { class: "reply-body" }, renderReport(data, ctx))))));
}

function renderReport(data, ctx) {
  const r = data.report;
  const out = [];
  const media = data.media_urls || {};
  const inds = r.indicators || [];
  const count = (st) => inds.filter((i) => i.status === st).length;
  const measured = inds.length - count("不可测");

  // 拍摄质量提示
  const q = (r.quality && r.quality.items) || [];
  q.filter((it) => it.level !== "info" || q.length <= 3).forEach((it) => {
    out.push(h("div", { class: `notice${it.level === "info" ? " info" : it.level === "error" ? " bad" : ""}` },
      icon(it.level === "info" ? "info" : "alert"),
      h("span", {}, it.message, it.hint ? h("span", { class: "hint" }, it.hint) : null)));
  });

  // 总分
  const latestReview = (data.reviews || []).slice(-1)[0];
  const ideal = r.ideal_self || {};
  const side = [];
  if (latestReview && latestReview.total_override !== null) side.push(h("span", {}, "教师复核 ", h("b", { class: "num" }, fmtScore(latestReview.total_override))));
  if (ideal.total_after !== null && ideal.total_after !== undefined && ideal.total_after > (r.total ?? 0) + 0.05)
    side.push(h("span", {}, "按建议改正后预计 ", h("b", { class: "num" }, fmtScore(ideal.total_after))));
  side.push(h("span", {}, `已测 ${measured} 项指标，覆盖 ${Math.round((r.coverage || 0) * 100)}%`));
  if ((r.strokes || []).length > 1) side.push(h("span", {}, `视频里共 ${r.strokes.length} 次击球，展示总分居中的一次`));
  out.push(h("div", { class: "score" },
    h("div", { class: "score-num num", "aria-label": `总分 ${fmtScore(r.total)}` }, fmtScore(r.total), h("small", {}, "/ 100")),
    h("div", { class: "score-side" }, side)));
  if (r.input && r.input.sample) out.push(h("p", {}, h("span", { class: "pill accent" }, "示例动作：由程序合成，不是真人视频")));

  // 概述
  const issues = r.issues || [];
  const para = [`这次一共测了 ${measured} 项指标：${count("达标")} 项达标，${count("接近")} 项接近标准，${count("需改进")} 项需要改进。`];
  if (issues.length) para.push(`最需要先改的是“${issues[0].name}”，出现在${issues[0].phase_name}阶段。`);
  else para.push("各项指标都在标准范围内，保持这个动作，下一步可以加快挥拍速度。");
  const rec = (r.consistency && r.consistency.recurring_issues) || [];
  if (rec.length) para.push(`这段视频的 ${r.consistency.n} 次击球里，“${rec.map((x) => x.name).join("”“")}”反复出现，是稳定的问题，比偶尔出现的更值得练。`);
  out.push(h("div", { class: "prose" }, h("p", {}, para.join(""))));

  // 最需要改的地方
  if (issues.length) {
    out.push(h("h2", {}, "最需要改的地方"));
    issues.slice(0, 3).forEach((it, k) => {
      const img = h("div", {});
      const key = `keyframe_${k + 1}`;
      if (media[key]) {
        mediaSrc(media[key]).then((src) => img.replaceChildren(h("img", { src, alt: `${it.name}的画面`, loading: "lazy" }))).catch(() => {});
      }
      const val = it.value === null ? "—" : fmtValue(it.value, it.unit);
      out.push(h("div", { class: "issue" },
        h("div", {},
          h("div", { class: "issue-head" }, h("span", { class: "issue-no num" }, `${k + 1}`), h("span", { class: "issue-title" }, it.name)),
          h("div", { class: "issue-tags" }, h("span", { class: "pill" }, `${it.phase_name}阶段`),
            it.low_confidence ? h("span", { class: "pill warn", title: it.note || "" }, "可信度较低") : null),
          h("dl", {},
            h("div", {}, h("dt", {}, "测得与标准"), h("dd", { class: "num" }, `${val}，标准 ${rangeText(it.range, it.unit)}`)),
            it.cause ? h("div", {}, h("dt", {}, "常见原因"), h("dd", {}, it.cause)) : null,
            it.drill ? h("div", {}, h("dt", {}, "怎么练"), h("dd", {}, it.drill)) : null)),
        img));
    });
  }

  // 理想的你
  const vids = [["ideal_self", "理想的你", "左边是你的动作，右边只修正了上面的问题，其余保持你自己的节奏。"],
    ["overlay", "骨架叠加", "原视频叠加识别出的关键点，标出了问题出现的时刻。"]].filter(([k]) => media[k]);
  if (vids.length || ideal.note) {
    out.push(h("h2", {}, "理想的你"));
    if (vids.length) {
      const frame = h("div", { class: "media-frame" });
      const cap = h("p", { class: "caption" });
      const tabs = h("div", { class: "tabs", role: "tablist" });
      const show = (i) => {
        tabs.querySelectorAll("button").forEach((b, j) => b.classList.toggle("on", i === j));
        cap.textContent = vids[i][2];
        frame.replaceChildren(h("div", { class: "steps", style: { padding: "18px", color: "#ccc" } }, h("div", { class: "step" }, h("span", { class: "spin" }), "加载视频")));
        mediaSrc(media[vids[i][0]]).then((src) => frame.replaceChildren(
          h("video", { src, controls: true, playsinline: true, preload: "metadata", loop: true }))).catch((e) => frame.replaceChildren(errorBox(e)));
      };
      vids.forEach(([, label], i) => tabs.append(h("button", { type: "button", role: "tab", onclick: () => show(i) }, label)));
      out.push(vids.length > 1 ? tabs : null, frame, cap);
      show(0);
    }
    if (ideal.note) out.push(h("p", { class: "caption" }, ideal.note));
  }

  // 动作分期
  if (r.phases && Object.keys(r.phases).length) {
    out.push(h("h2", {}, "动作分期"));
    out.push(h("div", { class: "timeline" }, phaseTimeline(r.phases, r.contact_frame, r.phase_scores, r.fps)));
    out.push(h("p", { class: "caption" }, "黑色竖线是击球瞬间。各阶段下方是该阶段得分和用时。"));
  }

  // 多次击球
  if ((r.strokes || []).length > 1) {
    out.push(h("h2", {}, `这段视频里的 ${r.strokes.length} 次击球`));
    out.push(h("div", { class: "chart" }, strokeBars(r.strokes)));
    const c = r.consistency || {};
    if (c.std_total !== null && c.std_total !== undefined) out.push(h("p", { class: "caption" }, `平均 ${fmtScore(c.mean_total)} 分，波动 ${fmtScore(c.std_total)} 分。橙色是上面展示的那一次。`));
  }

  // 全部指标
  out.push(indicatorTable(r));

  // 教师复核
  out.push(reviewBlock(data, ctx));

  // 操作
  const actions = h("div", { class: "actions" },
    h("button", { class: "btn", type: "button", onclick: async () => {
      try { await navigator.clipboard.writeText(await api(`/api/analyses/${data.session_id}/text`)); toast("文字报告已复制"); }
      catch { toast("复制失败，请检查浏览器权限"); }
    } }, icon("copy"), "复制文字报告"),
    data.student_id ? h("a", { class: "btn", href: `#/s/${encodeURIComponent(data.student_id)}` }, icon("user"), "查看学生档案") : null,
    h("button", { class: "btn ghost", type: "button", onclick: () => {
      resetDraft();
      if (data.student_id) presetStudent({ id: data.student_id, name: data.student_name, class_name: data.class_name });
      location.hash = "#/";
    } }, icon("refresh"), data.student_id ? "给这名学生再测一次" : "再测一次"));
  out.push(actions);
  return out;
}

function rangeText(range, unit) {
  if (!range || range.length < 2) return "—";
  const f = (v) => (Math.abs(v) >= 10 ? Number(v).toFixed(0) : Number(v).toFixed(2).replace(/\.?0+$/, ""));
  return `${f(range[0])} 到 ${f(range[1])}${unit ? (unit === "°" ? "°" : ` ${unit}`) : ""}`;
}

function indicatorTable(r) {
  const order = ["preparation", "backswing", "acceleration", "contact", "follow_through", "effect"];
  const byPhase = {};
  (r.indicators || []).forEach((i) => { (byPhase[i.phase] = byPhase[i.phase] || []).push(i); });
  const rows = [];
  order.filter((p) => byPhase[p]).forEach((p) => {
    rows.push(h("tr", { class: "group" }, h("td", { colspan: "4" }, byPhase[p][0].phase_name)));
    byPhase[p].forEach((i) => rows.push(h("tr", {},
      h("td", {}, i.name, i.note ? h("div", { class: "faint", style: { fontSize: "12.5px" } }, i.note) : null),
      h("td", { class: "r num" }, i.value === null ? "—" : fmtValue(i.value, i.unit)),
      h("td", { class: "num muted" }, rangeText(i.range, i.unit)),
      h("td", {}, h("span", { class: "status" }, h("span", { class: `dot ${STATUS_CLASS[i.status] || "none"}` }), i.status,
        i.low_confidence ? h("span", { class: "faint" }, "，可信度低") : null)))));
  });
  return h("details", { class: "more" },
    h("summary", {}, `全部 ${(r.indicators || []).length} 项指标`, h("span", { html: ICONS.chevron })),
    h("div", { class: "tbl-wrap" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "指标"), h("th", { class: "r" }, "测得"), h("th", {}, "标准"), h("th", {}, "结果"))),
      h("tbody", {}, rows))),
    r.standard_status ? h("p", { class: "caption" }, `技术标准 ${r.standard_version}：${r.standard_status}`) : null);
}

// 数据库里是 UTC 时间（YYYY-MM-DD HH:MM:SS），按浏览器所在时区显示
function localTime(utc) {
  const d = new Date(`${utc.replace(" ", "T")}Z`);
  if (Number.isNaN(d.getTime())) return utc.slice(0, 16);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}月${d.getDate()}日 ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function reviewBlock(data, ctx) {
  const score = h("input", { class: "input num", type: "number", min: "0", max: "100", step: "0.5", placeholder: "如 82" });
  const comment = h("textarea", { class: "input", placeholder: "评语，比如：引拍到位了，击球点还要再往前" });
  const who = h("input", { class: "input", placeholder: "复核人", value: "教师" });
  const list = h("div", { class: "review-list" });
  const drawList = (reviews) => list.replaceChildren(...reviews.slice().reverse().map((rv) => h("div", { class: "review-item" },
    h("div", {}, h("b", {}, rv.reviewer || "教师"), rv.total_override !== null ? `，复核总分 ${fmtScore(rv.total_override)}` : "",
      h("span", { class: "faint" }, rv.created ? `，${localTime(rv.created)}` : "")),
    rv.comment ? h("div", { class: "muted" }, rv.comment) : null)));
  drawList(data.reviews || []);
  const submitBtn = h("button", { class: "btn primary", type: "button" }, "提交复核");
  submitBtn.addEventListener("click", async () => {
    const v = score.value === "" ? null : Number(score.value);
    if (v !== null && (v < 0 || v > 100)) { toast("复核总分应在 0 到 100 之间"); return; }
    if (v === null && !comment.value.trim()) { toast("请填写复核总分或评语"); return; }
    submitBtn.disabled = true;
    try {
      await api(`/api/analyses/${data.session_id}/reviews`, { method: "POST", json: { reviewer: who.value.trim() || "教师", total_override: v, comment: comment.value.trim() } });
      const fresh = await api(`/api/analyses/${data.session_id}`);
      drawList(fresh.reviews || []);
      score.value = ""; comment.value = "";
      toast("复核已保存");
      ctx.refreshRecents();
    } catch (e) { toast(e.message); }
    submitBtn.disabled = false;
  });
  const open = (data.reviews || []).length > 0;
  return h("details", { class: "more", open },
    h("summary", {}, (data.reviews || []).length ? `教师复核（${data.reviews.length}）` : "教师复核", h("span", { html: ICONS.chevron })),
    h("p", { class: "muted", style: { margin: "6px 0 14px" } }, "复核分会进入学生档案；复核满 10 条后，可以用这些分数校准评分权重。"),
    h("div", { class: "review-form" },
      h("div", { class: "field" }, h("label", {}, "复核总分"), score),
      h("div", { class: "field" }, h("label", {}, "评语"), comment),
      h("div", { class: "field" }, h("label", {}, "复核人"), who),
      h("div", { style: { alignSelf: "end" } }, submitBtn)),
    list);
}
