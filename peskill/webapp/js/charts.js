// 手绘 SVG 图表：成长曲线、动作分期时间轴、多次击球对比
import { fmtDay } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, text) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}
const C = { ink: "#22211e", ink2: "#5d5a53", ink3: "#928e85", line: "#e6e2d8", accent: "#c2613c", soft: "#efede5", good: "#4c7a55" };

// 成长曲线：系统总分实线，教师复核分空心点
export function growthChart(points, { width = 720, height = 260 } = {}) {
  const pad = { l: 40, r: 18, t: 16, b: 34 };
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "历次测评总分变化" });
  const vals = points.flatMap((p) => [p.total, p.reviewed_total]).filter((v) => v !== null && v !== undefined);
  if (!vals.length) return svg;
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 8) / 10) * 10);
  const hi = 100;
  const W = width - pad.l - pad.r, H = height - pad.t - pad.b;
  const x = (i) => pad.l + (points.length === 1 ? W / 2 : (i * W) / (points.length - 1));
  const y = (v) => pad.t + H - ((v - lo) / (hi - lo)) * H;
  for (let g = lo; g <= hi; g += 10) {
    if ((g - lo) % (hi - lo > 40 ? 20 : 10)) continue;
    svg.append(s("line", { x1: pad.l, x2: width - pad.r, y1: y(g), y2: y(g), stroke: C.line, "stroke-width": 1 }));
    svg.append(s("text", { x: pad.l - 10, y: y(g) + 4, "text-anchor": "end", "font-size": 11, fill: C.ink3 }, g));
  }
  const pts = points.map((p, i) => [x(i), p.total]).filter(([, v]) => v !== null && v !== undefined);
  if (pts.length > 1) {
    const area = `M${pts[0][0]},${y(lo)} ` + pts.map(([px, v]) => `L${px},${y(v)}`).join(" ") + ` L${pts[pts.length - 1][0]},${y(lo)} Z`;
    svg.append(s("path", { d: area, fill: C.accent, opacity: 0.07 }));
    svg.append(s("path", { d: "M" + pts.map(([px, v]) => `${px},${y(v)}`).join(" L"), fill: "none", stroke: C.ink, "stroke-width": 1.8, "stroke-linejoin": "round" }));
  }
  pts.forEach(([px, v], i) => {
    const c = s("circle", { cx: px, cy: y(v), r: i === pts.length - 1 ? 4.5 : 3.2, fill: i === pts.length - 1 ? C.accent : C.ink });
    c.append(s("title", {}, `${v.toFixed(1)} 分`));
    svg.append(c);
  });
  points.forEach((p, i) => {
    if (p.reviewed_total === null || p.reviewed_total === undefined) return;
    svg.append(s("circle", { cx: x(i), cy: y(p.reviewed_total), r: 5, fill: "#fff", stroke: C.accent, "stroke-width": 1.8 }));
  });
  const step = Math.max(1, Math.ceil(points.length / 6));
  points.forEach((p, i) => {
    if (i % step && i !== points.length - 1) return;
    svg.append(s("text", { x: x(i), y: height - 10, "text-anchor": "middle", "font-size": 11, fill: C.ink3 }, fmtDay(p.day)));
  });
  return svg;
}

// 动作分期：各阶段按时长排成一条，标出击球瞬间和阶段得分
const PHASE_ORDER = ["preparation", "backswing", "acceleration", "contact", "follow_through"];
const PHASE_FILL = { preparation: "#ece9e1", backswing: "#ddd8cc", acceleration: "#cfc8b8", contact: "#c2613c", follow_through: "#e3ddd1" };

export function phaseTimeline(phases, contactFrame, phaseScores, fps, { width = 720 } = {}) {
  const height = 96;
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "动作分期时间轴" });
  const list = PHASE_ORDER.filter((k) => phases[k]).map((k) => ({ k, ...phases[k] }));
  if (!list.length) return svg;
  const start = list[0].start_frame, end = list[list.length - 1].end_frame;
  const span = Math.max(1, end - start);
  const minW = 124;
  const raw = list.map((p) => Math.max(1, p.end_frame - p.start_frame));
  const total = raw.reduce((a, b) => a + b, 0);
  let widths = raw.map((r) => Math.max(minW, (r / total) * width));
  const scale = width / widths.reduce((a, b) => a + b, 0);
  widths = widths.map((w) => w * scale);
  let xx = 0;
  list.forEach((p, i) => {
    const w = widths[i];
    const isContact = p.k === "contact";
    svg.append(s("rect", { x: xx + 1, y: 14, width: Math.max(2, w - 2), height: 22, rx: 6, fill: PHASE_FILL[p.k] }));
    svg.append(s("text", { x: xx + w / 2, y: 58, "text-anchor": "middle", "font-size": 13, fill: isContact ? C.accent : C.ink }, p.name));
    const sc = phaseScores ? phaseScores[p.k] : null;
    const dur = ((p.end_frame - p.start_frame) / fps).toFixed(2);
    svg.append(s("text", { x: xx + w / 2, y: 78, "text-anchor": "middle", "font-size": 11.5, fill: C.ink3 },
      sc !== null && sc !== undefined ? `${Math.round(sc)} 分，${dur} 秒` : `${dur} 秒`));
    xx += w;
  });
  // 击球瞬间
  let acc = 0, cx = null;
  list.forEach((p, i) => {
    if (cx === null && contactFrame >= p.start_frame && contactFrame <= p.end_frame) {
      cx = acc + ((contactFrame - p.start_frame) / Math.max(1, p.end_frame - p.start_frame)) * widths[i];
    }
    acc += widths[i];
  });
  if (cx !== null) {
    svg.append(s("line", { x1: cx, x2: cx, y1: 6, y2: 44, stroke: C.ink, "stroke-width": 1.5 }));
    svg.append(s("circle", { cx, cy: 6, r: 3.5, fill: C.ink }));
  }
  void span;
  return svg;
}

// 多次击球：每次的总分
export function strokeBars(strokes, { width = 720 } = {}) {
  const rowH = 30, height = strokes.length * rowH + 8;
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "各次击球总分" });
  const labelW = 70, valW = 52, W = width - labelW - valW;
  strokes.forEach((st, i) => {
    const y = i * rowH + 6;
    const v = st.total ?? 0;
    svg.append(s("text", { x: 0, y: y + 15, "font-size": 13, fill: st.main ? C.ink : C.ink2 }, `第 ${st.index} 次`));
    svg.append(s("rect", { x: labelW, y: y + 4, width: W, height: 12, rx: 6, fill: C.soft }));
    svg.append(s("rect", { x: labelW, y: y + 4, width: Math.max(4, (v / 100) * W), height: 12, rx: 6, fill: st.main ? C.accent : C.ink2 }));
    svg.append(s("text", { x: width, y: y + 15, "text-anchor": "end", "font-size": 13, fill: C.ink }, st.total === null ? "—" : st.total.toFixed(1)));
  });
  return svg;
}
