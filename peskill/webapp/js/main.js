// 入口：页面切换、侧栏最近测评、连接状态、设置
import { api, getToken, setToken, ApiError } from "./api.js";
import { h, hydrateIcons, dayGroup, fmtDay, fmtScore, modal, closeModal, toast } from "./ui.js";
import { homeView, jobView, reportView, resetDraft } from "./analysis.js";
import { studentsView, profileView, classView } from "./people.js";
import { standardsView } from "./standards.js";

const view = document.getElementById("view");
const app = document.getElementById("app");
const main = document.getElementById("main");
const recentsEl = document.getElementById("recents");
let cleanup = null;
let activeHash = location.hash;

const ROUTES = [
  [/^#?\/?$/, homeView, ""],
  [/^#\/job\/([\w-]+)$/, jobView, ""],
  [/^#\/a\/(\d+)$/, reportView, ""],
  [/^#\/students$/, studentsView, "students"],
  [/^#\/s\/(.+)$/, profileView, "students"],
  [/^#\/class(?:\/(.+))?$/, classView, "class"],
  [/^#\/standards(?:\/(.+))?$/, standardsView, "standards"],
];

const ctx = {
  refreshRecents: () => refreshRecents(),
  setActive: (hash) => { activeHash = hash; markRecents(); },
};

async function route() {
  if (cleanup) { try { cleanup(); } catch { /* 忽略 */ } cleanup = null; }
  const hash = location.hash || "#/";
  activeHash = hash;
  let found = null;
  for (const [re, fn, nav] of ROUTES) {
    const m = hash.match(re);
    if (m) { found = [fn, m.slice(1).map((x) => (x === undefined ? undefined : decodeURIComponent(x))), nav]; break; }
  }
  if (!found) { location.hash = "#/"; return; }
  const [fn, params, nav] = found;
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("on", a.dataset.route === nav));
  app.classList.remove("side-open");
  document.getElementById("scrim").classList.add("hidden");
  main.scrollTop = 0;
  markRecents();
  try {
    const c = await fn(view, ctx, ...params);
    if (typeof c === "function") cleanup = c;
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) { askToken(); return; }
    view.replaceChildren(h("div", { class: "page" }, h("div", { class: "notice bad" }, e.message || String(e))));
  }
}

// ---------------- 侧栏：最近测评 ----------------
let jobTimer = null;
async function refreshRecents() {
  let rows = [], jobs = [];
  try { [rows, jobs] = await Promise.all([api("/api/analyses?limit=60"), api("/api/jobs")]); }
  catch (e) {
    if (e instanceof ApiError && e.status === 401) recentsEl.replaceChildren(h("div", { class: "recent-group" }, "需要访问令牌，点左下角设置"));
    return;
  }
  const items = [];
  if (jobs.length) {
    items.push(h("div", { class: "recent-group" }, "正在分析"));
    jobs.forEach((j) => items.push(h("a", { class: "recent", href: `#/job/${j.id}`, "data-hash": `#/job/${j.id}` },
      h("span", { class: "spin" }),
      h("span", { class: "recent-main" }, h("div", { class: "recent-title" }, j.student_name || j.student_id || "新的测评"),
        h("div", { class: "recent-sub" }, j.status === "queued" ? "排队中" : (j.message || "分析中"))),
      h("span", { class: "recent-score num" }, `${Math.round((j.progress || 0) * 100)}%`))));
  }
  let group = null;
  rows.forEach((r) => {
    const g = dayGroup(r.day);
    if (g !== group) { group = g; items.push(h("div", { class: "recent-group" }, g)); }
    const title = r.student_name || r.student_id || (r.total !== null ? "未记入档案" : "测评");
    const score = r.reviewed_total !== null ? r.reviewed_total : r.total;
    items.push(h("a", { class: "recent", href: `#/a/${r.session_id}`, "data-hash": `#/a/${r.session_id}`, title: `${title}，${r.stroke_name}` },
      h("span", { class: "recent-main" }, h("div", { class: "recent-title" }, title),
        h("div", { class: "recent-sub" }, `${r.stroke_name}，${fmtDay(r.day)}`)),
      h("span", { class: "recent-score num" }, fmtScore(score))));
  });
  if (!items.length) items.push(h("div", { class: "recent-group" }, "还没有测评，上传一段视频开始吧"));
  recentsEl.replaceChildren(...items);
  markRecents();
  clearTimeout(jobTimer);
  if (jobs.length) jobTimer = setTimeout(refreshRecents, 2500);
}
function markRecents() {
  recentsEl.querySelectorAll(".recent").forEach((a) => a.classList.toggle("on", a.dataset.hash === activeHash));
}
window.addEventListener("peskill:jobs", () => { setTimeout(refreshRecents, 300); });

// ---------------- 连接状态与设置 ----------------
async function health() {
  const el = document.getElementById("health");
  try {
    const hh = await api("/api/health");
    el.textContent = hh.pose_model_ready ? "服务正常" : "服务正常，姿态模型首次使用时下载";
  } catch { el.textContent = "连不上服务器"; }
}

function askToken() {
  const inp = h("input", { class: "input", type: "password", value: getToken(), placeholder: "管理员给的访问令牌", autocomplete: "off" });
  modal("设置", h("div", {},
    h("div", { class: "field" }, h("label", {}, "访问令牌"), inp),
    h("p", { class: "caption" }, "服务器设置了 PESKILL_API_TOKEN 时才需要填写，只保存在这台电脑的浏览器里。"),
    h("p", { class: "caption" }, "开发者接口文档：", h("a", { href: "/docs", target: "_blank", rel: "noopener" }, "/docs"))),
  [h("button", { class: "btn ghost", type: "button", onclick: closeModal }, "取消"),
    h("button", { class: "btn primary", type: "button", onclick: () => { setToken(inp.value.trim()); closeModal(); toast("已保存"); refreshRecents(); route(); } }, "保存")]);
}

// ---------------- 启动 ----------------
hydrateIcons();
document.getElementById("newBtn").addEventListener("click", () => { resetDraft(); if (location.hash === "#/" || location.hash === "") route(); else location.hash = "#/"; });
document.getElementById("settingsBtn").addEventListener("click", askToken);
document.getElementById("menuBtn").addEventListener("click", () => { app.classList.add("side-open"); document.getElementById("scrim").classList.remove("hidden"); });
document.getElementById("scrim").addEventListener("click", () => { app.classList.remove("side-open"); document.getElementById("scrim").classList.add("hidden"); });
window.addEventListener("hashchange", route);
route();
refreshRecents();
health();
