// 小工具：元素构建、图标、日期、弹出菜单、弹窗、提示

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;            // 仅用于本文件内的常量图标
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const S = (d, extra = "") =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" ${extra}>${d}</svg>`;

export const ICONS = {
  mark: `<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="10" cy="22" r="5.5" fill="#c2613c"/><path d="M13.5 18.5 27 7M11.5 16.5 19 4.5M15.5 20.5 28 14" stroke="#c2613c" stroke-width="2.4" stroke-linecap="round"/><path d="M19 4.5c4.5-.5 7.7.6 8 2.5M28 14c.4-3-.2-5.6-1-7" stroke="#c2613c" stroke-width="1.6" stroke-linecap="round" fill="none" opacity=".55"/></svg>`,
  plus: S('<path d="M12 5v14M5 12h14"/>', 'stroke-width="2.2"'),
  users: S('<circle cx="9" cy="8" r="3.2"/><path d="M3.5 19c.6-3.2 2.8-5 5.5-5s4.9 1.8 5.5 5"/><path d="M15.5 5.2a3.1 3.1 0 0 1 0 5.8M17.5 14.3c1.6.6 2.7 2.2 3 4.7"/>'),
  chart: S('<path d="M4 19V5M4 19h16"/><path d="m7.5 14 3.5-4 3 2.5 4.5-6"/>'),
  book: S('<path d="M5 4.5h9.5a3 3 0 0 1 3 3V20H8a3 3 0 0 1-3-3z"/><path d="M5 17a3 3 0 0 1 3-3h9.5"/>'),
  sliders: S('<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>'),
  menu: S('<path d="M4 7h16M4 12h16M4 17h10"/>'),
  film: S('<rect x="3.5" y="5" width="17" height="14" rx="2.5"/><path d="M8 5v14M16 5v14M3.5 9.5H8M3.5 14.5H8M16 9.5h4.5M16 14.5h4.5"/>'),
  upload: S('<path d="M12 15V4M7.5 8.5 12 4l4.5 4.5"/><path d="M5 14v3.5A2.5 2.5 0 0 0 7.5 20h9a2.5 2.5 0 0 0 2.5-2.5V14"/>'),
  arrowUp: S('<path d="M12 19V5M6 11l6-6 6 6"/>', 'stroke-width="2.2"'),
  x: S('<path d="M6 6l12 12M18 6 6 18"/>'),
  check: S('<path d="m5 12.5 4.5 4.5L19 7.5"/>', 'stroke-width="2.2"'),
  chevron: S('<path d="m6 9 6 6 6-6"/>'),
  alert: S('<path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4M12 17h.01"/>'),
  info: S('<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>'),
  user: S('<circle cx="12" cy="8.5" r="3.5"/><path d="M5 20c.8-3.8 3.6-6 7-6s6.2 2.2 7 6"/>'),
  hand: S('<path d="M8 11V5.5a1.5 1.5 0 0 1 3 0V11M11 10V4.5a1.5 1.5 0 0 1 3 0V10M14 10.5V6a1.5 1.5 0 0 1 3 0v7c0 4-2.5 7-6.5 7-2.5 0-4-1.2-5.5-3.5L3.2 13a1.5 1.5 0 0 1 2.5-1.6L8 14"/>'),
  gauge: S('<path d="M4.5 17a8 8 0 1 1 15 0"/><path d="m12 13 4-4"/>'),
  sparkle: S('<path d="M12 3.5 13.8 9l5.7 1.8-5.7 1.8L12 18.2l-1.8-5.6L4.5 10.8 10.2 9z"/>'),
  camera: S('<path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2l1.5-2h6l1.5 2h2A1.5 1.5 0 0 1 20 8.5v9A1.5 1.5 0 0 1 18.5 19h-13A1.5 1.5 0 0 1 4 17.5z"/><circle cx="12" cy="13" r="3.5"/>'),
  copy: S('<rect x="8" y="8" width="12" height="12" rx="2.5"/><path d="M16 8V6.5A2.5 2.5 0 0 0 13.5 4h-7A2.5 2.5 0 0 0 4 6.5v7A2.5 2.5 0 0 0 6.5 16H8"/>'),
  search: S('<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/>'),
  refresh: S('<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5v4h-4"/>'),
  pen: S('<path d="m14.5 5.5 4 4L8 20H4v-4z"/>'),
};

export function icon(name) {
  return h("span", { class: "ico", "aria-hidden": "true", style: { display: "inline-flex" }, html: ICONS[name] || "" });
}

export function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = ICONS[el.dataset.icon] || "";
    el.style.display = el.style.display || "inline-flex";
  });
}

// ---------------- 文字与日期 ----------------
export function fmtDay(day) {
  if (!day) return "";
  const [y, m, d] = day.split("-").map(Number);
  const now = new Date();
  return y === now.getFullYear() ? `${m}月${d}日` : `${y}年${m}月${d}日`;
}

export function dayGroup(day) {
  if (!day) return "更早";
  const d = new Date(`${day}T00:00:00`);
  const t = new Date(); t.setHours(0, 0, 0, 0);
  const diff = Math.round((t - d) / 86400000);
  if (diff <= 0) return "今天";
  if (diff === 1) return "昨天";
  if (diff < 7) return "最近 7 天";
  if (diff < 31) return "最近 30 天";
  return "更早";
}

export function greeting() {
  const hr = new Date().getHours();
  if (hr < 5) return "夜深了";
  if (hr < 11) return "早上好";
  if (hr < 13) return "中午好";
  if (hr < 18) return "下午好";
  return "晚上好";
}

export const fmtSize = (b) => (b > 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
export const fmtScore = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(1));

export function fmtValue(v, unit) {
  if (v === null || v === undefined) return "—";
  const n = Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2);
  return unit ? `${n}${unit === "°" ? "" : " "}${unit}` : n;
}

export const STATUS_CLASS = { 达标: "good", 接近: "warn", 需改进: "bad", 不可测: "none" };

// ---------------- 弹出菜单 ----------------
let openPop = null;
export function closePop() {
  if (openPop) { openPop.el.remove(); openPop.anchor.classList.remove("open"); openPop = null; }
}
export function popover(anchor, content) {
  if (openPop && openPop.anchor === anchor) { closePop(); return null; }
  closePop();
  const el = h("div", { class: "pop", role: "menu" }, content);
  document.body.append(el);
  const r = anchor.getBoundingClientRect();
  const w = el.offsetWidth, ht = el.offsetHeight;
  let left = Math.min(r.left, window.innerWidth - w - 12);
  let top = r.bottom + 6;
  if (top + ht > window.innerHeight - 12) top = Math.max(12, r.top - ht - 6);
  el.style.left = `${Math.max(12, left)}px`;
  el.style.top = `${top}px`;
  anchor.classList.add("open");
  openPop = { el, anchor };
  return el;
}
document.addEventListener("mousedown", (e) => {
  if (openPop && !openPop.el.contains(e.target) && !openPop.anchor.contains(e.target)) closePop();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closePop(); closeModal(); } });
window.addEventListener("resize", closePop);

export function menuItem({ label, sub, on, onClick }) {
  return h("button", { class: `pop-item${on ? " on" : ""}`, type: "button", role: "menuitemradio", "aria-checked": on ? "true" : "false", onclick: onClick },
    h("span", { class: "check", html: ICONS.check }),
    h("span", {}, label, sub ? h("small", {}, sub) : null));
}

// ---------------- 弹窗与提示 ----------------
let modalEl = null;
export function closeModal() { if (modalEl) { modalEl.remove(); modalEl = null; } }
export function modal(title, body, actions = []) {
  closeModal();
  const box = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
    h("h2", {}, title), body,
    actions.length ? h("div", { class: "modal-actions" }, actions) : null);
  modalEl = h("div", { class: "modal-back", onclick: (e) => { if (e.target === modalEl) closeModal(); } }, box);
  document.body.append(modalEl);
  const f = box.querySelector("input, textarea, button");
  if (f) f.focus();
  return box;
}

let toastTimer = null;
export function toast(msg) {
  document.querySelectorAll(".toast").forEach((t) => t.remove());
  const t = h("div", { class: "toast", role: "status" }, msg);
  document.body.append(t);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.remove(), 2600);
}

export function emptyState(title, text, action) {
  return h("div", { class: "empty" }, h("h3", {}, title), h("p", {}, text), action || null);
}

export function errorBox(err) {
  return h("div", { class: "notice bad" }, icon("alert"), h("span", {}, err.message || String(err)));
}
