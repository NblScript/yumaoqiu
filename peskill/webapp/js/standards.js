// 技术标准库
import { api } from "./api.js";
import { h, errorBox } from "./ui.js";

const ORDER = ["preparation", "backswing", "acceleration", "contact", "follow_through", "effect"];
const NEEDS = { racket: "球拍关键点模型", shuttle: "羽毛球轨迹或手动输入落点", standard_template: "标准动作模板" };
const PHASE = { preparation: "准备", backswing: "引拍", acceleration: "挥拍加速", contact: "击球", follow_through: "随挥", effect: "击球效果" };

function rangeText(r, unit) {
  const f = (v) => (Math.abs(v) >= 10 ? Number(v).toFixed(0) : String(Number(v)));
  return `${f(r[0])} 到 ${f(r[1])}${unit ? (unit === "°" ? "°" : ` ${unit}`) : ""}`;
}

export async function standardsView(root, ctx, stroke) {
  root.replaceChildren(h("div", { class: "page" }, h("div", { class: "steps" }, h("div", { class: "step" }, h("span", { class: "spin" }), "正在加载"))));
  let list, std;
  try {
    list = await api("/api/standards");
    const cur = stroke && list.some((x) => x.stroke === stroke) ? stroke : list[0].stroke;
    std = await api(`/api/standards/${cur}`);
  } catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }

  const byPhase = {};
  std.indicators.forEach((i) => { (byPhase[i.phase] = byPhase[i.phase] || []).push(i); });
  const cal = std.calibrated_weights || null;
  root.replaceChildren(h("div", { class: "page" },
    h("div", { class: "page-head" }, h("div", {},
      h("h1", {}, "技术标准"),
      h("p", { class: "lede" }, "每个动作拆成几个阶段，每个阶段有若干可测量的指标和合理区间。系统按这里的标准打分，并给出对应的错误原因和练习方法。"))),
    list.length > 1 ? h("div", { class: "tabs", role: "tablist" }, list.map((x) =>
      h("button", { type: "button", role: "tab", class: x.stroke === std.stroke ? "on" : "", onclick: () => { location.hash = `#/standards/${x.stroke}`; } }, x.name))) : null,
    h("div", { class: "notice info", style: { marginTop: "8px" } },
      h("span", {}, `版本 ${std.version}。${std.status}`, cal ? h("span", { class: "hint" }, "已启用教师复核数据校准后的权重。") : null)),
    ORDER.filter((p) => byPhase[p]).map((p) => [
      h("h2", {}, PHASE[p] || p, std.phase_weights[p] !== undefined ? h("span", { class: "faint", style: { fontFamily: "var(--sans)", fontSize: "14px", marginLeft: "10px" } }, `阶段权重 ${Math.round(std.phase_weights[p] * 100)}%`) : null),
      h("div", { class: "card", style: { padding: "4px 20px" } }, byPhase[p].map((i) => h("div", { class: "ind-row" },
        h("div", {}, h("div", {}, i.name),
          Object.values(i.errors || {}).length ? h("div", { class: "ind-errs" }, Object.values(i.errors).map((e) => e.name).join("；")) : null,
          (i.requires || []).length ? h("div", { class: "ind-errs" }, "需要额外数据：", i.requires.map((r) => NEEDS[r] || r).join("、")) : null),
        h("div", { class: "num muted" }, rangeText(i.range, i.unit)),
        h("div", { class: "num faint", style: { textAlign: "right" } }, `权重 ${cal && cal[i.id] !== undefined ? cal[i.id].toFixed(2) : i.weight}`))))])));
  void ctx;
}
