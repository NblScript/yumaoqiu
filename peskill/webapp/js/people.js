// 学生档案、个人成长、班级总览
import { api } from "./api.js";
import { growthChart } from "./charts.js";
import { h, icon, fmtDay, fmtScore, emptyState, errorBox, toast } from "./ui.js";
import { presetStudent, resetDraft } from "./analysis.js";

function loading(root, text = "正在加载") {
  root.replaceChildren(h("div", { class: "page" }, h("div", { class: "steps" }, h("div", { class: "step" }, h("span", { class: "spin" }), text))));
}

async function makeDemo(btn, after) {
  btn.disabled = true;
  try { await api("/api/demo/populate", { method: "POST" }); toast("已生成演示班级（合成数据）"); after(); }
  catch (e) { toast(e.message); btn.disabled = false; }
}

// ---------------- 学生列表 ----------------
export async function studentsView(root, ctx) {
  loading(root);
  let students, recent;
  try { [students, recent] = await Promise.all([api("/api/students"), api("/api/analyses?limit=200")]); }
  catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }
  const stats = {};
  recent.forEach((r) => {
    if (!r.student_id) return;
    const s = (stats[r.student_id] = stats[r.student_id] || { n: 0, last: null, lastDay: null });
    s.n += 1;
    if (!s.lastDay || r.day >= s.lastDay) { s.lastDay = r.day; s.last = r.total; }
  });
  const q = h("input", { class: "input", placeholder: "搜索姓名、学号或班级", "aria-label": "搜索学生" });
  const body = h("tbody", {});
  const draw = () => {
    const k = q.value.trim();
    const hits = students.filter((s) => !k || [s.name, s.id, s.class_name].some((v) => (v || "").includes(k)));
    body.replaceChildren(...hits.map((s) => {
      const st = stats[s.id] || {};
      return h("tr", { class: "link", tabindex: "0", onclick: () => { location.hash = `#/s/${encodeURIComponent(s.id)}`; },
        onkeydown: (e) => { if (e.key === "Enter") location.hash = `#/s/${encodeURIComponent(s.id)}`; } },
        h("td", {}, h("div", {}, s.name || "未填姓名"), h("div", { class: "faint", style: { fontSize: "12.5px" } }, s.id)),
        h("td", { class: "muted" }, s.class_name || "—"),
        h("td", { class: "r num" }, st.n || 0),
        h("td", { class: "r num" }, fmtScore(st.last)),
        h("td", { class: "muted" }, st.lastDay ? fmtDay(st.lastDay) : "—"));
    }));
  };
  q.addEventListener("input", draw);
  const demoBtn = h("button", { class: "btn", type: "button" }, "生成演示班级");
  demoBtn.addEventListener("click", () => makeDemo(demoBtn, () => { ctx.refreshRecents(); studentsView(root, ctx); }));
  root.replaceChildren(h("div", { class: "page" },
    h("div", { class: "page-head" },
      h("div", {}, h("h1", {}, "学生档案"), h("p", { class: "lede" }, `${students.length} 名学生。每次测评都会记入个人档案，形成成长曲线。`)),
      h("div", { class: "search" }, icon("search"), q)),
    students.length
      ? h("div", { class: "card", style: { padding: "4px 12px" } }, h("div", { class: "tbl-wrap" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, h("th", {}, "学生"), h("th", {}, "班级"), h("th", { class: "r" }, "测评次数"), h("th", { class: "r" }, "最近总分"), h("th", {}, "最近测评"))),
        body)))
      : h("div", { class: "card" }, emptyState("还没有学生", "测评时在输入框下方选择“记入档案”，或者先生成一个演示班级看看效果。", demoBtn))));
  draw();
}

// ---------------- 个人档案 ----------------
export async function profileView(root, ctx, sid) {
  loading(root, "正在打开档案");
  let st, prof, sessions;
  try {
    [st, prof, sessions] = await Promise.all([api(`/api/students/${encodeURIComponent(sid)}`),
      api(`/api/students/${encodeURIComponent(sid)}/profile`), api(`/api/students/${encodeURIComponent(sid)}/sessions`)]);
  } catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }

  const totals = sessions.map((s) => s.total).filter((v) => v !== null);
  const first = totals[0], last = totals[totals.length - 1];
  const delta = totals.length > 1 ? last - first : null;
  const reviewed = sessions.filter((s) => s.reviewed_total !== null).length;

  const mastery = Object.entries(prof.mastery || {}).sort((a, b) => a[1] - b[1]);
  const masteryEl = mastery.length
    ? h("div", {}, mastery.map(([name, v]) => h("div", { class: "hbar" },
      h("span", {}, name),
      h("span", { class: "hbar-track" }, h("i", { class: v < 0.5 ? "low" : v < 0.8 ? "mid" : "high", style: { width: `${Math.round(v * 100)}%` } })),
      h("span", { class: "r num muted", style: { textAlign: "right" } }, `${Math.round(v * 100)}%`))))
    : h("p", { class: "muted" }, "测评次数还不够，暂时估计不了掌握程度。");

  const recos = (prof.recommendations || []);
  const again = h("button", { class: "btn accent", type: "button" }, icon("plus"), "再测一次");
  again.addEventListener("click", () => { resetDraft(); presetStudent({ id: st.id, name: st.name, class_name: st.class_name }); location.hash = "#/"; });

  root.replaceChildren(h("div", { class: "page" },
    h("div", { class: "page-head" },
      h("div", {}, h("h1", {}, st.name || st.id),
        h("div", { class: "who-line" },
          h("span", { class: "pill" }, `学号 ${st.id}`),
          st.class_name ? h("a", { href: `#/class/${encodeURIComponent(st.class_name)}`, style: { textDecoration: "none" } }, h("span", { class: "pill" }, st.class_name)) : null,
          h("span", { class: "pill" }, st.handedness === "left" ? "左手持拍" : "右手持拍"))),
      again),
    h("div", { class: "stats" },
      stat(sessions.length, "测评次数"),
      stat(fmtScore(last), "最近总分"),
      stat(delta === null ? "—" : `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`, "比第一次"),
      stat(reviewed, "教师复核")),
    h("h2", {}, "成长曲线"),
    sessions.length
      ? h("div", { class: "chart card pad" }, growthChart(prof.growth || []),
        h("div", { class: "chart-legend" },
          h("span", {}, h("span", { class: "dot", style: { background: "#22211e" } }), "系统总分"),
          h("span", {}, h("span", { class: "dot", style: { background: "#fff", border: "1.5px solid #c2613c" } }), "教师复核分")))
      : h("p", { class: "muted" }, "还没有测评记录。"),
    h("h2", {}, "下一步练什么"),
    recos.length
      ? h("div", {}, recos.map((r, i) => h("div", { class: "reco" },
        h("span", { class: "reco-no num" }, i + 1),
        h("div", {}, h("h3", {}, r.skill), r.drill ? h("p", { class: "muted", style: { margin: "4px 0 0" } }, r.drill) : null))))
      : h("p", { class: "muted" }, "各项技能都已掌握得不错，继续保持。"),
    h("h2", {}, "各项技能的掌握程度"),
    h("p", { class: "muted", style: { marginTop: "-6px" } }, "根据历次测评推算，会考虑练习后的遗忘，低于 50% 的优先练。"),
    masteryEl,
    h("h2", {}, "历次测评"),
    h("div", { class: "card", style: { padding: "4px 12px" } }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "日期"), h("th", {}, "动作"), h("th", { class: "r" }, "系统总分"), h("th", { class: "r" }, "复核分"))),
      h("tbody", {}, sessions.slice().reverse().map((s) => h("tr", { class: "link", tabindex: "0", onclick: () => { location.hash = `#/a/${s.session_id}`; } },
        h("td", {}, fmtDay(s.day)), h("td", { class: "muted" }, s.stroke === "forehand_clear" ? "正手高远球" : s.stroke === "forehand_serve_high" ? "正手发高远球" : s.stroke),
        h("td", { class: "r num" }, fmtScore(s.total)), h("td", { class: "r num" }, fmtScore(s.reviewed_total)))))))));
  void ctx;
}

function stat(v, k) {
  return h("div", { class: "stat" }, h("div", { class: "stat-v num" }, v), h("div", { class: "stat-k" }, k));
}

// ---------------- 班级总览 ----------------
export async function classView(root, ctx, name) {
  loading(root);
  let classes;
  try { classes = await api("/api/classes"); }
  catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }
  if (!classes.length) {
    const demoBtn = h("button", { class: "btn primary", type: "button" }, "生成演示班级");
    demoBtn.addEventListener("click", () => makeDemo(demoBtn, () => { ctx.refreshRecents(); classView(root, ctx); }));
    root.replaceChildren(h("div", { class: "page" }, h("h1", {}, "班级总览"),
      h("div", { class: "card", style: { marginTop: "24px" } }, emptyState("还没有班级", "测评时给学生填上班级，这里就会出现班级的整体情况。也可以先生成一个演示班级。", demoBtn))));
    return;
  }
  const cur = name && classes.includes(name) ? name : classes[0];
  let sm;
  try { sm = await api(`/api/classes/${encodeURIComponent(cur)}/summary`); }
  catch (e) { root.replaceChildren(h("div", { class: "page" }, errorBox(e))); return; }

  const maxErr = Math.max(1, ...sm.frequent_errors.map((e) => e.count));
  root.replaceChildren(h("div", { class: "page wide" },
    h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "班级总览"), h("p", { class: "lede" }, "进步幅度看每名学生第一次和最近一次测评的差距。"))),
    classes.length > 1 ? h("div", { class: "class-pills" }, classes.map((c) =>
      h("a", { href: `#/class/${encodeURIComponent(c)}`, class: c === cur ? "on" : "" }, h("span", { class: "pill" }, c)))) : null,
    h("h2", { style: { marginTop: "0" } }, cur),
    h("div", { class: "stats" },
      stat(sm.n_students, "名学生"),
      stat(fmtScore(sm.mean_latest), "最近平均分"),
      stat(sm.mean_improvement === null ? "—" : `${sm.mean_improvement >= 0 ? "+" : ""}${sm.mean_improvement.toFixed(1)}`, "平均进步"),
      stat(sm.pending_reviews, "待教师复核")),
    h("h2", {}, "全班最常见的问题"),
    sm.frequent_errors.length
      ? h("div", { class: "card pad" }, sm.frequent_errors.slice(0, 8).map((e) => h("div", { class: "hbar" },
        h("span", {}, e.name),
        h("span", { class: "hbar-track" }, h("i", { style: { width: `${(e.count / maxErr) * 100}%` } })),
        h("span", { class: "num muted", style: { textAlign: "right" } }, `${e.count} 次`))),
        h("p", { class: "caption" }, "适合拿来安排全班的集中练习。"))
      : h("p", { class: "muted" }, "暂无数据。"),
    h("h2", {}, "学生"),
    h("div", { class: "card", style: { padding: "4px 12px" } }, h("div", { class: "tbl-wrap" }, h("table", { class: "data" },
      h("thead", {}, h("tr", {}, h("th", {}, "学生"), h("th", { class: "r" }, "测评次数"), h("th", { class: "r" }, "第一次"), h("th", { class: "r" }, "最近"), h("th", { class: "r" }, "进步"), h("th", {}, "复核"))),
      h("tbody", {}, sm.students.slice().sort((a, b) => (b.improvement ?? -999) - (a.improvement ?? -999)).map((s) =>
        h("tr", { class: "link", tabindex: "0", onclick: () => { location.hash = `#/s/${encodeURIComponent(s.student_id)}`; } },
          h("td", {}, s.name || s.student_id),
          h("td", { class: "r num" }, s.n_sessions),
          h("td", { class: "r num muted" }, fmtScore(s.first_total)),
          h("td", { class: "r num" }, fmtScore(s.latest_total)),
          h("td", { class: "r num", style: { color: s.improvement > 0 ? "var(--good)" : s.improvement < 0 ? "var(--bad)" : "" } },
            s.improvement === null ? "—" : `${s.improvement >= 0 ? "+" : ""}${s.improvement.toFixed(1)}`),
          h("td", {}, s.latest_reviewed_total === null
            ? h("a", { href: `#/a/${s.latest_session_id}`, onclick: (e) => e.stopPropagation(), class: "pill warn", style: { textDecoration: "none" } }, "待复核")
            : h("span", { class: "pill good" }, "已复核"))))))))));
}
