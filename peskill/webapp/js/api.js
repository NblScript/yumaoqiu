// 后端接口封装：同源访问 /api，可选访问令牌（PESKILL_API_TOKEN）
const TOKEN_KEY = "peskill.token";

export function getToken() {
  try { return localStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
}
export function setToken(t) {
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch { /* 浏览器禁用存储时忽略 */ }
}

export class ApiError extends Error {
  constructor(status, detail) { super(detail); this.status = status; }
}

function authHeaders(extra = {}) {
  const t = getToken();
  return t ? { ...extra, Authorization: `Bearer ${t}` } : extra;
}

function detailOf(j, fallback) {
  if (!j) return fallback;
  if (typeof j.detail === "string") return j.detail;
  if (Array.isArray(j.detail)) return j.detail.map((d) => d.msg || JSON.stringify(d)).join("；");
  return fallback;
}

export async function api(path, { method = "GET", json, body } = {}) {
  const opts = { method, headers: authHeaders(json !== undefined ? { "Content-Type": "application/json" } : {}) };
  if (json !== undefined) opts.body = JSON.stringify(json);
  else if (body) opts.body = body;
  let r;
  try { r = await fetch(path, opts); } catch { throw new ApiError(0, "连不上服务器，请检查网络或服务是否启动"); }
  if (!r.ok) {
    let j = null;
    try { j = await r.json(); } catch { /* 非 JSON 错误 */ }
    throw new ApiError(r.status, detailOf(j, r.statusText || "请求失败"));
  }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}

// 带上传进度的提交
export function upload(path, form, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", path);
    const t = getToken();
    if (t) x.setRequestHeader("Authorization", `Bearer ${t}`);
    x.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    x.onload = () => {
      let j = null;
      try { j = JSON.parse(x.responseText); } catch { /* 忽略 */ }
      if (x.status >= 200 && x.status < 300) resolve(j);
      else reject(new ApiError(x.status, detailOf(j, x.statusText || "上传失败")));
    };
    x.onerror = () => reject(new ApiError(0, "网络连接中断，上传失败"));
    x.send(form);
  });
}

// 视频和图片：设置了令牌时 <video src> 无法带请求头，改为带令牌下载后生成本地地址
const blobCache = new Map();
export async function mediaSrc(url) {
  if (!getToken()) return url;
  if (blobCache.has(url)) return blobCache.get(url);
  const r = await fetch(url, { headers: authHeaders() });
  if (!r.ok) throw new ApiError(r.status, "媒体文件加载失败");
  const u = URL.createObjectURL(await r.blob());
  blobCache.set(url, u);
  return u;
}
