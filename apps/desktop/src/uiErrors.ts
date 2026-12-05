import { t } from "./i18n";

/** 界面报错记录：页面出错、没接住的异常都记下来（存在本机，重启后还在），反馈时附在日志后面 */

const KEY = "uiErrors";
const MAX = 20;

interface UiError {
  time: string;
  where: string;
  msg: string;
  stack: string;
}

function read(): UiError[] {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

function errMsg(e: unknown): [string, string] {
  if (e instanceof Error) return [`${e.name}: ${e.message}`, e.stack ?? ""];
  try {
    return [typeof e === "string" ? e : JSON.stringify(e), ""];
  } catch {
    return [String(e), ""];
  }
}

/** 记一条：where 是出错的地方（页面名、全局异常等），extra 是 React 的组件栈 */
export function recordUiError(where: string, e: unknown, extra = "") {
  const [msg, stack] = errMsg(e);
  const list = read();
  // 同一个错误连着出很多次（比如每次渲染都报）只记一次
  if (list.length && list[list.length - 1].msg === msg && list[list.length - 1].where === where) return;
  list.push({ time: new Date().toLocaleString(), where, msg: msg.slice(0, 500), stack: (stack + "\n" + extra).trim().slice(0, 2000) });
  try {
    localStorage.setItem(KEY, JSON.stringify(list.slice(-MAX)));
  } catch {
    // 存不下就算了
  }
}

/** 反馈日志里的「界面报错」一节；没有报错时是空字符串 */
export function uiErrorsText(): string {
  const list = read();
  if (!list.length) return "";
  const body = list
    .map((e) => `[${e.time}] ${e.where}\n${e.msg}${e.stack ? "\n" + e.stack : ""}`)
    .join("\n\n");
  return `\n\n## ${t("界面报错（最近 {n} 条）", { n: list.length })}\n${body}\n`;
}

/** 没接住的异常（代码里漏了 catch 的）也记下来 */
export function watchUiErrors() {
  window.addEventListener("error", (ev) => recordUiError("window.onerror", ev.error ?? ev.message));
  window.addEventListener("unhandledrejection", (ev) => recordUiError("unhandledrejection", ev.reason));
}
