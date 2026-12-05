import React from "react";
import ReactDOM from "react-dom/client";
import { App as AntApp, ConfigProvider, theme } from "antd";
import type { Locale } from "antd/es/locale";
import { initI18n, type Lang } from "./i18n";
import { initTheme } from "./theme";
import { isRemote } from "./transport";
import "./styles.css";
import ErrorBoundary from "./components/ErrorBoundary";
import { watchUiErrors } from "./uiErrors";

/** 界面组件库（按钮、分页、日期等）自带文字的语言 */
const ANTD_LOCALES: Record<Lang, () => Promise<{ default: Locale }>> = {
  zh: () => import("antd/locale/zh_CN"),
  "zh-TW": () => import("antd/locale/zh_TW"),
  en: () => import("antd/locale/en_US"),
  ja: () => import("antd/locale/ja_JP"),
  ko: () => import("antd/locale/ko_KR"),
  es: () => import("antd/locale/es_ES"),
  pt: () => import("antd/locale/pt_BR"),
  ru: () => import("antd/locale/ru_RU"),
  de: () => import("antd/locale/de_DE"),
  fr: () => import("antd/locale/fr_FR"),
  vi: () => import("antd/locale/vi_VN"),
  id: () => import("antd/locale/id_ID"),
};

const FONTS: Partial<Record<Lang, string>> = {
  zh: '"Microsoft YaHei UI","PingFang SC",system-ui,sans-serif',
  "zh-TW": '"Microsoft JhengHei UI","PingFang TC",system-ui,sans-serif',
  ja: '"Yu Gothic UI","Hiragino Sans",system-ui,sans-serif',
  ko: '"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif',
};

// 先加载语言包，再加载界面（界面模块顶层的常量里也用了 t()）
async function start() {
  watchUiErrors();
  const dark = initTheme() === "dark";
  const lang = await initI18n();
  if (!isRemote) {
    // 后端的提示和训练日志也用同一种语言
    import("@tauri-apps/api/core").then(({ invoke }) => invoke("set_language", { lang })).catch(() => {});
  }
  const [{ default: antdLocale }, { default: App }, { default: RemoteApp }] = await Promise.all([
    ANTD_LOCALES[lang]().catch(() => import("antd/locale/en_US")),
    import("./App"),
    import("./RemoteApp"),
  ]);
  ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
    <React.StrictMode>
      <ConfigProvider
        locale={antdLocale}
        theme={{
          algorithm: dark ? theme.darkAlgorithm : theme.defaultAlgorithm,
          token: {
            ...(dark
              ? {
                  colorPrimary: "#3d8bfd",
                  colorBgBase: "#14161a",
                  colorBgContainer: "#1b1e23",
                  colorBgElevated: "#22262c",
                  colorBorder: "#2e333a",
                  colorBorderSecondary: "#2e333a",
                }
              : {
                  colorPrimary: "#2f7cf6",
                  colorBgLayout: "#f4f6f9",
                  colorBgContainer: "#ffffff",
                  colorBgElevated: "#ffffff",
                  colorBorder: "#d9dee5",
                  colorBorderSecondary: "#e6e9ee",
                }),
            borderRadius: 6,
            fontFamily: FONTS[lang] ?? 'system-ui,"Segoe UI",Roboto,"Microsoft YaHei UI",sans-serif',
          },
        }}
      >
        <AntApp>
          {/* 整个界面的兜底：页面以外（顶栏、菜单）出错时显示「重新加载」，不会一片空白 */}
          <ErrorBoundary where="App">{isRemote ? <RemoteApp /> : <App />}</ErrorBoundary>
        </AntApp>
      </ConfigProvider>
    </React.StrictMode>,
  );
}

start();
