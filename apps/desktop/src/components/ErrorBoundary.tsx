import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button, Result } from "antd";
import { t } from "../i18n";
import { recordUiError } from "../uiErrors";

interface Props {
  /** 出错的地方，记进反馈日志 */
  where: string;
  children: ReactNode;
  /** 页面级：给「回到首页」「反馈」按钮；不传时是整个界面出错，只能重新加载 */
  onHome?: () => void;
  onFeedback?: () => void;
}

/** 出错兜底：里面哪个组件报错，只有这一块显示出错提示，不会整个窗口变白 */
export default class ErrorBoundary extends Component<Props, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    recordUiError(this.props.where, error, info.componentStack ?? "");
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const page = !!this.props.onHome;
    return (
      <div style={{ padding: 24 }}>
        <Result
          status="warning"
          title={page ? t("这个页面出错了") : t("界面出错了")}
          subTitle={
            page
              ? t("左边的菜单还能用。可以先重试或回到首页；点「反馈」会把错误信息一起发给作者，方便修复。")
              : t("点「重新加载」恢复；之后点右上角「反馈」，错误信息会一起发给作者。")
          }
          extra={
            page ? (
              <>
                <Button type="primary" onClick={() => this.setState({ error: null })}>
                  {t("重试")}
                </Button>
                <Button onClick={this.props.onHome}>{t("回到首页")}</Button>
                <Button onClick={this.props.onFeedback}>{t("反馈")}</Button>
              </>
            ) : (
              <Button type="primary" onClick={() => location.reload()}>
                {t("重新加载")}
              </Button>
            )
          }
        >
          <pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-all", fontSize: 12, margin: 0, maxHeight: 200, overflow: "auto" }}>
            {error.name}: {error.message}
          </pre>
        </Result>
      </div>
    );
  }
}
