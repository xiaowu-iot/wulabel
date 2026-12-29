import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { Alert, App, Button, Descriptions, Input, Progress, Radio, Select, Space, Spin, Switch, Tag } from "antd";
import { CheckCircleOutlined, FolderOpenOutlined, ReloadOutlined, ThunderboltOutlined, ToolOutlined } from "@ant-design/icons";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { api, appApi, EnvStatus, EnvStep, errText, OPEN_FEEDBACK_EVENT, SpeedResult, UpdateInfo } from "../api";
import { prefs, useApp } from "../store";
import UpdateModal from "../components/UpdateModal";
import LlmProviders from "../components/LlmProviders";
import { LANGS, langSetting, setLangSetting, systemLang, t, type Lang } from "../i18n";
import { setThemeSetting, themeSetting, type ThemeSetting } from "../theme";

/** 把译文里的 {key} 换成一个元素（比如加粗的部分） */
const fill = (s: string, key: string, node: ReactNode) => {
  const i = s.indexOf(`{${key}}`);
  return i < 0 ? s : <>{s.slice(0, i)}{node}{s.slice(i + key.length + 2)}</>;
};

/** 界面语言：默认跟随系统，改了之后重新加载界面 */
function LanguageCard() {
  const [value, setValue] = useState<Lang | "auto">(langSetting());
  const sys = LANGS.find((l) => l.value === systemLang())?.label ?? "English";
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h2 style={{ fontSize: 15, marginTop: 0 }}>{t("语言")} / Language</h2>
      <Select
        style={{ width: 260 }}
        value={value}
        onChange={(v) => {
          setValue(v);
          setLangSetting(v);
          location.reload();
        }}
        options={[{ value: "auto", label: t("跟随系统（{sys}）", { sys }) }, ...LANGS]}
      />
      <div className="dim" style={{ fontSize: 12, marginTop: 8 }}>
        {t("译文由 AI 翻译，可能有不准确的地方，欢迎通过右上角「反馈」告诉我们。")}
      </div>
    </div>
  );
}

/** 外观：浅色 / 深色，默认跟随系统，改了之后重新加载界面 */
function ThemeCard() {
  const [value, setValue] = useState<ThemeSetting>(themeSetting());
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h2 style={{ fontSize: 15, marginTop: 0 }}>{t("外观")}</h2>
      <Radio.Group
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          setThemeSetting(e.target.value);
          location.reload();
        }}
        optionType="button"
        options={[
          { value: "auto", label: t("跟随系统") },
          { value: "light", label: t("浅色") },
          { value: "dark", label: t("深色") },
        ]}
      />
    </div>
  );
}

/** 关于与更新：当前版本、手动检查更新、自动检查开关 */
function UpdateCard() {
  const [auto, setAuto] = useState(prefs.get("updateCheck", "1") === "1");
  const [checking, setChecking] = useState(false);
  const [info, setInfo] = useState<UpdateInfo | null>(null);
  const [error, setError] = useState("");
  const [installing, setInstalling] = useState(false);

  const check = async () => {
    setChecking(true);
    setError("");
    try {
      setInfo(await api.checkUpdate());
    } catch (e) {
      setError(errText(e));
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="card" style={{ marginTop: 16 }}>
      <h2 style={{ fontSize: 15, marginTop: 0 }}>{t("关于与更新")}</h2>
      <Space wrap>
        <Button icon={<ReloadOutlined />} loading={checking} onClick={check}>
          {t("检查更新")}
        </Button>
        {info && !info.newer && <span className="muted">{t("当前 v{v}，已经是最新版", { v: info.current })}</span>}
        {info?.newer && (
          <>
            <span>
              {fill(t("有新版本 {latest}（当前 v{current}）", { current: info.current }), "latest", <b>v{info.latest}</b>)}
            </span>
            <Button type="primary" onClick={() => setInstalling(true)}>
              {t("立即更新")}
            </Button>
            {info.url && (
              <Button onClick={() => api.openUrl(info.url).catch(() => {})}>
                {t("去下载")}
              </Button>
            )}
          </>
        )}
        {error && <span style={{ color: "var(--bad)" }}>{error}</span>}
      </Space>
      {info?.newer && info.notes && <div className="muted" style={{ marginTop: 8 }}>{info.notes}</div>}
      <UpdateModal info={info} open={installing} onClose={() => setInstalling(false)} />
      <div className="row" style={{ marginTop: 14, gap: 10, alignItems: "flex-start", flexWrap: "nowrap" }}>
        <Switch
          checked={auto}
          onChange={(v) => {
            setAuto(v);
            prefs.set("updateCheck", v ? "1" : "0");
          }}
        />
        <div>
          <div>{t("启动时自动检查更新")}</div>
          <div className="dim" style={{ fontSize: 12 }}>
            {t("检查时只发送软件版本、系统类型和一个随机的匿名编号，用来统计大概有多少人在用，不含图片、项目和任何个人信息。关掉后就不会再发这个请求。")}
          </div>
        </div>
      </div>
    </div>
  );
}

interface DlProgress {
  file: string;
  downloaded: number;
  total: number;
  speed: number;
}

const fmtSize = (b: number) => (b >= 1 << 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : `${(b / 2 ** 20).toFixed(1)} MB`);
const fmtSpeed = (b: number) => (b >= 1 << 20 ? `${(b / 2 ** 20).toFixed(1)} MB/s` : `${(b / 1024).toFixed(0)} KB/s`);
const fmtEta = (p: DlProgress) => {
  if (!p.speed || p.total <= p.downloaded) return "";
  const s = Math.round((p.total - p.downloaded) / p.speed);
  return s >= 60 ? ` · ${t("剩余约 {m} 分 {s} 秒", { m: Math.floor(s / 60), s: s % 60 })}` : ` · ${t("剩余约 {s} 秒", { s })}`;
};

/** cu128 → [12, 8]；不是 CUDA 版返回 null */
const cudaOf = (v: string): [number, number] | null => {
  const m = /^cu(\d+)(\d)$/.exec(v);
  return m ? [Number(m[1]), Number(m[2])] : null;
};

/** 驱动报的「CUDA Version: 12.4」→ [12, 4] */
const driverCuda = (s: string): [number, number] => {
  const [a, b] = s.split(".").map((x) => Number(x) || 0);
  return [a ?? 0, b ?? 0];
};

const newer = (a: [number, number], b: [number, number]) => a[0] > b[0] || (a[0] === b[0] && a[1] > b[1]);

/** 显卡算力 "6.1" → [6, 1]；查不到返回 null */
const capOf = (s?: string): [number, number] | null => {
  const m = /^(\d+)\.(\d+)$/.exec(s?.trim() ?? "");
  return m ? [Number(m[1]), Number(m[2])] : null;
};

const VARIANTS = [
  { value: "cu130", label: t("CUDA 13.0（需要较新的驱动）") },
  { value: "cu128", label: t("CUDA 12.8（RTX 50 系列等新显卡）") },
  { value: "cu126", label: t("CUDA 12.6（GTX 10 系列、MX 系列等老显卡）") },
  { value: "cu118", label: t("CUDA 11.8（较老的显卡和驱动）") },
  { value: "cpu", label: t("CPU 版（没有 NVIDIA 显卡）") },
  { value: "mps", label: t("macOS 版（Apple 芯片用 MPS 加速）") },
];

export default function Settings() {
  const { message, modal } = App.useApp();
  const [st, setSt] = useState<EnvStatus | null>(null);
  const [loading, setLoading] = useState(false);
  const [installing, setInstalling] = useState(false);
  // 刚装好训练环境：给个「去训练」
  const [installed, setInstalled] = useState(false);
  const setPage = useApp((s) => s.setPage);
  const hasProject = useApp((s) => !!s.project);
  const [variant, setVariant] = useState<string | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const [progress, setProgress] = useState<DlProgress | null>(null);
  // 安装进行到第几步
  const [step, setStep] = useState<EnvStep | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const cancelled = useRef(false);
  const [python, setPython] = useState("");
  const [uvPath, setUvPath] = useState("");
  const [ffmpegPath, setFfmpegPath] = useState("");
  const [root, setRoot] = useState("");
  const [speed, setSpeed] = useState<SpeedResult | null>(null);
  const [testing, setTesting] = useState(false);
  const logBox = useRef<HTMLDivElement>(null);

  const load = useCallback(
    async (refresh: boolean) => {
      setLoading(true);
      try {
        const s = await api.envStatus(refresh);
        setSt(s);
        setPython(s.settings.python ?? "");
        setUvPath(s.settings.uv ?? "");
        setFfmpegPath(s.settings.ffmpeg ?? "");
        setRoot(s.settings.envRoot ?? "");
        setInstalling(s.installing);
      } catch (e) {
        message.error(errText(e));
      } finally {
        setLoading(false);
      }
    },
    [message],
  );

  useEffect(() => {
    load(false);
  }, [load]);

  // 安装是在这个页面点的（装完由 install 刷新）；切到别的页面再回来时不是
  const mine = useRef(false);
  // 回来时安装还在进行：隔几秒查一次，装完刷新状态，按钮不再一直转圈
  useEffect(() => {
    if (!installing || mine.current) return;
    const timer = window.setInterval(async () => {
      const s = await api.envStatus(false).catch(() => null);
      if (s && !s.installing) {
        window.clearInterval(timer);
        load(true);
      }
    }, 3000);
    return () => window.clearInterval(timer);
  }, [installing, load]);

  useEffect(() => {
    const un = listen<string>("env-log", (e) => {
      setLines((ls) => [...ls.slice(-400), e.payload]);
      requestAnimationFrame(() => logBox.current?.scrollTo(0, logBox.current.scrollHeight));
    });
    const up = listen<DlProgress>("env-progress", (e) => setProgress(e.payload));
    // 换到下一步时，上一步的下载进度条就不用显示了
    const us = listen<EnvStep>("env-step", (e) => {
      setStep(e.payload);
      setProgress(null);
    });
    return () => {
      un.then((f) => f());
      up.then((f) => f());
      us.then((f) => f());
    };
  }, []);

  /** 安装失败：显示原因，可以直接反馈（反馈会带上安装日志） */
  const showInstallError = (e: unknown) => {
    if (cancelled.current) {
      message.info(t("已取消安装"));
      return;
    }
    const text = errText(e);
    // 按报错里的关键词先说一句人话：磁盘满了、网络不好最常见
    const disk = /no space|磁盘空间|os error (112|28)\b|ENOSPC/i.test(text);
    const net =
      !disk && /time[d ]?\s*out|超时|重试 ?\d+ ?次|没下下来|connection|connect|SSL|certificate|\b40[34]\b|network|dns/i.test(text);
    const m = modal.error({
      title: t("安装没有完成"),
      width: 640,
      content: (
        <div>
          {disk && (
            <Alert type="warning" showIcon style={{ marginBottom: 10 }} message={t("磁盘空间不够，把安装位置换到空间大的盘")} />
          )}
          {net && (
            <Alert
              type="warning"
              showIcon
              style={{ marginBottom: 10 }}
              message={t("网络不太好，点「测速并推荐」换个下载源再装")}
              action={
                <Button
                  size="small"
                  type="primary"
                  icon={<ThunderboltOutlined />}
                  onClick={() => {
                    m.destroy();
                    runSpeedTest();
                  }}
                >
                  {t("测速并推荐")}
                </Button>
              }
            />
          )}
          <pre style={{ whiteSpace: "pre-wrap", fontSize: 12 }}>{text}</pre>
          <Button
            size="small"
            onClick={() => {
              m.destroy();
              window.dispatchEvent(new Event(OPEN_FEEDBACK_EVENT));
            }}
          >
            {t("反馈这个问题")}
          </Button>
        </div>
      ),
    });
  };

  /** 选的版本可能用不了显卡时先确认 */
  const confirmVariant = (v: string): Promise<boolean> => {
    const want = cudaOf(v);
    if (!want || !st) return Promise.resolve(true);
    let warn: string | null = null;
    const cap = capOf(st.gpu?.cap);
    if (!st.gpu) {
      warn = t("没有检测到 NVIDIA 显卡，装显卡版也用不上，建议选 CPU 版。");
    } else if (st.gpu.cuda && newer(want, driverCuda(st.gpu.cuda))) {
      warn = t("显卡驱动只支持 CUDA {cuda}，装 {variant} 版很可能用不了显卡。建议选推荐的版本，或者先更新显卡驱动。", { cuda: st.gpu.cuda, variant: v });
    } else if (/RTX\s*50\d\d/i.test(st.gpu.name) && newer([12, 8], want)) {
      warn = t("这张显卡需要 CUDA 12.8 版的 PyTorch，请改选后重新安装");
    } else if (cap && newer([5, 0], cap)) {
      warn = t("这张显卡太老，现在的 PyTorch 已经用不了它，请改选 CPU 版后重新安装");
    } else if (cap && newer([7, 5], cap) && newer(want, [12, 6])) {
      // CUDA 12.8 起的 PyTorch 不再支持算力 7.5 以下的老显卡（GTX 10 系列、MX 系列等）
      warn = t("这张显卡比较老，要用 CUDA 12.6 版的 PyTorch，请改选 CUDA 12.6 后重新安装");
    }
    if (!warn) return Promise.resolve(true);
    return new Promise<boolean>((resolve) =>
      modal.confirm({
        title: t("确定装这个版本？"),
        content: warn,
        okText: t("仍然安装"),
        cancelText: t("取消"),
        onOk: () => resolve(true),
        onCancel: () => resolve(false),
      }),
    );
  };

  /** 安装、补装共用：日志、进度、第几步都清空，结束后刷新状态 */
  const runInstall = async (task: () => Promise<void>, ok: string) => {
    mine.current = true;
    cancelled.current = false;
    setInstalling(true);
    setInstalled(false);
    setLines([]);
    setProgress(null);
    setStep(null);
    try {
      await task();
      message.success(ok);
      setInstalled(true);
    } catch (e) {
      showInstallError(e);
    } finally {
      mine.current = false;
      setInstalling(false);
      setCancelling(false);
      setProgress(null);
      setStep(null);
      load(true);
    }
  };

  const install = async () => {
    const v = variant ?? st?.variant ?? "cpu";
    if (!(await confirmVariant(v))) return;
    // 改了安装位置没点保存：先保存，免得还是装到默认位置（C 盘）
    const envRoot = root.trim() || null;
    if (st && envRoot !== (st.settings.envRoot || null)) {
      try {
        await api.saveSettings({ ...st.settings, envRoot });
      } catch (e) {
        message.error(errText(e));
        return;
      }
    }
    await runInstall(() => api.envInstall(v), t("训练环境安装完成"));
  };

  const repair = () => runInstall(() => appApi.envRepair(), t("缺的组件已经补装好了"));

  const cancelInstall = async () => {
    cancelled.current = true;
    setCancelling(true);
    await appApi.envCancel().catch(() => {});
  };

  const runSpeedTest = async () => {
    const v = variant ?? st?.variant ?? "cpu";
    setTesting(true);
    setSpeed(null);
    try {
      const r = await api.speedTest(v);
      setSpeed(r);
      if (r.recommend !== (st?.settings.mirror ?? "china")) {
        await saveSettings({ mirror: r.recommend });
      }
      message.success(t("推荐使用{src}，已自动选择", { src: r.recommend === "china" ? t("国内镜像") : t("官方源") }));
    } catch (e) {
      message.error(errText(e));
    } finally {
      setTesting(false);
    }
  };

  const saveSettings = async (patch: Partial<EnvStatus["settings"]>) => {
    if (!st) return;
    try {
      await api.saveSettings({ ...st.settings, ...patch });
      await load(true);
    } catch (e) {
      message.error(errText(e));
    }
  };

  const info = st?.info as Record<string, string | number | boolean> | null | undefined;

  return (
    <div className="page" style={{ maxWidth: 1000 }}>
      <h1>{t("设置")}</h1>
      <p className="desc">{t("训练环境和下载源。标注、导入导出不需要训练环境。")}</p>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
          <h2 style={{ fontSize: 15, margin: 0 }}>
            {t("训练环境")}{" "}
            {st && (st.ready ? <Tag color="success" icon={<CheckCircleOutlined />}>{t("就绪")}</Tag> : <Tag color="warning">{t("未就绪")}</Tag>)}
          </h2>
          <Button size="small" icon={<ReloadOutlined />} loading={loading} onClick={() => load(true)}>
            {t("重新检查")}
          </Button>
        </div>
        {!st ? (
          <Spin />
        ) : (
          <>
            <Descriptions column={1} size="small" bordered labelStyle={{ width: 140 }}>
              <Descriptions.Item label={t("显卡")}>
                {st.gpu
                  ? t("{name} · {mem} GB · 驱动 {driver} · 支持 CUDA {cuda}", { name: st.gpu.name, mem: (st.gpu.vramMb / 1024).toFixed(0), driver: st.gpu.driver, cuda: st.gpu.cuda })
                  : st.variant === "mps"
                    ? t("Mac：Apple 芯片用 MPS 加速训练（Intel 芯片的 Mac 只能用 CPU）")
                    : t("没有检测到 NVIDIA 显卡，只能用 CPU 训练（会慢很多）")}
              </Descriptions.Item>
              <Descriptions.Item label="Python">{st.python ?? <span className="dim">{t("未安装")}</span>}</Descriptions.Item>
              {info && (
                <Descriptions.Item label="PyTorch">
                  {info.torch ? (
                    `${info.torch} · ${info.cuda ? t("显卡可用（{device}）", { device: String(info.device) }) : info.mps ? t("Apple 芯片 MPS 加速可用") : "CPU"}`
                  ) : (
                    <span style={{ color: "var(--bad)" }}>{String(info.error ?? t("未安装"))}</span>
                  )}
                </Descriptions.Item>
              )}
              {st.error && (
                <Descriptions.Item label={t("问题")}>
                  <span style={{ color: "var(--bad)", whiteSpace: "pre-wrap" }}>{st.error}</span>
                </Descriptions.Item>
              )}
            </Descriptions>

            {st.gpu && st.minDriver && (
              <Alert
                type="info"
                showIcon
                style={{ marginTop: 12 }}
                message={t("现在推荐装 CPU 版")}
                description={
                  st.gpu.cuda
                    ? t("显卡驱动只支持 CUDA {cuda}，更新驱动到 {ver} 以上就能用显卡训练", { cuda: st.gpu.cuda, ver: st.minDriver })
                    : t("显卡驱动太旧，更新驱动到 {ver} 以上就能用显卡训练", { ver: st.minDriver })
                }
              />
            )}
            {st.cpuFallback && (
              <Alert
                type="warning"
                showIcon
                style={{ marginTop: 12 }}
                message={t("显卡不可用，现在用 CPU 训练")}
                description={t("装的是显卡版 PyTorch，但现在用不了显卡（会慢很多）。可以更新 NVIDIA 驱动，或者换一个 CUDA 版本重新安装。")}
              />
            )}
            {!!info?.torch && st.missing.length > 0 && (
              <Alert
                type="warning"
                showIcon
                style={{ marginTop: 12 }}
                message={t("训练环境缺组件：{list}", { list: st.missing.join("、") })}
                action={
                  <Button size="small" type="primary" loading={installing} onClick={repair}>
                    {t("补装缺的组件")}
                  </Button>
                }
              />
            )}

            {st.managed && (
              <div style={{ marginTop: 16 }}>
                <div className="row" style={{ marginBottom: 8 }}>
                  <span>{t("PyTorch 版本")}</span>
                  <Select
                    style={{ width: 300 }}
                    value={variant ?? st.variant}
                    onChange={setVariant}
                    options={VARIANTS.filter((v) => (st.variant === "mps" ? v.value === "mps" : v.value !== "mps")).map((v) => ({
                      ...v,
                      label: v.value === st.variant ? t("{label}（推荐）", { label: v.label }) : v.label,
                    }))}
                  />
                  <Button type="primary" icon={<ToolOutlined />} loading={installing} onClick={install}>
                    {st.ready ? t("重新安装") : t("一键安装")}
                  </Button>
                </div>
                <div className="dim" style={{ fontSize: 12, marginBottom: 8 }}>
                  {t("GPU 版约 3GB，只需要一次。会自动下载 uv、Python 3.11、PyTorch。")}
                </div>
                <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                  <span style={{ whiteSpace: "nowrap" }}>{t("安装位置")}</span>
                  {/* 安装中不能改位置：装到一半换地方，装好的和记下的位置对不上 */}
                  <Input
                    size="small"
                    value={root}
                    disabled={installing}
                    placeholder={t("默认：系统的本机数据目录（C 盘）")}
                    onChange={(e) => setRoot(e.target.value)}
                  />
                  <Button
                    size="small"
                    icon={<FolderOpenOutlined />}
                    disabled={installing}
                    onClick={async () => {
                      const d = await open({ directory: true, title: t("选择训练环境安装位置（建议空间大的盘）") });
                      // 选完就保存，不用再点「保存」
                      if (typeof d === "string") {
                        setRoot(d);
                        saveSettings({ envRoot: d });
                      }
                    }}
                  />
                  <Button
                    size="small"
                    disabled={installing || (root.trim() || null) === (st.settings.envRoot || null)}
                    onClick={() => saveSettings({ envRoot: root.trim() || null })}
                  >
                    {t("保存")}
                  </Button>
                </div>
                <div className="dim" style={{ fontSize: 12, marginTop: 4 }}>{t("当前：{dir}。改位置后需要重新安装。", { dir: st.envDir })}</div>
              </div>
            )}

            {installed && !installing && st.ready && (
              <Alert
                type="success"
                showIcon
                style={{ marginTop: 12 }}
                message={t("训练环境安装完成")}
                action={
                  hasProject ? (
                    <Button size="small" type="primary" onClick={() => setPage("train")}>
                      {t("去训练")}
                    </Button>
                  ) : undefined
                }
              />
            )}
            {installing && (
              <div style={{ marginTop: 12 }}>
                <div className="row" style={{ justifyContent: "space-between", flexWrap: "nowrap" }}>
                  <span>{step ? t("第 {n}/{total} 步：{text}", { n: step.step, total: step.total, text: step.text }) : t("正在安装…")}</span>
                  <Button danger size="small" loading={cancelling} onClick={cancelInstall}>
                    {t("取消")}
                  </Button>
                </div>
                {/* 没有下载进度时（uv 装包、检查环境）显示整体进度，条纹动画表示还在进行 */}
                {step && !(progress && progress.total > 0) && (
                  <Progress percent={Math.round(((step.step - 1) / step.total) * 100)} status="active" showInfo={false} />
                )}
              </div>
            )}
            {installing && progress && progress.total > 0 && (
              <div style={{ marginTop: 12 }}>
                <Progress percent={Math.floor((progress.downloaded / progress.total) * 100)} status="active" />
                <div className="dim" style={{ fontSize: 12 }}>
                  {progress.file} · {fmtSize(progress.downloaded)} / {fmtSize(progress.total)} · {fmtSpeed(progress.speed)}
                  {fmtEta(progress)}
                </div>
              </div>
            )}

            {(installing || lines.length > 0) && (
              <div
                ref={logBox}
                style={{ marginTop: 12, height: 220, overflow: "auto", background: "var(--log-bg)", borderRadius: 6, padding: 10, font: "12px/1.6 Consolas, monospace", color: "var(--log-text)", whiteSpace: "pre-wrap", userSelect: "text" }}
              >
                {lines.join("\n")}
              </div>
            )}
          </>
        )}
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
          <h2 style={{ fontSize: 15, margin: 0 }}>{t("下载源")}</h2>
          <Button size="small" icon={<ThunderboltOutlined />} loading={testing} onClick={runSpeedTest}>
            {t("测速并推荐")}
          </Button>
        </div>
        <Radio.Group value={st?.settings.mirror ?? "china"} onChange={(e) => saveSettings({ mirror: e.target.value })}>
          <Space direction="vertical">
            <Radio value="china">
              {t("国内镜像（阿里云、清华、npmmirror，推荐国内使用）")}
              {speed?.china != null && <Tag style={{ marginLeft: 8 }} color={speed.recommend === "china" ? "success" : "default"}>{speed.china.toFixed(1)} MB/s{speed.recommend === "china" ? ` · ${t("更快")}` : ""}</Tag>}
              {speed != null && speed.china == null && <Tag style={{ marginLeft: 8 }}>{t("连不上")}</Tag>}
            </Radio>
            <Radio value="official">
              {t("官方源（PyPI、download.pytorch.org）")}
              {speed?.official != null && <Tag style={{ marginLeft: 8 }} color={speed.recommend === "official" ? "success" : "default"}>{speed.official.toFixed(1)} MB/s{speed.recommend === "official" ? ` · ${t("更快")}` : ""}</Tag>}
              {speed != null && speed.official == null && <Tag style={{ marginLeft: 8 }}>{t("连不上")}</Tag>}
            </Radio>
          </Space>
        </Radio.Group>
        <div className="dim" style={{ fontSize: 12, marginTop: 8 }}>
          {t("点「测速并推荐」会分别从两个源各拉几 MB 实测，自动勾选更快的。国内镜像也会让 SAM、文本提示模型从 hf-mirror.com 下载。")}
        </div>
      </div>

      {st && <LlmProviders settings={st.settings} onSaved={() => load(false)} />}

      <div className="card">
        <h2 style={{ fontSize: 15, marginTop: 0 }}>{t("使用已有的 Python 环境（高级）")}</h2>
        <p className="muted" style={{ marginTop: 0 }}>
          {t("已经有装好 PyTorch 的环境可以直接指定，就不用再下载。需要 torch、torchvision、numpy、pillow，导出 ONNX 还需要 onnx。")}
        </p>
        <Space.Compact style={{ width: "100%" }}>
          <Input value={python} placeholder={t("例如 D:\\envs\\torch\\Scripts\\python.exe（留空则用软件自己安装的环境）")} onChange={(e) => setPython(e.target.value)} />
          <Button
            icon={<FolderOpenOutlined />}
            onClick={async () => {
              const f = await open({ title: t("选择 python.exe"), filters: [{ name: "Python", extensions: ["exe", ""] }] });
              if (typeof f === "string") setPython(f);
            }}
          />
          <Button type="primary" onClick={() => saveSettings({ python: python.trim() || null })}>
            {t("保存")}
          </Button>
        </Space.Compact>
        {st && !st.managed && (
          <Alert style={{ marginTop: 10 }} type="info" showIcon message={t("正在使用你指定的 Python 环境。清空后保存可改回软件自己管理的环境。")} />
        )}
      </div>
      <div className="card" style={{ marginTop: 16 }}>
        <h2 style={{ fontSize: 15, marginTop: 0 }}>{t("uv 和 ffmpeg（高级）")}</h2>
        <p className="muted" style={{ marginTop: 0 }}>
          {t("一般不用填，软件会自动查找、下载。自动下载不下来时，可以自己装好后在这里指定位置。")}
        </p>
        <Space direction="vertical" style={{ width: "100%" }}>
          <Space.Compact style={{ width: "100%" }}>
            <Input addonBefore="uv" value={uvPath} placeholder={t("uv 程序的位置，例如 D:\\tools\\uv.exe（留空自动查找、下载）")} onChange={(e) => setUvPath(e.target.value)} />
            <Button
              icon={<FolderOpenOutlined />}
              onClick={async () => {
                const f = await open({ title: t("选择 uv 程序"), filters: [{ name: "uv", extensions: ["exe", ""] }] });
                if (typeof f === "string") setUvPath(f);
              }}
            />
            <Button disabled={!st || (uvPath.trim() || null) === (st.settings.uv || null)} onClick={() => saveSettings({ uv: uvPath.trim() || null })}>
              {t("保存")}
            </Button>
          </Space.Compact>
          <Space.Compact style={{ width: "100%" }}>
            <Input addonBefore="ffmpeg" value={ffmpegPath} placeholder={t("ffmpeg 程序或它所在的文件夹（留空自动查找、下载）")} onChange={(e) => setFfmpegPath(e.target.value)} />
            <Button
              icon={<FolderOpenOutlined />}
              onClick={async () => {
                const f = await open({ title: t("选择 ffmpeg 程序"), filters: [{ name: "ffmpeg", extensions: ["exe", ""] }] });
                if (typeof f === "string") setFfmpegPath(f);
              }}
            />
            <Button disabled={!st || (ffmpegPath.trim() || null) === (st.settings.ffmpeg || null)} onClick={() => saveSettings({ ffmpeg: ffmpegPath.trim() || null })}>
              {t("保存")}
            </Button>
          </Space.Compact>
        </Space>
      </div>
      <LanguageCard />
      <ThemeCard />
      <UpdateCard />
    </div>
  );
}
