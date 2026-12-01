import { useCallback, useEffect, useRef, useState } from "react";
import { App, Button, Empty, Progress, Tag, Tooltip } from "antd";
import { DeleteOutlined, FolderOpenOutlined, PlusOutlined } from "@ant-design/icons";
import { open } from "@tauri-apps/plugin-dialog";
import { api, errText, ProjectSummary, RecentProject, taskName } from "../api";
import { useApp } from "../store";
import NewProjectModal from "../components/NewProjectModal";
import GuideCard from "../components/GuideCard";
import { t } from "../i18n";

function ago(ts: number) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return t("刚刚");
  if (s < 3600) return t("{n} 分钟前", { n: Math.floor(s / 60) });
  if (s < 86400) return t("{n} 小时前", { n: Math.floor(s / 3600) });
  if (s < 86400 * 30) return t("{n} 天前", { n: Math.floor(s / 86400) });
  return new Date(ts * 1000).toLocaleDateString();
}

export default function Home() {
  const [recent, setRecent] = useState<RecentProject[]>([]);
  const [showNew, setShowNew] = useState(false);
  const [sums, setSums] = useState<Record<string, ProjectSummary | null>>({});
  // 「打开项目」选到的是照片文件夹：用它新建项目，建好自动导入
  const [fromFolder, setFromFolder] = useState<string | null>(null);
  const { message, modal } = App.useApp();
  const setProject = useApp((s) => s.setProject);

  const load = useCallback(() => {
    api.recentProjects().then(setRecent).catch((e) => message.error(errText(e)));
  }, [message]);

  useEffect(load, [load]);

  // 每个项目的概况（图片数、标注进度、训练次数、封面），读不到的不显示
  useEffect(() => {
    recent
      .filter((r) => r.exists)
      .forEach((r) =>
        api
          .projectSummary(r.path)
          .then((s) => setSums((m) => ({ ...m, [r.path]: s })))
          .catch(() => {}),
      );
  }, [recent]);

  const openPath = async (path: string) => {
    try {
      setProject(await api.openProject(path));
    } catch (e) {
      message.error(errText(e));
      load();
    }
  };

  // 选的文件夹里有项目（比如选了放项目的 文档/Wulabel）：问打开哪个，不提新建
  const askWhichProject = (dir: string, projects: string[]) => {
    const sep = dir.includes("\\") ? "\\" : "/";
    const full = (rel: string) => dir.replace(/[\\/]+$/, "") + sep + rel;
    if (projects.length === 1) {
      modal.confirm({
        title: t("打开项目「{name}」？", { name: projects[0] }),
        okText: t("打开"),
        cancelText: t("取消"),
        onOk: () => openPath(full(projects[0])),
      });
      return;
    }
    const shown = projects.slice(0, 6);
    const list = shown.join(t("、")) + (projects.length > shown.length ? t("等 {n} 个", { n: projects.length }) : "");
    const dlg = modal.info({
      title: t("这个文件夹里有项目：{list}，要打开哪个？", { list }),
      closable: true,
      okText: t("取消"),
      content: (
        <div className="row" style={{ flexWrap: "wrap", gap: 8, marginTop: 8 }}>
          {projects.map((p) => (
            <Button
              key={p}
              onClick={() => {
                dlg.destroy();
                openPath(full(p));
              }}
            >
              {p}
            </Button>
          ))}
        </div>
      ),
    });
  };

  // 选文件夹、看文件夹的这段时间不让重复点
  const picking = useRef(false);
  const [scanning, setScanning] = useState(false);

  const pickAndOpen = async () => {
    if (picking.current) return;
    picking.current = true;
    try {
      await pickAndOpenInner();
    } finally {
      picking.current = false;
      setScanning(false);
    }
  };

  const pickAndOpenInner = async () => {
    const dir = await open({ directory: true, title: t("选择项目文件夹") });
    if (typeof dir !== "string") return;
    try {
      setProject(await api.openProject(dir));
    } catch (e) {
      // 不是项目但里面有图：问要不要用这些图新建项目；里面有项目就问打开哪个；
      // 没有图（或本来就是项目、只是打不开）照常报错
      setScanning(true);
      const scan = await api.scanFolder(dir).catch(() => null);
      setScanning(false);
      if (scan && !scan.isProject && scan.projects.length > 0) {
        askWhichProject(dir, scan.projects);
        return;
      }
      if (!scan || scan.isProject || scan.total === 0) {
        message.error(errText(e));
        load();
        return;
      }
      modal.confirm({
        title: t("这个文件夹不是项目，用里面的图新建一个项目？"),
        content: (
          <div>
            <div>
              {scan.truncated
                ? t("至少找到 {n} 张图片。建好项目后会自动导入，原来的文件夹不会被改动。", { n: scan.total })
                : t("找到 {n} 张图片。建好项目后会自动导入，原来的文件夹不会被改动。", { n: scan.total })}
            </div>
            {scan.folders.length >= 2 && (
              <div className="muted" style={{ marginTop: 6 }}>
                {t("图片按子文件夹分好了类的话，任务类型选「图像分类」，导入时可以直接按文件夹名标好。")}
              </div>
            )}
          </div>
        ),
        okText: t("新建项目"),
        cancelText: t("取消"),
        onOk: () => {
          setFromFolder(dir);
          setShowNew(true);
        },
      });
    }
  };

  const remove = async (path: string) => {
    await api.removeRecent(path);
    load();
  };

  // 项目文件夹挪了位置：重新选一下，打开新位置并把旧的记录去掉
  const relocate = async (old: string) => {
    const dir = await open({ directory: true, title: t("选择挪过位置的项目文件夹") });
    if (typeof dir !== "string") return;
    try {
      const p = await api.openProject(dir);
      if (dir !== old) await api.removeRecent(old).catch(() => {});
      setProject(p);
    } catch (e) {
      message.error(errText(e));
      load();
    }
  };

  // 新手引导用最近打开的项目判断导入、标注、训练做了没有
  const latest = recent.find((r) => r.exists);

  return (
    <div className="page">
      <h1>{t("项目")}</h1>
      <p className="desc">{t("一个项目就是一个文件夹，整个拷走就能在另一台电脑上打开。")}</p>

      <GuideCard hasProject={recent.length > 0} latest={latest} summary={latest ? sums[latest.path] : null} onNewProject={() => setShowNew(true)} />

      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ fontSize: 14, margin: 0 }}>{t("最近项目")}</h2>
        <div className="row">
          <Button icon={<FolderOpenOutlined />} loading={scanning} onClick={pickAndOpen}>
            {scanning ? t("正在查看文件夹…") : t("打开项目…")}
          </Button>
          <Button type="primary" icon={<PlusOutlined />} onClick={() => setShowNew(true)}>
            {t("新建项目")}
          </Button>
        </div>
      </div>

      {recent.length === 0 ? (
        <div className="card" style={{ padding: 48 }}>
          <Empty description={t("还没有项目")}>
            <Button type="primary" onClick={() => setShowNew(true)}>
              {t("新建第一个项目")}
            </Button>
          </Empty>
        </div>
      ) : (
        <div className="cards" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))" }}>
          {recent.map((r) => (
            <div
              key={r.path}
              className={r.exists ? "card click" : "card"}
              style={r.exists ? undefined : { opacity: 0.6 }}
              onClick={() => r.exists && openPath(r.path)}
            >
              {sums[r.path]?.cover && (
                <img
                  src={sums[r.path]!.cover!}
                  alt=""
                  draggable={false}
                  style={{ width: "100%", height: 120, objectFit: "cover", borderRadius: 6, marginBottom: 10, display: "block", background: "var(--thumb-bg)" }}
                />
              )}
              <div className="row" style={{ justifyContent: "space-between", flexWrap: "nowrap" }}>
                <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.name}</strong>
                <Tooltip title={t("从列表移除（不会删除文件）")}>
                  <Button
                    size="small"
                    type="text"
                    icon={<DeleteOutlined />}
                    onClick={(e) => {
                      e.stopPropagation();
                      remove(r.path);
                    }}
                  />
                </Tooltip>
              </div>
              <div style={{ margin: "4px 0 8px" }}>
                <Tag>{taskName(r.task)}</Tag>
                {!r.exists && <Tag color="error">{t("找不到文件夹")}</Tag>}
                {!r.exists && (
                  <Button
                    size="small"
                    type="link"
                    onClick={(e) => {
                      e.stopPropagation();
                      relocate(r.path);
                    }}
                  >
                    {t("重新定位…")}
                  </Button>
                )}
              </div>
              {sums[r.path] && (
                <div style={{ marginBottom: 6 }}>
                  <div className="row" style={{ justifyContent: "space-between", fontSize: 12 }}>
                    <span className="muted">
                      {t("{images} 张图，已标 {labeled} 张", { images: sums[r.path]!.images, labeled: sums[r.path]!.labeled })}
                    </span>
                    <span className="dim">{sums[r.path]!.runs ? t("训练过 {n} 次", { n: sums[r.path]!.runs }) : t("还没训练")}</span>
                  </div>
                  <Progress
                    percent={sums[r.path]!.images ? Math.round((sums[r.path]!.labeled / sums[r.path]!.images) * 100) : 0}
                    size="small"
                    showInfo={false}
                  />
                </div>
              )}
              <div className="dim" style={{ fontSize: 12, wordBreak: "break-all" }}>
                {r.path}
              </div>
              <div className="dim" style={{ fontSize: 12, marginTop: 4 }}>
                {t("{time}打开", { time: ago(r.openedAt) })}
              </div>
            </div>
          ))}
        </div>
      )}

      <NewProjectModal
        openState={showNew}
        onClose={() => {
          setShowNew(false);
          setFromFolder(null);
        }}
        initialName={fromFolder ? fromFolder.split(/[\\/]/).filter(Boolean).pop() : undefined}
        importDir={fromFolder}
      />
    </div>
  );
}
