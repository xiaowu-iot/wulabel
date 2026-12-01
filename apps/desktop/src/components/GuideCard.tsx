import { useEffect, useState } from "react";
import { App, Button } from "antd";
import { CheckOutlined, CloseOutlined, ReadOutlined } from "@ant-design/icons";
import { api, errText, isClsTask, ProjectSummary, RecentProject } from "../api";
import { PageKey, prefs, useApp } from "../store";
import { currentLang, t } from "../i18n";
import { allReady, readyOf } from "../trainReady";

/** 官网教程：中文在根目录，其他语言在 /<语言>/ 下 */
export const guideUrl = () => {
  const l = currentLang();
  return `https://wulabel.xiaowuiot.com/${l === "zh" ? "" : l + "/"}guide.html`;
};

/** 「标一小批」按任务说怎么标、每类标多少 */
const labelTip = (task: string | undefined) => {
  const min = readyOf(task).min;
  if (task === "classify") return t("每个类别先标 {min} 张以上：按数字键选类别，一键一张", { min });
  if (task === "multilabel") return t("每个类别先勾 {min} 张以上；没问题的图勾「正常」这样的类别", { min });
  if (task === "detect") return t("每个类别先标 {min} 个框以上；文本提示能自动找目标", { min });
  if (task === "segment") return t("每个类别先描 {min} 个以上；SAM 点一下出轮廓", { min });
  if (task === "pose") return t("每个类别先标 {min} 个以上", { min });
  return t("先标几十到一两百张；SAM 点一下出轮廓，文本提示自动找目标");
};

/** 首页的新手引导：从新建项目到部署的六步，能判断的步骤自动打勾。
 *  latest / summary：最近打开的项目和它的概况（图片数、各类别标了多少、训练次数），用来判断导入、标注、训练三步，
 *  这三步的按钮直接打开这个项目的对应页面 */
export default function GuideCard({
  hasProject,
  latest,
  summary,
  onNewProject,
}: {
  hasProject: boolean;
  latest?: RecentProject | null;
  summary?: ProjectSummary | null;
  onNewProject: () => void;
}) {
  const [hidden, setHidden] = useState(prefs.get("guideHidden", "0") === "1");
  const [envReady, setEnvReady] = useState<boolean | null>(null);
  // 环境装了但缺组件：提示去补装，而不是重新装
  const [envMissing, setEnvMissing] = useState(false);
  const setPage = useApp((s) => s.setPage);
  const setProject = useApp((s) => s.setProject);
  const openPath = useApp((s) => s.project?.path);
  const { message } = App.useApp();
  const task = latest?.task;

  /** 打开最近的项目，去它的某个页面 */
  const go = async (page: PageKey) => {
    if (!latest) return;
    try {
      if (openPath !== latest.path) setProject(await api.openProject(latest.path));
      setPage(page);
    } catch (e) {
      message.error(errText(e));
    }
  };
  const goBtn = (page: PageKey, text: string) =>
    latest ? (
      <Button size="small" type="primary" onClick={() => go(page)}>
        {text}
      </Button>
    ) : null;

  useEffect(() => {
    if (hidden) return;
    api
      .envStatus(false)
      .then((s) => {
        setEnvReady(s.ready);
        setEnvMissing(!s.ready && !!s.python && s.missing.length > 0);
      })
      .catch(() => setEnvReady(false));
  }, [hidden]);

  if (hidden) {
    return (
      <div style={{ textAlign: "right", marginBottom: 8 }}>
        <Button
          size="small"
          type="link"
          onClick={() => {
            prefs.set("guideHidden", "0");
            setHidden(false);
          }}
        >
          {t("显示新手引导")}
        </Button>
      </div>
    );
  }

  const imported = !!summary && summary.images > 0;
  const labeled = !!summary && allReady(task, summary.labelCounts ?? []);
  const trained = !!summary && summary.runs > 0;
  // 装训练环境放在训练前一步：先把项目建起来、标上，用不着训练的人不用先装
  const steps = [
    {
      title: t("新建项目"),
      description: t("选任务类型：检测、分割、分类、关键点"),
      done: hasProject,
      action: hasProject ? null : (
        <Button size="small" type="primary" onClick={onNewProject}>
          {t("新建项目")}
        </Button>
      ),
    },
    {
      title: t("导入图片"),
      description: isClsTask(task)
        ? t("已经按类别分好文件夹的，导入时可以直接按文件夹名标好")
        : t("图片、文件夹、视频抽帧、摄像头采集，或导入已有数据集"),
      done: imported,
      action: imported ? null : goBtn("data", t("去导入")),
    },
    { title: t("标一小批"), description: labelTip(task), done: labeled, action: labeled || !imported ? null : goBtn("annotate", t("去标注")) },
    {
      title: t("装训练环境"),
      description: envReady ? t("已装好") : envMissing ? t("还缺几个组件，去设置页补装") : t("设置页一键安装；只标注可以跳过"),
      done: !!envReady,
      action: envReady ? null : (
        <Button size="small" onClick={() => setPage("settings")}>
          {t("去设置")}
        </Button>
      ),
    },
    {
      title: t("训练"),
      description: isClsTask(task) ? t("按推荐设置直接训；分类训得快，看哪类分错多就补哪类") : t("按推荐设置直接训；先看效果，再用模型预标注加图"),
      done: trained,
      action: trained || !labeled ? null : goBtn("train", t("去训练")),
    },
    { title: t("预标注和部署"), description: t("用训好的模型预标注剩下的图，评估后导出部署"), done: false, action: null },
  ];
  const current = steps.findIndex((s) => !s.done);

  return (
    <div className="card" style={{ marginBottom: 16 }}>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12, alignItems: "flex-start" }}>
        <div>
          <h2 style={{ fontSize: 15, margin: 0 }}>{t("第一次用？跟着这六步走一遍")}</h2>
          <div className="dim" style={{ fontSize: 12, marginTop: 2 }}>
            {t("标一小批 → 训练 → 用模型预标注剩下的 → 再训，越标越快")}
          </div>
        </div>
        <div className="row" style={{ flexWrap: "nowrap" }}>
          <Button size="small" icon={<ReadOutlined />} onClick={() => api.openUrl(guideUrl()).catch(() => {})}>
            {t("看使用教程")}
          </Button>
          <Button
            size="small"
            type="text"
            icon={<CloseOutlined />}
            title={t("不再显示")}
            onClick={() => {
              prefs.set("guideHidden", "1");
              setHidden(true);
            }}
          />
        </div>
      </div>
      {/* 自动换行的网格：宽屏一行六步，窗口窄或文字长（英文等）时排成两三行，不会挤在一起 */}
      <div className="guide-steps">
        {steps.map((s, i) => (
          <div key={s.title} className={"guide-step" + (s.done ? " done" : i === current ? " cur" : "")}>
            <div className="n">{s.done ? <CheckOutlined /> : i + 1}</div>
            <div style={{ minWidth: 0 }}>
              <div className="tt">{s.title}</div>
              <div className="dd">{s.description}</div>
              {s.action && <div style={{ marginTop: 6 }}>{s.action}</div>}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
