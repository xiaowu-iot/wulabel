import { isClsTask } from "./api";

/** 每个类别标多少才能训练：分类按张数，检测、分割、关键点按目标（框）数。
 *  min 是最低线（低于它训练页会提醒「标得太少」），good 是建议数。标注页、训练页、新手引导都用这一套 */
export const READY = {
  cls: { min: 20, good: 50 },
  box: { min: 30, good: 100 },
} as const;

export function readyOf(task: string | undefined) {
  return isClsTask(task) ? READY.cls : READY.box;
}

/** 所有类别都达到最低线（没有类别时算没达到） */
export function allReady(task: string | undefined, counts: number[]) {
  const { min } = readyOf(task);
  return counts.length > 0 && counts.every((n) => n >= min);
}
