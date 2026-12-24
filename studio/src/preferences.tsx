import { createContext, useContext, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Capabilities } from "./api";

type Locale = "en" | "zh-CN";
interface Preferences {
  locale: Locale;
  theme: "light" | "dark" | "system";
}
type Scope = Capabilities["preferences_storage"];
type Status = "ready" | "loading" | "saving" | "load-error" | "save-error";

const defaults: Preferences = {
  locale: "en", theme: "system",
};
const browserKey = "tributo.studio.preferences";
function displayPreferences(stored: unknown): Preferences {
  if (!stored || typeof stored !== "object") return defaults;
  const locale: unknown = Reflect.get(stored, "locale");
  const theme: unknown = Reflect.get(stored, "theme");
  return {
    locale: locale === "zh-CN" ? locale : defaults.locale,
    theme: theme === "light" || theme === "dark" || theme === "system" ? theme : defaults.theme,
  };
}

interface PreferenceSession {
  controller: AbortController;
  values: Preferences;
  changes: Partial<Preferences>;
  writing: boolean;
}

export function usePreferences(scope: Scope, token: string) {
  const [values, setValues] = useState<Preferences>(defaults);
  const [status, setStatus] = useState<Status>("ready");
  const [reload, setReload] = useState(0);
  const active = useRef<PreferenceSession>(undefined);

  useEffect(() => {
    const session: PreferenceSession = {
      controller: new AbortController(), values: defaults, changes: {}, writing: false,
    };
    active.current = session;
    setValues(defaults);
    setStatus(scope === "project" ? "loading" : "ready");
    if (scope === "browser") {
      try {
        session.values = displayPreferences(JSON.parse(window.localStorage.getItem(browserKey) ?? "{}"));
        setValues(session.values);
      } catch {
        // An unavailable or invalid browser store starts with defaults.
      }
    }
    if (scope === "project") {
      const { signal } = session.controller;
      api<{ preferences: Preferences }>(token, "/platform/preferences", { signal })
        .then(({ preferences }) => {
          if (signal.aborted) return;
          session.values = displayPreferences(preferences);
          setValues(session.values);
          setStatus("ready");
        })
        .catch(() => { if (!signal.aborted) setStatus("load-error"); });
    }
    return () => session.controller.abort();
  }, [scope, token, reload]);

  useEffect(() => {
    const page = document.documentElement;
    page.lang = values.locale;
    page.dataset.studioTheme = values.theme;
    return () => {
      page.lang = "en";
      delete page.dataset.studioTheme;
    };
  }, [values.locale, values.theme]);

  async function save(session: PreferenceSession) {
    if (scope === "browser") {
      try {
        window.localStorage.setItem(browserKey, JSON.stringify(session.values));
        setStatus("ready");
      } catch {
        setStatus("save-error");
      }
      return;
    }
    if (scope !== "project" || session.writing) return;
    const { signal } = session.controller;
    session.writing = true;
    setStatus("saving");
    try {
      while (!signal.aborted && Object.keys(session.changes).length) {
        const changes = session.changes;
        session.changes = {};
        try {
          const result = await api<{ preferences: Preferences }>(token, "/platform/preferences", {
            method: "PATCH", body: JSON.stringify(changes), signal,
          });
          if (signal.aborted) return;
          session.values = { ...displayPreferences(result.preferences), ...session.changes };
          setValues(session.values);
        } catch (error) {
          session.changes = { ...changes, ...session.changes };
          throw error;
        }
      }
      if (!signal.aborted) setStatus("ready");
    } catch {
      if (!signal.aborted) setStatus("save-error");
    } finally {
      session.writing = false;
    }
  }

  function update(changes: Partial<Preferences>) {
    const session = active.current;
    if (!session || session.controller.signal.aborted || status === "loading" || status === "load-error") return;
    session.values = { ...session.values, ...changes };
    setValues(session.values);
    if (scope === "project") session.changes = { ...session.changes, ...changes };
    void save(session);
  }

  function retry() {
    if (status === "load-error") setReload((value) => value + 1);
    else if (active.current) void save(active.current);
  }

  return { values, status, update, retry };
}

export const StudioLocale = createContext<Locale>("en");

const chinese: Record<string, string> = {
  "Runtime profiles": "运行配置",
  "Rows written": "已写入行数",
  "Prediction configuration": "预测配置",
  "Boosting rounds": "提升轮数",
  "Model": "模型",
  "Output": "输出",
  "Training": "训练",
  "Configure": "配置",
  "Parameters": "参数",
  "Inputs": "输入",
  "Required inputs": "必需输入",
  "Optional inputs": "可选输入",
  "How it works": "算法原理",
  "Use cases": "适用场景",
  "Data requirements": "数据要求",
  "Key parameters": "核心参数",
  "SDK default": "SDK 默认值",
  "Parameter": "参数名",
  "Description": "说明",
  "Compatible profiles": "兼容运行模式",
  "Local / Cluster": "本地 / 集群",
  "Implementation details": "实现详情",
  "Model family": "模型类别",
  "Problem types": "任务类型",
  "val": "验证集",
  "local": "本地",
  "cluster": "集群",
  "binary_classification": "二分类",
  "multi_class_classification": "多分类",
  "regression": "回归",
  "clustering": "聚类",
  "pu_learning": "正例与未标记学习",
  "causal_effect_estimation": "因果效应估计",
  "Advanced parameters": "高级参数",
  "Evaluation metric": "评估指标",
  "Max depth": "最大深度",
  "Learning rate": "学习率",
  "Subsample": "子采样比例",
  "Label column": "标签列",
  "Checkpoint path": "检查点路径",
  "Replace the example Bundle and checkpoint paths before running.": "运行前请替换示例 Bundle 路径和检查点路径。",
  "Provide a train input with ingestion and ordered features.": "请提供包含数据读取配置和有序特征的训练输入。",
  "SDK validation input": "SDK 验证输入",
  "Nullable": "可空",
  "Yes": "是",
  "No": "否",
  "Active filters": "当前过滤条件",
  "Last completed run": "最近完成的运行",
  "Workers in last completed run": "最近运行的 Worker 数",
  "Nodes in last completed run": "最近运行的节点数",
  "Execution duration": "执行耗时",
  "Run created": "运行已创建",
  "Ray job started": "Ray 作业已开始",
  "Ray job ended": "Ray 作业已结束",
  "Training result confirmed": "训练结果已确认",
  "Recorded stages": "已记录阶段",
  "min": "分",
  "sec": "秒",
  "Algorithm": "算法",
  "Algorithm library": "算法库",
  "Apply binding": "应用绑定",
  "Apply the saved binding for this model or edit the input JSON.": "请为当前模型应用保存的绑定，或编辑输入 JSON。",
  "Back": "上一步",
  "Back to datasets": "返回数据集",
  "Back to runs": "返回运行列表",
  "Bindings": "绑定",
  "Column name": "列名",
  "Column type": "列类型",
  "Continue working": "继续工作",
  "End session": "结束会话",
  "Studio · Managed": "Studio · 托管",
  "SDK · Local / S3": "SDK · 本地 / S3",
  "No built-in connector": "暂无内置连接器",
  "Boosting": "提升学习",
  "Ensemble": "集成学习",
  "Regression": "回归",
  "Classification": "分类",
  "Clustering": "聚类",
  "Deep learning": "深度学习",
  "Causal inference": "因果推断",
  "Copy selected IDs": "复制选中 ID",
  "Create dataset": "新建数据集",
  "Create prediction binding": "新建预测绑定",
  "Create training run": "创建训练运行",
  "Current revision": "当前修订",
  "Data access": "数据访问",
  "Dataset details": "数据集详情",
  "Duplicate run": "复制运行",
  "Edit dataset": "编辑数据集",
  "Environment": "环境",
  "Execution": "执行摘要",
  "Features": "特征",
  "Illustration": "原理示意",
  "Label": "标签",
  "Live reference": "实时引用",
  "Loading dataset revision…": "正在读取数据集修订…",
  "Logs": "日志",
  "Metadata": "元数据",
  "Metrics": "指标",
  "Configuration": "配置",
  "Artifacts": "制品",
  "New run": "新建运行",
  "Newest first": "最新优先",
  "Next": "下一步",
  "No matching columns.": "没有匹配的列。",
  "No datasets saved.": "尚未保存数据集。",
  "No recently opened datasets.": "暂无最近打开的数据集。",
  "No runtime profile selected.": "尚未选择运行配置。",
  "No training metrics were returned.": "未返回训练指标。",
  "Oldest first": "最早优先",
  "Open dataset": "打开数据集",
  "Prediction binding applied. Verify the columns against your local Parquet file.": "已应用预测绑定。请核对本地 Parquet 文件中的列。",
  "Recent algorithms": "最近访问的算法",
  "Recent datasets": "最近的数据集",
  "Recorded training metrics by round": "记录的逐轮训练指标",
  "Related runs": "关联运行",
  "Resolved model version": "解析后的模型版本",
  "Review": "确认",
  "Revision": "修订",
  "Revisions": "修订记录",
  "Run details": "运行详情",
  "Run events": "运行事件",
  "Run IDs copied.": "已复制运行 ID。",
  "Run summary": "运行摘要",
  "Save draft": "保存草稿",
  "Schema": "字段结构",
  "Search columns": "搜索字段",
  "Search datasets": "搜索数据集",
  "Set new Bundle and checkpoint paths in the algorithm configuration.": "请在算法配置中设置新的 Bundle 和检查点路径。",
  "Sort runs": "运行排序",
  "Sources": "数据源",
  "Submitting uses the selected runtime. Review the input and output paths before proceeding.": "作业将提交到所选的运行环境。请确认输入和输出路径。",
  "The revision fixes the query. Source rows may change.": "该修订固定查询条件，源表数据仍可能变化。",
  "Training run": "训练运行",
  "Training setup": "训练配置步骤",
  "Unchecked": "未检查",
  "Use binding in prediction": "在预测中使用绑定",
  "Use mapped columns": "使用已映射的列",
  "Replace data with a JSON object before applying mapped columns.": "应用映射前，请将 data 改为 JSON 对象。",
  "Use the JSON editor for this model input signature.": "此模型的输入签名需要使用 JSON 编辑器配置。",
  "Validation": "验证集",
  "View Bundle": "查看 Bundle",
  "View all runs": "查看全部运行",
  "View revisions": "查看修订记录",
  "Overview": "概览",
  "Algorithms": "算法",
  "Data": "数据",
  "Runtime": "运行环境",
  "Runs": "训练运行",
  "Models": "模型",
  "Predictions": "批量预测",
  "Workspace": "工作台",
  "Language": "语言",
  "Theme": "主题",
  "Navigation": "导航",
  "Use light theme": "使用浅色主题",
  "Use dark theme": "使用深色主题",
  "Follow system theme": "跟随系统主题",
  "Could not load preferences.": "无法读取偏好。",
  "Preferences have not been saved.": "偏好尚未保存。",
  "Retry": "重试",
  "Disconnect": "断开连接",
  "Runtime unchecked": "运行环境未检查",
  "Connect to Tributo Studio": "连接 Tributo Studio",
  "Checking connection…": "正在检查连接…",
  "Local access token": "本地访问令牌",
  "Connecting…": "正在连接…",
  "Connect": "连接",
  "Loading algorithm…": "正在加载算法…",
  "Registration": "注册状态",
  "Registered": "已注册",
  "Unavailable": "不可用",
  "Default FIT implementation": "默认训练实现",
  "Capabilities": "能力",
  "Input views": "输入视图",
  "Input roles": "输入角色",
  "Validated SDK profiles": "已验证的 SDK 配置",
  "Undeclared": "未声明",
  "required": "必填",
  "optional": "可选",
  "Search algorithms": "搜索算法",
  "Algorithm details": "算法详情",
  "No algorithms available.": "没有可用算法。",
  "No matching algorithms.": "没有匹配的算法。",
  "Algorithm configuration": "算法配置",
  "Editor mode": "编辑模式",
  "Form": "表单",
  "Configuration JSON": "配置 JSON",
  "Restore last valid JSON": "恢复上次有效的 JSON",
  "Validate configuration": "验证配置",
  "Validating…": "正在验证…",
  "This implementation has no form schema. Edit its configuration as JSON.": "此实现未提供表单结构，请使用 JSON 编辑配置。",
  "JSON validation paths": "JSON 中的路径仅用于配置验证：",
  "Use JSON to view and edit the remaining fields.": "用 JSON 查看和编辑其余字段。",
  "Enter a valid JSON object to continue.": "请输入有效的 JSON 对象。",
  "Configuration validation is unavailable.": "配置验证不可用。",
  "Configuration valid. Runtime environment unchecked.": "配置有效，运行环境尚未检查。",
  "Select…": "请选择…",
  "Data sources": "数据源",
  "Existing connection": "现有连接",
  "Connection name": "连接名称",
  "Source target": "数据源目标",
  "Save connection revision": "保存连接修订",
  "Test and save connection": "测试并保存连接",
  "Test saved connection": "测试已保存的连接",
  "Connection checked and saved.": "连接已检查并保存。",
  "Server connection succeeded.": "Server 已成功连接。",
  "Datasets": "数据集",
  "Train with this dataset": "使用此数据集训练",
  "Dataset name": "数据集名称",
  "Existing dataset": "现有数据集",
  "Connection": "连接",
  "Table name prefix": "表名前缀",
  "Source table": "源表",
  "Column name prefix": "列名前缀",
  "Selected columns:": "所选列：",
  "Comma-separated. Available:": "用逗号分隔。可用列：",
  "Unknown": "未知",
  "sufficient capacity": "容量充足",
  "insufficient capacity": "容量不足",
  "verified": "已验证",
  "Columns": "列",
  "Filters": "过滤条件",
  "Live table": "实时表",
  "Save dataset revision": "保存数据集修订",
  "Dataset revision saved.": "数据集修订已保存。",
  "Loading data sources…": "正在加载数据源…",
  "Ordered features": "有序特征",
  "dataset": "数据集",
  "label": "标签",
  "identity": "行标识",
  "treatment": "处理变量",
  "train": "训练集",
  "validation": "验证集",
  "test": "测试集",
  "Prediction input": "预测输入",
  "Training inputs": "训练输入",
  "Saved input binding": "已保存的输入绑定",
  "Load input binding": "加载输入绑定",
  "Save input binding": "保存输入绑定",
  "Input binding loaded.": "已加载输入绑定。",
  "Dataset binding saved.": "已保存数据集绑定。",
  "Save a dataset to map its columns.": "保存数据集后即可映射列。",
  "Loading training inputs…": "正在加载训练输入…",
  "Training environment": "训练环境",
  "Runtime profile": "运行配置",
  "Save a profile in Runtime to check the target environment.": "在运行环境页保存配置后即可检查目标环境。",
  "Probe dataset": "探测数据集",
  "Workers": "Worker 数量",
  "CPUs per worker": "每个 Worker 的 CPU 数",
  "Working…": "正在处理…",
  "Check Worker read": "检查 Worker 读取",
  "Training input": "训练输入",
  "SDK inputs": "SDK 输入",
  "SDK inputs (JSON)": "SDK 输入（JSON）",
  "Saved dataset binding": "已保存的数据集绑定",
  "Load or save a binding to submit training.": "加载或保存绑定后即可提交训练。",
  "Submit training": "提交训练",
  "Worker read": "Worker 读取",
  "Verified": "已验证",
  "Unverified": "未验证",
  "Worker CPU capacity": "Worker CPU 容量",
  "dependency": "依赖",
  "Installed distributions": "已安装的软件包",
  "Run": "运行",
  "Status": "状态",
  "Created": "创建时间",
  "Open run": "打开运行",
  "Open data workspace": "打开数据工作区",
  "Check runtime": "检查运行环境",
  "Recent training runs": "最近的训练运行",
  "Training submission is unavailable for this connection.": "当前连接无法提交训练。",
  "Loading training runs…": "正在加载训练运行…",
  "No training runs yet.": "暂无训练运行。",
  "Training runs": "训练运行",
  "Search loaded runs": "搜索已加载的运行",
  "Run status": "运行状态",
  "All statuses": "全部状态",
  "No matching runs.": "没有匹配的运行。",
  "Select": "选择",
  "Select run": "选择运行",
  "Run comparison": "运行比较",
  "Close comparison": "关闭比较",
  "Compare selected runs": "比较所选运行",
  "Clear selection": "清除选择",
  "Only completed runs can be compared.": "只能比较已完成的运行。",
  "Objective": "目标函数",
  "Training rounds": "训练轮数",
  "Parameter or metric": "参数或指标",
  "Metric definitions differ or are unavailable.": "指标口径不同或无法确认。",
  "Input revisions differ or are unverified.": "输入修订不同或无法确认。",
  "No comparable metrics were recorded.": "没有记录可比较的指标。",
  "Cancel run": "取消运行",
  "Retry run": "重试运行",
  "Check result again": "重新检查结果",
  "Attempt": "尝试",
  "Cancellation requested.": "已请求取消。",
  "A new Attempt was queued.": "新的尝试已排队。",
  "Result check requested.": "已请求检查结果。",
  "Ray submission": "Ray 提交",
  "Stages": "阶段",
  "Bundle location": "Bundle 位置",
  "Ray Train storage": "Ray Train 存储",
  "Training metrics": "训练指标",
  "Register model": "登记模型",
  "Registered model version": "已登记模型版本",
  "Load job logs": "加载作业日志",
  "The job has not emitted training logs.": "作业尚未输出训练日志。",
  "Ray job logs are unavailable.": "Ray 作业日志不可用。",
  "Model versions": "模型版本",
  "Register a Bundle from a successful training attempt.": "从已成功的训练尝试登记 Bundle。",
  "Model version": "模型版本",
  "Flavor": "制品类型",
  "Batch capability": "批量预测能力",
  "Declared by SDK": "由 SDK 声明",
  "Training attempt": "训练尝试",
  "Input binding": "输入绑定",
  "Aliases": "别名",
  "Alias": "别名",
  "None": "无",
  "Open training run": "打开训练运行",
  "Predict with this version": "使用此版本预测",
  "Alias saved.": "已保存别名。",
  "Model alias": "模型别名",
  "Set alias": "设置别名",
  "Prediction queued.": "预测已排队。",
  "Batch predictions": "批量预测",
  "Model or alias": "模型或别名",
  "Local test Parquet path": "本地测试 Parquet 路径",
  "Output binding": "输出绑定",
  "Preprocessing JSON (optional)": "预处理 JSON（可选）",
  "Submit prediction": "提交预测",
  "Prediction run": "预测运行",
  "Prediction runs": "预测运行",
  "Pinned model version": "固定模型版本",
  "Cancel prediction": "取消预测",
  "Retry prediction": "重试预测",
  "Parquet files": "Parquet 文件",
  "rows in": "行，位置",
  "Runtime profile saved.": "运行配置已保存。",
  "Loading runtime profiles…": "正在加载运行配置…",
  "Ray execution environments": "Ray 执行环境",
  "Ray Cluster": "Ray 集群",
  "Local": "本机",
  "Not configured": "未配置",
  "Not declared by Server": "Server 未声明",
  "Existing profile": "现有运行配置",
  "Profile name": "运行配置名称",
  "Ray target": "Ray 目标",
  "Save runtime profile": "保存运行配置",
  "Worker capability": "Worker 能力",
  "pending submission": "待提交",
  "submitting": "提交中",
  "queued": "排队中",
  "running": "运行中",
  "succeeded": "成功",
  "failed": "失败",
  "cancelled": "已取消",
  "Configure a local runtime profile for batch prediction.": "请配置本地运行环境以提交批量预测。",
  "result unconfirmed": "结果未确认",
  "Studio could not reach the Server. Try again.": "Studio 无法连接 Server，请重试。",
  "The access token was rejected.": "访问令牌无效。",
  "The Server could not complete this request.": "Server 无法完成请求。",
};

export function useStudioText() {
  const locale = useContext(StudioLocale);
  return { locale, t: (key: string) => studioText(locale, key) };
}

export function studioText(locale: Locale, key: string): string {
  return locale === "zh-CN" && Object.hasOwn(chinese, key) ? chinese[key] : key;
}

const languageLabels = { en: "EN", "zh-CN": "中文" } as const;
const themeOptions = [
  { value: "light", label: "Use light theme", icon: "M12 4v2m0 12v2M4 12h2m12 0h2M6.3 6.3l1.4 1.4m8.6 8.6 1.4 1.4m0-11.4-1.4 1.4m-8.6 8.6-1.4 1.4M15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 0 1 7 0Z" },
  { value: "dark", label: "Use dark theme", icon: "M20 15a8 8 0 0 1-11-11 8 8 0 1 0 11 11Z" },
  { value: "system", label: "Follow system theme", icon: "M4 5h16v11H4ZM8 20h8m-4-4v4" },
] as const;

export function PreferencesControls({ values, status, update, retry }: ReturnType<typeof usePreferences>) {
  const { t } = useStudioText();
  const disabled = status === "loading" || status === "load-error";
  return <div className="preference-tools">
    <div className="display-switch language-switch" role="group" aria-label={t("Language")}>
      {(["en", "zh-CN"] as const).map((locale) => <button type="button" key={locale}
        disabled={disabled} aria-pressed={values.locale === locale} lang={locale}
        aria-label={locale === "en" ? "English" : "简体中文"}
        onClick={() => { if (values.locale !== locale) update({ locale }); }}>{languageLabels[locale]}</button>)}
    </div>
    <div className="display-switch theme-switch" role="group" aria-label={t("Theme")}>
      {themeOptions.map(({ value, label, icon }) => <button type="button" key={value}
        disabled={disabled} aria-pressed={values.theme === value} aria-label={t(label)} title={t(label)}
        onClick={() => { if (values.theme !== value) update({ theme: value }); }}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d={icon} /></svg>
      </button>)}
    </div>
    {(status === "load-error" || status === "save-error") && <div className="display-switch-error">
      <p role="alert">{t(status === "load-error" ? "Could not load preferences." : "Preferences have not been saved.")}</p>
      <button type="button" onClick={retry}>{t("Retry")}</button>
    </div>}
  </div>;
}
