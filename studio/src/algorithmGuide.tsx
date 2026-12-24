import type { AlgorithmDetail } from "./api";
import { AlgorithmIllustration } from "./algorithmIllustration";
import { useStudioText } from "./preferences";

type Copy = [english: string, chinese: string];
interface Guide {
  summary: Copy;
  explanation: Copy;
  stages: [Copy, Copy, Copy];
  uses: [Copy, Copy, Copy];
  inputs: Copy;
  parameters: [key: string, description: Copy, defaultValue: string | null][];
}

// These describe the built-in SDK recipes. They never populate the user's draft.
const rounds: Guide["parameters"][number] = ["training.num_rounds", ["Boosting rounds", "提升轮数"], "10"];
const tolerance: Guide["parameters"][number] = ["tolerance", ["Convergence tolerance", "收敛容差"], "1e-6"];
const hidden: Guide["parameters"][number] = ["model.hidden_units", ["Units per hidden layer", "各隐藏层的神经元数"], "[16, 8]"];
const supervised: Copy = ["Feature columns and a target column for the selected task.", "提供特征列和与任务匹配的目标列。"];
const trees: Guide["stages"] = [["Tree 1", "树 1"], ["Tree 2", "树 2"], ["Tree 3", "树 3"]];

const guides = new Map<string, Guide>([
  ["xgboost", {
    summary: ["Boosted decision trees for classification and regression.", "逐轮训练决策树，完成分类或回归预测。"],
    explanation: ["Each new tree corrects errors from earlier rounds.", "每一棵新树都在前几轮的基础上修正预测误差。"],
    stages: trees,
    uses: [["Credit risk scoring", "信用风险评分"], ["Conversion prediction", "转化率预测"], ["Sales forecasting", "销量预测"]],
    inputs: supervised,
    parameters: [rounds, ["model.max_depth", ["Maximum tree depth", "最大树深度"], null],
      ["model.learning_rate", ["Contribution of each new tree", "每棵新树的贡献权重"], null]],
  }],
  ["lightgbm", {
    summary: ["Grow trees one leaf at a time for classification and regression.", "逐叶生长决策树，用于分类和回归。"],
    explanation: ["At each step, split the leaf with the largest gain.", "每一步选择收益最大的叶节点进行分裂。"],
    stages: [["First split", "首次分裂"], ["Best leaf", "选择最优叶子"], ["Grow branch", "生长分支"]],
    uses: [["Demand forecasting", "需求预测"], ["Click prediction", "点击率预测"], ["Fraud detection", "欺诈识别"]],
    inputs: supervised,
    parameters: [rounds, ["model.objective", ["Training objective", "训练目标"], null]],
  }],
  ["random_forest", {
    summary: ["Combine independent trees for classification and regression.", "汇总多棵独立决策树的分类或回归结果。"],
    explanation: ["Trees train on varied samples and features. Their predictions are averaged.", "各棵树使用不同的样本和特征，将预测概率或回归值取平均。"],
    stages: [["Sample", "抽样"], ["Fit trees", "训练多棵树"], ["Average", "取平均"]],
    uses: [["Fault detection", "故障识别"], ["Risk classification", "风险分类"], ["Price estimation", "价格估计"]],
    inputs: supervised,
    parameters: [["n_estimators", ["Number of trees", "决策树数量"], "32"], ["seed", ["Random seed", "随机种子"], "42"]],
  }],
  ["linear_regression", {
    summary: ["Predict a continuous value from a weighted sum of features.", "用特征的加权和预测连续数值。"],
    explanation: ["Adjust the line to reduce the squared distances between observations and predictions.", "调整直线，减小观测值与预测值之间的残差平方和。"],
    stages: [["Observations", "观测值"], ["Adjust slope", "调整斜率"], ["Fitted line", "拟合直线"]],
    uses: [["Revenue forecasting", "营收预测"], ["Cost estimation", "成本估计"], ["Energy demand", "能耗预测"]],
    inputs: ["Feature columns and a numeric target.", "提供特征列和连续数值目标列。"],
    parameters: [["learning_rate", ["Step size for coefficient updates", "系数更新步长"], "0.05"], tolerance],
  }],
  ["logistic_regression", {
    summary: ["Estimate the probability of a binary outcome.", "估计二分类任务中正例的概率。"],
    explanation: ["A sigmoid maps scores to probabilities. A threshold separates the two classes.", "用 Sigmoid 函数将得分转换为概率，再按阈值划分两类。"],
    stages: [["Scores", "得分"], ["Probability", "概率"], ["Threshold", "分类阈值"]],
    uses: [["Churn prediction", "流失预测"], ["Default risk", "违约风险"], ["Response prediction", "响应预测"]],
    inputs: ["Feature columns and a binary target.", "提供特征列和二分类目标列。"],
    parameters: [["C", ["Inverse regularization strength", "正则化强度的倒数"], "1.0"],
      ["learning_rate", ["Step size for coefficient updates", "系数更新步长"], "0.25"], tolerance],
  }],
  ["kmeans", {
    summary: ["Group similar observations by distance to cluster centers.", "依据样本与聚类中心的距离，将相似样本分组。"],
    explanation: ["Assign points to the nearest center, then move each center to its group mean.", "将样本分配给最近的中心，再将中心移到组内样本的均值处。"],
    stages: [["Initialize", "初始化"], ["Assign & update", "分配与更新"], ["Converge", "收敛"]],
    uses: [["Customer segmentation", "客户分群"], ["Product grouping", "商品分组"], ["Document clustering", "文档聚类"]],
    inputs: ["Train on numeric features only. Omit labels and sample weights.", "训练集仅使用数值特征，不传标签和样本权重。"],
    parameters: [["n_clusters", ["Number of clusters", "聚类数量"], "8"], ["max_iter", ["Maximum iterations", "最大迭代次数"], "100"],
      ["tolerance", ["Convergence tolerance", "收敛容差"], "1e-4"]],
  }],
  ["dnn", {
    summary: ["Learn nonlinear patterns in tabular data for binary classification.", "学习表格数据中的非线性规律，用于二分类。"],
    explanation: ["Each hidden layer transforms signals from the previous layer into new features.", "每层神经元对上一层的信号进行变换，形成新的特征。"],
    stages: [["Features", "输入特征"], ["Hidden layers", "隐藏层"], ["Prediction", "预测"]],
    uses: [["Ad response", "广告响应"], ["Transaction risk", "交易风险"], ["Purchase intent", "购买意向"]],
    inputs: ["Ordered features and a binary label.", "提供顺序固定的特征列和二分类标签。"],
    parameters: [hidden, ["optimizer.learning_rate", ["Optimizer step size", "优化器步长"], "0.001"]],
  }],
  ["pu", {
    summary: ["Learn from confirmed positives and unlabeled observations.", "利用已确认的正例和未标记样本学习分类。"],
    explanation: ["The unlabeled group can contain positives. The class prior helps estimate risk.", "未标记样本中也可能存在正例，利用正类先验估计分类风险。"],
    stages: [["Positives", "已知正例"], ["Unlabeled", "未标记样本"], ["Estimated scores", "估计得分"]],
    uses: [["Lead scoring", "潜客评分"], ["Anomaly screening", "异常筛查"], ["Content discovery", "内容发现"]],
    inputs: ["Identify positives and unlabeled rows. Set the positive class prior between 0 and 1, exclusive.", "标明正例和未标记样本，正类先验须大于 0 且小于 1。"],
    parameters: [["loss.class_prior", ["Positive class prior", "正类先验"], "required"], ["loss.type", ["Risk estimator", "风险估计方法"], "nnpu"], hidden],
  }],
  ["x_learner", {
    summary: ["Estimate how treatment effects vary across groups.", "估计干预效果在不同人群中的差异。"],
    explanation: ["Estimate outcomes for each group, impute effects, then combine the two effect models.", "分别估计两组结果，推算个体效应，再对两组效应模型加权。"],
    stages: [["Group outcomes", "分组结果"], ["Impute effects", "推算效应"], ["Combine", "加权合并"]],
    uses: [["Campaign uplift", "营销增益"], ["Offer targeting", "优惠投放"], ["Retention effects", "挽留效果评估"]],
    inputs: ["Provide feature, treatment, outcome and identity columns.", "提供特征列、干预列、结果列和样本标识列。"],
    parameters: [["training.cross_fit_folds", ["Cross-fitting folds", "交叉拟合折数"], "5"],
      ["training.propensity_clip", ["Bounds for propensity scores", "倾向得分截断区间"], "[0.01, 0.99]"]],
  }],
]);

export function useAlgorithmGuide(name: string) {
  const { locale } = useStudioText();
  const guide = guides.get(name);
  if (!guide) return;
  const translate = (copy: Copy) => copy[locale === "zh-CN" ? 1 : 0];
  return {
    summary: translate(guide.summary),
    explanation: translate(guide.explanation),
    stages: guide.stages.map(translate),
    uses: guide.uses.map(translate),
    inputs: translate(guide.inputs),
    parameters: guide.parameters.map(([key, description, value]) => ({ key, description: translate(description), value })),
  };
}

export function InputFacts({ detail }: { detail: AlgorithmDetail }) {
  const { t } = useStudioText();
  const guide = useAlgorithmGuide(detail.name);
  function roles(required: boolean) {
    // Some SDK validators require a train binding without declaring a routing policy.
    if (!detail.input_roles) {
      const requiresTrain = ["kmeans", "random_forest", "linear_regression", "logistic_regression", "x_learner"];
      if (required && detail.registered && requiresTrain.includes(detail.name)) return t("train");
      return t("Undeclared");
    }
    return detail.input_roles.filter((role) => role.required === required)
      .map(({ name }) => t(name)).join(", ") || t("None");
  }
  return <>
    <dl className="input-facts">
      <div><dt>{t("Input views")}</dt><dd>{detail.input_views.map((view) => view === "ray_data" ? "Ray Data" : view).join(", ") || t("Undeclared")}</dd></div>
      <div><dt>{t("Required inputs")}</dt><dd>{roles(true)}</dd></div>
      <div><dt>{t("Optional inputs")}</dt><dd>{roles(false)}</dd></div>
    </dl>
    {guide && <p className="input-hint">{guide.inputs}</p>}
  </>;
}

export function AlgorithmOverview({ detail }: { detail: AlgorithmDetail }) {
  const { t } = useStudioText();
  const guide = useAlgorithmGuide(detail.name);
  // The built-ins share these compatible profiles in docs/reference/support-matrix.md.
  // Validation evidence is separate and comes from the running SDK.
  const builtIn = guide && detail.fit_implementation?.startsWith("tributo.official.");
  return <div className="algorithm-overview">
    {guide && <AlgorithmIllustration name={detail.name} stages={guide.stages} explanation={guide.explanation} />}
    <div className="guide-columns">
      {guide && <section className="guide-card">
        <h3>{t("Use cases")}</h3>
        <ul className="guide-uses">{guide.uses.map((item) => <li key={item}>{item}</li>)}</ul>
      </section>}
      <section className="guide-card"><h3>{t("Data requirements")}</h3><InputFacts detail={detail} /></section>
    </div>
    <section className="guide-card">
      <h3>{t("Execution")}</h3>
      <dl className="facts algorithm-facts">
        <div><dt>{t("Configuration")}</dt><dd>{detail.form_schema ? t("Form") + " / JSON" : "JSON"}</dd></div>
        <div><dt>{t("Compatible profiles")}</dt><dd>{builtIn && detail.registered ? t("Local / Cluster") : t("Undeclared")}</dd></div>
        <div><dt>{t("Validated SDK profiles")}</dt><dd>{detail.validated_profiles.map(t).join(", ") || t("Undeclared")}</dd></div>
        <div><dt>{t("Registration")}</dt><dd>{t(detail.registered ? "Registered" : "Unavailable")}</dd></div>
      </dl>
      <details>
        <summary>{t("Implementation details")}</summary>
        <dl className="facts algorithm-facts">
          <div><dt>{t("Capabilities")}</dt><dd>{detail.capabilities.join(", ") || t("Undeclared")}</dd></div>
          <div><dt>{t("Default FIT implementation")}</dt><dd><code>{detail.fit_implementation ?? t("Unavailable")}</code></dd></div>
          <div><dt>{t("Model family")}</dt><dd>{detail.model_family?.replaceAll("_", " ") || t("Undeclared")}</dd></div>
          <div><dt>{t("Problem types")}</dt><dd>{detail.problem_types.map((type) => t(type).replaceAll("_", " ")).join(", ") || t("Undeclared")}</dd></div>
        </dl>
      </details>
      {detail.limitations.length > 0 && <ul>{detail.limitations.map((item) => <li key={item}>{item}</li>)}</ul>}
    </section>
  </div>;
}
