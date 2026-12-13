"""Static data-flow analysis: where did each variable come from, and what was fitted or scored on it?

The walker visits statements top to bottom and tags every value with its provenance:

    full / train / test / val   which rows it holds
    pre:<n>                     it went through the transformer fitted at event n
    fit:<n>                     it was predicted by the model fitted at event n
    pred / proba / agg / win    hard prediction / score / column statistic / windowed or grouped
    idx / mask                  row positions from a CV splitter / a boolean row filter

Tools read the resulting event list. It is a heuristic, not an interpreter: user code never runs.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field, replace

from .parser import ParsedPipeline, Unit

HOLDOUT = {"test", "val"}
ROWS = {"full", "train"} | HOLDOUT

PREPROCESSORS = set(
    "StandardScaler MinMaxScaler RobustScaler MaxAbsScaler PowerTransformer QuantileTransformer SimpleImputer "
    "KNNImputer IterativeImputer PCA TruncatedSVD NMF FastICA KernelPCA FactorAnalysis TfidfVectorizer "
    "CountVectorizer KBinsDiscretizer ColumnTransformer VarianceThreshold".split()
)
ENCODERS = {"OneHotEncoder", "OrdinalEncoder"}
SUPERVISED = set(
    "SelectKBest SelectPercentile SelectFromModel RFE RFECV SelectFdr SelectFpr SelectFwe SequentialFeatureSelector "
    "TargetEncoder LeaveOneOutEncoder CatBoostEncoder WOEEncoder JamesSteinEncoder".split()
)
RESAMPLERS = set(
    "SMOTE SMOTENC SMOTEN BorderlineSMOTE SVMSMOTE KMeansSMOTE ADASYN RandomOverSampler RandomUnderSampler "
    "SMOTEENN SMOTETomek NearMiss TomekLinks EditedNearestNeighbours".split()
)
STATELESS = set(
    "LabelEncoder LabelBinarizer Normalizer PolynomialFeatures FunctionTransformer HashingVectorizer KMeans DBSCAN "
    "TSNE UMAP AgglomerativeClustering GaussianMixture MiniBatchKMeans NearestNeighbors Tokenizer".split()
)
SEARCHERS = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "BayesSearchCV"}
CLASSIFIERS = {"LogisticRegression", "LogisticRegressionCV", "SVC", "LinearSVC", "NuSVC", "GaussianNB", "MultinomialNB",
               "BernoulliNB", "ComplementNB", "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis", "Perceptron"}
REGRESSORS = {"LinearRegression", "Ridge", "RidgeCV", "Lasso", "LassoCV", "ElasticNet", "ElasticNetCV", "SVR",
              "LinearSVR", "BayesianRidge", "HuberRegressor", "PoissonRegressor"}
OTHER_MODELS = {"Sequential", "Model", "Pipeline", "ImbPipeline"}
SPLITTERS = set(
    "KFold StratifiedKFold GroupKFold StratifiedGroupKFold TimeSeriesSplit RepeatedKFold RepeatedStratifiedKFold "
    "ShuffleSplit StratifiedShuffleSplit GroupShuffleSplit LeaveOneOut LeaveOneGroupOut PredefinedSplit".split()
)
CV_FUNCS = {"cross_val_score", "cross_validate", "cross_val_predict"}

CLASSIFICATION_METRICS = set(
    "accuracy_score balanced_accuracy_score precision_score recall_score f1_score fbeta_score roc_auc_score "
    "average_precision_score precision_recall_curve roc_curve classification_report confusion_matrix log_loss "
    "matthews_corrcoef cohen_kappa_score brier_score_loss precision_recall_fscore_support jaccard_score".split()
)
REGRESSION_METRICS = set(
    "mean_squared_error root_mean_squared_error mean_absolute_error r2_score mean_absolute_percentage_error "
    "median_absolute_error explained_variance_score mean_squared_log_error max_error mean_pinball_loss".split()
)
SCORING_NAMES = {
    "accuracy": "accuracy_score", "acc": "accuracy_score", "balanced_accuracy": "balanced_accuracy_score",
    "f1": "f1_score", "f1_macro": "f1_score", "f1_weighted": "f1_score", "f1_micro": "f1_score",
    "precision": "precision_score", "recall": "recall_score", "roc_auc": "roc_auc_score",
    "average_precision": "average_precision_score", "neg_log_loss": "log_loss", "r2": "r2_score",
    "neg_mean_squared_error": "mean_squared_error", "neg_root_mean_squared_error": "root_mean_squared_error",
    "neg_mean_absolute_error": "mean_absolute_error", "mse": "mean_squared_error", "mae": "mean_absolute_error",
    "auc": "roc_auc_score",
}
STATS = {"mean", "median", "std", "var", "min", "max", "mode", "quantile"}
NOT_COLUMNS = {"values", "T", "iloc", "loc", "at", "iat", "index", "columns", "shape", "dt", "str", "data", "target",
               "dtypes", "size", "cat", "feature_names", "best_estimator_"}
TIME_NAME = re.compile(r"(^|_)(date|datetime|timestamp|time|year|month|week|day|ds)(_|$)", re.I)


@dataclass(frozen=True)
class Cols:
    """Which columns a frame may hold. included=None means 'all of them, minus dropped'."""

    included: frozenset | None = None
    dropped: frozenset = frozenset()

    def has(self, c: str) -> bool:
        return c not in self.dropped and (self.included is None or c in self.included)

    def drop(self, names) -> "Cols":
        return replace(self, dropped=self.dropped | frozenset(names))

    @property
    def single(self) -> str | None:
        return next(iter(self.included)) if self.included is not None and len(self.included) == 1 else None


@dataclass(frozen=True)
class Val:
    tags: frozenset = frozenset()
    cols: Cols | None = None
    cls: str | None = None
    inner: tuple[str, ...] = ()
    kw: tuple = ()  # constructor keyword constants
    items: tuple["Val", ...] | None = None

    def tag(self, *add: str, remove=()) -> "Val":
        return replace(self, tags=(self.tags - frozenset(remove)) | frozenset(add), items=None)

    @property
    def rows(self) -> set[str]:
        return set(self.tags & ROWS)

    @property
    def options(self) -> dict:
        return dict(self.kw)


@dataclass
class Event:
    kind: str  # split | fit | cv | score | time | early_stop
    n: int
    loc: str
    snippet: str
    tags: frozenset = frozenset()
    name: str = ""  # class, function or metric name
    role: str = ""
    info: dict = field(default_factory=dict)
    loops: tuple = ()

    @property
    def rows(self) -> set[str]:
        return set(self.tags & ROWS)


def role_of(v: Val) -> str:
    names = (v.cls,) if v.cls and v.cls != "?" else v.inner
    if v.cls in {"Pipeline", "ImbPipeline"} and v.inner and not any(is_model(c) for c in v.inner):
        names = v.inner  # a preprocessing-only pipeline
    for c in names:
        if c in RESAMPLERS:
            return "resample"
        if c in SUPERVISED:
            return "select"
        if c in PREPROCESSORS:
            return "preprocess"
        if c in ENCODERS:
            return "encode"
        if c in STATELESS:
            return "stateless"
        if c in SEARCHERS:
            return "search"
        if is_model(c):
            return "model"
    return ""


def is_model(c: str) -> bool:
    return c in CLASSIFIERS | REGRESSORS | OTHER_MODELS or c.endswith(("Classifier", "Regressor"))


def is_estimator(c: str) -> bool:
    return is_model(c) or c in PREPROCESSORS | ENCODERS | SUPERVISED | RESAMPLERS | STATELESS | SEARCHERS | SPLITTERS


def rows_from_name(name: str) -> str | None:
    tokens = [t for t in re.split(r"[_\d.]+", name.lower()) if t]
    for t in tokens:
        t = t[1:] if t[:1] in "xy" and t[1:] in {"train", "test", "val", "valid", "tr", "te"} else t
        if t in {"train", "tr", "training"}:
            return "train"
        if t in {"val", "valid", "validation", "dev"}:
            return "val"
        if t in {"test", "te", "holdout", "oot"}:
            return "test"
    return None


class Analysis:
    def __init__(self, pipeline: ParsedPipeline):
        self.pipeline = pipeline
        self.events: list[Event] = []
        self.derived: dict[str, dict] = {}  # column -> how it was computed
        self.target_issues: list[dict] = []
        self.targets: list[str] = []
        self.imports: set[str] = set()
        self.alias: dict[str, str] = {}
        self.consts: dict[str, object] = {}
        self.compiled_metrics: list[str] = []
        self.incomplete = False
        self.env: dict[str, Val] = {}
        self._funcs: dict[str, tuple[ast.FunctionDef, Unit]] = {}
        self._called: set[str] = set()
        self._stack: list[str] = []
        self._returns: list[list[Val]] = []
        self._loops: list[tuple[int, str]] = []
        self._budget = 60_000  # nodes; bounds work on adversarial input
        self.unit: Unit = pipeline.units[0]
        try:
            for unit in pipeline.units:
                if unit.tree:
                    self.unit = unit
                    self.body(unit.tree.body)
            for name, (fn, unit) in list(self._funcs.items()):
                if name not in self._called:
                    self.unit = unit
                    self.call_function(name, [], {})
        except (RecursionError, _Budget):
            self.incomplete = True

    # ---------- helpers ----------
    def of(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]

    @property
    def model_fits(self) -> list[Event]:
        return [e for e in self.of("fit") if e.role in ("model", "search")]

    def emit(self, kind: str, node: ast.AST, tags=frozenset(), name="", role="", **info) -> Event:
        line = getattr(node, "lineno", 1)
        e = Event(kind, len(self.events), self.unit.loc(line), self.unit.line(line), frozenset(tags), name, role, info,
                  tuple(self._loops))
        self.events.append(e)
        return e

    def names(self, node) -> list[str] | None:
        """Resolve a string / list of strings, following simple constants."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            out = []
            for e in node.elts:
                got = self.names(e)
                if got is None:
                    return None
                out += got
            return out
        if isinstance(node, ast.Name):
            v = self.consts.get(node.id)
            return v if isinstance(v, list) else None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = self.names(node.left), self.names(node.right)
            return a + b if a is not None and b is not None else None
        return None

    def colspec(self, node) -> Cols | None:
        """Columns picked out by an index expression."""
        got = self.names(node)
        if got is not None:
            return Cols(frozenset(got))
        if isinstance(node, ast.Name) and isinstance(self.consts.get(node.id), Cols):
            return self.consts[node.id]
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            gen = node.generators[0]
            if ast.unparse(gen.iter).endswith((".columns", ".columns)", ".columns.tolist()")):
                dropped: list[str] = []
                for cond in gen.ifs:
                    if not (isinstance(cond, ast.Compare) and isinstance(cond.ops[0], (ast.NotEq, ast.NotIn))):
                        return None
                    got = self.names(cond.comparators[0])
                    if got is None:
                        return None
                    dropped += got
                return Cols().drop(dropped)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"drop", "difference"} and node.args and ast.unparse(node.func.value).endswith(".columns"):
                got = self.names(node.args[0])
                return Cols().drop(got) if got is not None else None
            if node.func.attr in {"tolist", "to_list"}:
                return self.colspec(node.func.value)
        return None

    # ---------- statements ----------
    def body(self, stmts) -> None:
        for s in stmts:
            self.stmt(s)

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, ast.Import):
            for a in s.names:
                self.imports.add(a.name.split(".")[0])
        elif isinstance(s, ast.ImportFrom):
            self.imports.add((s.module or "").split(".")[0])
            for a in s.names:
                self.alias[a.asname or a.name] = a.name
        elif isinstance(s, ast.Assign):
            v = self.eval(s.value)
            for t in s.targets:
                self.assign(t, v, s.value)
        elif isinstance(s, ast.AnnAssign) and s.value:
            self.assign(s.target, self.eval(s.value), s.value)
        elif isinstance(s, ast.AugAssign):
            self.assign(s.target, self.union([self.eval(s.target), self.eval(s.value)]), s.value)
        elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._funcs[s.name] = (s, self.unit)
        elif isinstance(s, ast.ClassDef):
            self.body([b for b in s.body if isinstance(b, (ast.FunctionDef, ast.Assign))])
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            v = self.eval(s.iter)
            nested = [x for i in v.items or () for x in (i, *(i.items or ()))]
            kind = "cv" if any("idx" in x.tags for x in nested) else self.loop_kind(s.iter)
            self.bind_loop(s.target, v)
            self._loops.append((id(s), kind))
            self.body(s.body)
            self._loops.pop()
            self.body(s.orelse)
        elif isinstance(s, ast.While):
            self.eval(s.test)
            self.body(s.body)
        elif isinstance(s, ast.If):
            self.eval(s.test)
            self.body(s.body)
            self.body(s.orelse)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for i in s.items:
                self.eval(i.context_expr)
            self.body(s.body)
        elif isinstance(s, ast.Try):
            for part in (s.body, *[h.body for h in s.handlers], s.orelse, s.finalbody):
                self.body(part)
        elif isinstance(s, ast.Return):
            v = self.eval(s.value) if s.value else Val()
            if self._returns:
                self._returns[-1].append(v)
        elif isinstance(s, ast.Delete):
            for t in s.targets:
                if isinstance(t, ast.Subscript):
                    self.drop_cols(t.value, self.names(t.slice))
        elif isinstance(s, ast.Expr):
            self.eval(s.value)

    @staticmethod
    def loop_kind(it: ast.expr) -> str:
        text = ast.unparse(it)
        if re.search(r"range\(|ParameterGrid|product\(|linspace|logspace|arange", text):
            return "params"
        if isinstance(it, (ast.List, ast.Tuple)) and it.elts and all(isinstance(e, ast.Constant) for e in it.elts):
            return "params"
        return "other"

    def bind_loop(self, target, v: Val) -> None:
        if isinstance(target, ast.Tuple):
            if v.items and len(target.elts) == len(v.items):
                for t, x in zip(target.elts, v.items):
                    self.bind_loop(t, x)
            else:  # enumerate(...), zip(...), dict.items()
                for t in target.elts:
                    self.bind_loop(t, v)
        elif isinstance(target, ast.Name):
            est = v.inner and not v.cls
            self.env[target.id] = replace(v, cls="?") if est else v
            self.consts.pop(target.id, None)

    def assign(self, target, v: Val, value: ast.expr, unpacked: bool = False) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            n = len(target.elts)
            parts = v.items if v.items and len(v.items) == n else [v] * n
            values = value.elts if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == n else [value] * n
            for t, x, node in zip(target.elts, parts, values):
                self.assign(t, x, node, unpacked=True)
            return
        if isinstance(target, ast.Starred):
            return
        if isinstance(target, ast.Subscript):
            self.assign_column(target, v, value)
            return
        key = ast.unparse(target)
        spec = self.names(value)
        self.consts[key] = spec if spec is not None else self.colspec(value)
        self.env[key] = self.rename_rows(key, v, value, unpacked)

    def is_row_index(self, name: ast.Name) -> bool:
        """A stored mask or row index, as opposed to a stored list of column names."""
        return bool(self.env.get(name.id, Val()).tags & {"mask", "idx"}) or rows_from_name(name.id) is not None

    def selects_rows(self, node: ast.Subscript) -> bool:
        idx = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) and node.slice.elts else node.slice
        if isinstance(idx, ast.Slice):
            return idx.lower is not None or idx.upper is not None
        if isinstance(idx, ast.Name):
            return self.is_row_index(idx)
        return isinstance(idx, (ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Call)) and self.colspec(idx) is None

    def rename_rows(self, key: str, v: Val, value: ast.expr, unpacked: bool) -> Val:
        """`test = df[df.date >= cutoff]`: the variable's name tells us which rows it holds."""
        hint = rows_from_name(key)
        if not hint or v.cls:
            return v
        if v.rows & HOLDOUT and hint in HOLDOUT and "train" not in v.rows:
            return v.tag(hint, remove=HOLDOUT)
        if "full" not in v.tags:
            return v
        text = ast.unparse(value)
        picks_rows = any(isinstance(n, ast.Subscript) and self.selects_rows(n) for n in ast.walk(value)) or re.search(
            r"\.(sample|query|head|tail|drop\(\w+\.index)", text)
        loads = re.search(r"\bread_\w+\(", text)
        custom = unpacked and isinstance(value, ast.Call) and not loads  # X_train, X_test = my_split(X)
        if hint == "train" and not (picks_rows or custom):
            return v
        if hint in HOLDOUT and not (picks_rows or custom or loads):
            return v
        if hint in HOLDOUT:
            random = bool(re.search(r"\.sample\(|\.index\)|rand|permutation|shuffle", text))
            self.emit("split", value, v.tags, "separate file" if loads else "manual split", random=random, manual=True)
        return v.tag(hint, remove=ROWS)

    def assign_column(self, target: ast.Subscript, v: Val, value: ast.expr) -> None:
        base = target.value.value if isinstance(target.value, ast.Attribute) and target.value.attr in {"loc", "iloc"} else target.value
        idx = target.slice.elts[-1] if isinstance(target.slice, ast.Tuple) and target.slice.elts else target.slice
        key = ast.unparse(base)
        old = self.env.get(key)
        if old is None:
            return
        cols = self.names(idx)
        self.env[key] = replace(old, tags=old.tags | {t for t in v.tags if t.startswith("pre:")})
        if cols is None:
            return
        if old.cols:
            inc = old.cols.included
            self.env[key] = replace(self.env[key], cols=Cols(None if inc is None else inc | set(cols), old.cols.dropped - set(cols)))
        if len(cols) == 1:
            shifts = [n for n in ast.walk(value) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "shift"]
            future = any(a for n in shifts for a in [*n.args, *[k.value for k in n.keywords if k.arg == "periods"]]
                         if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub))
            deps = self.column_refs(value)
            if cols[0] in deps and len(deps) == 1:
                return  # in-place transform of the same column
            self.derived[cols[0]] = {"deps": deps - {cols[0]}, "shift": bool(shifts), "future": future,
                                     "loc": self.unit.loc(value.lineno), "snippet": self.unit.line(value.lineno)}

    def column_refs(self, node) -> set[str]:
        refs: set[str] = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Subscript) and self.env.get(ast.unparse(n.value), Val()).rows:
                refs |= set(self.names(n.slice) or [])
            elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Call) and "groupby" in ast.unparse(n.value):
                refs |= set(self.names(n.slice) or [])
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and self.env.get(n.value.id, Val()).cols:
                if n.attr not in NOT_COLUMNS and not any(isinstance(c, ast.Call) and c.func is n for c in ast.walk(node)):
                    refs.add(n.attr)
        return refs

    def drop_cols(self, base, names) -> None:
        key = ast.unparse(base)
        if key in self.env and self.env[key].cols and names is not None:
            self.env[key] = replace(self.env[key], cols=self.env[key].cols.drop(names))

    # ---------- expressions ----------
    @staticmethod
    def union(vals: list[Val]) -> Val:
        tags: frozenset = frozenset().union(*[v.tags for v in vals]) if vals else frozenset()
        inner = tuple(c for v in vals for c in ((v.cls,) if v.cls else ()) + v.inner)
        return Val(tags, inner=inner[:50])

    def eval(self, node) -> Val:
        self._budget -= 1
        if self._budget < 0:
            raise _Budget
        if node is None or isinstance(node, (ast.Constant, ast.Lambda)):
            return Val()
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            hint = rows_from_name(node.id)
            return Val(frozenset({hint})) if hint else Val()
        if isinstance(node, ast.Attribute):
            key = ast.unparse(node)
            if key in self.env:
                return self.env[key]
            base = self.eval(node.value)
            if base.cols and node.attr not in NOT_COLUMNS:
                return replace(base, cols=Cols(frozenset({node.attr})))
            return base
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, (ast.Tuple, ast.List)):
            vals = [self.eval(e) for e in node.elts]
            return replace(self.union(vals), items=tuple(vals) if isinstance(node, ast.Tuple) else None)
        if isinstance(node, ast.BinOp):
            a, b = self.eval(node.left), self.eval(node.right)
            out = self.union([a, b])
            stats = [v for v in (a, b) if "agg" in v.tags]
            data = [v for v in (a, b) if v.rows and not v.tags & {"agg", "pred", "proba"}]
            if stats and data:
                return self.manual_stat(node, data[0], stats)
            return replace(out, cols=a.cols if not b.rows else None)
        if isinstance(node, ast.Compare):
            left = self.eval(node.left)
            v = replace(self.union([left, *[self.eval(c) for c in node.comparators]]), cols=left.cols)
            return v.tag("mask", "pred", remove=("proba", "agg")) if "proba" in v.tags else v.tag("mask", remove=("agg",))
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for g in node.generators:
                self.bind_loop(g.target, self.eval(g.iter))
                for c in g.ifs:
                    self.eval(c)
            if isinstance(node, ast.DictComp):
                return self.union([self.eval(node.key), self.eval(node.value)])
            return self.eval(node.elt).tag()
        if isinstance(node, ast.NamedExpr):
            v = self.eval(node.value)
            self.assign(node.target, v, node.value)
            return v
        return self.union([self.eval(c) for c in ast.iter_child_nodes(node) if isinstance(c, (ast.expr,))])

    def manual_stat(self, node, data: Val, stats: list[Val]) -> Val:
        """`X - X.mean()` or `df.fillna(df.median())`: the statistic is 'fitted' on the rows it was computed from."""
        e = self.emit("fit", node, self.union(stats).tags, "A column statistic (such as a mean)", "preprocess")
        return data.tag(f"pre:{e.n}")

    def subscript(self, node: ast.Subscript) -> Val:
        base, idx = self.eval(node.value), self.eval(node.slice)
        fold = idx.tags & ROWS - {"full"}
        if fold and "idx" in idx.tags:
            base = base.tag(*fold, remove=ROWS)
        if base.items and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
            if -len(base.items) <= node.slice.value < len(base.items):
                return base.items[node.slice.value]
        if not base.cols:
            return replace(base, items=None)
        if isinstance(node.slice, ast.Tuple):
            spec = self.colspec(node.slice.elts[-1]) if ast.unparse(node.value).endswith(".loc") else None
            return replace(base, cols=spec, items=None)
        spec = self.colspec(node.slice)
        if spec:
            # `df[features]` where features = all-but-target keeps earlier drops too.
            return replace(base, cols=Cols(spec.included, base.cols.dropped - (spec.included or frozenset()) | spec.dropped), items=None)
        unknown_list = isinstance(node.slice, ast.Name) and not self.is_row_index(node.slice) or isinstance(node.slice, ast.ListComp)
        return replace(base, cols=None if unknown_list else base.cols, items=None)

    def call(self, node: ast.Call) -> Val:
        func = node.func
        is_method = isinstance(func, ast.Attribute)
        raw = func.attr if is_method else ast.unparse(func)
        name = self.alias.get(raw, raw) if not is_method else raw
        recv = self.eval(func.value) if is_method else Val()
        args = [self.eval(a.value if isinstance(a, ast.Starred) else a) for a in node.args]
        kw = {k.arg: self.eval(k.value) for k in node.keywords if k.arg}
        kwn = {k.arg: k.value for k in node.keywords if k.arg}
        const = {k: v.value for k, v in kwn.items() if isinstance(v, ast.Constant)}
        every = args + list(kw.values())

        if not is_method and name in self._funcs:
            return self.call_function(name, args, kw)
        if name == "train_test_split":
            return self.split(node, args, const, [v for k, v in kw.items() if k not in {"test_size", "stratify"}])
        if name in CV_FUNCS:
            return self.cross_validate(node, name, args, kw, kwn)
        if name in CLASSIFICATION_METRICS | REGRESSION_METRICS:
            self.emit("score", node, self.union(every).tags, name)
            return Val()
        if (name in SPLITTERS or is_estimator(name) or name == "make_pipeline") and not recv.cls:
            cls = "Pipeline" if name == "make_pipeline" else name
            u = self.union(every)
            opts = tuple(const.items())
            if "scoring" in kwn:
                opts += (("scoring", tuple(self.names(kwn["scoring"]) or ["custom"])),)
            if "cv" in kw:
                opts += (("cv_cls", kw["cv"].cls or ""), ("cv_shuffle", kw["cv"].options.get("shuffle")))
            return Val(cls=cls, inner=u.inner, kw=opts)
        if re.match(r"read_(csv|excel|parquet|json|feather|pickle|sql|table)", name) or re.match(
            r"(fetch_|make_(classification|regression|moons|circles|blobs|friedman))|load_(iris|wine|digits|diabetes|breast_cancer|dataset)", name):
            if "parse_dates" in kwn:
                self.emit("time", node, name="parse_dates", strong=False)
            imbalanced = name == "make_classification" and "weights" in kwn and ast.unparse(kwn["weights"])
            if imbalanced:
                self.emit("imbalance", node, name=f"make_classification(weights={imbalanced})")
            item = Val(frozenset({"full"}))
            return replace(item, cols=Cols()) if name.startswith("read_") or name == "load_dataset" else replace(item, items=(item, item))
        if name == "enumerate" and args:
            return Val(items=(Val(), args[0]))
        if name in {"argmax", "round", "where"} and "proba" in self.union(every).tags:
            return self.union(every).tag("pred", remove=("proba",))
        if name == "to_datetime":
            self.emit("time", node, name="to_datetime", strong=False)
        if is_method:
            return self.method(node, name, recv, args, kw, kwn, const)
        if name == "DataFrame" or name == "Series":
            u = self.union(every)
            return Val(u.tags or frozenset({"full"}), args[0].cols if args else None)
        if name == "resample" and self.union(args).rows:
            e = self.emit("fit", node, self.union(args).tags, "sklearn.utils.resample", "resample")
            v = self.union(args).tag(f"pre:{e.n}")
            return replace(v, cols=args[0].cols, items=tuple(v for _ in args) if len(args) > 1 else None)
        return self.generic(args, every)

    def generic(self, args, every) -> Val:
        u = self.union(every)
        only = args[0] if len(args) == 1 else None
        # e.g. get_dummies(df), list(...), enumerate(kf.split(X)), xgb.DMatrix(X_train, y_train)
        return replace(u, cols=args[0].cols if args else None, items=only.items if only else None)

    def call_function(self, name: str, args: list[Val], kw: dict[str, Val]) -> Val:
        self._called.add(name)
        if name in self._stack or len(self._stack) >= 5:
            return self.union(args + list(kw.values()))
        fn, unit = self._funcs[name]
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        saved_env, saved_unit, saved_loops, saved_consts = self.env, self.unit, self._loops, self.consts
        self.env, self.consts = dict(saved_env), dict(saved_consts)
        for p in params + [a.arg for a in fn.args.kwonlyargs]:
            self.env.pop(p, None)
            self.consts.pop(p, None)
        self.env.update(dict(zip(params, args)) | kw)
        self.unit = unit
        self._stack.append(name)
        self._returns.append([])
        try:
            self.body(fn.body)
        finally:
            self._stack.pop()
            returned = self._returns.pop()
            self.env, self.unit, self._loops, self.consts = saved_env, saved_unit, saved_loops, saved_consts
        return returned[-1] if returned else Val()

    def split(self, node, args, const, extra) -> Val:
        args = [a for a in args] or extra
        shuffle = const.get("shuffle", True) is not False
        self.emit("split", node, self.union(args).tags, "train_test_split", random=shuffle, manual=False)
        out = []
        for a in args:
            if a.rows and a.rows <= HOLDOUT:
                out += [a.tag(), a.tag()]
            else:
                out += [a.tag("train", remove=ROWS), a.tag("test", remove=ROWS)]
        return Val(items=tuple(out))

    def metric_names(self, node) -> list[str]:
        got = self.names(node) if node is not None else None
        if got is None and isinstance(node, ast.Dict):
            got = [v.value for v in node.values if isinstance(v, ast.Constant)]
        return [SCORING_NAMES.get(g, g) for g in got] if got else []

    def cross_validate(self, node, name, args, kw, kwn) -> Val:
        est = args[0] if args else kw.get("estimator", Val())
        x = args[1] if len(args) > 1 else kw.get("X", Val())
        y = args[2] if len(args) > 2 else kw.get("y", Val())
        cv = kw.get("cv", Val())
        self.check_target(node, x, y, est)
        self.emit("fit", node, x.tags, est.cls or "estimator", "model", inner=est.inner, cv=True)
        self.emit("cv", node, x.tags, name, splitter=cv.cls or "", shuffle=cv.options.get("shuffle", False))
        if name == "cross_val_predict":
            return Val(frozenset({"test", "proba" if "method" in kwn else "pred"}))
        for m in self.metric_names(kwn.get("scoring")) or (["custom"] if "scoring" in kwn else [self.default_metric(est)]):
            self.emit("score", node, {"val"}, m, cv=True)
        return Val()

    def default_metric(self, est: Val) -> str:
        task = self.task([est.cls or "", *est.inner])
        return {"classification": "accuracy_score", "regression": "r2_score"}.get(task, "estimator default score")

    def method(self, node, m, recv, args, kw, kwn, const) -> Val:
        every = args + list(kw.values())
        role = role_of(recv)
        key = ast.unparse(node.func.value)
        x = args[0] if args else kw.get("X", kw.get("x", Val()))
        y = args[1] if len(args) > 1 else kw.get("y", Val())

        if recv.cls in SPLITTERS and m == "split":
            self.emit("cv", node, x.tags, recv.cls, splitter=recv.cls, shuffle=recv.options.get("shuffle", False))
            return Val(items=(Val(frozenset({"train", "idx"})), Val(frozenset({"val", "idx"}))))
        if m in {"fit", "fit_transform", "fit_resample", "fit_sample", "fit_predict"} and not recv.rows:
            if not role:
                role = "preprocess" if m == "fit_transform" else "model" if y.rows or y.cols or "y" in kw else ""
            return self.fit(node, m, recv, role, x, y, every, kw, kwn, const, key)
        if m == "train" and key in {"xgb", "lgb", "xgboost", "lightgbm"}:
            return self.fit(node, m, Val(cls="Booster"), "model", args[1] if len(args) > 1 else Val(), Val(), args[1:2], kw, kwn, const, key)
        fitted = [t for t in recv.tags if t.startswith("fit:")]
        if m in {"predict", "predict_classes"}:
            return Val(frozenset({"proba" if recv.cls in {"Sequential", "Model", "Booster"} else "pred", *fitted}) | x.tags)
        if m in {"predict_proba", "decision_function", "predict_log_proba"}:
            return Val(frozenset({"proba", *fitted}) | x.tags)
        if m == "transform" and (recv.cls or fitted):
            return replace(x, tags=x.tags | {t.replace("fit:", "pre:") for t in fitted}, items=None)
        if m in {"score", "evaluate"} and every and (role in ("model", "search") or fitted):
            names = [self.default_metric(recv)] if m == "score" else self.compiled_metrics or ["loss"]
            for n in names:
                self.emit("score", node, self.union(every).tags | set(fitted), n)
            return Val()
        if m == "compile":
            self.compiled_metrics = self.metric_names(kwn.get("metrics"))
            return Val()

        if m in {"shift", "rolling", "ewm", "asfreq", "pct_change", "diff"} or (m == "resample" and recv.rows):
            if recv.rows:
                self.emit("time", node, name=f".{m}()", strong=True)
        if m in {"sort_values", "set_index"} and recv.rows:
            by = self.names(node.args[0]) if node.args else self.names(kwn.get("by")) if "by" in kwn else None
            if any(TIME_NAME.search(b) for b in by or []):
                self.emit("time", node, name=f".{m}({by[0]!r})", strong=False)
        if not recv.rows:
            return self.generic(args, every) if not recv.cls and not recv.inner else replace(recv, items=None)

        if m == "drop":
            target = kwn.get("columns") or kwn.get("labels") or (node.args[0] if node.args else None)
            names = self.names(target) if target is not None else None
            if const.get("inplace"):
                self.drop_cols(node.func.value, names)
                return Val()
            if recv.cols and names is None and "index" not in ast.unparse(node):
                return replace(recv, cols=None)
            return replace(recv, cols=recv.cols.drop(names)) if recv.cols and names else recv
        if m == "pop":
            names = self.names(node.args[0]) if node.args else None
            self.drop_cols(node.func.value, names)
            return replace(recv, cols=Cols(frozenset(names)) if names else None)
        if m in {"rolling", "expanding", "ewm", "groupby", "resample"}:
            return recv.tag("win")
        if m in STATS and "win" not in recv.tags and not ("axis" in const and const["axis"] in (1, "columns")):
            return recv.tag("agg")
        if m == "fillna" and any("agg" in v.tags for v in every):
            return self.manual_stat(node, recv, [v for v in every if "agg" in v.tags])
        others = self.union(every)
        return Val(recv.tags | others.tags, recv.cols if m not in {"rename", "join", "melt", "pivot"} else None)

    def fit(self, node, m, recv, role, x, y, every, kw, kwn, const, key) -> Val:
        data = self.union([x, y])
        if role in ("", "stateless"):
            return replace(data, items=None) if m != "fit" else recv
        e = self.emit("fit", node, data.tags, recv.cls if recv.cls not in (None, "?") else key, role,
                      inner=recv.inner, model_rows=x.rows)
        if role in ("model", "search"):
            self.check_target(node, x, y, recv)
            if role == "search" or (recv.cls or "").endswith("CV"):
                o = recv.options
                self.emit("cv", node, x.tags, recv.cls, splitter=o.get("cv_cls", ""), shuffle=o.get("cv_shuffle") or False)
                scoring = [SCORING_NAMES.get(s, s) for s in o.get("scoring", ())] or [self.default_metric(recv)]
                for s in scoring:
                    self.emit("score", node, {"val"}, s, cv=True)
            watch = [kw[k] for k in ("eval_set", "validation_data", "evals", "valid_sets") if k in kw]
            if watch:
                text = ast.unparse(node)
                stops = "early_stopping" in text or "EarlyStopping" in text or "early_stopping_rounds" in recv.options \
                    or ("callbacks" in kwn and "EarlyStopping" in self.pipeline.code)
                self.emit("watch", node, self.union(watch).tags, "validation_data" if "validation_data" in kw else "eval_set", stops=stops)
            if "validation_split" in kwn or "validation_data" in kw:
                for n in self.compiled_metrics or ["loss"]:
                    self.emit("score", node, {"val"}, n)
            if "validation_split" in kwn:
                self.emit("split", node, x.tags, "validation_split", random=False, manual=False)
        fitted = recv.tag(f"fit:{e.n}", remove=[t for t in recv.tags if t.startswith("fit:")])
        if m in {"fit", "train"}:
            if key in self.env and m == "fit":
                self.env[key] = fitted
            return fitted
        out = x.tag(f"pre:{e.n}")
        if key in self.env:
            self.env[key] = fitted
        return replace(out, items=(out, y.tag(f"pre:{e.n}"))) if "resample" in m else out

    # ---------- semantic checks made while column lineage is known ----------
    def check_target(self, node, x: Val, y: Val, est: Val) -> None:
        t = y.cols.single if y.cols else None
        if not t:
            return
        if t not in self.targets:
            self.targets.append(t)
        if not x.cols:
            return
        at = {"loc": self.unit.loc(node.lineno), "snippet": self.unit.line(node.lineno), "target": t,
              "selects": "ColumnTransformer" in (est.cls, *est.inner)}  # it may drop the column itself

        def add(kind: str, column: str, d: dict | None = None) -> None:
            issue = at | {"kind": kind, "column": column, "source": d}
            if not any(i["kind"] == kind and i["column"] == column for i in self.target_issues):
                self.target_issues.append(issue)

        if x.cols.has(t):
            add("target_in_features", t)
        for c, d in self.derived.items():
            if c != t and x.cols.has(c):
                if t in d["deps"] and not d["shift"]:
                    add("feature_from_target", c, d)
                elif d["future"]:
                    add("future_feature", c, d)
        d = self.derived.get(t)
        if d and not d["shift"]:
            for c in sorted(d["deps"]):
                if x.cols.has(c):
                    add("target_from_feature", c, d)

    # ---------- summaries ----------
    @staticmethod
    def task(classes) -> str:
        cls = any(c in CLASSIFIERS or c.endswith("Classifier") for c in classes)
        reg = any(c in REGRESSORS or c.endswith("Regressor") for c in classes)
        return "classification" if cls and not reg else "regression" if reg and not cls else "unknown"

    @property
    def model_classes(self) -> list[str]:
        found = [c for e in self.model_fits for c in (e.name, *e.info.get("inner", ())) if is_model(c)]
        return sorted(set(found) - OTHER_MODELS)

    def facts(self) -> list[str]:
        out = [f"Models fitted: {', '.join(self.model_classes) or 'none recognised'} (task: {self.task(self.model_classes)})"]
        if self.targets:
            out.append(f"Target column: {', '.join(self.targets)}")
        for e in self.events:
            rows = "+".join(sorted(e.rows)) or "unknown rows"
            if e.kind == "split":
                out.append(f"{e.loc}: {e.name} ({'random' if e.info['random'] else 'not shuffled'}) on {rows}")
            elif e.kind == "fit" and not e.info.get("cv"):
                out.append(f"{e.loc}: {e.name} fitted on {rows}")
            elif e.kind == "cv":
                out.append(f"{e.loc}: cross-validation via {e.name}, splitter={e.info['splitter'] or 'default'}")
            elif e.kind == "score":
                out.append(f"{e.loc}: metric {e.name} on {rows}")
            elif e.kind == "time":
                out.append(f"{e.loc}: temporal signal {e.name}")
        return list(dict.fromkeys(out))[:60]


class _Budget(Exception):
    pass
