"""Definição dos estágios do sweep v2 e materialização dos configs.

Cada estágio é uma função ``(dataset_id, StageContext) -> list[RunSpec]``.
``RunSpec.overrides`` são ABSOLUTOS em relação a base.yaml (o acumulado dos
estágios anteriores + o delta deste); ``delta`` é só o que o estágio muda em
relação ao seu centro. O centro de cada estágio vem de
``centers/<dataset>/<estágio-anterior>.yaml``, gravado por
``summarize.py --promote`` (ver README.md).
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import yaml

ROOT = Path(__file__).resolve().parents[2]
SWEEP_DIR = Path(__file__).resolve().parent
RESULTS = ROOT / "data" / "results" / "sweep_v2"
GENERATED = SWEEP_DIR / "generated"
CENTERS = SWEEP_DIR / "centers"

FM = "multifocus.focus_measure"
PRE = f"{FM}.preprocessing"
INT = "hybrid.integration"
SOLVER = "photometric.solver"

Mode = Literal["full", "photometric", "integration"]


@dataclass
class RunSpec:
    stage: str
    dataset: str
    name: str
    overrides: dict[str, Any]
    mode: Mode
    source_run: str | None = None
    delta: dict[str, Any] = field(default_factory=dict)

    def out_dir(self, root: Path | None = None) -> Path:
        return (root or RESULTS) / self.stage / self.dataset / self.name


@dataclass
class StageContext:
    datasets: dict[str, dict]
    # centers[stage] = conteúdo de centers/<ds>/<stage>.yaml
    # ({winner: {...}, top: [{...}, ...]}), cada item com name/overrides/run_dir
    centers: dict[str, dict]

    def winner(self, stage: str) -> dict:
        if stage not in self.centers:
            raise SystemExit(f"centro ausente: promova o estágio {stage} antes (summarize --promote)")
        return self.centers[stage]["winner"]

    def top(self, stage: str) -> list[dict]:
        if stage not in self.centers or not self.centers[stage].get("top"):
            raise SystemExit(f"top-N ausente: rode summarize --stage {stage} --promote --top 3")
        return self.centers[stage]["top"]


# --- helpers de desenho ------------------------------------------------------


def grid(axes: dict[str, list]) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(axes[k] for k in keys))]


def ofat(axes: dict[str, list], center: dict[str, Any]) -> list[dict]:
    """Um eixo por vez; valores iguais ao do centro não geram spec."""
    out = []
    for key, values in axes.items():
        out.extend({key: v} for v in values if not (key in center and center[key] == v))
    return out


_ABBR = {
    "method": "",
    "radius": "r",
    "kernel_size": "k",
    "smooth": "sm",
    "spatial_median_filter": "med",
    "zero_border": "zb",
    "square": "sq",
    "median_ksize": "mk",
    "smooth_sigma": "ss",
    "r_max": "rmax",
    "interpolation": "",
    "shadow_threshold": "sh",
    "outlier_threshold_multiplier": "om",
    "hints_weight": "hw",
    "use_hints": "uh",
    "initial_method": "init",
    "pixel_size": "px",
    "max_iter": "it",
    "conv_tol": "tol",
}
_VALUE_ABBR = {"linear_interpolation": "lin", "quadratic_interpolation": "quad"}


def _fmt_value(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if v is None:
        return "none"
    if isinstance(v, float):
        return f"{v:g}"
    return _VALUE_ABBR.get(str(v), str(v))


def config_name(delta: dict[str, Any]) -> str:
    """Nome curto, legível e determinístico para um delta de overrides."""
    if not delta:
        return "center"
    parts = []
    for key, value in delta.items():
        leaf = key.rsplit(".", 1)[-1]
        parts.append(_ABBR.get(leaf, leaf) + _fmt_value(value))
    name = "_".join(parts)
    if len(name) > 80:
        digest = hashlib.sha1(json.dumps(delta, sort_keys=True, default=str).encode()).hexdigest()
        name = f"h{digest[:8]}"
    return name


def _spec(stage, ds, delta, mode, base_overrides=None, source_run=None, prefix="") -> RunSpec:
    overrides = {**(base_overrides or {}), **delta}
    return RunSpec(stage, ds, prefix + config_name(delta), overrides, mode, source_run, dict(delta))


def _base_value(dotted: str) -> Any:
    node: Any = load_base()
    for k in dotted.split("."):
        node = node[k]
    return node


def _center_values(overrides: dict[str, Any], keys) -> dict[str, Any]:
    return {k: overrides.get(k, _base_value(k)) for k in keys}


# --- estágios ----------------------------------------------------------------


def stage_s0(ds: str, ctx: StageContext) -> list[RunSpec]:
    # A base É a config "legacy13" do sweep 2026-07 (fourier 0.05 + smooth +
    # median + zero_border off); legacy15 = laplaciano com o mesmo denoise.
    specs = [RunSpec("S0", ds, "base", {}, "full")]
    if ctx.datasets[ds].get("role") == "dev":
        specs.append(
            RunSpec("S0", ds, "legacy15", {f"{FM}.method": "laplacian"}, "full",
                    delta={f"{FM}.method": "laplacian"})
        )
    return specs


def stage_s0conv(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Convergência da integração: rerun sobre o base de S0."""
    center = ctx.winner("S0")
    deltas = grid({f"{INT}.max_iter": [2000, 5000, 10000, 20000], f"{INT}.conv_tol": [5e-7, 1e-7]})
    return [_spec("S0conv", ds, d, "integration", center["overrides"], center["run_dir"]) for d in deltas]


A1_RADII = [0.02, 0.03, 0.04, 0.05, 0.07, 0.10]
A1_KERNELS = [5, 9, 15, 21, 31]
A1_PRE = {f"{PRE}.smooth": [False, True], f"{PRE}.spatial_median_filter": [False, True],
          f"{PRE}.zero_border": [False, True]}


def stage_a1(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Grade fatorial da medida de foco × denoise × zero_border (89 specs)."""
    specs = []
    pre = grid(A1_PRE)
    for r in A1_RADII:
        for p in pre:
            specs.append(_spec("A1", ds, {f"{FM}.method": "fourier", f"{FM}.parameters.radius": r, **p}, "full"))
    for k in A1_KERNELS:
        for p in pre:
            specs.append(_spec("A1", ds, {f"{FM}.method": "laplacian", f"{FM}.parameters.kernel_size": k, **p}, "full"))
    specs.append(_spec("A1", ds, {f"{FM}.method": "wavelet", f"{PRE}.smooth": True,
                                  f"{PRE}.spatial_median_filter": True, f"{PRE}.zero_border": False}, "full"))
    return specs


def stage_a2(ds: str, ctx: StageContext) -> list[RunSpec]:
    """OFAT do multifocus em torno dos top-3 de A1."""
    specs = []
    for i, center in enumerate(ctx.top("A1")):
        ov = center["overrides"]
        cv = _center_values(ov, [f"{PRE}.smooth", f"{PRE}.spatial_median_filter",
                                 "multifocus.optimization.r_max", "multifocus.parameters.interpolation",
                                 f"{PRE}.square"])
        axes: dict[str, list] = {
            "multifocus.optimization.r_max": [1, 2, 3, 4],
            "multifocus.parameters.interpolation": ["linear_interpolation", "quadratic_interpolation"],
            f"{PRE}.square": [False, True],
        }
        if cv[f"{PRE}.spatial_median_filter"]:
            axes[f"{PRE}.median_ksize"] = [3]
        if cv[f"{PRE}.smooth"]:
            axes[f"{PRE}.smooth_sigma"] = [0.75, 1.5, 2.5, 3.5, 5.0]  # 3.5/5.0: extensão (2.5 venceu na borda)
        for d in ofat(axes, cv):
            specs.append(_spec("A2", ds, d, "full", ov, prefix=f"c{i}_"))
        if cv[f"{PRE}.smooth"] and not cv[f"{PRE}.square"]:
            # combinação dos dois melhores efeitos do OFAT (adicionada após a 1ª rodada)
            combo = {f"{PRE}.smooth_sigma": 3.5, f"{PRE}.square": True}
            specs.append(_spec("A2", ds, combo, "full", ov, prefix=f"c{i}_"))
    return specs


def stage_b(ds: str, ctx: StageContext) -> list[RunSpec]:
    center = ctx.winner("A2")
    deltas = grid({f"{SOLVER}.shadow_threshold": [1e-4, 1e-3, 1e-2, 5e-2],
                   f"{SOLVER}.outlier_threshold_multiplier": [2, 2.5, 3, 4, 1e9]})
    # extensão: a 1ª rodada venceu no canto (sh 0.05, om 2) nos dois datasets
    ext = grid({f"{SOLVER}.shadow_threshold": [5e-2, 0.1, 0.2],
                f"{SOLVER}.outlier_threshold_multiplier": [1.25, 1.5, 1.75, 2]})
    deltas += [d for d in ext if d not in deltas]
    return [_spec("B", ds, d, "photometric", center["overrides"], center["run_dir"]) for d in deltas]


C_HINTS = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]


def _c1_deltas() -> list[dict]:
    deltas = [{f"{INT}.use_hints": False, f"{INT}.initial_method": "zero"}]  # hints_weight 0
    for hw in C_HINTS:
        for init in ("zero", "hints"):
            deltas.append({f"{INT}.use_hints": True, f"{INT}.hints_weight": hw, f"{INT}.initial_method": init})
    return deltas


def stage_c1(ds: str, ctx: StageContext) -> list[RunSpec]:
    center = ctx.winner("B")
    return [_spec("C1", ds, d, "integration", center["overrides"], center["run_dir"]) for d in _c1_deltas()]


def stage_c2(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Sensibilidade do pixel_size (só reportada, não promovida)."""
    center = ctx.winner("C1")
    px = ctx.datasets[ds]["pixel_size"]
    deltas = [{f"{INT}.pixel_size": round(px * f, 4)} for f in (0.8, 0.9, 1.1, 1.25)]
    return [_spec("C2", ds, d, "integration", center["overrides"], center["run_dir"]) for d in deltas]


def stage_c3(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Interação: cada um dos top-3 de A1, já com o smooth_sigma vencedor de A2, sob o
    fotométrico de B e a integração de C1. Responde se a escolha da medida de foco muda
    depois de B/C1. (Redesenho: o C1 manteve hints_weight 0.1 = referência, então o par
    {vencedor, 0.1} do plano seria duplicado; e os top-3 de A1 sem o sigma de A2 perderiam
    por construção.)"""
    c1 = ctx.winner("C1")["overrides"]
    a2 = ctx.winner("A2")["overrides"]
    solver = {k: v for k, v in c1.items() if k.startswith(SOLVER)}
    integ = {k: v for k, v in c1.items() if k.startswith(INT)}
    sigma_key = f"{PRE}.smooth_sigma"
    sigma = a2.get(sigma_key)
    specs = []
    for i, center in enumerate(ctx.top("A1")):
        name = f"c{i}_" + config_name({sigma_key: sigma}) if sigma is not None else None
        src_cfg = RESULTS / "A2" / ds / name if name else None
        src = latest_done_run(src_cfg) if src_cfg else None
        if src is None:  # sem o run de A2 correspondente: usa o próprio run de A1
            base_ov, src = dict(center["overrides"]), center["run_dir"]
        else:
            base_ov = {**center["overrides"], sigma_key: sigma}
        delta = {**solver, **integ}
        specs.append(RunSpec("C3", ds, f"a1top{i}", {**base_ov, **delta}, "photometric", str(src), delta))
    return specs


def stage_v(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Validação: cada candidato de candidates.yaml, completo, em cada dataset."""
    path = SWEEP_DIR / "candidates.yaml"
    if not path.exists():
        raise SystemExit("crie configs/sweep_v2/candidates.yaml ({nome: {chave.pontuada: valor}})")
    cands = yaml.safe_load(path.read_text()) or {}
    return [RunSpec("V", ds, name, dict(ov or {}), "full", delta=dict(ov or {})) for name, ov in cands.items()]


def stage_vhints(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Mini-C nos datasets de teste: hints da recomendada (centro = V promovido)."""
    center = ctx.winner("V")
    deltas = [{f"{INT}.use_hints": False, f"{INT}.initial_method": "zero"},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 0.03},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 0.1},
              # extensão: 0.1 venceu na borda em d3
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 0.2},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 0.3},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 0.5},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 1.0},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 2.0},
              {f"{INT}.use_hints": True, f"{INT}.hints_weight": 5.0}]
    return [_spec("Vhints", ds, d, "integration", center["overrides"], center["run_dir"]) for d in deltas]


VFINAL_CANDS = ["legacy13", "fourier_ss3.5", "lap9_ss3.5", "fourier_ss3.5_om2", "lap9_ss3.5_om2"]


def stage_vfinal(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Reconfirma a escolha de V com o hints_weight vencedor do Vhints (1.0): rerun de
    integração sobre os runs de V de cada candidato sem o solver de B."""
    cands = yaml.safe_load((SWEEP_DIR / "candidates.yaml").read_text()) or {}
    delta = {f"{INT}.use_hints": True, f"{INT}.hints_weight": 1.0}
    specs = []
    for name in VFINAL_CANDS:
        src = latest_done_run(RESULTS / "V" / ds / name)
        if src is None:
            continue
        ov = {**dict(cands.get(name) or {}), **delta}
        specs.append(RunSpec("Vfinal", ds, f"{name}_hw1", ov, "integration", str(src), delta))
    return specs


# Configuração recomendada do sweep v2 (lap k9 + σ 3,5 + hints 1,0; sem hints em cena sem textura).
REC = {f"{FM}.method": "laplacian", f"{FM}.parameters.kernel_size": 9, f"{PRE}.smooth_sigma": 3.5,
       f"{INT}.use_hints": True, f"{INT}.hints_weight": 1.0}
REC_SEM_TEXTURA = {**REC, f"{INT}.use_hints": False, f"{INT}.initial_method": "zero"}
_D_SWITCHES = {
    # (refocus, confidence.method, fit_domain)
    "antigo": ("per_light", "residual", "index"),   # regressão: deve reproduzir Vhints/uh1_hw1
    "refoco": ("common", "residual", "index"),       # item 1 isolado
    "rotacional": ("per_light", "product", "index"),  # item 2 isolado
    "z": ("per_light", "residual", "z"),            # item 8 isolado (= antigo com passo uniforme)
    "novo": ("common", "product", "z"),             # tudo ligado = novos padrões do código
}


def stage_d(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Divergências tese × código (revisoes/2026-11-27-divergencias, na tese): cada item
    ligado isoladamente e todos juntos, sobre a config recomendada, runs completos."""
    base_ov = REC_SEM_TEXTURA if ds == "d4" else REC
    specs = []
    for name, (refocus, conf, dom) in _D_SWITCHES.items():
        delta = {"hybrid.refocus": refocus, "photometric.confidence.method": conf,
                 "multifocus.optimization.fit_domain": dom}
        specs.append(RunSpec("D", ds, name, {**base_ov, **delta}, "full", delta=delta))
    return specs


def stage_dhints(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Peso das âncoras com o código novo: os deltas do Vhints sobre o run D/<ds>/novo."""
    src = latest_done_run(RESULTS / "D" / ds / "novo")
    if src is None:
        raise SystemExit(f"rode o estágio D em {ds} antes (D/{ds}/novo sem metrics.json)")
    refocus, conf, dom = _D_SWITCHES["novo"]
    base_ov = {**REC, "hybrid.refocus": refocus, "photometric.confidence.method": conf,
               "multifocus.optimization.fit_domain": dom}
    deltas = [{f"{INT}.use_hints": False, f"{INT}.initial_method": "zero"}] + [
        {f"{INT}.use_hints": True, f"{INT}.hints_weight": w} for w in (0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)
    ]
    return [_spec("Dhints", ds, d, "integration", base_ov, str(src)) for d in deltas]


_E_SWITCHES = {
    # (multifocus.confidence.method, preprocessing.smooth_mode)
    "base": ("sharpness", "gaussian"),                     # regressão: deve reproduzir D/novo
    "hibrida": ("sharpness_x_strength", "gaussian"),        # item 3: W^em = agudeza x c1
    "ponderada": ("sharpness", "weighted_gaussian"),        # item 4: suavização ponderada por W^2
    "hibrida_ponderada": ("sharpness_x_strength", "weighted_gaussian"),
}
_D_NOVO = {"hybrid.refocus": "common", "photometric.confidence.method": "product",
           "multifocus.optimization.fit_domain": "z"}


def stage_e(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Itens 3 e 4 das divergências (2026-11-28) sobre D/novo, runs completos. Inclui d4
    COM âncoras: a híbrida deve dispensar a regra manual "sem textura, use_hints False"."""
    specs = []
    for name, (wem, smooth) in _E_SWITCHES.items():
        delta = {"multifocus.confidence.method": wem, f"{PRE}.smooth_mode": smooth}
        specs.append(RunSpec("E", ds, name, {**REC, **_D_NOVO, **delta}, "full", delta=delta))
    return specs


def stage_ehints(ds: str, ctx: StageContext) -> list[RunSpec]:
    """Item 5: curva de zeta (hints_weight) para cada variante do estágio E."""
    specs = []
    for name, (wem, smooth) in _E_SWITCHES.items():
        src = latest_done_run(RESULTS / "E" / ds / name)
        if src is None:
            raise SystemExit(f"rode o estágio E em {ds} antes (E/{ds}/{name} sem metrics.json)")
        base_ov = {**REC, **_D_NOVO, "multifocus.confidence.method": wem, f"{PRE}.smooth_mode": smooth}
        deltas = [{f"{INT}.use_hints": False, f"{INT}.initial_method": "zero"}] + [
            {f"{INT}.use_hints": True, f"{INT}.hints_weight": w} for w in (0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)
        ]
        specs += [_spec("Ehints", ds, d, "integration", base_ov, str(src), prefix=f"{name}_") for d in deltas]
    return specs


STAGES: dict[str, Callable[[str, StageContext], list[RunSpec]]] = {
    "S0": stage_s0,
    "S0conv": stage_s0conv,
    "A1": stage_a1,
    "A2": stage_a2,
    "B": stage_b,
    "C1": stage_c1,
    "C2": stage_c2,
    "C3": stage_c3,
    "V": stage_v,
    "Vhints": stage_vhints,
    "Vfinal": stage_vfinal,
    "D": stage_d,
    "Dhints": stage_dhints,
    "E": stage_e,
    "Ehints": stage_ehints,
}


# --- I/O ---------------------------------------------------------------------


def latest_done_run(config_dir: Path) -> Path | None:
    """Run mais recente da config cuja avaliação existe E cuja integração deu certo.

    Um run cuja integração falhou (binário ausente, crash: o pipeline segue e grava
    metrics.json com integration_height 'skipped') não conta como feito, para que o
    runner o refaça.
    """
    if not config_dir.is_dir():
        return None
    for run in sorted((d for d in config_dir.iterdir() if d.is_dir() and not d.name.startswith("_")), reverse=True):
        mfile = run / "evaluation" / "metrics.json"
        if not mfile.exists():
            continue
        try:
            status = json.loads(mfile.read_text()).get("integration_height", {}).get("status")
        except (json.JSONDecodeError, AttributeError):
            continue
        if status == "ok":
            return run
    return None


def load_base() -> dict:
    return yaml.safe_load((SWEEP_DIR / "base.yaml").read_text())


def load_datasets() -> dict[str, dict]:
    return yaml.safe_load((SWEEP_DIR / "datasets.yaml").read_text())


def load_centers(ds: str) -> dict[str, dict]:
    d = CENTERS / ds
    if not d.is_dir():
        return {}
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(d.glob("*.yaml"))}


def apply_override(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node:
            raise KeyError(f"{dotted}: chave inexistente no config base")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"{dotted}: chave inexistente no config base")
    node[keys[-1]] = value


def materialize(spec: RunSpec, datasets: dict, base: dict, out_root: Path | None = None,
                extra: dict[str, Any] | None = None, gen_root: Path | None = None) -> Path:
    """Grava o YAML do spec e devolve o caminho."""
    ds = datasets[spec.dataset]
    if ds.get("pixel_size") is None:
        raise ValueError(f"{spec.dataset}: pixel_size nulo em datasets.yaml (calibre antes)")
    cfg = copy.deepcopy(base)
    input_dir = Path(ds["input"])
    if not input_dir.is_absolute():
        input_dir = ROOT / input_dir
    cfg["experiment"]["paths"]["input"] = str(input_dir)
    cfg["experiment"]["paths"]["data_folder"] = ds["data_folder"]
    cfg["experiment"]["paths"]["output"] = str(spec.out_dir(out_root))
    cfg["hybrid"]["integration"]["pixel_size"] = float(ds["pixel_size"])
    for key, value in {**spec.overrides, **(extra or {})}.items():
        apply_override(cfg, key, value)
    gen = (gen_root or (out_root / "_generated" if out_root else GENERATED)) / spec.stage / spec.dataset
    gen.mkdir(parents=True, exist_ok=True)
    path = gen / f"{spec.name}.yaml"
    header = f"# sweep v2 {spec.stage}/{spec.dataset}/{spec.name} (gerado por stages.py)\n"
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return path
