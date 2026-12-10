"""Hipótese: escores calibrados como inversos da variância do erro de cada equação
tornam ζ desnecessário (ótimo em ζ' ≈ 1) e reduzem o peso das âncoras nas cenas em
que o EF já é quase exato.

Ideia de origem: docs/ideias/2026-11-28-calibracao-por-variancia.md.

Partimos da configuração final (etapa F, sweep_v2/F/<ds>/hibrida_uh1_hw0.3) e trocamos
SÓ os pesos das duas famílias de equações do integrador:

  gradiente (EF):  W^ef[p]      →  w^G[p] = 1 / σ_G²(W^ef[p])
  âncora (EM):     ζ · W^em[p]  →  ζ' · w^Z[p],  w^Z[p] = 1 / σ_Z²(W^em[p])

σ²(escore) é a média do erro quadrático da equação em faixas de quantis do escore,
com ajuste monotônico não crescente (PAV), medido nas unidades do solver:

  e_G = ∇Z do EF − ∇Z do GT   (normais → inclinações × pixel_size; média dos 2 eixos)
  e_Z = Z^em − Z^ref          (Z^ref = hAvg em unidades de z_foc, escala pela regressão
                               da altura reconstruída sobre o GT)

Variantes de calibração:
  oraculo   σ²(·) medida no próprio conjunto (limite superior do princípio);
  loo       σ²(·) medida nos outros três conjuntos, agrupados (o que se usaria de fato).

Para cada variante, varre-se o multiplicador ζ' ∈ ZETAS. A hipótese prevê ótimo em
ζ' ≈ 1 em todos os conjuntos. O fator comum K (mediana de w^G) só reescala os dois
pesos juntos e não muda a solução.

Saída: data/results/tese_cap7_calibracao_variancia/<ds>/<variante>_z<ζ'>/<run>/,
scripts/tese_cap7/saida/calibracao_variancia{,_diag,_curvas}.csv.

Uso: python scripts/tese_cap7/calibracao_variancia.py [-j 8] [--so-diagnostico] [--so-coleta]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablacao as AB  # noqa: E402

from hybrid_stereo_method.evaluation.loaders import (  # noqa: E402
    load_height_gt,
    load_normals_gt,
    scale_band_rows,
)
from hybrid_stereo_method.infrastructure.io.image_io import (  # noqa: E402
    convert_image_array_to_fni,
    read_fni_to_image_array,
)

OUT = AB.RAIZ / "data" / "results" / "tese_cap7_calibracao_variancia"
SAIDA = AB.SAIDA
ZETAS = ("0.1", "1", "10", "100", "1000", "10000", "100000")
ZETAS_ORD = ("0.03", "0.1", "0.2", "0.3", "0.5", "1", "2", "5")  # curva da etapa F
VARIANTES = ("oraculo", "loo")
N_FAIXAS = 24
MAX_SLOPE = 1000.0  # mesmo corte do gus_integrate_recursive (-normals)


# ------------------------------------------------------------------ erros por equação


def _sharp(ds: str) -> Path:
    p = yaml.safe_load((AB.run_final(ds) / "parameters.yaml").read_text())
    return sorted((AB.DADOS / p["experiment"]["paths"]["data_folder"]).glob("L000*/sharp"))[0]


def _inclinacoes(n: np.ndarray, escala: float) -> np.ndarray:
    """Normais (H, W, 3) → inclinações (H, W, 2) = −(nx, ny)/nz · escala, como no solver."""
    nz = n[..., 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = -n[..., :2] / nz
    return np.clip(g, -MAX_SLOPE, MAX_SLOPE) * escala


def erros(ds: str) -> dict:
    """Escores e erros quadráticos por pixel (NaN fora do objeto e na faixa de escala)."""
    rd = AB.run_final(ds)
    p = yaml.safe_load((rd / "parameters.yaml").read_text())
    ps = float(p["hybrid"]["integration"]["pixel_size"])
    sharp = _sharp(ds)
    h = load_height_gt(sharp)
    b = scale_band_rows(sharp, h.shape[0])
    n_gt, fg = load_normals_gt(sharp)
    n_est = np.load(Path(os.path.realpath(rd / "photometric_stereo")) / "normal_map.npy")[..., :3]
    w_ef = np.load(Path(os.path.realpath(rd / "photometric_stereo")) / "confidence_map.npy")
    zc = read_fni_to_image_array(
        Path(os.path.realpath(rd / "multifocus_stereo")) / "average" / "zMos_with_confidence.fni")
    z_em, w_em = zc[..., 0].astype(np.float64), zc[..., 1].astype(np.float64)

    obj = np.zeros(h.shape, bool)
    obj[b:] = fg[b:]

    # Orientação do y do GT: a de menor erro (mesma regra da avaliação, CONV-2).
    g_est = _inclinacoes(n_est, ps)
    melhor = None
    for flip in (False, True):
        ng = n_gt.copy()
        if flip:
            ng[..., 1] *= -1.0
        g_gt = _inclinacoes(ng, ps)
        e2 = np.mean((g_est - g_gt) ** 2, axis=-1)
        med = np.nanmedian(np.where(obj, e2, np.nan))
        if melhor is None or med < melhor[0]:
            melhor = (med, flip, g_gt, e2)
    _, flip, g_gt, e2_g = melhor

    # Escala do GT (hAvg, PNG 16 bits quantizado em passos de 256) em unidades de z_foc:
    # regressão da altura reconstruída SOBRE o GT (o GT como regressor não dilui a
    # escala). d1–d3: run final; d4 (sem textura): integração sem âncoras, como em
    # figuras.escala_gt. Z^ref = α·hAvg + d, com d = mediana(Z^em − α·hAvg).
    from hybrid_stereo_method.evaluation.loaders import load_height_map, vertex_to_cell
    rd_esc = rd if ds != "d4" else AB.ultimo(AB.SWEEP / AB.ETAPA / ds / "hibrida_uh0_initzero")
    hf = vertex_to_cell(load_height_map(rd_esc))
    vv = obj & np.isfinite(hf)
    alfa = float(np.polyfit(h[vv], hf[vv], 1)[0])
    v = obj & np.isfinite(z_em)
    alfa_em = float(np.polyfit(h[v], z_em[v], 1)[0])  # conferência (Z^em sobre o GT)
    d = float(np.median(z_em[v] - alfa * h[v]))
    z_ref = alfa * h + d
    e2_z = (z_em - z_ref) ** 2

    nan = np.nan
    return {
        "ds": ds, "band": b, "pixel_size": ps, "flip_y_gt": flip,
        "obj": obj, "s_g": w_ef, "s_z": w_em, "z_em": z_em,
        "e2_g": np.where(obj & np.isfinite(e2_g), e2_g, nan),
        "e2_z": np.where(obj & np.isfinite(e2_z), e2_z, nan),
        "alfa_gt": alfa, "alfa_gt_pelo_zem": alfa_em,
    }


# ------------------------------------------------------------------ calibração σ²(escore)


def _pav_nao_crescente(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Regressão isotônica não crescente (pool-adjacent-violators)."""
    blocos: list[list[float]] = []  # [média, peso, n]
    for yi, wi in zip(y, w, strict=True):
        blocos.append([yi, wi, 1])
        while len(blocos) > 1 and blocos[-2][0] < blocos[-1][0]:
            m2, w2, n2 = blocos.pop()
            m1, w1, n1 = blocos.pop()
            blocos.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(n, m) for m, _, n in blocos])


def calibra(s: np.ndarray, e2: np.ndarray, n_faixas: int = N_FAIXAS) -> tuple[np.ndarray, np.ndarray]:
    """(escore médio por faixa, σ² monotônica) a partir de pares (escore, erro²)."""
    v = np.isfinite(s) & np.isfinite(e2)
    s, e2 = s[v], e2[v]
    bordas = np.unique(np.quantile(s, np.linspace(0, 1, n_faixas + 1)))
    idx = np.clip(np.searchsorted(bordas, s, side="right") - 1, 0, max(len(bordas) - 2, 0))
    xs, ys, ns = [], [], []
    for i in np.unique(idx):
        m = idx == i
        xs.append(s[m].mean())
        ys.append(e2[m].mean())
        ns.append(m.sum())
    xs, ys, ns = np.array(xs), np.array(ys), np.array(ns, float)
    o = np.argsort(xs)
    return xs[o], _pav_nao_crescente(ys[o], ns[o])


def peso(cal: tuple[np.ndarray, np.ndarray], s: np.ndarray) -> np.ndarray:
    xs, var = cal
    w = 1.0 / np.interp(np.nan_to_num(s, nan=0.0), xs, var)
    return np.where(np.isfinite(s), w, 0.0)


def calibracoes(dados: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """{(ds, variante): {"g": cal_g, "z": cal_z}}."""
    out = {}
    for ds in dados:
        out[(ds, "oraculo")] = {c: calibra(dados[ds][f"s_{c}"], dados[ds][f"e2_{c}"]) for c in "gz"}
        outros = [dados[o] for o in dados if o != ds]
        out[(ds, "loo")] = {
            c: calibra(np.concatenate([o[f"s_{c}"].ravel() for o in outros]),
                       np.concatenate([o[f"e2_{c}"].ravel() for o in outros]))
            for c in "gz"
        }
    return out


def pesos(d: dict, cal: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """w^G e w^Z divididos pelo mesmo K = mediana de w^G (a razão não muda)."""
    wg = peso(cal["g"], d["s_g"])
    wz = np.where(np.isfinite(d["z_em"]), peso(cal["z"], d["s_z"]), 0.0)
    K = float(np.median(wg[wg > 0]))
    return wg / K, wz / K, K


# ------------------------------------------------------------------ diagnóstico


def diagnostico(dados: dict[str, dict], cals: dict) -> None:
    linhas, curvas = [], []
    for ds, d in dados.items():
        o = d["obj"]
        e2g, e2z = d["e2_g"][o], d["e2_z"][o]
        lin = {
            "dataset": ds, "pixel_size": d["pixel_size"], "flip_y_gt": d["flip_y_gt"],
            "alfa_gt": d["alfa_gt"], "alfa_gt_pelo_zem": d["alfa_gt_pelo_zem"],
            "rms_e_g": float(np.sqrt(np.nanmean(e2g))), "mediana_abs_e_g": float(np.sqrt(np.nanmedian(e2g))),
            "rms_e_z": float(np.sqrt(np.nanmean(e2z))), "mediana_abs_e_z": float(np.sqrt(np.nanmedian(e2z))),
            "media_wef": float(np.nanmean(d["s_g"][o])), "media_wem": float(np.nanmean(d["s_z"][o])),
            # razão peso total das âncoras / peso total do EF no objeto
            "razao_ordinal_zeta0.3": float(AB.ZETA * np.nansum(d["s_z"][o]) / np.nansum(d["s_g"][o])),
        }
        for var in VARIANTES:
            wg, wz, K = pesos(d, cals[(ds, var)])
            raz = float(np.sum(wz[o]) / np.sum(wg[o]))
            lin[f"razao_{var}"] = raz
            # ζ ordinal que daria a mesma razão total com os escores antigos
            lin[f"zeta_equiv_{var}"] = raz / lin["razao_ordinal_zeta0.3"] * AB.ZETA
            for c in "gz":
                for x, y in zip(*cals[(ds, var)][c], strict=True):
                    curvas.append({"dataset": ds, "variante": var, "equacao": c,
                                   "escore": float(x), "sigma": float(np.sqrt(y))})
        linhas.append(lin)
    _grava(SAIDA / "calibracao_variancia_diag.csv", linhas)
    _grava(SAIDA / "calibracao_variancia_curvas.csv", curvas)
    for lin in linhas:
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in lin.items()))


def _grava(arq: Path, linhas: list[dict]) -> None:
    arq.parent.mkdir(parents=True, exist_ok=True)
    with arq.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


# ------------------------------------------------------------------ runs


def fonte(ds: str, var: str, d: dict, cal: dict) -> Path:
    """Cópia leve do run final com confidence_map.npy = w^G e canal 1 do zMos = w^Z."""
    fin = AB.run_final(ds)
    dst = OUT / "_fontes" / ds / var
    if (dst / "parameters.yaml").exists():
        return dst
    wg, wz, _ = pesos(d, cal)
    src_ps = Path(os.path.realpath(fin / "photometric_stereo"))
    ps = dst / "photometric_stereo"
    ps.mkdir(parents=True, exist_ok=True)
    for f in src_ps.iterdir():
        if f.name != "confidence_map.npy":
            AB._link(f, ps / f.name)
    np.save(ps / "confidence_map.npy", wg.astype(np.float32))
    src_mf = Path(os.path.realpath(fin / "multifocus_stereo"))
    mf = dst / "multifocus_stereo"
    (mf / "average").mkdir(parents=True, exist_ok=True)
    for f in src_mf.iterdir():
        if f.name != "average":
            AB._link(f, mf / f.name)
    for f in (src_mf / "average").iterdir():
        if f.name != "zMos_with_confidence.fni":
            AB._link(f, mf / "average" / f.name)
    zc = np.array(read_fni_to_image_array(src_mf / "average" / "zMos_with_confidence.fni"),
                  dtype=np.float64)
    zc[..., 1] = wz
    convert_image_array_to_fni(zc, mf / "average" / "zMos_with_confidence.fni")
    (dst / "parameters.yaml").write_text((AB.run_fonte(ds) / "parameters.yaml").read_text())
    return dst


def executar(ds: str, var: str, zeta: str, src: Path, threads: int) -> str:
    pasta = OUT / ds / f"{var}_z{zeta}"
    if AB.ultimo(pasta) is not None:
        return f"{ds}/{var}_z{zeta}: já feito"
    pasta.mkdir(parents=True, exist_ok=True)
    p = AB.params_base(ds)
    p["hybrid"]["integration"]["hints_weight"] = float(zeta)
    p["experiment"]["paths"]["output"] = str(pasta)
    cfg = pasta / "config.yaml"
    cfg.write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True))
    cmd = [sys.executable, "-m", "hybrid_stereo_method.hybrid.rerun", "--source_run", str(src),
           "--from_stage", "integration", "--param_file", str(cfg)]
    env = dict(os.environ, MPLBACKEND="Agg")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    import subprocess
    with (pasta / "_run.log").open("w") as fh:
        rc = subprocess.run(cmd, cwd=AB.RAIZ, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and AB.ultimo(pasta) is not None
    return f"{ds}/{var}_z{zeta}: {'ok' if ok else f'FALHOU (rc={rc}, ver {pasta}/_run.log)'}"


# ------------------------------------------------------------------ coleta


def _r(rd: Path | None) -> float:
    if rd is None:
        return float("nan")
    m = json.loads((rd / "evaluation" / "metrics.json").read_text())
    return float(m["integration_height_object"]["pearson_r"])


def coleta(dss) -> None:
    linhas = []
    for ds in dss:
        linhas.append({"dataset": ds, "esquema": "ordinal", "zeta": "0 (sem âncoras)",
                       "r": _r(AB.ultimo(AB.SWEEP / AB.ETAPA / ds / "hibrida_uh0_initzero"))})
        for z in ZETAS_ORD:
            linhas.append({"dataset": ds, "esquema": "ordinal", "zeta": z,
                           "r": _r(AB.ultimo(AB.SWEEP / AB.ETAPA / ds / f"hibrida_uh1_hw{z}"))})
        for var in VARIANTES:
            for z in ZETAS:
                linhas.append({"dataset": ds, "esquema": var, "zeta": z,
                               "r": _r(AB.ultimo(OUT / ds / f"{var}_z{z}"))})
    _grava(SAIDA / "calibracao_variancia.csv", linhas)
    for esq in ("ordinal", *VARIANTES):
        zs = [ln["zeta"] for ln in linhas if ln["dataset"] == dss[0] and ln["esquema"] == esq]
        print(f"\n{esq}: r por ζ")
        print("ζ".ljust(16) + "".join(ds.ljust(9) for ds in dss) + "média d1–d3")
        for z in zs:
            rs = [next(ln["r"] for ln in linhas if ln["dataset"] == ds and ln["esquema"] == esq
                       and ln["zeta"] == z) for ds in dss]
            tex = [r for ds, r in zip(dss, rs, strict=True) if ds != "d4"]
            print(str(z).ljust(16) + "".join(f"{r:.4f}".ljust(9) for r in rs)
                  + f"{np.mean(tex):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--so-diagnostico", action="store_true")
    ap.add_argument("--so-coleta", action="store_true")
    a = ap.parse_args()
    dss = list(AB.DSS)
    if not a.so_coleta:
        dados = {ds: erros(ds) for ds in dss}
        cals = calibracoes(dados)
        diagnostico(dados, cals)
        if a.so_diagnostico:
            return
        fontes = {(ds, var): fonte(ds, var, dados[ds], cals[(ds, var)])
                  for ds in dss for var in VARIANTES}
        tarefas = [(ds, var, z) for ds in dss for var in VARIANTES for z in ZETAS]
        with ThreadPoolExecutor(a.j) as ex:
            futs = [ex.submit(executar, ds, var, z, fontes[(ds, var)], a.threads)
                    for ds, var, z in tarefas]
            for f in as_completed(futs):
                print(f.result(), flush=True)
    coleta(dss)


if __name__ == "__main__":
    main()
