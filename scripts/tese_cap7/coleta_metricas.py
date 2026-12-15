"""Coleta as métricas dos runs do sweep v2 usadas no cap. 7 da tese.

Lê os metrics.json de data/results/sweep_v2 e grava um CSV consolidado
(uma linha por dataset × configuração) em scripts/tese_cap7/saida/.

Configurações (código de 2026-11-28: refoco comum, W^ef resíduo × rotacional, ajuste em Z,
W^em = agudeza × c1, suavização gaussiana):
  rec      etapa F (02/12/2026): laplaciano k9, só gaussiana σ 2,5, interpolação quadrática,
           ζ 0,3 nos 4 conjuntos, Z^syn inicial = Z^em (F hibrida_uh1_hw0.3)
  ef_only  mesma config, integração sem âncoras (F hibrida_uh0_initzero)
  wem_agudeza / ponderada  W^em só agudeza; suavização ponderada por W^2 (F)
  rec_E / ef_only_E  as mesmas com a config anterior (Ehints: σ 3,5 + mediana, linear)
  hwX      curva de ζ (F hibrida_uh1_hwX)
  <var>_hwX curvas de ζ das 4 variantes do estágio E (base, hibrida, ponderada, hibrida_ponderada)
  dhints   escolha anterior: W^em antigo, ζ 0,2 (Dhints uh1_hw0.2; 0 em C4)
  antigo   recomendada com o código anterior (D antigo = números da 1ª versão do cap. 7)
  legacy13 config de 2026-07 (V legacy13, hints 0,1)

Uso: python scripts/tese_cap7/coleta_metricas.py
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
SWEEP = RAIZ / "data" / "results" / "sweep_v2"
SAIDA = Path(__file__).resolve().parent / "saida"

DATASETS = {
    "d1": "stQ-melon14 glo 0,00",
    "d2": "stQ-melon14 glo 0,50",
    "d3": "stF-melon24 glo 0,00",
    "d4": "stQ-white01 glo 0,00",
}


def run_dir(stage: str, ds: str, cfg: str) -> Path | None:
    hits = sorted(glob.glob(str(SWEEP / stage / ds / cfg / "2*" / "evaluation" / "metrics.json")))
    return Path(hits[-1]).parent.parent if hits else None


def metricas_run(rd: Path) -> dict:
    """Métricas de um run (evaluation/metrics.json), sem dataset/config/run."""
    m = json.loads((rd / "evaluation" / "metrics.json").read_text())
    h = m["integration_height_object"]
    mf = m["multifocus_depth_object"]
    fs = m["focus_selection"]
    nr = m["photometric_normals"]
    win = nr[nr["winning_orientation"]]
    mo = m["mosaics"]
    return {
        # altura final
        "r_syn": h["pearson_r"],
        "rmse_syn_gt": h["rmse_affine"],
        "a_syn": h["a"],
        "gt_std": h["gt_std"],
        # EM isolado (zMos)
        "r_em": mf["pearson_r"],
        "rmse_em_gt": mf["rmse_affine"],
        "a_em": mf["a"],
        # seleção de foco
        "foco_med_quadros": fs["median_err_frames"],
        "foco_p90_quadros": fs["p90_err_frames"],
        "foco_ate1_pct": fs["within_1_frame_pct"],
        "passo_z": fs["step_z"],
        "n_planos": fs["n_frames"],
        # normais
        "ang_media_graus": win["mean_deg"],
        "ang_mediana_graus": win["median_deg"],
        "ang_p95_graus": win["p95_deg"],
        "normais_validas": nr["valid_fraction"],
        # mosaicos
        "psnr_media": mo.get("psnr_mean"),
        "psnr_min": mo.get("psnr_min"),
        "ssim_media": mo.get("ssim_mean"),
        "ssim_min": mo.get("ssim_min"),
        # ganho
        "ganho_rmse": m["hybrid_gain_object"]["gain"],
    }


def linha(stage: str, ds: str, cfg: str, rotulo: str) -> dict | None:
    rd = run_dir(stage, ds, cfg)
    if rd is None:
        return None
    return {"dataset": ds, "config": rotulo, "run": str(rd.relative_to(RAIZ))} | metricas_run(rd)


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for ds in DATASETS:
        for stage, cfg, rot in [
            ("F", "hibrida_uh1_hw0.3", "rec"),
            ("F", "hibrida_uh0_initzero", "ef_only"),
            ("F", "base_uh1_hw0.3", "wem_agudeza"),
            ("F", "hibrida_ponderada_uh1_hw0.3", "ponderada"),
            ("Ehints", "hibrida_uh1_hw0.3", "rec_E"),
            ("Ehints", "hibrida_uh0_initzero", "ef_only_E"),
            ("Dhints", "uh0_initzero" if ds == "d4" else "uh1_hw0.2", "dhints"),
            ("V", "legacy13", "legacy13"),
            ("D", "antigo", "antigo"),
        ]:
            r = linha(stage, ds, cfg, rot)
            if r:
                linhas.append(r)
        for hw in ("0.03", "0.1", "0.2", "0.3", "0.5", "1", "2", "5"):  # curva de ζ
            r = linha("F", ds, f"hibrida_uh1_hw{hw}", f"hw{hw}")
            if r:
                linhas.append(r)
        for var in ("base", "hibrida", "ponderada", "hibrida_ponderada"):  # estágio E
            for hw in ("0", "0.03", "0.1", "0.2", "0.3", "0.5", "1", "2", "5"):
                cfg = f"{var}_uh0_initzero" if hw == "0" else f"{var}_uh1_hw{hw}"
                r = linha("Ehints", ds, cfg, f"{var}_hw{hw}")
                if r:
                    linhas.append(r)
    with open(SAIDA / "metricas_cap7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    for r in linhas:
        if r["config"] in ("rec", "ef_only", "wem_agudeza", "ponderada", "rec_E", "ef_only_E"):
            print(
                f"{r['dataset']} {r['config']:9s} r_syn={r['r_syn']:.4f} r_em={r['r_em']:.4f} "
                f"nrmse_syn={r['rmse_syn_gt']/r['gt_std']:.3f} nrmse_em={r['rmse_em_gt']/r['gt_std']:.3f} "
                f"rmseZ_syn={r['rmse_syn_gt']/r['a_syn']:.2f} rmseZ_em={r['rmse_em_gt']/r['a_em']:.2f} "
                f"a={r['a_syn']:.1f} foco={r['foco_med_quadros']:.2f}/{r['foco_ate1_pct']:.1f}% "
                f"ang={r['ang_media_graus']:.2f}/{r['ang_p95_graus']:.2f} val={r['normais_validas']:.3f} "
                f"psnr={r['psnr_media']:.1f} ssim={r['ssim_media']:.4f} ganho={r['ganho_rmse']:.2f} "
                f"passo={r['passo_z']:.2f} m={r['n_planos']}"
            )
    print(f"\n{len(linhas)} linhas -> {SAIDA / 'metricas_cap7.csv'}")


if __name__ == "__main__":
    main()
