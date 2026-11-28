# Relatório: W^em híbrido, suavização ponderada e ζ (itens 3, 4 e 5 das divergências)

28/11/2026 · Branch `feat/wem-hibrido-zeta` · Análise de origem: `revisoes/2026-11-27-divergencias/` no repo da tese. Os testes preliminares estão no scratchpad da sessão e foram confirmados aqui com o pipeline completo.

## O que mudou no código

| Item | Opção nova | Padrão | Comportamento antigo |
|---|---|---|---|
| 3. Confiança do EM | `multifocus.confidence.method: sharpness_x_strength`: W^em = mín.–máx.(\|a2\|/μ̃) × c1, c1 = μ̃/(μ̃+ε1), `strength_epsilon` ε1 = 0,25 (mediana de μ̃ em C1) | sim | `sharpness` |
| 4. Suavização do indicador | `preprocessing.smooth_mode: weighted_gaussian`: G_σ\*(W²F)/G_σ\*(W²), W de uma primeira passada sem suavização | não (`gaussian`) | `gaussian` |
| 5. Peso das âncoras | `hybrid.integration.hints_weight` = ζ (w^Z = ζ·W^em), validado ≥ 0 | 0,3 | 0,2 |

O W^em agora é gravado em `zMos_with_confidence.fni` **sem nova normalização mín.–máx.** Nada muda com `sharpness`, que já sai em [0, 1]. Com a híbrida, a média baixa de W^em numa cena sem textura é justamente o sinal que desliga as âncoras. `configs/sweep_v2/base.yaml` fixa os valores antigos.

## Estágio E (16 runs completos, 0 falhas) e Ehints (144 runs de integração, 0 falhas)

Base: a mesma config do D/`novo` (lap k9 + σ 3,5, refoco comum, W^ef resíduo × rotacional, ajuste em Z), agora **com âncoras também em C4**. Métrica: r de Pearson da altura final no objeto.

Regressão: `base` com ζ = 0,2 reproduz o Dhints/uh1_hw0.2 (0,9862 / 0,9877 / 0,9695), e com ζ = 1 reproduz o D/novo (0,9853 / 0,9857 / 0,9645).

### r × ζ (C1 / C2 / C3 / C4, média C1–C3)

| ζ | base (W^em antigo) | **híbrida** | ponderada | híbrida + ponderada |
|---|---|---|---|---|
| 0 | 0,799 / 0,800 / 0,815 / 0,808 | (igual) | 0,793 / 0,800 / 0,796 / 0,810 | (igual) |
| 0,03 | 0,9796 / 0,9845 / 0,9676 / 0,065 — 0,9772 | 0,9663 / 0,9749 / 0,9630 / **0,830** — 0,9681 | 0,9645 / 0,9828 / 0,9566 / −0,673 | 0,9255 / 0,9652 / 0,9515 / 0,775 |
| 0,1 | 0,9853 / 0,9877 / 0,9701 / −0,104 — 0,9811 | 0,9809 / 0,9851 / 0,9688 / 0,813 — 0,9783 | 0,9747 / 0,9868 / 0,9579 / −0,624 | 0,9573 / 0,9809 / 0,9577 / 0,646 |
| 0,2 | 0,9862 / 0,9877 / 0,9695 / −0,145 — **0,9812** | 0,9843 / 0,9871 / 0,9700 / 0,788 — 0,9805 | 0,9769 / 0,9873 / 0,9569 / −0,588 — 0,9737 | 0,9678 / 0,9848 / 0,9595 / 0,528 |
| **0,3** | 0,9863 / 0,9874 / 0,9686 / −0,166 — 0,9808 | **0,9853 / 0,9875 / 0,9700 / 0,772 — 0,9809** | 0,9774 / 0,9873 / 0,9559 / −0,568 | 0,9717 / 0,9860 / 0,9599 / 0,456 |
| 0,5 | 0,9860 / 0,9867 / 0,9670 / −0,193 — 0,9799 | 0,9859 / 0,9874 / 0,9693 / 0,755 — 0,9809 | 0,9775 / 0,9870 / 0,9544 / −0,544 | 0,9749 / 0,9869 / 0,9598 / 0,366 |
| 1 | 0,9853 / 0,9857 / 0,9645 / −0,236 — 0,9785 | 0,9857 / 0,9867 / 0,9675 / 0,737 — 0,9800 | 0,9768 / 0,9863 / 0,9521 / −0,516 | 0,9770 / 0,9871 / 0,9585 / 0,233 — 0,9742 |
| 2 | 0,9844 / 0,9847 / 0,9618 / −0,287 | 0,9851 / 0,9858 / 0,9652 / 0,718 | 0,9756 / 0,9856 / 0,9498 / −0,493 | 0,9777 / 0,9867 / 0,9564 / 0,074 |
| 5 | 0,9833 / 0,9836 / 0,9587 / −0,348 | 0,9840 / 0,9845 / 0,9619 / 0,672 | 0,9739 / 0,9848 / 0,9473 / −0,470 | 0,9771 / 0,9858 / 0,9530 / −0,160 |

r do Z^em isolado: gaussiana 0,9687 / 0,9747 / 0,9313; ponderada 0,9647 / **0,9803** / **0,9382**.

## Leitura

- **Item 3 (W^em híbrido):** pela regra do sweep, empata com a base nos conjuntos com textura (0,9809 com ζ = 0,3 contra 0,9812 com ζ = 0,2; |Δr| < 0,005). Em C4, a base precisa desligar as âncoras à mão (com qualquer ζ > 0 o r cai para −0,1 a −0,35); a híbrida dá 0,772 com o mesmo ζ dos outros conjuntos, porque W^em em C4 tem média 0,003. O custo é 0,036 de r em C4 contra a regra manual (0,808), e em troca o método fica sem nenhuma regra por cena. **Adotada.**
- **Item 4 (suavização ponderada):** o Z^em melhora um pouco em C2 e C3, mas a altura final piora em C1 e C3 (até −0,014) e só empata em C2. Em C4, sem a híbrida, o resultado é pior que o da base. **Mantida como opção; o padrão continua a gaussiana.**
- **Item 5 (ζ):** o ótimo vai de 0,03 a 1 conforme a fórmula de W^em, a suavização e o conjunto, e já tinha sido 1,0 (sweep v2) e 0,2 (Dhints). ζ é um hiperparâmetro necessário enquanto os escores forem ordinais. Proposta para eliminá-lo: `docs/ideias/2026-11-28-calibracao-por-variancia.md`. **Adotado ζ = 0,3**: empata com 0,5 em C1–C3 e é melhor em C3 e C4.

## Configuração final (hb_experiment.yaml)

`multifocus.confidence.method: sharpness_x_strength`, `strength_epsilon: 0.25`, `smooth_mode: gaussian`, `hints_weight: 0.3`, `use_hints: true` em todos os conjuntos. Resultado: C1 0,9853 · C2 0,9875 · C3 0,9700 · C4 0,7722.

Números e figuras do cap. 7: `scripts/tese_cap7/{coleta_metricas,figuras}.py`, agora apontando para `Ehints/<ds>/hibrida_uh1_hw0.3`.
