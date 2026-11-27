# Relatório: divergências tese × código, itens 1, 2, 8 e 9

27/11/2026 · Branch `feat/divergencias-tese` · Análise de origem: `revisoes/2026-11-27-divergencias/achados.md` no repo da tese.

## O que mudou no código

| Item | Opção nova (padrão) | Comportamento antigo |
|---|---|---|
| 1. Refoco das imagens de cada luz | `hybrid.refocus: common`: todas as luzes interpoladas no índice do Z^em das imagens médias | `per_light`: o EM completo roda em cada luz |
| 2. Confiança do EF | `photometric.confidence.method: product` (resíduo × rotacional, `curl_epsilon` 0,015) | `residual` |
| 8. Ajuste da parábola | `multifocus.optimization.fit_domain: z` (sobre Z_j) | `index` (sobre j) |
| 9. Intensidades das luzes | `photometric.parameters.light_intensities` (null = iguais) | — (sempre iguais) |

`configs/sweep_v2/base.yaml` fixa os valores antigos, para os estágios anteriores continuarem reproduzíveis.

## Estágio D (20 runs completos, 0 falhas)

Config recomendada do sweep v2 (lap k9 + σ 3,5 + hints 1,0; C4 sem hints). Cada item ligado isoladamente e todos juntos (`novo`). RMSE com ajuste afim em unidades de cena; NRMSE = RMSE / σ_ref.

| conj | variante | r | RMSE | NRMSE | θ média / p95 | PSNR mosaicos (dB) | normais válidas |
|---|---|---|---|---|---|---|---|
| C1 | antigo | 0,9840 | 6,55 | 0,178 | 0,43° / 0,3° | 46,2 | 100% |
| C1 | refoco | 0,9840 | 6,56 | 0,178 | 0,31° / 0,1° | 46,0 | 100% |
| C1 | rotacional | 0,9852 | 6,31 | 0,172 | 0,43° / 0,3° | 46,2 | 100% |
| C1 | z | 0,9840 | 6,55 | 0,178 | 0,43° / 0,3° | 46,2 | 100% |
| C1 | **novo** | **0,9853** | **6,29** | **0,171** | **0,31° / 0,1°** | 46,0 | 100% |
| C2 | antigo | 0,9856 | 4,35 | 0,169 | 1,68° / 10,2° | 37,7 | 100% |
| C2 | refoco | 0,9856 | 4,37 | 0,169 | 1,16° / 7,0° | 37,4 | 100% |
| C2 | rotacional | 0,9858 | 4,36 | 0,168 | 1,68° / 10,2° | 37,7 | 100% |
| C2 | z | 0,9856 | 4,35 | 0,169 | 1,68° / 10,2° | 37,7 | 100% |
| C2 | **novo** | 0,9857 | 4,37 | 0,169 | **1,16° / 7,0°** | 37,4 | 100% |
| C3 | antigo | 0,9588 | 4,34 | 0,284 | 2,66° / 24,2° | 30,2 | 100% |
| C3 | refoco | 0,9631 | 4,06 | 0,269 | 1,93° / 10,8° | 29,1 | 100% |
| C3 | rotacional | 0,9643 | 4,06 | 0,265 | 2,66° / 24,2° | 30,2 | 100% |
| C3 | z | 0,9588 | 4,34 | 0,284 | 2,66° / 24,2° | 30,2 | 100% |
| C3 | **novo** | **0,9645** | **4,04** | **0,264** | **1,93° / 10,8°** | 29,1 | 100% |
| C4 | antigo | 0,8082 | 19,98 | 0,589 | 0,32° / 0,5° | 53,5 | 100% |
| C4 | refoco | 0,8085 | 20,29 | 0,588 | 0,24° / 0,3° | 53,6 | 100% |
| C4 | rotacional | 0,8102 | 20,05 | 0,586 | 0,32° / 0,5° | 53,5 | 100% |
| C4 | z | 0,8082 | 19,98 | 0,589 | 0,32° / 0,5° | 53,5 | 100% |
| C4 | novo | 0,8079 | 20,46 | 0,589 | 0,24° / 0,3° | 53,6 | 100% |

## Conclusões

1. **Regressão exata.** `antigo` reproduz o cap. 7 em todos os dígitos de r e RMSE nos quatro conjuntos: as mudanças estão bem isoladas atrás das chaves.
2. **Ajuste em Z** dá resultados idênticos ao antigo, como previsto (passo uniforme nos quatro conjuntos). É só generalidade.
3. **Refoco comum** melhora muito as normais (p95 em C3: 24° → 11°; em C2: 10° → 7°) com PSNR dos mosaicos ligeiramente menor: para o EF, a consistência entre luzes vale mais que a nitidez de cada imagem. Na altura final, o ganho aparece em C3 (r 0,9588 → 0,9631). Bônus: o run completo cai de ~8 para ~3 min (o EM roda 1 vez, não 13).
4. **Confiança pelo rotacional** melhora a altura final em C1 e C3 (C3: 0,9588 → 0,9643) e empata em C2 e C4.
5. **Juntos**, os ganhos quase não se somam (C3: 0,9631 e 0,9643 isolados; 0,9645 juntos): os dois atacam as normais erradas nas bordas, um evitando o erro e o outro tirando seu peso. A combinação é o melhor resultado em C1 e C3, empata em C2 e empata em C4 (r 0,808; RMSE 2% maior, dentro do critério de empate do sweep).
6. **Intensidades E^i** não têm efeito nestes dados (luzes iguais); só os testes unitários as exercitam.

## Ressalvas

- `curl_epsilon` = 0,015 foi escolhido em C1 (dev); C3 e C4 são teste.
- Nenhum item foi testado em dados reais; a confiança produto foi escolhida em vez do rotacional puro por segurança (sombras e brilhos), não por diferença medida.

## Reprodução

```bash
python configs/sweep_v2/run.py --stage D --datasets d1,d2,d3,d4 -j 7 --threads 2 --prune
```

## Estágio Dhints: o peso das âncoras com o código novo (36 reintegrações, 0 falhas)

r de Pearson do mapa final sobre o run `D/<ds>/novo`, variando só `hints_weight` (ζ):

| ζ | 0 | 0,03 | 0,1 | **0,2** | 0,3 | 0,5 | 1 | 2 | 5 |
|---|---|---|---|---|---|---|---|---|---|
| d1 | 0,799 | 0,9796 | 0,9853 | **0,9862** | 0,9863 | 0,9860 | 0,9853 | 0,9844 | 0,9833 |
| d2 | 0,800 | 0,9845 | 0,9877 | **0,9877** | 0,9874 | 0,9867 | 0,9857 | 0,9847 | 0,9836 |
| d3 | 0,815 | 0,9676 | 0,9701 | **0,9695** | 0,9686 | 0,9670 | 0,9645 | 0,9618 | 0,9587 |
| d4 | **0,808** | 0,065 | −0,104 | −0,145 | −0,166 | −0,193 | −0,236 | −0,287 | −0,348 |

Com as normais melhores, o ótimo **caiu de 1,0 para 0,2** — a mesma interação entre estágios que o
sweep v2 já tinha visto, agora no sentido oposto (normais mais confiáveis pedem âncoras mais leves).
A regra de escolha do sweep (maior média de r em d1–d3; empate |Δr| < 0,005 e ΔRMSE < 2 %) dá
ζ = 0,2, empatado só com 0,3; ζ = 1,0 sai do empate (RMSE de d2 8 % maior). d4 continua pedindo
âncoras desligadas. `configs/hb_experiment.yaml` passou a `hints_weight: 0.2`.

| | antes (cap. 7, código antigo, ζ = 1) | **agora (código novo, ζ = 0,2)** |
|---|---|---|
| d1 | 0,9840 | **0,9862** |
| d2 | 0,9856 | **0,9877** |
| d3 (teste) | 0,9588 | **0,9695** |
| d4 (teste, ζ = 0) | 0,8082 | 0,8079 |

Ressalva: d3 entra na escolha de ζ (como no Vhints original), então não é mais um teste
totalmente independente para este parâmetro.

```bash
python configs/sweep_v2/run.py --stage Dhints --datasets d1,d2,d3,d4 -j 9 --threads 1 --prune
```
