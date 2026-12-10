# Ideia (testada em 10/12/2026, refutada): escores de confiança calibrados como inversos de variância

Registrada em 2026-11-28, durante a avaliação dos itens 3–5 das divergências tese × código
(`revisoes/2026-11-27-divergencias/` no repositório da tese).

## Problema

A integração resolve um mínimos quadrados ponderado com duas famílias de equações:

- gradiente (EF), com peso por pixel `W^ef` (resíduo × rotacional, em (0, 1]);
- âncoras de altura (EM), com peso `w^Z = ζ · W^em` (`hybrid.integration.hints_weight` = ζ).

`W^em` e `W^ef` são escores **ordinais**: ordenam bem os pixels (AUC alta), mas a escala
de cada um é arbitrária. ζ compensa essa diferença, e o seu ótimo muda com a fórmula do
escore e com o conjunto: 0,03–0,5 nos testes de 2026-11-28, 1,0 no sweep v2 antes da
correção das normais e 0,2 depois. Por isso ζ precisa ser recalibrado sempre que um
escore muda.

## Ideia

Se cada peso for o inverso da variância do erro da sua equação,

    w^Z[p]  ≈ 1 / σ_Z²[p]     (σ_Z em unidades de Z)
    w^ef[p] ≈ 1 / σ_G²[p]     (σ_G em unidades de inclinação × pixel_size²)

o problema ponderado passa a ser a estimativa de máxima verossimilhança sob ruído
gaussiano independente, e ζ deixa de ser necessário (≈ 1 por construção).

## Caminho possível

1. Nos sintéticos com referência (C1–C3), medir por pixel o erro `|Z^em − Z^ref|` (após o
   ajuste afim) e o erro do gradiente do EF contra as normais de referência.
2. Agrupar os pixels por faixas do escore atual e estimar σ(escore) em cada faixa
   (regressão isotônica, ou paramétrica, p. ex. σ² = a/escore + b).
3. Usar `w = 1/σ(escore)²` no integrador e conferir se o ótimo de ζ vai para ≈ 1 nos
   quatro conjuntos (estágio de sweep como o Ehints).
4. Validar em C4 (sem textura) e, quando houver, nos dados reais. A calibração pode não
   transferir entre conjuntos (profundidade de bits, exposição, kernel do indicador).

## Relação com a tese

O cap. 6 apresenta ζ como hiperparâmetro. Esta ideia pode entrar no cap. 8 como trabalho
futuro.

## Resultado (10/12/2026)

Testada em `scripts/tese_cap7/calibracao_variancia.py`; relatório em
`docs/relatorios/2026-12-10-calibracao-variancia.md`. Com w = 1/σ²(escore), o ótimo de ζ'
vai de 10 a 10⁵ entre C1–C3 (e ≤ 0,1 em C4), e nenhum ζ' alcança a final com ζ = 0,3. A
variância por equação ignora a correlação espacial do erro do EF integrado. Fica pendente
calibrar w^Z contra o erro da altura integrada pelo EF.
