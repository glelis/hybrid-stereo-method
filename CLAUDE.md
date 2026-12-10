# CLAUDE.md

## Relatório por ciclo de trabalho

Ao fim de cada ciclo de trabalho (uma tarefa, experimento, investigação ou correção
concluída, mesmo que parcial ou com resultado negativo), escreva um relatório em Markdown
e salve em `docs/relatorios/`, antes de dar o ciclo por encerrado.

- **Nome do arquivo:** `docs/relatorios/AAAA-MM-DD-<tema-curto>.md` (data do dia, tema em
  kebab-case). Se já existir um relatório do mesmo tema no mesmo dia, atualize-o em vez de
  criar outro.
- **Idioma:** português.
- **Cabeçalho:** título `# Relatório: <tema>` e, logo abaixo, uma linha com data
  (DD/MM/AAAA), branch, scripts usados, tabelas/CSVs gerados e pasta dos runs, quando
  houver.
- **Seções** (omita as que não se aplicarem):
  - `## Pergunta` — o que se queria saber ou resolver, e por quê.
  - `## Código` — o que mudou (módulos, funções, parâmetros novos, padrões mantidos).
  - `## Desenho` — configuração, conjuntos de dados, variantes comparadas, métricas.
  - `## Resultados` — tabelas com os números reais, sem arredondar a ponto de esconder
    diferenças.
  - `## Conclusão` — decisão tomada, o que fica como padrão, o que foi descartado.
  - `## Pendências` — o que ficou em aberto ou o próximo passo.
- Reporte os resultados como saíram: testes que falharam, etapas puladas e resultados
  negativos entram no relatório.
- Inclua o relatório no commit da entrega (ver fluxo git: branch própria + squash na main).
