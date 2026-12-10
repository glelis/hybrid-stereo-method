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
- Inclua o relatório no commit da entrega (ver fluxo git abaixo).

## Fluxo git por ciclo de trabalho

- **Cada ciclo de trabalho começa numa branch nova**, criada a partir da `main` atualizada
  (`feat/<tema>`, `fix/<tema>`, `docs/<tema>`…). Nada é commitado direto na `main`.
- Durante o ciclo, commite na branch do ciclo quantas vezes precisar.
- **Ao terminar**, apresente o resultado e o relatório e **peça minha confirmação**. Só
  integre depois que eu validar o trabalho e confirmar explicitamente.
- **Integração (após a confirmação):** push da branch (`git push -u origin <branch>`),
  depois `git checkout main && git merge --squash <branch>` e **um único commit** na
  `main`, com mensagem que resuma o ciclo e cite a branch (`… (squash de <branch>)`), e
  push da `main`.
- **Nunca apague a branch do ciclo**, nem a local nem a remota. Ela fica como registro.
