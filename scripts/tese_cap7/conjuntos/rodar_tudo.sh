#!/usr/bin/env bash
# Gera, registra, roda e coleta os 36 conjuntos, em sequência (render e pipeline nunca juntos).
# Uso: mkdir -p saida; setsid nohup bash rodar_tudo.sh > saida/rodar_tudo.log 2>&1 &
# Nota: SIGKILL/OOM no bash mata o script sem passar pelo trap, logo sem a linha FIM.
set -euo pipefail
cd "$(dirname "$0")/../../.."
status=ERRO
trap 'echo "FIM rodar_tudo $status"' EXIT
date -Is
python scripts/tese_cap7/conjuntos/gerar.py --todos -j 12
python scripts/tese_cap7/conjuntos/registrar.py --todos
python scripts/tese_cap7/conjuntos/rodar.py --todos -j 6
python scripts/tese_cap7/conjuntos/coleta.py
status=OK
date -Is
