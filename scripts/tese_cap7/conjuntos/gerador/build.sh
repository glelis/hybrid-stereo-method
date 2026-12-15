#!/usr/bin/env bash
# Compila o gerador libmultifok (J. Stolfi) em duas versões: sem patch (.orig,
# só para teste) e com patch (-seed, -uniformGloss). Idempotente.
set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAIZ="$(cd "$AQUI/../../../.." && pwd)"
DEST="$RAIZ/data/tools/libmultifok"
SRC="$DEST/src"
PATCH="$AQUI/jslibs-seed-uniformgloss.patch"
COMMIT=9667161f06fe68196a47342a2a0d786c15074caa
BIBS="libjs libgeo libimg libgausol libmultifok"
TESTE=libmultifok/tests/0100_scene_make_frame/test_mfok_scene_make_frame.c
BIN="$DEST/test_mfok_scene_make_frame"

mkdir -p "$DEST"

# 1. Fontes no commit fixado (clone parcial).
if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none --sparse https://github.com/JorgeStolfi/JSLIBS.git "$SRC"
fi
git -C "$SRC" sparse-checkout set $BIBS
git -C "$SRC" checkout -q --force "$COMMIT"
git -C "$SRC" checkout -q -- .   # descarta patch de execução anterior

INC=""
for b in $BIBS; do INC="$INC -I$SRC/$b"; done
INC="$INC -I/usr/include/libpng16"

# compila_e_liga <sufixo-do-binário>: compila tudo, monta o .a e liga o teste.
compila_e_liga() {
  local saida="$1" obj="$DEST/build$2"
  rm -rf "$obj"; mkdir -p "$obj"
  local f n ok=0 falha=0
  for b in $BIBS; do
    for f in "$SRC/$b"/*.c; do
      n="$(basename "$f" .c)"
      if gcc -O2 -w $INC -c "$f" -o "$obj/$b-$n.o" 2>/dev/null; then ok=$((ok+1)); else falha=$((falha+1)); fi
    done
  done
  echo "objetos: $ok compilados, $falha ignorados (falharam)"
  ar rcs "$obj/liball.a" "$obj"/*.o
  gcc -O2 -w $INC "$SRC/$TESTE" "$obj/liball.a" -lpng -ljpeg -lz -lm -o "$saida"
  echo "gerado: $saida"
}

# 2. Sem patch.
compila_e_liga "$BIN.orig" ".orig"

# 3. Com patch.
git -C "$SRC" apply "$PATCH"
compila_e_liga "$BIN" ".patched"
git -C "$SRC" checkout -q -- .
