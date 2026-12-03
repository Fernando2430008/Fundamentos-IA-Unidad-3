"""Configuración común de pytest para 03-aprendizaje-supervisado."""

import sys
from pathlib import Path

RAIZ_MODULO = Path(__file__).resolve().parents[1]
if str(RAIZ_MODULO) not in sys.path:
    sys.path.insert(0, str(RAIZ_MODULO))
