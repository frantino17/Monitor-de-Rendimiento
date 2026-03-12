#!/bin/bash
# ============================================================
# setup.sh — Instalación rápida del Monitor de Rendimiento
# Ejecutar una sola vez en la máquina destino:
#   chmod +x setup.sh && ./setup.sh
# ============================================================

set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   Monitor de Rendimiento — Instalación Automática   ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── 1. Verificar Python 3 ───────────────────────────────────
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] Python 3 no está instalado."
    echo "        Ubuntu/Debian: sudo apt install python3 python3-pip"
    echo "        Windows:       https://python.org/downloads"
    exit 1
fi
PY=$(python3 --version)
echo "✓ $PY encontrado"

# ── 2. Verificar pip ────────────────────────────────────────
if ! python3 -m pip --version &>/dev/null; then
    echo "[!] pip no encontrado. Instalando..."
    python3 -m ensurepip --upgrade 2>/dev/null || \
        curl -s https://bootstrap.pypa.io/get-pip.py | python3
fi
echo "✓ pip disponible"

# ── 3. Crear entorno virtual (recomendado) ──────────────────
if [ ! -d "venv" ]; then
    echo "→ Creando entorno virtual en ./venv ..."
    python3 -m venv venv
fi
source venv/bin/activate
echo "✓ Entorno virtual activado"

# ── 4. Instalar dependencias ────────────────────────────────
echo "→ Instalando dependencias desde requirements.txt ..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "✓ Dependencias instaladas"

# ── 5. Crear directorios de salida ──────────────────────────
mkdir -p reports/plots logs
echo "✓ Directorios reports/ y logs/ listos"

echo ""
echo "══════════════════════════════════════════════════════"
echo "  Instalación completada."
echo ""
echo "  Ejecutar con:"
echo "    source venv/bin/activate"
echo "    python main.py"
echo ""
echo "  Modo continuo (cada 5 min):"
echo "    python main.py --watch --interval 300"
echo "══════════════════════════════════════════════════════"
echo ""
