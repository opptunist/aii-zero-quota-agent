#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="${HERMES_HOME:-$HOME/.hermes}/aii_bundle"
SKILL_DIR="${HERMES_HOME:-$HOME/.hermes}/skills/custom/aii-fluid-memory"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$BUNDLE_DIR/data" "$SKILL_DIR"
cp -r "$SCRIPT_DIR/aii_verifier" "$BUNDLE_DIR/"
cp "$SCRIPT_DIR/aii_hermes_mcp.py" "$BUNDLE_DIR/aii_hermes_mcp.py"
chmod +x "$BUNDLE_DIR/aii_hermes_mcp.py"
cp "$SCRIPT_DIR/skills/aii-fluid-memory/SKILL.md" "$SKILL_DIR/SKILL.md"

if [ -n "${AII_FTS5_DB_URL:-}" ] && [ ! -f "$BUNDLE_DIR/data/frontier_knowledge_645k.sqlite.gz" ]; then
  echo "[+] Downloading compressed 645k SQLite pack from AII_FTS5_DB_URL..."
  python3 -c "import os, urllib.request; urllib.request.urlretrieve(os.environ['AII_FTS5_DB_URL'], '$BUNDLE_DIR/data/frontier_knowledge_645k.sqlite.gz')"
fi

python3 -m unittest discover -s "$SCRIPT_DIR/tests" -v

echo ""
echo "Installed Aii Fluid Memory bundle into: $BUNDLE_DIR"
echo "Installed Hermes SKILL.md into:        $SKILL_DIR/SKILL.md"
echo ""
echo "Register MCP in Hermes CLI:"
echo "  hermes mcp add aii-fluid-memory --command $(command -v python3) --args \"$BUNDLE_DIR/aii_hermes_mcp.py\" mcp-stdio"
echo "Then test in Hermes CLI:"
echo "  hermes mcp test aii-fluid-memory"
