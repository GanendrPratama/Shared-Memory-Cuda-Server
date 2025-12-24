#!/bin/bash
# ============================================================================
# Package httpServer for Google Colab upload
# ============================================================================
# Creates a zip file containing only the necessary source files.
# Upload the resulting zip to Colab and extract.
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_FILE="${PROJECT_DIR}/httpServer_colab.zip"

echo "📦 Packaging httpServer for Colab..."
echo "   Source: $PROJECT_DIR"
echo "   Output: $OUTPUT_FILE"
echo ""

cd "$PROJECT_DIR"

# Remove old zip if exists
rm -f "$OUTPUT_FILE"

# Create zip with only necessary files (exclude build artifacts)
zip -r "$OUTPUT_FILE" \
    CMakeLists.txt \
    README.md \
    DESIGN.md \
    Dockerfile \
    src/ \
    test/ \
    scripts/ \
    colab_setup.ipynb \
    -x "*.o" \
    -x "*.a" \
    -x "*.so" \
    -x "build/*" \
    -x ".git/*" \
    -x "__pycache__/*" \
    -x "*.pyc"

# Show result
echo ""
echo "✅ Package created!"
echo ""
ls -lh "$OUTPUT_FILE"
echo ""
echo "📤 Upload this file to Google Colab:"
echo "   1. Open colab.research.google.com"
echo "   2. Create a new notebook with T4 GPU runtime"
echo "   3. Upload httpServer_colab.zip"
echo "   4. Run: !unzip httpServer_colab.zip -d httpServer"
echo "   5. Run: %cd httpServer && !chmod +x scripts/setup_colab.sh && !./scripts/setup_colab.sh"
echo ""
