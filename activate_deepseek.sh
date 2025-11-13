#!/bin/bash
# DeepSeek-OCR Environment Activation Script
# Virtual environment is located in /tmp/deepseek-venv

echo "Activating DeepSeek-OCR environment..."
source /tmp/deepseek-venv/bin/activate
echo "✓ Virtual environment activated: /tmp/deepseek-venv"
echo "✓ Python: $(python --version)"
echo "✓ PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "✓ CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "✓ GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"
echo ""
echo "Note: This environment is in /tmp and will be lost on reboot!"
echo "To run DeepSeek-OCR examples, cd to DeepSeek-OCR-master/DeepSeek-OCR-hf"
echo ""
