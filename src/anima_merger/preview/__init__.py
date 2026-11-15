"""Image generation for the previews: memory profiles, samplers, the request and its command.

The pure parts live here and are imported both by the app and by the script that runs in the
runtime venv (`runtime_scripts/generate.py`); `samplers.py` is the only module that needs torch.
"""
