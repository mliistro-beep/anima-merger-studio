"""Scripts run by the Python of the runtime venv, where torch, sd-scripts and Pillow are.

The app never imports them: it starts them as processes (`preview/command.py`). What they do
without torch and sd-scripts lives in `preview/`, where the tests cover it; these files hold
only the calls into those libraries and are left out of the coverage measure.
"""
