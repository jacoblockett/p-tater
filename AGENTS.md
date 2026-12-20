# P-Tater Agent Runbook

## Environment & Testing

- Use the Conda Python executable at `C:\Users\jacob\.conda\envs\p-tater\python.exe` with `PYTHONNOUSERSITE=1`.
- If `huggingface_hub` breaks pytest plugin loading, run pytest with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- Verify ASR and cleanup changes against real audio or real dictation history on the GPU path. Do not rely solely on synthetic uniform-timestamp evals or CPU-only benchmarks.

## Running & Updating the Live Windows App

- Bare `Start-Process` from an agent shell is killed by Windows Job Object teardown when the shell exits. Launch detached via WMI `Win32_Process.Create` or `explorer.exe`.
- After launching or updating, verify the live PID and running version in a separate command and inspect `ptater.log` for errors before reporting done.
- Whenever a testable change is ready, update and restart the user's running live instance unless asked to test locally only.
- Never publish or overwrite GitHub Releases unless explicitly asked.

## Product & Code Invariants

- P-Tater is a domain-agnostic dictation app. Keep `BUILTIN_PHONETIC_LEXICON` in `ptater/phonetic.py` empty; phonetic matching uses only the user's personal glossary, active window context, and earlier terms from the current dictation.
- Keep rolling cleanup blocks in the 180 to 260 word range and preserve comma-delimited run-on sentence splitting without regressing stop latency.
- Preserve existing `# WHY:` comments when editing cleanup, chunking, or targeting code, and add a brief `# WHY:` comment when fixing a subtle regression.
- Chromium UIA elements can expose `TextPattern` on read-only buttons; never classify read-only buttons as editable text fields.
- Keep the overlay strictly monochrome, omit toast notifications, and keep packaging lean without bundling duplicate CUDA DLLs.
