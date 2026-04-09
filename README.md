# StateCoder Artifact

Thanks for the reviewing! This directory contains a runnable artifact for the StateCoder paper. It includes the `StateCoderAgent` implementation together with a minimal `mini-swe-agent` style runtime, config, and CLI.

## Files

```text
artifact/
├── README.md
├── pyproject.toml
└── src/statecoder/
    ├── __main__.py
    ├── cli.py
    ├── config/mini.yaml
    ├── models.py
    ├── runtime.py
    └── statecoder.py
```


`src/statecoder/statecoder.py` contains the method logic. The other files provide the minimal runnable agent scaffold needed to execute it locally.

## Dependencies

- Python 3.10+
- `tree_sitter`
- `tree_sitter_python`
- `jinja2`
- `pyyaml`
- optional: `openai`

## Run

Set key and base URL with CLI flags:

```bash
PYTHONPATH=src python -m statecoder \
  --task "Inspect the repository and continue." \
  --model-backend openai \
  --model-name gpt-4o-mini \
  --api-key "$OPENAI_API_KEY" \
  --base-url "https://your-endpoint/v1"
```

Or put them in `src/statecoder/config/mini.yaml` under `model.api_key` and `model.base_url`.

The bundled config is `src/statecoder/config/mini.yaml`. You can also pass a custom config with `--config`.