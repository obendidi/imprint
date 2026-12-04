# Contributing to Imprint

Imprint is a research prototype. Bug reports, reproductions on other hardware and small focused pull requests are the most useful contributions.

## Set up

```bash
git clone https://github.com/obendidi/imprint.git
cd imprint
uv sync --extra dev
IMPRINT_ENGINE=mock uv run imprint    # preview mode, no model download
```

Preview mode is enough for UI, API, storage and docs work. Changes to training, the adapter or the hub need an Apple Silicon Mac and the real models: see [Getting started](https://obendidi.github.io/imprint/getting-started/).

## Before you open a pull request

```bash
uv run pytest
uv run ruff check .
uv run --only-group docs mkdocs build --strict
```

- Keep each pull request to one change, and say what a user will see differently.
- Add screenshots for UI changes.
- If you change training, the adapter, the hub or cold start, rerun the matching benchmark from [Run the benchmarks](https://obendidi.github.io/imprint/guides/benchmarks/) and put the before and after numbers in the pull request, with your hardware.

## Reporting results

Numbers in the docs say how they were measured: hardware, model, sample size and the script that produced them. Follow the same rule in issues and pull requests, and say when something was not measured.

## Data

Never commit the `data/` folder, chat logs, or anyone's writing samples. Only build souls from your own writing or from people who agreed to it.

## License

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).
