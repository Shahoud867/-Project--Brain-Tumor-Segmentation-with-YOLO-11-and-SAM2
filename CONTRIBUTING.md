# Contributing

Thanks for considering a contribution.

## Getting set up

```bash
git clone https://github.com/Shahoud867/-Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2.git
cd -Project--Brain-Tumor-Segmentation-with-YOLO-11-and-SAM2
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Workflow

1. Open an issue first for anything non-trivial, so we can align on approach before you put
   in the work.
2. Create a branch off `main`: `git checkout -b feature/short-description`.
3. Make your change with tests. Run the full check locally before pushing:
   ```bash
   ruff check src tests
   black --check src tests
   mypy src
   pytest tests -v
   ```
4. Open a PR using the provided template. CI must pass before merge.

## Code style

- Formatting is enforced by `black`; linting by `ruff`. Both run in CI and via
  `pre-commit`— don't hand-format around them.
- Type hints are expected on new public functions; `mypy` runs advisory in CI for now.
- Prefer small, focused PRs over large ones.

## Commit messages

Describe *why* a change was made, not just what changed — the diff already shows what
changed.

## Reporting bugs / requesting features

Use the issue templates under `.github/ISSUE_TEMPLATE/`.

By participating, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
