# Contributing to AerialShield AI

Contributions are welcome, including your first one. AerialShield AI is licensed under the [MIT License](LICENSE).

Not sure where to start? Look for issues labelled [good first issue](https://github.com/LUCIFERLAMO/AERIALSHIELD-AI/labels/good%20first%20issue) or [help wanted](https://github.com/LUCIFERLAMO/AERIALSHIELD-AI/labels/help%20wanted), and comment on one before you begin so that two people don't do the same work.

## Set up the project

You need Python 3.12 or newer. No GPU is needed. First fork the repository, clone your fork, and open a terminal in its folder.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

**macOS** has not been tested yet. Try the Linux steps, and please open an issue to say whether they worked.

## Make a change

1. Create a branch: `git checkout -b feat/your-feature`
2. Make your change, and add or update a test in `tests/`.
3. Run the tests:

   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/   # Windows
   ```

   ```bash
   .venv/bin/python -m pytest -v tests/              # Linux
   ```

4. Open a pull request that says what you changed and how you checked it. The same tests run automatically on GitHub.

The full pipeline overwrites `data/`, `models/` and `results/`. Commit those files only if your change is meant to change the results.

## Where things live

| To change | Open |
| :--- | :--- |
| Path loss and wall materials | `src/propagation/channel_models.py` |
| Jammers and interference | `src/interference/interference_model.py` |
| How the dataset is made | `src/datasets/dataset_generator.py` |
| Detection models | `src/anomaly_detection/detector.py` |
| Attacks | `src/adversarial_security/attacks.py` |
| Defense | `src/defenses/defensive_suite.py` |
| Dashboard | `src/dashboard/app.py` |

[docs/architecture.md](docs/architecture.md) explains how these parts fit together.

## Keep the results honest

- Choose models, thresholds and settings on the training or validation split, never on the test split.
- Report results that got worse, not only those that improved.
- If a new feature uses exact simulator values, mark it `ground_truth` in `FEATURE_PROVENANCE`.
