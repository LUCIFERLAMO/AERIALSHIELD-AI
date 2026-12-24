# Contributing to AerialShield AI

Contributions are welcome! AerialShield AI is licensed under the [MIT License](LICENSE).

## Getting Started

1. Fork the repository and clone your fork.
2. Set up the local environment (Python 3.12 or newer):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Create a feature branch (`git checkout -b feat/your-feature`).
4. Make your changes and add/update tests under `tests/`.
5. Run the test suite before submitting a pull request:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/
   ```
6. Open a Pull Request describing your changes and test results.
