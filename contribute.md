# Contributing

Thank you for helping improve the Singapore Live Traffic Prediction project.
Contributions to forecasting, the Streamlit dashboard, tests, and documentation
are welcome.

## Before you start

- Check existing issues and pull requests before opening a new one.
- For a significant feature or behavior change, open an issue to discuss the
  proposed approach first.
- Keep changes focused and avoid unrelated formatting or cleanup.
- Do not commit API keys, live datasets, model checkpoints, or local virtual
  environments. The repository ignores `.env`, `.venv`, `data/raw`, and
  `models/*.pt`.

## Development setup

Python 3.10 or later is required.

```powershell
git clone https://github.com/Theivanth/Singapore-Live-Traffic-Prediction.git
cd Singapore-Live-Traffic-Prediction

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[test,dashboard]"
```

The last command installs the package and both optional test and dashboard
dependencies. Alternatively, install the full runtime dependencies with:

```powershell
python -m pip install -r requirements.txt
```

For dashboard development, copy or create an ignored `.env` file in the
repository root:

```text
LTA_ACCOUNT_KEY=your-key
```

Never publish the account key in source, screenshots, logs, or pull requests.

## Create a change

1. Fork the repository and clone your fork.
2. Create a descriptive branch from the latest default branch:

   ```powershell
   git switch -c feature/short-description
   ```

3. Make focused changes and add or update tests for changed behavior.
4. Run the relevant test suite or the complete suite locally.
5. Review the diff before committing.

Keep code compatible with Python 3.10 and follow the existing function-oriented
style and naming conventions. Preserve chronological data splits, training-only
normalization statistics, and UTC/Singapore time handling unless a change
specifically addresses those behaviors.

## Testing

Run all tests with:

```powershell
python -m unittest discover -s tests -v
```

For an individual test module:

```powershell
python -m unittest tests.test_forecasting -v
```

For dashboard changes, also start the application and verify the relevant view:

```powershell
streamlit run app.py
```

Add focused tests for bugs and new behavior. Tests should not depend on an
account key or make live network requests.

## Pull requests

When opening a pull request:

- Explain the problem and summarize the solution.
- Reference the issue it addresses, if applicable.
- Describe how it was tested.
- Include screenshots for dashboard or user-interface changes.
- Call out compatibility changes, configuration changes, or migration steps.
- Confirm that no API key or sensitive data is included.

Keep commit messages short and descriptive. Each pull request should ideally
contain one logical change.

## Data and third-party terms

Historical traffic data must be obtained and used under its own license.
The live dashboard uses LTA DataMall and is subject to current Singapore Open
Data Licence and LTA API Terms of Service. Do not upload LTA data or camera
images to the repository unless their terms permit redistribution and proper
attribution is included.

Do not weaken existing feed-failure handling or present estimated or
speed-band midpoint values as exact measured speeds.

## Documentation

Update [README.md](README.md) when setup steps, commands, configuration,
public behavior, or data-processing assumptions change. Documentation should
remain accurate for Windows PowerShell users.

## License

By contributing, you agree that your contribution may be distributed under the
repository's [MIT License](LICENSE).
