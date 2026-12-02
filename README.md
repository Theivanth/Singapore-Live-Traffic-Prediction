# Singapore Traffic Speed Forecasting

A function-oriented Pandas/PyTorch pipeline for forecasting road-sensor speeds
15, 30, 45, and 60 minutes ahead. It trains one multivariate model over selected
sensors and saves the best validation checkpoint to `models/best_model.pt`.
The separate Streamlit dashboard displays current LTA traffic speeds,
congestion, incidents, and camera snapshots.

## Dashboard

The live dashboard shows a network-average speed estimate, the most congested
roads, a map limited to roads in that list, current road incidents, and up to
five live camera images matched to monitored roads.

![Dashboard overview](assets/dashboard-overview.png)

![Live road camera snapshots](assets/dashboard-cameras.png)

Screenshots were captured on 2 December 2026. They are illustrative captures
of the live dashboard, not guarantees of current conditions. LTA traffic and
camera feeds update over time.

## Model and data pipeline

```text
Historical CSV files
        │
        ▼
Load, normalize columns, parse timestamps, validate non-negative speeds
        │
        ▼
Pivot to timestamp × sensor matrix; resample to 5-minute intervals
        │
        ▼
Chronological 70% train / 10% validation / 20% test split
        │
        ├── Fit per-sensor mean/std on training data only
        ├── Impute missing speeds with training means; standardize speeds
        └── Add four cyclical Singapore local-time features
        │
        ▼
Sliding windows: past 60 minutes → future +15, +30, +45, +60 minutes
        │
        ▼
2-layer GRU (256 hidden units) → LayerNorm → Linear(256) → GELU
        → Dropout(0.1) → Linear(horizons × sensors)
        │
        ▼
AdamW + MSE training; validation-based early stopping and best checkpoint
        │
        ▼
models/best_model.pt → forecast table (optionally CSV)
```

### Input data

Training accepts one CSV or a directory of CSV files. Long-format input needs a
timestamp, sensor/link identifier, and measured speed in km/h. Wide-format
input uses one timestamp column and one numeric column per sensor. Column names
are matched case-insensitively against common aliases.

```csv
timestamp,sensor_id,speed_kmh
2025-01-01 08:00:00,LINK_001,54.2
2025-01-01 08:05:00,LINK_001,51.7
2025-01-01 08:00:00,LINK_002,62.1
```

Naive timestamps are interpreted as Singapore local time and converted to UTC.
If a long-format dataset provides `MinimumSpeed` and `MaximumSpeed` but no
measured speed, their midpoint is used as an approximate target. Ordinal speed
bands without numeric bounds are not interpreted as km/h.

Historical training data must be supplied as local CSV files and obtained and
used under its own license. The live dashboard uses LTA DataMall APIs
separately; dashboard live feeds are not automatically used to train the
forecasting model.

### Processing and training

By default, speeds are resampled into five-minute bins. The data is split
chronologically into 70% training, 10% validation, and 20% test partitions.
Missing input readings are imputed using training-only per-sensor means, then
standardized using training-only means and standard deviations. Four cyclical
features encode Singapore local time of day and day of week.

The model receives the previous 60 minutes of network speeds and four time
features at each step (12 five-minute steps by default). A two-layer GRU with
256 hidden units encodes the sequence. A LayerNorm, Linear(256), GELU,
Dropout(0.1), and final linear projection predict all configured horizons for
all sensors in one forward pass. Training uses AdamW with mean-squared error,
gradient clipping, and early stopping based on validation loss. The best
validation checkpoint is restored, evaluated on the held-out test partition,
and written to `models/best_model.pt`.

The checkpoint includes model weights, sensor order, normalization
statistics, model configuration, and forecast horizons. At inference, sensors
missing from the recent input are filled from their training means; extra
sensors are ignored.

## Install

Python 3.10 or later is required. Install the project runtime dependencies
(forecasting and dashboard) with:

```powershell
python -m pip install -r requirements.txt
```

Alternatively, install only selected features from the package metadata:

```powershell
python -m pip install -e .
python -m pip install -e ".[dashboard]"
```

## Train the model

Use your project Python environment (select `m1` in VS Code when available),
then train from a downloaded CSV file or directory:

```powershell
python -m traffic_forecasting.train --data data\raw\traffic.csv
python -m traffic_forecasting.train --data data\raw --epochs 50 --batch-size 64
```

By default, the best checkpoint is saved to `models/best_model.pt`. Override
this with `--output`. See all options with:

```powershell
python -m traffic_forecasting.train --help
```

## Generate forecasts

Provide recent CSV data in the same schema used for training:

```powershell
python -m traffic_forecasting.predict --model models\best_model.pt --data data\recent
```

The command prints four forecast timestamps and each sensor's predicted speed
in km/h. Add `--output forecasts.csv` to save the results.

## Run the live dashboard

Set `LTA_ACCOUNT_KEY` in the ignored `.env` file using an API key from
[LTA DataMall](https://datamall.lta.gov.sg/), then run:

```powershell
streamlit run app.py
```

The dashboard polls the `v4/TrafficSpeedBands`, `TrafficIncidents`, and
`Traffic-Imagesv2` endpoints every five minutes and caches the result for five
minutes across connected viewers. Camera images are matched to nearby
monitored roads within 300 m. A failure in one feed does not hide data from
another feed; unavailable sections are labeled.

LTA reports speed ranges, not exact speeds. The network average is estimated
from band midpoints. A road link is classified as congested when the upper end
of its reported speed band is below 30 km/h. This is a dashboard threshold,
not an official LTA severity classification.

## LTA terms, attribution, and data use

The source code in this repository is licensed under MIT; that license does
not cover LTA datasets, camera images, or third-party datasets. This project is
intended to be used in accordance with applicable Singapore requirements and
LTA DataMall terms. LTA DataMall dataset use is governed by the Singapore Open
Data Licence, and API/SDK access is subject to LTA's API Terms of Service.
Those terms may change; users are responsible for reviewing and following the
current terms, access quotas, attribution requirements, and restrictions.

The dashboard attributes its live traffic source to LTA DataMall and links the
Singapore Open Data Licence. The data is provided by LTA and does not imply
LTA endorsement of this project. Do not publish the DataMall AccountKey.
Any third-party historical training data remains subject to its own terms.

## Citations and sources

Sources below were accessed on 2 December 2026. Verify current data and license
terms before reuse.

1. Land Transport Authority, [DataMall](https://datamall.lta.gov.sg/content/datamall/en.html)
   and [dynamic-data catalogue](https://datamall.lta.gov.sg/content/datamall/en/dynamic-data.html).
2. Land Transport Authority, [Singapore Open Data Licence v1.0](https://datamall.lta.gov.sg/content/datamall/en/SingaporeOpenDataLicence.html).
3. Land Transport Authority, [API Terms of Service](https://datamall.lta.gov.sg/content/datamall/en/api-terms-of-service.html).
4. LTA, [OneMotoring traffic updates and road closures](https://onemotoring.lta.gov.sg/content/onemotoring/home/driving/traffic_information/traffic_updates_and_road_closures.html).
5. PyTorch, [`torch.nn.GRU`](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html) documentation.
6. pandas, [documentation](https://pandas.pydata.org/docs/).
7. Cho, K. et al. (2014), [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078), which introduced the gated recurrent unit (GRU) architecture used by the forecaster.

## License

The project code is provided under the [MIT License](LICENSE). Third-party
data, images, libraries, and APIs remain subject to their own licenses and
terms.

## Tests

```powershell
python -m unittest discover -s tests -v
```
