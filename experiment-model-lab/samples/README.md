# Sample files

These files are included so a first run does not require an upload.

## housing_prices.csv

Regression table. Predict `price` from property attributes.

| Column | Meaning |
| --- | --- |
| size_sqft | Floor area |
| rooms | Room count |
| age_years | Building age |
| distance_km | Distance to the city centre |
| local_income | Neighbourhood income index |
| price | Target sale price |

## customer_response.csv

Classification table. Predict `responded` (`yes` / `no`) from customer attributes.

| Column | Meaning |
| --- | --- |
| age | Customer age |
| income | Annual income |
| visits | Visits in the last quarter |
| plan | `basic`, `plus`, or `premium` |
| region | `north`, `south`, `east`, or `west` |
| responded | Target label |

## sequence_windows.npz

Labeled windows for RNN, LSTM, and GRU.

| Array | Shape / meaning |
| --- | --- |
| `X` | `(n_windows, seq_len, n_channels)` numeric traces |
| `y` | integer class id for each window |
| `class_names` | `class_a` … `class_d` |
| `channel_names` | `channel_1` … `channel_4` |

A matching long CSV is also included as `sequence_windows.csv` with columns `window_id`, `time`, channel columns, and `label`.
