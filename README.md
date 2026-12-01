# Sri Lanka Tourism Arrival Prediction and Analysis

A data science project that analyzes historical monthly tourist arrivals to Sri Lanka and evaluates forecasting models to predict arrivals from major international origin markets.

## Research Question

How accurately can monthly tourist arrivals to Sri Lanka from different countries be predicted using historical tourism patterns and seasonal factors, and how does prediction performance vary across countries of origin?

## Project Objectives

- Collect and analyze historical monthly tourist arrival data published by the Sri Lanka Tourism Development Authority (SLTDA).
- Identify tourism trends and seasonal patterns.
- Develop baseline and advanced time-series forecasting models.
- Evaluate and compare forecasting performance across major tourist origin markets.
- Analyze prediction errors and differences in model performance between countries.
- Explore the potential for presenting forecasting results through a dashboard or application.

## Dataset

The project uses publicly available monthly tourist arrival statistics published by the **Sri Lanka Tourism Development Authority (SLTDA)**.

### Source Data

- **Source:** Sri Lanka Tourism Development Authority (SLTDA)
- **Period:** January 2018 â€“ October 2026
- **Format:** Microsoft Excel workbooks
- **Original files:** 9 annual workbooks stored in `data/raw/`
- **Processed data:** CSV files stored in `data/processed/`

### Data Preparation

The data preparation process includes:

1. Inspecting the original Excel workbooks and identifying their different table structures.
2. Cleaning inconsistent country names, repeated headers, total rows, and duplicate records.
3. Handling missing arrival values without incorrectly replacing them with zero.
4. Standardizing country names using a curated country-name mapping.
5. Aggregating tourist arrivals by standardized country and month.
6. Validating the processed data against the original annual arrival totals.

### Processed Dataset Summary

| Description | Result |
|---|---:|
| Original country-name variations | 343 |
| Standardized geographic origin labels | 206 |
| Country-month records after aggregation | 20,254 |
| Missing arrival values | 22 |
| Duplicate country-month records | 0 |
| Negative arrival values | 0 |

**Note:** The 2026 dataset covers January to October only. The 206 standardized labels represent geographic origin categories and should not all be interpreted as sovereign countries.

## Exploratory Data Analysis

Exploratory data analysis (EDA) was conducted to understand historical tourism trends, seasonal variations, and differences between major tourist origin markets.

The analysis includes:

- Monthly and yearly tourist arrival trends.
- Comparison of pre-COVID, COVID-19, and recovery periods.
- Monthly seasonal patterns.
- Country-level arrival trends for the top 10 origin markets.
- Comparison of tourism recovery patterns across countries.
- Investigation of missing values and zero-arrival months.

### Key Findings

- India was the largest source market during the analyzed period, followed by the United Kingdom and Russian Federation.
- The top 10 origin markets accounted for approximately 68.25% of total recorded arrivals.
- April 2020 recorded zero tourist arrivals during the COVID-19 disruption.
- 2025 recorded the highest complete-year total, with 2,362,521 tourist arrivals.
- Recovery patterns and seasonal variations differed across origin markets.

EDA visualizations are available in `reports/figures/`.

## Forecasting Methodology

Forecasting experiments were conducted using the 10 major tourist origin markets identified from historical arrival totals.

### Forecasting Period

A chronological data split was used to preserve the time-series structure.

| Dataset | Period | Observations per country |
|---|---|---:|
| Training | January 2018 â€“ October 2025 | 94 |
| Testing | November 2025 â€“ October 2026 | 12 |

The final test period was kept separate from model training and validation.

### Forecasting Models

Four forecasting approaches were implemented and evaluated:

1. **NaÃ¯ve Forecasting:** Uses the most recent observed arrival value as the forecast.
2. **Seasonal NaÃ¯ve Forecasting:** Uses the corresponding month from the previous year.
3. **SARIMA:** Seasonal Autoregressive Integrated Moving Average models for time-series forecasting.
4. **Random Forest Regression:** Uses historical lag values, rolling averages, and calendar features to predict tourist arrivals recursively.

### Model Evaluation

Forecasting performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Symmetric Mean Absolute Percentage Error (sMAPE)

Models were compared using the same 12-month test period and the same 10 origin markets. Country-level and overall macro-average performance were examined.

### Validation Strategy

Chronological validation was used to compare model configurations before final testing. Random Forest hyperparameters and SARIMA configurations were selected using historical training and validation data.

## Forecasting Results

The four forecasting models were evaluated on the same test period: November 2025 to October 2026, covering 10 major tourist origin markets.

### Overall Model Performance

The following results represent macro-average metrics across the 10 origin markets.

| Model | MAE | RMSE | MAPE | sMAPE |
|---|---:|---:|---:|---:|
| Seasonal NaÃ¯ve | **2,418.15** | 3,081.53 | **21.07%** | **18.90%** |
| SARIMA | 2,692.39 | **3,080.93** | 35.71% | 24.76% |
| Random Forest | 2,897.24 | 3,522.67 | 34.76% | 25.01% |
| NaÃ¯ve | 3,809.90 | 4,742.50 | 49.58% | 37.10% |

### Best Model by Origin Market

The following table identifies the model with the lowest MAE for each market on the final test period.

| Origin Market | Best-performing Model |
|---|---|
| Australia | SARIMA |
| Canada | Random Forest |
| China | Random Forest |
| France | Seasonal NaÃ¯ve |
| Germany | Seasonal NaÃ¯ve |
| India | NaÃ¯ve |
| Maldives | Seasonal NaÃ¯ve |
| Russian Federation | Seasonal NaÃ¯ve |
| United Kingdom | Seasonal NaÃ¯ve |
| United States | Random Forest |

### Key Observations

- Seasonal NaÃ¯ve achieved the lowest overall MAE, MAPE, and sMAPE.
- SARIMA achieved the lowest overall RMSE, although its result was very close to Seasonal NaÃ¯ve.
- Seasonal NaÃ¯ve achieved the lowest MAE in five of the ten origin markets.
- Random Forest achieved the lowest MAE in three markets.
- SARIMA and NaÃ¯ve each achieved the lowest MAE in one market.

These results demonstrate that forecasting performance varies across origin markets. No single model achieved the lowest MAE for every market.

## Forecasting Error Analysis

Forecasting errors were analyzed to understand how each model performed beyond the overall accuracy metrics.

The analysis includes:

- Country-level MAE and RMSE.
- Monthly forecasting error patterns.
- Overprediction and underprediction analysis.
- Mean forecasting bias.
- Identification of the largest absolute and percentage errors.

### Key Findings

- Random Forest had the smallest overall mean bias (-42.78 arrivals), but this did not make it the most accurate model.
- Seasonal NaÃ¯ve had the lowest overall MAE.
- SARIMA showed an overall positive bias, indicating a tendency to overpredict across the test observations.
- Random Forest and Seasonal NaÃ¯ve consistently underpredicted arrivals from India during the test period.
- All three non-NaÃ¯ve models examined overpredicted Russian arrivals across the 12 test months.
- Percentage errors were particularly high for Russia when actual monthly arrivals were relatively small.

### Error Analysis Visualizations

The following visualizations are available in `reports/figures/`:

- `four_model_country_mae.png`
- `four_model_monthly_mae.png`
- `four_model_forecasting_bias.png`

**Note:** MAPE can become disproportionately large when actual arrival values are small. Therefore, it should be interpreted alongside MAE, RMSE, and sMAPE.

## Project Structure

```text
Sri_Lanka_Tourism_Data/
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/                 # Original SLTDA Excel workbooks
â”‚   â””â”€â”€ processed/           # Cleaned datasets and forecasting outputs
â”‚
â”œâ”€â”€ docs/                    # Dataset inspection documentation
â”‚
â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ figures/             # EDA and forecasting visualizations
â”‚   â””â”€â”€ tables/              # Reserved for report tables
â”‚
â”œâ”€â”€ scripts/
â”‚   â”œâ”€â”€ data_preparation/    # Data cleaning and standardization
â”‚   â”œâ”€â”€ exploratory_analysis/# Exploratory data analysis
â”‚   â”œâ”€â”€ forecasting/         # Forecasting model development
â”‚   â””â”€â”€ evaluation/          # Model comparison and error analysis
â”‚
â”œâ”€â”€ .gitignore
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt
```

## Installation and Usage

### Requirements

- Python 3.13 or compatible version
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Sri_Lanka_Tourism_Data.git
cd Sri_Lanka_Tourism_Data
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Project Scripts

Run scripts from the project root directory to ensure relative data and output paths work correctly.

For example:

```powershell
python .\scripts\data_preparation\clean_tourism_data.py
```

Other scripts are organized into the following directories:

- `scripts/data_preparation/`
- `scripts/exploratory_analysis/`
- `scripts/forecasting/`
- `scripts/evaluation/`

**Important:** Run scripts in their required workflow order because some scripts depend on datasets generated by earlier scripts.

## Limitations

The project has several limitations that should be considered when interpreting the results.

- **Limited forecasting markets:** Forecasting experiments focus on the 10 major origin markets rather than all 206 standardized geographic origin labels.
- **Short test period:** Final model evaluation covers only 12 months.
- **COVID-19 disruption:** The pandemic introduced unusual patterns into historical tourism data.
- **SARIMA configuration search:** Only two candidate SARIMA configurations were compared for each origin market.
- **Recursive forecasting:** Random Forest forecasts use previous predictions as inputs, which can accumulate forecasting errors over time.
- **Percentage error sensitivity:** MAPE can be misleading when actual monthly arrivals are relatively small.
- **Country aggregation:** Some geographic origin labels, such as the European Union aggregate, require careful interpretation because of possible overlap with individual country records.
- **Model selection:** The best-performing model for each country in the final test comparison was identified retrospectively using test MAE. Such results should not be treated as a pre-test model-selection strategy.

The findings describe historical patterns and forecasting performance. They do not establish causal relationships between tourism arrivals and external events.

## Author

**Chamara Wanasinghe**

BSc (Hons) in Information Technology
University of Vavuniya, Sri Lanka

### Project Links

- **GitHub:** [WanaBro227](https://github.com/WanaBro227)
- **Portfolio:** [Chamara Wanasinghe](https://wanabro227.github.io/Portfolio/)

## Acknowledgements

The original tourism arrival statistics used in this project are published by the Sri Lanka Tourism Development Authority (SLTDA).

## License

A license has not yet been selected for this repository. Please contact the author before reusing or redistributing project materials.
