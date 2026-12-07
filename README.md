# Paris Airbnb Data Analysis

## 📌 Project Overview

This project focuses on collecting, cleaning, processing, and analyzing Airbnb listing data in Paris, France.

The main objective is to explore the Paris short-term rental market through data analysis and visualization, identifying pricing patterns, listing distributions, customer preferences, and other relevant insights.

The project uses Python and data analysis libraries to transform raw Airbnb datasets into meaningful information that can support data-driven conclusions.

## 🎯 Project Objectives

- Explore the Airbnb market in Paris.
- Understand the distribution of Airbnb listings across Paris neighbourhoods.
- Analyze accommodation prices and their variations.
- Investigate relationships between prices, room types, availability, and other listing characteristics.
- Identify the most popular areas and accommodation types.
- Analyze customer reviews and their distribution over time.
- Create meaningful visualizations to communicate findings.
- Extract useful insights from the available datasets.

## 📂 Project Structure

```text
paris-airbnb-data-analysis/
│
├── data/
│   ├── raw/                    # Original datasets
│   ├── processed/              # Cleaned and transformed datasets
│   └── external/               # Additional external datasets
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_data_visualization.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_collection.py      # Data acquisition
│   ├── data_cleaning.py        # Data cleaning and preprocessing
│   ├── transformation.py       # Data transformation and feature engineering
│   ├── analysis.py             # Statistical analysis
│   └── visualization.py        # Data visualization functions
│
├── reports/
│   └── figures/                # Generated charts and figures
│
├── requirements.txt            # Project dependencies
├── .gitignore
└── README.md
```

## 📊 Dataset

The project uses publicly available Airbnb data from **Inside Airbnb**.

**Dataset source:** https://insideairbnb.com/get-the-data/

The datasets include:

| Dataset | Description |
|---|---|
| `listings.csv.gz` | Airbnb listings, prices, locations, room types, availability, and host information. |
| `reviews.csv.gz` | Guest reviews and review dates. |
| `neighbourhoods.csv` | Neighbourhood information for Paris. |

The original datasets are stored in `data/raw/`, while cleaned and transformed datasets are stored in `data/processed/`.

## 🛠️ Technologies & Libraries

- **Python** – Main programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computing.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **SciPy** – Scientific and statistical computing.
- **Jupyter Notebook** – Exploratory data analysis.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/anescodes/paris-airbnb-data-analysis.git
cd paris-airbnb-data-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Linux / macOS**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Project Workflow

The project follows a structured data science workflow:

### 1. Data Collection

- Obtain the original datasets from Inside Airbnb.
- Organize the downloaded files in `data/raw/`.
- Inspect the available datasets and their structures.

### 2. Data Exploration

- Examine dataset dimensions and columns.
- Identify data types.
- Investigate missing values.
- Explore statistical summaries and distributions.

### 3. Data Cleaning

- Handle missing values.
- Identify and remove duplicate records when appropriate.
- Detect inconsistent formats.
- Identify invalid or irrelevant records.
- Improve overall data quality.

### 4. Data Transformation

- Convert variables into appropriate data types.
- Extract useful information from dates.
- Create new analytical features.
- Aggregate data when necessary.
- Prepare datasets for statistical analysis and visualization.

### 5. Exploratory Data Analysis (EDA)

- Investigate pricing distributions.
- Analyze neighbourhood characteristics.
- Explore relationships between variables.
- Identify trends and patterns in the Airbnb market.

### 6. Data Visualization

- Create statistical charts and graphs.
- Compare Airbnb prices across neighbourhoods.
- Visualize listing distributions.
- Present important analytical findings.

### 7. Insights & Conclusions

- Interpret the results.
- Identify significant market patterns.
- Summarize the main findings.
- Draw conclusions based on the available data.

## 📈 Research Questions

The project aims to answer the following questions:

1. Which Paris neighbourhoods have the highest concentration of Airbnb listings?
2. What is the average Airbnb accommodation price in Paris?
3. Which neighbourhoods have the highest and lowest prices?
4. What types of accommodation are most common?
5. Is there a relationship between accommodation prices and availability?
6. How are customer reviews distributed across listings?
7. Are there seasonal patterns in customer reviews?
8. What interesting patterns can be identified in the Paris Airbnb market?

## 📌 Project Status

**In Progress** — Data collection, preprocessing, and exploratory analysis.

## 👨‍💻 Author

**Anes Touati & Tesnim Boussema**

Master's Student in Artificial Intelligence, Data and Agentic Systems  
Université Paris Dauphine – PSL

- GitHub: https://github.com/anescodes
- Portfolio: https://anestouati.tech

---

*This project is developed for academic and educational purposes as part of my data science learning journey.*