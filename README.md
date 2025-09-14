# Media Mix Modeling (MMM) with Mediation Analysis

## 📋 Project Overview

This project implements a comprehensive Media Mix Modeling solution with explicit treatment of Google spend as a mediator between social media channels and revenue. The analysis follows causal inference principles and provides actionable insights for marketing budget optimization.

## 🎯 Objective

Build and document a machine learning model that explains Revenue as a function of marketing variables, treating Google spend as a mediator between social channels (Facebook, TikTok, Instagram, Snapchat) and revenue.

## 📊 Dataset

- **Time Period**: September 2023 - September 2025 (104 weeks)
- **Granularity**: Weekly data
- **Variables**: 
  - Media Channels: Facebook, Google, TikTok, Instagram, Snapchat spend
  - Direct Response: Email sends, SMS sends
  - Control Variables: Average price, promotions, social followers
  - Target: Revenue

## 🔬 Methodology

### 1. Causal Framework
```
Social Channels → Google Spend → Revenue
     ↓              (Mediator)      ↑
     └─────── Direct Effects ───────┘
```

**Key Assumptions**:
- Google spend mediates relationship between social channels and revenue
- Social channels can stimulate search intent → Google spend → revenue
- Social channels may also have direct effects on revenue

### 2. Data Preparation

#### Feature Engineering:
- **Adstock Transformation**: Captures carryover effects with channel-specific decay rates
  - Facebook: 0.6, Google: 0.3, TikTok: 0.7, Instagram: 0.6, Snapchat: 0.5
- **Saturation Curves**: Models diminishing returns using exponential decay
- **Seasonality Features**: Cyclical encoding of monthly and weekly patterns
- **Lagged Features**: 1, 2, and 4-week lags for key variables
- **Trend**: Linear time trend to capture growth patterns

#### Zero-Spend Handling:
- **Google**: 56.7% zero-spend weeks
- **TikTok**: 65.4% zero-spend weeks  
- **Instagram**: 60.6% zero-spend weeks
- **Snapchat**: 60.6% zero-spend weeks
- **Facebook**: Always active (0% zero-spend)

### 3. Time Series Cross-Validation

**Split Strategy**:
- Training: 70% (70 weeks)
- Validation: 15% (15 weeks)
- Test: 15% (15 weeks)

**CV Method**: TimeSeriesSplit with 5 folds, expanding window to prevent data leakage

### 4. Two-Stage Modeling Approach

#### Stage 1: Social Channels → Google Spend
- **Model**: Ridge Regression (α=1.0)
- **Features**: Social channel adstock + control variables
- **Performance**: R² = 0.139 (train), -0.086 (validation)

#### Stage 2: Google Spend + Direct Effects → Revenue  
- **Models Tested**: Ridge, Lasso, ElasticNet, RandomForest, XGBoost
- **Best Model**: Ridge (α=10.0)
- **Performance**: R² = -0.126 (validation), MAPE = 8274%

## 📈 Key Findings

### ⚠️ Critical Issues Identified

1. **Weak Mediation Relationship**:
   - Stage 1 R² = 0.139 indicates social channels poorly predict Google spend
   - Correlation between social channels and Google spend < 0.1

2. **Poor Model Performance**:
   - All models show negative validation R²
   - Extremely high MAPE values (>1000%)
   - Model performs worse than baseline (predicting mean)

3. **Data Challenges**:
   - **High revenue variance**: $1 to $398K (std = $93K, mean = $49K)
   - **17 extreme outliers** (using IQR method)
   - **Bimodal distribution**: Most revenues <$50K with few very high spikes
   - **Non-normal residuals**: Shapiro-Wilk p < 0.001

### 🔍 Diagnostic Results

**Residual Analysis**:
- ❌ Non-normal residuals
- ⚠️ Autocorrelation detected (DW = 0.926)
- ⚠️ Heteroscedasticity present
- 📊 Clear patterns in residual plots indicating model inadequacy

**Feature Importance** (Stage 1):
1. Trend: +720 (strongest predictor)
2. Social Followers: -583 (negative relationship)
3. Instagram Spend: +405 (strongest social channel)
4. TikTok Spend: +196

## 💡 Business Insights

### Current Model Limitations
1. **Revenue prediction unreliable** for operational use
2. **Mediation assumption questionable** - weak social → Google relationship
3. **Extreme outliers dominate** model training
4. **High revenue volatility** makes attribution challenging

### Recommended Next Steps

#### 🔧 Data Quality Improvements
1. **Outlier Treatment**: 
   - Investigate extreme revenue spikes (Q4/Q1 effects)
   - Consider robust regression techniques
   - Apply revenue caps or log transformations

2. **Feature Engineering**:
   - Experiment with different adstock decay rates
   - Include interaction terms (price × promotions)
   - Add external factors (seasonality, holidays, competitor activity)

3. **Target Variable**:
   - Consider modeling revenue growth rates instead of absolute values
   - Segment analysis by revenue quintiles
   - Multi-target approach (brand vs. performance metrics)

#### 📊 Alternative Modeling Approaches
1. **Bayesian Methods**: Better uncertainty quantification
2. **Ensemble Methods**: Combine multiple weak learners
3. **Time Series Models**: ARIMA, VAR for temporal dependencies
4. **Robust Regression**: Less sensitive to outliers

#### 🎯 Causal Inference Refinements
1. **Direct Measurement**: Track search intent/impressions directly
2. **Instrumental Variables**: Use external shocks for identification
3. **Difference-in-Differences**: Exploit channel on/off periods
4. **Propensity Score Matching**: Control for selection bias

## 🚨 Risk Assessment

### High Risks
- **Model unreliable** for budget allocation decisions
- **Mediation assumption unvalidated** - may lead to incorrect insights
- **Extreme sensitivity** to outliers and data quality

### Medium Risks  
- **Seasonality effects** not fully captured
- **Channel saturation** effects difficult to identify
- **External factors** (competitors, market conditions) not included

## 🔄 Reproducibility

### Environment Setup
```bash
pip install pandas numpy scikit-learn xgboost statsmodels matplotlib seaborn
```

### Running the Analysis
1. Open `MMM_Analysis_with_Mediation.ipynb`
2. Run all cells sequentially
3. Results will be saved to output files

### Key Files
- `MMM_Analysis_with_Mediation.ipynb`: Main analysis notebook
- `Assessment 2 - MMM Weekly22.csv`: Input data
- `README.md`: This documentation

## 📚 References

- **Media Mix Modeling**: Adstock and saturation curves methodology
- **Causal Inference**: Pearl's Causal Hierarchy and DAG methodology  
- **Time Series Cross-Validation**: Preventing data leakage in temporal data
- **Marketing Attribution**: Multi-touch attribution models

---

**Note**: This analysis reveals significant challenges with the current dataset and modeling approach. The extremely high revenue variance and weak feature relationships suggest the need for alternative modeling strategies or additional data sources for reliable media mix modeling.