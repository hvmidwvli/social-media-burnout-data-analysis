import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

# --- PROJECT PATHS (robust) ---
# index.py is in .../SocialMediaBurnout_DataAnalysis_Python/src/index.py
BASE_DIR = Path(__file__).resolve().parents[1]         # .../SocialMediaBurnout_DataAnalysis_Python
OUTPUT_DIR = BASE_DIR / "outputs"                      # .../outputs
CSV_DIR = OUTPUT_DIR / "csv"
FIG_DIR = OUTPUT_DIR / "figures"

# Create folders if they don't exist
CSV_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# STEP 9.0: SETUP AND DATA LOADING
# ==============================================================================
# [MANUAL INPUT]: Verify your file name here.
DATA_DIR = BASE_DIR / "data"
file_name = 'cleaned_dataset_1.csv'
INPUT_PATH = DATA_DIR / file_name




try:
    df = pd.read_csv(INPUT_PATH)
    print(f"✅ File '{file_name}' loaded successfully.")
except FileNotFoundError:
    print(f"❌ Error: File '{file_name}' not found. Please upload it.")
    raise

# ==============================================================================
# STEP 9.5: CREATE COMPOSITE VARIABLES (SCALE AVERAGES) [DESCRIPTIVE ANALYSIS]
# ==============================================================================
# 1. Define Scale Items
# [MANUAL INPUT]: The code automatically selects columns based on text (e.g., 'ILMES').
# If you need to EXCLUDE items (e.g. use only 1-5), manually edit these lists.
lifestyle_items = [col for col in df.columns if 'ILMES' in col]
eating_items    = [col for col in df.columns if 'EAT' in col]
beauty_items    = [col for col in df.columns if 'SATAQ' in col]
burnout_items   = [col for col in df.columns if 'SMFS' in col]

print("\n--- Items Identified for Analysis ---")
print(f"Lifestyle Comparison ({len(lifestyle_items)} items): {lifestyle_items}")
print(f"Eating Concerns ({len(eating_items)} items): {eating_items}")
print(f"Beauty Internalization ({len(beauty_items)} items): {beauty_items}")
print(f"Overload Burnout ({len(burnout_items)} items): {burnout_items}")

# 2. Compute Mean Scores (Composite Variables)
df['LifestyleComparison']   = df[lifestyle_items].mean(axis=1)
df['EatingConcerns']        = df[eating_items].mean(axis=1)
df['BeautyInternalization'] = df[beauty_items].mean(axis=1)
df['OverloadBurnout']       = df[burnout_items].mean(axis=1)

# 3. Save Summary Stats and Updated Dataset
comp_stats = df[['LifestyleComparison', 'EatingConcerns', 'BeautyInternalization', 'OverloadBurnout']].describe().T.round(3)
comp_stats.to_csv(CSV_DIR / 'composite_variable_summary.csv', index=False)
df.to_csv(CSV_DIR / 'dataset_with_composites.csv', index=False)

print("\n✅ Composite variables created and summary saved to 'composite_variable_summary.csv'.")

# ==============================================================================
# PREPARATION FOR RELIABILITY ANALYSIS
# ==============================================================================
# [FIX]: This dictionary maps the display names to the item lists defined above.
# This is required for the loop in Step 9.4 to work.
constructs = {
    'Lifestyle Comparison (ILMES)': lifestyle_items,
    'Eating Concerns (EAT)': eating_items,
    'Beauty Internalization (SATAQ)': beauty_items,
    'Overload Burnout (SMFS)': burnout_items
}

# ==============================================================================
# STEP 9.4: RELIABILITY ANALYSIS (CRONBACH'S ALPHA)
# ==============================================================================

def calculate_cronbach_alpha(df_items):
    """
    Calculates Cronbach's Alpha and 'Alpha if Item Deleted'.
    """
    k = df_items.shape[1]
    if k < 2: return np.nan, pd.DataFrame()

    # Calculate Variances
    item_variances = df_items.var(axis=0, ddof=1)
    total_score_var = df_items.sum(axis=1).var(ddof=1)
    
    # Alpha Formula
    if total_score_var == 0: alpha = np.nan
    else: alpha = (k / (k - 1)) * (1 - (item_variances.sum() / total_score_var))
    
    # 'Alpha if Deleted' Calculation
    alpha_if_deleted = []
    for item in df_items.columns:
        temp_df = df_items.drop(columns=[item])
        k_temp = temp_df.shape[1]
        temp_total_var = temp_df.sum(axis=1).var(ddof=1)
        
        if temp_total_var == 0 or k_temp < 2: a_deleted = np.nan
        else:
            temp_item_vars = temp_df.var(axis=0, ddof=1).sum()
            a_deleted = (k_temp / (k_temp - 1)) * (1 - (temp_item_vars / temp_total_var))
        alpha_if_deleted.append(a_deleted)
        
    stats_table = pd.DataFrame({
        'Item Mean': df_items.mean(),
        'Item SD': df_items.std(),
        'Alpha if Deleted': alpha_if_deleted
    })
    
    return alpha, stats_table

print("\n" + "="*60)
print("STARTING RELIABILITY ANALYSIS")
print("="*60)

for name, items in constructs.items():
    print(f"\nAnalyzing: {name}")
    
    # Select data
    scale_data = df[items].dropna()
    
    # Calculate
    alpha_val, detail_table = calculate_cronbach_alpha(scale_data)
    
    # Interpretation
    if alpha_val >= 0.9:   interp = "Excellent reliability"
    elif alpha_val >= 0.8: interp = "Good reliability"
    elif alpha_val >= 0.7: interp = "Acceptable reliability"
    else:                  interp = "Questionable/Poor reliability"
        
    print(f"--> Cronbach's Alpha: {alpha_val:.3f} ({interp})")
    
    # Save Tables
    safe_name = name.split('(')[0].strip().replace(" ", "_").lower()
    csv_filename = CSV_DIR / f"reliability_{safe_name}.csv"


    
    detail_table = detail_table.round(3)
    with open(csv_filename, 'w', encoding='utf-8') as f:
        f.write(f"Construct,{name}\n")
        f.write(f"Overall Cronbach Alpha,{alpha_val:.3f}\n")
        f.write(f"Interpretation,{interp}\n\n")
        detail_table.to_csv(f)
        
    print(f"✅ Table saved: {csv_filename}")
    print("-" * 60)

print("\n✅ All reliability tables generated successfully.")

import seaborn as sns
import statsmodels.api as sm
import matplotlib.pyplot as plt

# ==============================================================================
# STEP 9.6: CORRELATION ANALYSIS
# ==============================================================================
print("\n" + "="*60)
print("STEP 9.6: CORRELATION ANALYSIS")
print("="*60)

# 1. Calculate Pearson Correlation Matrix
# We select only the composite variables we created earlier
corr_vars = ['LifestyleComparison', 'EatingConcerns', 'BeautyInternalization', 'OverloadBurnout']
corr_matrix = df[corr_vars].corr()

# 2. Save Matrix to CSV (for Excel)
corr_matrix.round(3).to_csv(CSV_DIR / 'correlation_matrix.csv', index=False)
print("✅ Correlation matrix saved to 'correlation_matrix.csv'.")
print("\n--- Pearson Correlation Matrix ---")
print(corr_matrix.round(3))

# 3. Generate Heatmap Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title('Pearson Correlation Matrix')
plt.tight_layout()
plt.savefig(FIG_DIR / 'correlation_heatmap.png', dpi=300)
print("✅ Correlation heatmap saved to 'correlation_heatmap.png'.")

# Interpretation Comment
print("\n[INTERPRETATION GUIDE]:")
print("- Check if IVs (Lifestyle, Eating, Beauty) correlate positively with OverloadBurnout.")
print("- Check if correlation between IVs is < 0.8 to rule out multicollinearity.")

# ======================================================================
# STEP 9.65: CREATE DEMOGRAPHIC & USAGE CONTROL VARIABLES
# ======================================================================

# --- Daily Social Media Use (Ordinal) ---
daily_map = {
    'Less than 1 hour': 1,
    '1-2 hours': 2,
    '2-3 hours': 3,
    '3-4 hours': 4,
    'More than 4 hours': 5
}
df['DailyUse_ord'] = df['DailyUse'].map(daily_map)

# --- Age Group (Ordinal) ---
age_map = {
    '18-24': 1,
    '25-31': 2,
    '32-38': 3,
    '39-45': 4,
    '46-52': 5,
    '53+': 6
}
df['Age_ord'] = df['AgeGroup'].map(age_map)

# --- Gender (Binary) ---
df['Gender_Male'] = (df['Gender'] == 'Male').astype(int)

# --- Student / Working Status ---
df['Status_Student'] = df['Status'].str.contains('student', case=False, na=False).astype(int)
df['Status_Working'] = df['Status'].str.contains('working', case=False, na=False).astype(int)

# --- Body Type (Overweight?) ---
df['BodyType_overweight'] = df['BodyType'].isin(['Slightly overweight','Overweight']).astype(int)

# --- Previous Diagnosis (Mental Health) ---
df['Diagnosis_bin'] = df['Diagnosis'].map({'No': 0, 'Yes': 1})

# --- Body Satisfaction (already numeric 1–5) ---
# used as-is: df['BodySatisfaction']

# --- Platform Count ---
df['NumPlatforms'] = df['Platform'].str.count(',') + 1

# --- Platform dummies ---
df['Has_Instagram'] = df['Platform'].str.contains('Instagram', na=False).astype(int)
df['Has_TikTok']    = df['Platform'].str.contains('TikTok', na=False).astype(int)

print("\n✅ Demographic and usage control variables created.")


# ==============================================================================
# STEP 9.7: REGRESSION ANALYSIS (HYPOTHESIS TESTING)
# ==============================================================================
print("\n" + "="*60)
print("STEP 9.7: REGRESSION ANALYSIS")
print("="*60)

# 1. Define Variables
# IVs (Predictors)
X = df[['LifestyleComparison', 'EatingConcerns', 'BeautyInternalization']]
# DV (Outcome)
y = df['OverloadBurnout']

# 2. Add Constant (Intercept)
# Statsmodels requires this manually (unlike sklearn)
X = sm.add_constant(X)

# 3. Fit OLS (Ordinary Least Squares) Model
model = sm.OLS(y, X).fit()

# 4. Print Full Academic Summary (ANOVA, R-squared, Coefs, P-values)
print(model.summary())

# 5. Extract Results into a Clean Table for CSV Export
results_df = pd.DataFrame({
    'Beta (Coef)': model.params,
    'Std Error': model.bse,
    't-value': model.tvalues,
    'p-value': model.pvalues,
    'Significant?': model.pvalues < 0.05
})
# Map True/False to Yes/No
results_df['Significant?'] = results_df['Significant?'].map({True: 'Yes', False: 'No'})

# Round for cleanliness
results_df = results_df.round(4)

# Save to CSV
results_df.to_csv(CSV_DIR / 'regression_coefficients.csv', index=False)

# Extract Model Fit Stats (R-squared, ANOVA F-stat)
model_stats = pd.Series({
    'R-squared': model.rsquared,
    'Adj. R-squared': model.rsquared_adj,
    'F-statistic': model.fvalue,
    'Prob (F-statistic)': model.f_pvalue,
    'No. Observations': model.nobs
})
model_stats.to_csv(CSV_DIR / 'regression_model_summary.csv', header=True)

print("\n--- Regression Coefficients Table ---")
print(results_df)

print("\n--- Model Fit Summary ---")
print(model_stats)

print("\n✅ Regression tables saved to 'regression_coefficients.csv' and 'regression_model_summary.csv'.")

# ==============================================================================
# STEP 9.7A: REGRESSION WITH DEMOGRAPHIC & USAGE CONTROLS
# ==============================================================================

print("\n" + "="*60)
print("STEP 9.7A: FULL MODEL (CONTROLS + IVs)")
print("="*60)

# Control variables
controls = [
    'DailyUse_ord', 'Age_ord', 'Gender_Male',
    'Status_Student', 'Status_Working',
    'BodySatisfaction', 'BodyType_overweight', 'Diagnosis_bin',
    'NumPlatforms', 'Has_Instagram', 'Has_TikTok'
]

# Psychological IVs
ivs = ['LifestyleComparison', 'EatingConcerns', 'BeautyInternalization']

# Build regression dataframe
reg_cols = ['OverloadBurnout'] + controls + ivs
reg_df = df[reg_cols].dropna()

y = reg_df['OverloadBurnout']

# ----------------------------------------------------------------------
# (b) CONTROLS-ONLY MODEL
# ----------------------------------------------------------------------
X_ctrl = sm.add_constant(reg_df[controls])
model_ctrl = sm.OLS(y, X_ctrl).fit()

# Save coefficients for controls-only model
ctrl_coef_tbl = pd.DataFrame({
    'Predictor': model_ctrl.params.index,
    'Coef': model_ctrl.params.values,
    'StdErr': model_ctrl.bse.values,
    't': model_ctrl.tvalues.values,
    'p': model_ctrl.pvalues.values,
    'Significant?': model_ctrl.pvalues < 0.05
}).round(4)

ctrl_coef_tbl['Significant?'] = ctrl_coef_tbl['Significant?'].map({True: 'Yes', False: 'No'})

ctrl_coef_tbl.to_csv(CSV_DIR / 'controls_model_coefficients.csv', index=False)

# Save model summary stats for controls-only model
ctrl_model_stats = pd.Series({
    'R-squared': model_ctrl.rsquared,
    'Adj. R-squared': model_ctrl.rsquared_adj,
    'F-statistic': model_ctrl.fvalue,
    'Prob (F-statistic)': model_ctrl.f_pvalue,
    'No. Observations': model_ctrl.nobs
})
ctrl_model_stats.to_csv(CSV_DIR / 'controls_model_summary.csv', header=True)

# ----------------------------------------------------------------------
# (c) FULL MODEL: CONTROLS + PSYCHOLOGICAL IVs
# ----------------------------------------------------------------------
X_full = sm.add_constant(reg_df[controls + ivs])
model_full = sm.OLS(y, X_full).fit()

# Save coefficients for full model
full_coef_tbl = pd.DataFrame({
    'Predictor': model_full.params.index,
    'Coef': model_full.params.values,
    'StdErr': model_full.bse.values,
    't': model_full.tvalues.values,
    'p': model_full.pvalues.values,
    'Significant?': model_full.pvalues < 0.05
}).round(4)

full_coef_tbl['Significant?'] = full_coef_tbl['Significant?'].map({True: 'Yes', False: 'No'})

full_coef_tbl.to_csv(CSV_DIR / 'full_model_coefficients.csv', index=False)

# Save model summary stats for full model
full_model_stats = pd.Series({
    'R-squared': model_full.rsquared,
    'Adj. R-squared': model_full.rsquared_adj,
    'F-statistic': model_full.fvalue,
    'Prob (F-statistic)': model_full.f_pvalue,
    'No. Observations': model_full.nobs
})
full_model_stats.to_csv(CSV_DIR / 'full_model_summary.csv', header=True)


# ----------------------------------------------------------------------
# (d) DELTA R2 SUMMARY (COMPARISON TABLE)
# ----------------------------------------------------------------------
delta_stats = pd.Series({
    'Controls_R2': model_ctrl.rsquared,
    'FullModel_R2': model_full.rsquared,
    'Adj_R2_full': model_full.rsquared_adj,
    'Delta_R2_IVs': model_full.rsquared - model_ctrl.rsquared,
    'F_full': model_full.fvalue,
    'p_full': model_full.f_pvalue
})
delta_stats.to_csv(CSV_DIR / 'FULLMODEL_R2_STATS.csv', header=True)

print("\n--- CONTROLS-ONLY MODEL SUMMARY ---")
print(ctrl_model_stats)

print("\n--- FULL MODEL SUMMARY ---")
print(full_model_stats)

print("\n--- DELTA R2 SUMMARY ---")
print(delta_stats)

print("\n✅ Saved:")
print("  - 'controls_model_coefficients.csv'")
print("  - 'controls_model_summary.csv'")
print("  - 'full_model_coefficients.csv'")
print("  - 'full_model_summary.csv'")
print("  - 'FULLMODEL_R2_STATS.csv'")

# ======================================================================
# STEP 9.5.2: GROUP DIFFERENCE TESTS (t-TEST AND ANOVA ANALYSES)
# ======================================================================

print("\n" + "="*60)
print("STEP 9.5.2: GROUP DIFFERENCE TESTS (t-TEST & ANOVA)")
print("="*60)

# Helper function: create descriptive table for a grouping variable
def group_descriptives(df_in, group_col, dv_col='OverloadBurnout'):
    """
    Returns a table with N, mean, and SD of dv_col for each level of group_col.
    """
    temp = df_in[[group_col, dv_col]].dropna()
    desc = temp.groupby(group_col)[dv_col].agg(['count', 'mean', 'std']).round(3)
    desc = desc.rename(columns={'count': 'N',
                                'mean': 'Mean_Burnout',
                                'std': 'SD_Burnout'})
    return desc

# ----------------------------------------------------------------------
# 9.5.2.1 t-TEST: GENDER DIFFERENCES IN BURNOUT
# ----------------------------------------------------------------------
print("\n[9.5.2.1] t-test: Gender differences in burnout")

gender_data = df[['Gender_Male', 'OverloadBurnout']].dropna()

# Descriptive statistics by gender
gender_desc = group_descriptives(gender_data, 'Gender_Male')
gender_desc.index = ['Female / Other (0)', 'Male (1)']  # relabel index for clarity
gender_desc.to_csv(CSV_DIR / 'ttest_gender_burnout_descriptives.csv')
print("✅ Saved: 'ttest_gender_burnout_descriptives.csv'")

# Independent-samples t-test (Welch)
male_scores   = gender_data.loc[gender_data['Gender_Male'] == 1, 'OverloadBurnout']
female_scores = gender_data.loc[gender_data['Gender_Male'] == 0, 'OverloadBurnout']

t_stat, p_val = stats.ttest_ind(male_scores, female_scores, equal_var=False, nan_policy='omit')

gender_test = pd.DataFrame({
    'Statistic': ['t', 'p-value'],
    'Value': [round(t_stat, 4), round(p_val, 4)]
})
gender_test.to_csv(CSV_DIR / 'ttest_gender_burnout_results.csv', index=False)
print("✅ Saved: 'ttest_gender_burnout_results.csv'")
print("   Gender t-test: t =", round(t_stat, 4), ", p =", round(p_val, 4))

# ----------------------------------------------------------------------
# 9.5.2.2 ANOVA: DAILY SOCIAL MEDIA USE GROUPS
# ----------------------------------------------------------------------
print("\n[9.5.2.2] ANOVA: Daily social media use (usage time groups)")

daily_data = df[['DailyUse_ord', 'OverloadBurnout']].dropna()

# Descriptives by usage group
daily_desc = group_descriptives(daily_data, 'DailyUse_ord')
daily_desc.to_csv(CSV_DIR / 'anova_dailyuse_burnout_descriptives.csv')
print("✅ Saved: 'anova_dailyuse_burnout_descriptives.csv'")

# Prepare groups for ANOVA
daily_groups = [grp['OverloadBurnout'].values
                for _, grp in daily_data.groupby('DailyUse_ord')]
F_daily, p_daily = stats.f_oneway(*daily_groups)

daily_test = pd.DataFrame({
    'Statistic': ['F', 'p-value'],
    'Value': [round(F_daily, 4), round(p_daily, 4)]
})
daily_test.to_csv(CSV_DIR / 'anova_dailyuse_burnout_results.csv', index=False)
print("✅ Saved: 'anova_dailyuse_burnout_results.csv'")
print("   Daily use ANOVA: F =", round(F_daily, 4), ", p =", round(p_daily, 4))

# ----------------------------------------------------------------------
# 9.5.2.3 ANOVA: AGE GROUPS
# ----------------------------------------------------------------------
print("\n[9.5.2.3] ANOVA: Age group differences in burnout")

age_data = df[['Age_ord', 'OverloadBurnout']].dropna()

age_desc = group_descriptives(age_data, 'Age_ord')
age_desc.to_csv(CSV_DIR / 'anova_age_burnout_descriptives.csv')
print("✅ Saved: 'anova_age_burnout_descriptives.csv'")

age_groups = [grp['OverloadBurnout'].values
              for _, grp in age_data.groupby('Age_ord')]
F_age, p_age = stats.f_oneway(*age_groups)

age_test = pd.DataFrame({
    'Statistic': ['F', 'p-value'],
    'Value': [round(F_age, 4), round(p_age, 4)]
})
age_test.to_csv(CSV_DIR / 'anova_age_burnout_results.csv', index=False)
print("✅ Saved: 'anova_age_burnout_results.csv'")
print("   Age ANOVA: F =", round(F_age, 4), ", p =", round(p_age, 4))

# ----------------------------------------------------------------------
# 9.5.2.4 ANOVA: NUMBER OF PLATFORMS USED
# ----------------------------------------------------------------------
print("\n[9.5.2.4] ANOVA: Number of platforms used")

platform_data = df[['NumPlatforms', 'OverloadBurnout']].dropna()

platform_desc = group_descriptives(platform_data, 'NumPlatforms')
platform_desc.to_csv(CSV_DIR / 'anova_numplatforms_burnout_descriptives.csv')
print("✅ Saved: 'anova_numplatforms_burnout_descriptives.csv'")

platform_groups = [grp['OverloadBurnout'].values
                   for _, grp in platform_data.groupby('NumPlatforms')]
F_plat, p_plat = stats.f_oneway(*platform_groups)

platform_test = pd.DataFrame({
    'Statistic': ['F', 'p-value'],
    'Value': [round(F_plat, 4), round(p_plat, 4)]
})
platform_test.to_csv(CSV_DIR / 'anova_numplatforms_burnout_results.csv', index=False)
print("✅ Saved: 'anova_numplatforms_burnout_results.csv'")
print("   Platforms ANOVA: F =", round(F_plat, 4), ", p =", round(p_plat, 4))

print("\n✅ Group difference tests (t-test & ANOVAs) completed.")

# ==============================================================================
# STEP 10.0: REGRESSION DIAGNOSTICS
# ==============================================================================

# (a) Residuals vs Fitted (linearity & homoscedasticity)
fitted = model.fittedvalues
residuals = model.resid

plt.figure(figsize=(7,5))
sns.scatterplot(x=fitted, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted')
plt.tight_layout()
plt.savefig(FIG_DIR / 'residuals_vs_fitted.png', dpi=300)
plt.close()

# (b) Normality of residuals (Q–Q plot)
sm.qqplot(residuals, line='45')
plt.title('Q–Q Plot of Residuals')
plt.tight_layout()
plt.savefig(FIG_DIR / 'qqplot_residuals.png', dpi=300)
plt.close()

# (c) Breusch–Pagan test (heteroskedasticity)
from statsmodels.stats.diagnostic import het_breuschpagan

bp_test = het_breuschpagan(residuals, model.model.exog)
bp_results = pd.Series(
    bp_test,
    index=['LM Stat', 'LM p-value', 'F Stat', 'F p-value']
)
bp_results.to_csv(CSV_DIR / 'breusch_pagan_test.csv')

# (d) VIF (multicollinearity)
from statsmodels.stats.outliers_influence import variance_inflation_factor

X_vif = X.drop(columns='const')
vif_df = pd.DataFrame({
    'Variable': X_vif.columns,
    'VIF': [variance_inflation_factor(X_vif.values, i)
            for i in range(X_vif.shape[1])]
}).round(3)

vif_df.to_csv(CSV_DIR / 'vif_table.csv', index=False)

# Robustness Check (Controls vs No Controls)
robustness = pd.DataFrame({
    'Model': ['IVs Only', 'Controls Only', 'Full Model'],
    'R_squared': [
        model.rsquared,
        model_ctrl.rsquared,
        model_full.rsquared
    ],
    'Adj_R_squared': [
        model.rsquared_adj,
        model_ctrl.rsquared_adj,
        model_full.rsquared_adj
    ]
}).round(3)

robustness.to_csv(CSV_DIR / 'model_comparison_robustness.csv', index=False)

# Visualization of LifestyleComparison and OverloadBurnout
plt.figure(figsize=(7,5))
sns.regplot(
    x='LifestyleComparison',
    y='OverloadBurnout',
    data=df,
    scatter_kws={'alpha':0.4}
)
plt.title('Lifestyle Comparison → Burnout')
plt.tight_layout()
plt.savefig(FIG_DIR / 'lifestyle_vs_burnout.png', dpi=300)
plt.close()



# ----
print(f"\n📁 Saving CSVs to: {CSV_DIR}")
print(f"🖼️ Saving figures to: {FIG_DIR}\n")
