# src/hypothesis_testing.py
import pandas as pd
import numpy as np
from pathlib import Path

# stats & modeling
from scipy.stats import f_oneway, spearmanr, chi2_contingency, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import math

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/amazon_with_features.csv"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

def cohen_d(x, y):
    """Cohen's d for effect size between two samples"""
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1)*x.std(ddof=1)**2 + (ny - 1)*y.std(ddof=1)**2) / dof)
    return (x.mean() - y.mean()) / pooled_std

def eta_squared(groups):
    """Eta-squared for one-way ANOVA groups (list of arrays)"""
    all_vals = np.concatenate(groups)
    grand_mean = np.mean(all_vals)
    ss_between = sum([len(g) * (g.mean() - grand_mean)**2 for g in groups])
    ss_total = ((all_vals - grand_mean)**2).sum()
    return ss_between / ss_total if ss_total != 0 else 0

def cramers_v(contingency):
    chi2, p, dof, ex = chi2_contingency(contingency, correction=False)
    n = contingency.sum().sum()
    phi2 = chi2 / n
    r, k = contingency.shape
    # bias correction
    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
    rcorr = r - ((r-1)**2)/(n-1)
    kcorr = k - ((k-1)**2)/(n-1)
    return math.sqrt(phi2corr / min((kcorr-1), (rcorr-1))) if min((kcorr-1),(rcorr-1))>0 else 0

def write_summary(rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hypothesis_tests.csv", index=False)
    print(f"\nSaved hypothesis summary to: {OUT/'hypothesis_tests.csv'}")

def run_tests():
    print("🔵 Loading enhanced dataset...")
    df = pd.read_csv(DATA)
    rows = []

    # H1: Discounts → quantity
    if 'discount_percent' in df.columns and 'quantity' in df.columns:
        print("\nH1: Do higher discounts increase quantity sold?")
        # create buckets: 0-10,10-30,30-50,50+
        bins = [-1,10,30,50,1000]
        labels = ['0-10','10-30','30-50','50+']
        df['disc_bucket'] = pd.cut(df['discount_percent'].fillna(0), bins=bins, labels=labels)
        groups = [df[df['disc_bucket']==lab]['quantity'].dropna().values for lab in labels]
        # ANOVA
        fstat, pval = f_oneway(*groups)
        eta2 = eta_squared(groups)
        print(f"ANOVA F={fstat:.3f}, p={pval:.4f}, eta^2={eta2:.3f}")
        concl = "Reject H0 (discount affects quantity)" if pval<0.05 else "Fail to reject H0"
        rows.append({'hypothesis':'Discount affects quantity','test':'ANOVA','statistic':fstat,'p_value':pval,'effect_size_eta2':eta2,'conclusion':concl})

    # H2: Delivery days vs rating (Spearman)
    if 'delivery_days' in df.columns and 'review_rating' in df.columns:
        print("\nH2: Does longer delivery decrease ratings? (Spearman)")
        clean = df[['delivery_days','review_rating']].dropna()
        stat, pval = spearmanr(clean['delivery_days'], clean['review_rating'])
        print(f"Spearman rho={stat:.3f}, p={pval:.4f}")
        concl = "Negative correlation (longer delivery -> lower rating)" if stat<0 and pval<0.05 else "No significant negative correlation"
        rows.append({'hypothesis':'Delivery days vs rating','test':'Spearman','statistic':stat,'p_value':pval,'conclusion':concl})

    # H3: Age group 25-34 AOV
    if 'customer_age_group' in df.columns and 'final_price' in df.columns:
        print("\nH3: Do 25-34 age group have higher AOV? (ANOVA across age groups)")
        age_groups = df.dropna(subset=['customer_age_group','final_price']).groupby('customer_age_group')['final_price'].apply(lambda x: x.values)
        groups = [v for v in age_groups]
        # do ANOVA only if >=2 groups
        if len(groups) >= 2:
            fstat, pval = f_oneway(*groups)
            eta2 = eta_squared(groups)
            print(f"ANOVA F={fstat:.3f}, p={pval:.4f}, eta^2={eta2:.3f}")
            concl = "Reject H0 (AOV differs by age group)" if pval<0.05 else "Fail to reject H0"
            rows.append({'hypothesis':'AOV differs by age group','test':'ANOVA','statistic':fstat,'p_value':pval,'effect_size_eta2':eta2,'conclusion':concl})
        else:
            print("Not enough age groups to run ANOVA.")

    # H4: Region impacts return (Chi-square)
    if 'region' in df.columns and 'is_returned' in df.columns:
        print("\nH4: Does region affect return behaviour? (Chi-square)")
        contingency = pd.crosstab(df['region'], df['is_returned'])
        chi2, p, dof, ex = chi2_contingency(contingency)
        cram_v = cramers_v(contingency)
        print(f"Chi2={chi2:.3f}, p={p:.4f}, Cramer's V={cram_v:.3f}")
        concl = "Region associated with returns" if p<0.05 else "No association"
        rows.append({'hypothesis':'Region vs returns','test':'Chi-square','statistic':chi2,'p_value':p,'cramers_v':cram_v,'conclusion':concl})

    # H5: Mobile vs Desktop return rate (Chi-square)
    if 'device_type' in df.columns and 'is_returned' in df.columns:
        print("\nH5: Do mobile users return more than desktop? (Chi-square)")
        # Simplify device types to 'Mobile' vs 'Desktop' if contains variants
        df['device_simple'] = df['device_type'].fillna('Unknown').apply(lambda x: 'Mobile' if 'mobile' in str(x).lower() else ('Desktop' if 'desktop' in str(x).lower() or 'pc' in str(x).lower() else str(x)))
        contingency = pd.crosstab(df['device_simple'], df['is_returned'])
        chi2, p, dof, ex = chi2_contingency(contingency)
        cram_v = cramers_v(contingency)
        print(f"Chi2={chi2:.3f}, p={p:.4f}, Cramer's V={cram_v:.3f}")
        concl = "Device type associated with returns" if p<0.05 else "No association"
        rows.append({'hypothesis':'Device type vs returns','test':'Chi-square','statistic':chi2,'p_value':p,'cramers_v':cram_v,'conclusion':concl})

    # H6: Low ratings predictive of returns (Logistic regression)
    if 'review_rating' in df.columns and 'is_returned' in df.columns:
        print("\nH6: Are low ratings predictive of returns? (Logistic regression)")
        df_model = df[['review_rating','is_returned']].dropna()
        X = df_model[['review_rating']].values
        y = df_model['is_returned'].astype(int).values
        # train-test small
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        clf = LogisticRegression()
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, probs)
        coef = clf.coef_[0][0]
        odds_ratio = np.exp(coef)
        print(f"Logistic coef={coef:.3f}, odds_ratio={odds_ratio:.3f}, ROC AUC={auc:.3f}")
        concl = "Rating is predictive" if auc>0.6 else "Limited predictive power"
        rows.append({'hypothesis':'Low rating predicts return','test':'LogisticRegression','coef':coef,'odds_ratio':odds_ratio,'roc_auc':auc,'conclusion':concl})

    # Save summary
    write_summary(rows)
    print("\n✨ HYPOTHESIS TESTING COMPLETE!")

if __name__ == "__main__":
    run_tests()
