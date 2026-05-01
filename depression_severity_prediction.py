"""
================================================================
Depression Severity Prediction Using Machine Learning
BSc Data Science - 2nd Year Project
================================================================
Dataset: Simulated PHQ-9 (Patient Health Questionnaire) data
         with lifestyle and demographic features
Target : 4-class — Minimal, Mild, Moderate, Severe
Models : Logistic Regression, Gradient Boosting, SVM, Decision Tree
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

np.random.seed(7)
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']

# ---------------------------------------------------------------
# 1. DATASET GENERATION (PHQ-9 inspired)
# ---------------------------------------------------------------
def generate_dataset(n=1000):
    d = {}
    # PHQ-9 items (0=Not at all, 1=Several days, 2=More than half, 3=Nearly every day)
    phq_items = [
        'little_interest',      # Q1: Little interest or pleasure
        'feeling_down',         # Q2: Feeling down/hopeless
        'sleep_problems',       # Q3: Sleep problems
        'low_energy',           # Q4: Low energy/fatigue
        'appetite_change',      # Q5: Appetite change
        'feeling_bad',          # Q6: Feeling bad about yourself
        'concentration_issues', # Q7: Trouble concentrating
        'psychomotor_change',   # Q8: Moving/speaking slowly or restlessly
        'self_harm_thoughts',   # Q9: Thoughts of self-harm
    ]
    for item in phq_items:
        d[item] = np.random.randint(0, 4, n)

    # Lifestyle & contextual
    d['age']               = np.random.randint(18, 65, n)
    d['gender']            = np.random.choice(['Male','Female','Other'], n, p=[0.47,0.49,0.04])
    d['employment_status'] = np.random.choice(['Employed','Unemployed','Student','Retired'], n, p=[0.50,0.15,0.25,0.10])
    d['sleep_hours']       = np.round(np.random.normal(6.2, 1.6, n).clip(2, 10), 1)
    d['social_isolation']  = np.random.randint(1, 6, n)   # 1=very social, 5=very isolated
    d['past_trauma']       = np.random.choice([0, 1], n, p=[0.65, 0.35])
    d['family_history']    = np.random.choice([0, 1], n, p=[0.70, 0.30])
    d['exercise_days']     = np.random.randint(0, 7, n)
    d['alcohol_use']       = np.random.randint(0, 5, n)  # units/week category

    df = pd.DataFrame(d)

    phq_total = df[phq_items].sum(axis=1)
    composite = (phq_total * 0.7 +
                 df['social_isolation'] * 0.8 +
                 df['past_trauma'] * 2.5 +
                 df['family_history'] * 1.5 +
                 (7 - df['sleep_hours']) * 0.4 +
                 (7 - df['exercise_days']) * 0.3 +
                 df['alcohol_use'] * 0.4)
    composite += np.random.normal(0, 2, n)

    def label(s):
        if s < 12:   return 'Minimal'
        elif s < 18: return 'Mild'
        elif s < 25: return 'Moderate'
        else:        return 'Severe'

    df['depression_level'] = composite.apply(label)
    return df

# ---------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------
def explore_and_visualise(df):
    print("\n" + "="*60)
    print("       DATASET OVERVIEW")
    print("="*60)
    print(f"Shape: {df.shape}")
    print("\nClass distribution:\n", df['depression_level'].value_counts())
    print("\nDescriptive stats:\n", df.describe().round(2))

    order = ['Minimal', 'Mild', 'Moderate', 'Severe']
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Depression Severity Prediction – EDA', fontsize=14, fontweight='bold')

    # Class dist
    counts = df['depression_level'].value_counts()[order]
    axes[0,0].bar(order, counts.values, color=COLORS, edgecolor='white')
    axes[0,0].set_title('Class Distribution', fontweight='bold')
    for i, v in enumerate(counts.values):
        axes[0,0].text(i, v+4, str(v), ha='center', fontweight='bold')

    # PHQ total by class
    df['phq_total'] = df[['little_interest','feeling_down','sleep_problems','low_energy',
                           'appetite_change','feeling_bad','concentration_issues',
                           'psychomotor_change','self_harm_thoughts']].sum(axis=1)
    df_o = df.copy()
    df_o['depression_level'] = pd.Categorical(df_o['depression_level'], order)
    sns.boxplot(data=df_o, x='depression_level', y='phq_total', ax=axes[0,1],
                palette=dict(zip(order, COLORS)))
    axes[0,1].set_title('PHQ-9 Total Score by Class', fontweight='bold')

    # Sleep distribution
    sns.histplot(data=df, x='sleep_hours', hue='depression_level',
                 hue_order=order, palette=dict(zip(order, COLORS)),
                 kde=True, ax=axes[0,2], bins=14, alpha=0.55)
    axes[0,2].set_title('Sleep Hours Distribution', fontweight='bold')

    # Correlation heatmap (numeric)
    num_cols = df.select_dtypes(include=np.number).columns
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', cmap='RdYlGn_r',
                ax=axes[1,0], annot_kws={'size': 6}, linewidths=0.4)
    axes[1,0].set_title('Feature Correlation Matrix', fontweight='bold')

    # Social isolation vs severity
    iso_means = df.groupby('depression_level')['social_isolation'].mean()[order]
    axes[1,1].bar(order, iso_means.values, color=COLORS, edgecolor='white')
    axes[1,1].set_title('Avg Social Isolation by Class', fontweight='bold')
    axes[1,1].set_ylabel('Mean Isolation Score (1–5)')

    # Gender proportion
    gender_df = df.groupby(['depression_level','gender']).size().unstack().fillna(0)
    gender_df = gender_df.loc[order]
    gender_df.plot(kind='bar', ax=axes[1,2], colormap='Set2', edgecolor='white')
    axes[1,2].set_title('Gender Distribution by Class', fontweight='bold')
    axes[1,2].set_xticklabels(order, rotation=15)
    axes[1,2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('/home/claude/depression_eda.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved] depression_eda.png")

# ---------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------
def preprocess(df):
    df2 = df.copy()
    le = LabelEncoder()
    df2['gender_enc'] = le.fit_transform(df2['gender'])
    emp_map = {'Employed':0,'Student':1,'Unemployed':2,'Retired':3}
    df2['employment_enc'] = df2['employment_status'].map(emp_map)
    df2.drop(columns=['gender','employment_status'], inplace=True)
    lmap = {'Minimal':0,'Mild':1,'Moderate':2,'Severe':3}
    df2['target'] = df2['depression_level'].map(lmap)
    df2.drop(columns=['depression_level'], inplace=True)
    X = df2.drop(columns=['target'])
    y = df2['target']
    return X, y, lmap

# ---------------------------------------------------------------
# 4. TRAIN & EVALUATE
# ---------------------------------------------------------------
def train_and_evaluate(X, y, lmap):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y)

    models = {
        'Logistic Regression': Pipeline([
            ('sc', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, C=1.0))]),
        'Gradient Boosting': Pipeline([
            ('sc', StandardScaler()),
            ('clf', GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=7))]),
        'Support Vector Machine': Pipeline([
            ('sc', StandardScaler()),
            ('clf', SVC(kernel='rbf', C=10, probability=True, random_state=7))]),
        'Decision Tree': Pipeline([
            ('sc', StandardScaler()),
            ('clf', DecisionTreeClassifier(max_depth=8, random_state=7))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    results = {}
    labels = list(lmap.keys())

    print("\n" + "="*60)
    print("       MODEL TRAINING & EVALUATION")
    print("="*60)

    for name, model in models.items():
        cv_sc = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        results[name] = {'model':model,'y_pred':y_pred,'y_proba':y_proba,
                         'accuracy':acc,'auc':auc,'cv_mean':cv_sc.mean(),'cv_std':cv_sc.std()}
        print(f"\n{name}")
        print(f"  CV: {cv_sc.mean():.4f} ± {cv_sc.std():.4f}  |  Test: {acc:.4f}  |  AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=labels))

    return results, X_test, y_test, labels

# ---------------------------------------------------------------
# 5. RESULT PLOTS
# ---------------------------------------------------------------
def visualise_results(results, X_test, y_test, labels, X):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Depression Severity — Model Results', fontsize=14, fontweight='bold')

    names = list(results.keys())
    accs  = [results[n]['accuracy'] for n in names]
    aucs  = [results[n]['auc']      for n in names]
    cvs   = [results[n]['cv_mean']  for n in names]

    x = np.arange(len(names)); w = 0.28
    axes[0,0].bar(x-w, accs, w, label='Test Acc',   color=COLORS[0])
    axes[0,0].bar(x,   aucs, w, label='AUC-OvR',    color=COLORS[1])
    axes[0,0].bar(x+w, cvs,  w, label='CV Acc',     color=COLORS[2])
    axes[0,0].set_xticks(x)
    axes[0,0].set_xticklabels([n.replace(' ','\n') for n in names], fontsize=9)
    axes[0,0].set_ylim(0.5, 1.0)
    axes[0,0].set_title('Model Comparison', fontweight='bold')
    axes[0,0].legend(fontsize=9)

    best_name = max(results, key=lambda k: results[k]['accuracy'])
    best = results[best_name]
    cm = confusion_matrix(y_test, best['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[0,1])
    axes[0,1].set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
    axes[0,1].set_ylabel('Actual'); axes[0,1].set_xlabel('Predicted')

    n_cls = len(labels)
    y_bin = label_binarize(y_test, classes=range(n_cls))
    for i, (lbl, col) in enumerate(zip(labels, COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:,i], best['y_proba'][:,i])
        axes[1,0].plot(fpr, tpr, color=col, lw=2,
                       label=f'{lbl} (AUC={roc_auc_score(y_bin[:,i], best["y_proba"][:,i]):.2f})')
    axes[1,0].plot([0,1],[0,1],'--',color='grey')
    axes[1,0].set_title(f'ROC Curves — {best_name}', fontweight='bold')
    axes[1,0].set_xlabel('FPR'); axes[1,0].set_ylabel('TPR')
    axes[1,0].legend(fontsize=9)

    gb_clf = results['Gradient Boosting']['model'].named_steps['clf']
    fi = pd.Series(gb_clf.feature_importances_, index=X.columns).sort_values(ascending=True)
    fi.tail(10).plot(kind='barh', ax=axes[1,1], color=COLORS[0])
    axes[1,1].set_title('Top 10 Feature Importances (Gradient Boosting)', fontweight='bold')

    plt.tight_layout()
    plt.savefig('/home/claude/depression_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[Saved] depression_results.png")
    print(f"\n BEST MODEL: {best_name} | Acc: {best['accuracy']:.4f} | AUC: {best['auc']:.4f}")
    return best_name, best

# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == '__main__':
    print("\n========================================")
    print("  DEPRESSION SEVERITY PREDICTION — ML")
    print("========================================")
    df = generate_dataset(1000)
    explore_and_visualise(df)
    X, y, lmap = preprocess(df)
    results, X_test, y_test, labels = train_and_evaluate(X, y, lmap)
    visualise_results(results, X_test, y_test, labels, X)
    print("\n[Done] All outputs saved.")
