import matplotlib.pyplot as plt
import seaborn as sns

def plot_results(results):
    """
    Bar chart comparing errors.
    """
    plt.figure(figsize=(8, 6))
    sns.barplot(x=list(results.keys()), y=list(results.values()), palette=['gray', 'green'])
    
    plt.title("Error Comparison: Imputation vs Native Handling")
    plt.ylabel("Mean Absolute Error ($)")
    plt.xlabel("Strategy")
    
    # Add labels
    for i, v in enumerate(results.values()):
        plt.text(i, v + 50, f"${v:.0f}", ha='center', fontweight='bold')
        
    plt.show()

def plot_nan_insight(y_test, preds_imp, preds_native, X_test):
    """
    Shows predictions specifically for the rows that had Missing Values.
    This proves WHERE the imputation model failed.
    """
    # Identify rows in Test set that had NaN service scores
    nan_mask = X_test['Service_Score'].isna()
    
    if nan_mask.sum() == 0:
        return

    avg_actual = y_test[nan_mask].mean()
    avg_pred_imp = preds_imp[nan_mask].mean()
    avg_pred_native = preds_native[nan_mask].mean()
    
    plt.figure(figsize=(10, 5))
    data = {'Actual Price': avg_actual, 'Imputed Prediction': avg_pred_imp, 'Native Prediction': avg_pred_native}
    sns.barplot(x=list(data.keys()), y=list(data.values()), palette="rocket")
    plt.title("Performance on Incomplete Listings (Rows with NaNs)")
    plt.ylabel("Average Price ($)")
    plt.axhline(avg_actual, color='black', linestyle='--', alpha=0.5, label="True Value")
    plt.legend()
    plt.show()