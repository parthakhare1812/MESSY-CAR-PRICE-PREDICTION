from src.data_genrator import generate_messy_data
from src.experiments import run_comparison
from src.visualization import plot_results, plot_nan_insight

def main():
    # 1. Generate Data
    df = generate_messy_data(n_samples=10000)
    
    # 2. Run Experiments
    results, y_test, preds_imp, preds_native = run_comparison(df)
    
    # 3. Print Summary
    print("\n🏆 FINAL SCOREBOARD (Lower Error is Better):")
    print(f"   Imputed Error: ${results['Imputed (Mean)']:.2f}")
    print(f"   Native Error:  ${results['Native LightGBM']:.2f}")
    
    improvement = results['Imputed (Mean)'] - results['Native LightGBM']
    print(f"   LightGBM saved you ${improvement:.2f} per car by understanding 'Missingness'.")
    
    # 4. Visualize
    plot_results(results)
    
    # Recover X_test structure for the deep-dive plot
    # (We re-split to ensure indices match, in a real script we'd return X_test from experiment)
    from sklearn.model_selection import train_test_split
    X = df.drop('Price', axis=1)
    _, X_test, _, _ = train_test_split(X, df['Price'], test_size=0.2, random_state=42)
    
    # Show why Imputation failed on the NaN rows
    plot_nan_insight(y_test, preds_imp, preds_native, X_test)

if __name__ == "__main__":
    main()