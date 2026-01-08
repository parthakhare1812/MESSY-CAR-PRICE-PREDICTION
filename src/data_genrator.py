import pandas as pd
import numpy as np

def generate_messy_data(n_samples=10000):
    """
    Generates used car data with 'Informative Missingness'.
    """
    np.random.seed(42)
    print(f"🚗 Generating {n_samples} used car listings...")
    
    # 1. Basic Features
    years = np.random.randint(2000, 2024, n_samples)
    mileage = np.random.uniform(5000, 200000, n_samples)
    brand_factor = np.random.uniform(0.8, 1.5, n_samples) # Luxury vs Economy
    
    # 2. The "Hidden" Variable: Condition
    # 0 = Wrecked, 1 = Excellent
    condition = np.random.beta(5, 2, n_samples) 
    
    # 3. Create Price (Target)
    # Price depends on Year, Mileage, Brand, and Condition
    base_price = (years - 1990) * 1000 * brand_factor
    depreciation = mileage * 0.05
    price = (base_price - depreciation) * condition
    price = np.maximum(price, 500) # Minimum scrap value
    
    # 4. Introduce "Messy" Missing Values
    # Scenario: Sellers with bad cars (low condition) hide the 'Service_History'
    service_history_score = condition * 10 + np.random.normal(0, 1, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Year': years,
        'Mileage': mileage,
        'Brand_Factor': brand_factor,
        'Service_Score': service_history_score,
        'Price': price
    })
    
    # 5. DESTROY DATA (The "Missingness" Logic)
    # If condition is bad (< 0.6), seller is 80% likely to leave Service_Score blank (NaN)
    mask_hide = (condition < 0.6) & (np.random.rand(n_samples) < 0.8)
    
    # Also drop some random values just for general messiness
    mask_random = np.random.rand(n_samples) < 0.1
    
    df.loc[mask_hide | mask_random, 'Service_Score'] = np.nan
    
    print(f"   Missing Values created: {df['Service_Score'].isna().sum()}")
    return df