import pandas as pd
import numpy as np
import calendar
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def check_month_in_promo(month_int, promo_interval_str):
    if pd.isna(promo_interval_str):
        return False
    month_abbr = calendar.month_abbr[month_int]
    promo_months = [m.strip() for m in promo_interval_str.split(',')]
    return month_abbr in promo_months

def load_and_clean_data(train_path, store_path):
    print("Loading raw CSV files...")
    df_train = pd.read_csv(train_path, low_memory=False)
    df_store = pd.read_csv(store_path, low_memory=False)
    
    print("Merging data...")
    merged_df = pd.merge(df_train, df_store, on='Store', how='outer')
    
    print("Handling missing values & dates...")
    merged_df["is_missing_comp_date"] = (merged_df['CompetitionOpenSinceMonth'].isnull()).astype(int)
    merged_df['CompetitionDistance'] = merged_df['CompetitionDistance'].fillna(merged_df['CompetitionDistance'].max() * 2)
    merged_df['CompetitionOpenSinceMonth'] = merged_df['CompetitionOpenSinceMonth'].fillna(1)
    merged_df['CompetitionOpenSinceYear'] = merged_df['CompetitionOpenSinceYear'].fillna(1990)
    
    merged_df["Promo2SinceWeek"] = merged_df["Promo2SinceWeek"].fillna(0)
    merged_df["Promo2SinceYear"] = merged_df["Promo2SinceYear"].fillna(0)
    merged_df["PromoInterval"] = merged_df["PromoInterval"].fillna("None")
    
    merged_df['Date'] = pd.to_datetime(merged_df["Date"])
    merged_df["Day"] = merged_df['Date'].dt.day
    merged_df["Month"] = merged_df['Date'].dt.month
    merged_df["Year"] = merged_df['Date'].dt.year
    merged_df["Week_of_Year"] = merged_df["Date"].dt.isocalendar().week.astype('int32')
    merged_df = merged_df.sort_values(by=['Date'])
    
    merged_df['Is_Active_Promo_Month'] = merged_df.apply(
        lambda row: check_month_in_promo(row['Month'], row['PromoInterval']), axis=1
    ).astype(int)
    
    print("Applying One-Hot Encoding...")
    ct = ColumnTransformer(
        transformers=[
            ('encoder', OneHotEncoder(), ['StoreType', 'Assortment', 'StateHoliday'])
        ], 
        remainder='passthrough'
    )
    
    transformed_data = ct.fit_transform(merged_df)
    final_df = pd.DataFrame(transformed_data, columns=ct.get_feature_names_out())
    # Clean up sklearn's automatic prefix
    final_df.columns = final_df.columns.str.replace('remainder__', '', regex=False)
    
    cols_to_convert = [
        "encoder__StoreType_a", "encoder__StoreType_b", "encoder__StoreType_c", "encoder__StoreType_d",
        "encoder__Assortment_a", "encoder__Assortment_b", "encoder__Assortment_c", 
        "encoder__StateHoliday_0", "encoder__StateHoliday_a", "encoder__StateHoliday_b", "encoder__StateHoliday_c",
        "Store", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "Sales",
        "CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear", 
        "Promo2", "Promo2SinceWeek", "Promo2SinceYear", 
        "is_missing_comp_date", "Day", "Month", "Year", "Week_of_Year", 
        "Is_Active_Promo_Month"
    ]
    
    final_df[cols_to_convert] = final_df[cols_to_convert].astype('float32')
    
    # Filter only open stores
    final_df = final_df[final_df["Open"] == 1].copy()
    
    # Train / Test split by date
    cutoff_date = final_df["Date"].max() - pd.Timedelta(weeks=6)
    train_df = final_df[final_df["Date"] < cutoff_date].copy()
    test_df = final_df[final_df["Date"] >= cutoff_date].copy()
    
    print(f"Data Pipeline Complete. Train: {train_df.shape} | Test: {test_df.shape}")
    return train_df, test_df

# Allows script testing without running if imported elsewhere
if __name__ == "__main__":
    import os 
    path = os.getcwd()
    train, test = load_and_clean_data(path+"/data/train.csv", path+"/data/store.csv")