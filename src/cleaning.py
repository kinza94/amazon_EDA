# Initial Data Exploration & Cleaning
from data_utils import load_raw, basic_clean, save_processed

def main():
    print("Step: Load raw data")
    df = load_raw()
    print("Rows before cleaning:", len(df))
    df = basic_clean(df)
    print("Rows after cleaning:", len(df))

    # feature: unit price if possible
    if 'final_price' in df.columns and 'quantity' in df.columns:
        df['unit_price'] = df['final_price'] / df['quantity'].replace(0,1)
    save_processed(df)

if __name__ == "__main__":
    main()
