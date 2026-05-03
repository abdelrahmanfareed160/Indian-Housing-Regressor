import pandas as pd
from src.utils.config import get_settings
from src.controllers.Cleanser import Cleanser
from sklearn.model_selection import train_test_split

def main():
    settings = get_settings()
    df = pd.read_csv(settings.RAW_DATA_PATH)
    cleanser = Cleanser(df, return_target=True)
    cleaned_df = cleanser.clean()
    train, test = train_test_split(cleaned_df, test_size=settings.TEST_SIZE, random_state=settings.RANDOM_STATE)
    cleaned_df.to_csv(settings.PROCESSED_DATA_PATH, index=False)
    train.to_csv(settings.TRAIN_DATA_PATH, index=False)
    test.to_csv(settings.TEST_DATA_PATH, index=False)
    print("Data cleaning completed and files saved.")
    
if __name__ == "__main__":
    main()