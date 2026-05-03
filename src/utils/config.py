from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    RAW_DATA_PATH : str
    PROCESSED_DATA_PATH : str
    TRAIN_DATA_PATH : str
    TEST_DATA_PATH : str
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    PLOT_STYLE : str
    COLOR_PALETTE : str
    PLOT_SAVE_PATH : str

    class Config:
        env_file = ".env"
        
def get_settings():
    return Settings()