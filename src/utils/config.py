from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    RAW_DATA_PATH : str
    PROCESSED_DATA_PATH : str
    TRAIN_DATA_PATH : str
    TEST_DATA_PATH : str
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    
    class Config:
        env_file = ".env"
        
def get_settings():
    return Settings()