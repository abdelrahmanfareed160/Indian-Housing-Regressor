import pandas as pd
from src.controllers.EDAPlotter import EDAPlotter
from src.utils.config import get_settings

def main():
    settings = get_settings()
    df = pd.read_csv(settings.PROCESSED_DATA_PATH)
    plotter = EDAPlotter(df, save_dir=settings.PLOT_SAVE_PATH)
    plotter.cat_plotter()
    plotter.num_plotter(log=True)
    plotter.rent_trend('City')
    plotter.rent_trend('Month')
    print("EDA Completed. Plots saved to:", settings.PLOT_SAVE_PATH)
    
if __name__ == "__main__":
    main()