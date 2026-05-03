import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src.utils.config import get_settings

settings = get_settings()
plt.style.use(settings.PLOT_STYLE)
palette = sns.color_palette(settings.COLOR_PALETTE)
sns.set_palette(palette)

class EDAPlotter:
  def __init__(self, df, save_dir=None):
    self.df = df
    self.save_dir = save_dir
    if self.save_dir and not os.path.exists(self.save_dir):
        os.makedirs(self.save_dir)

  def __distp(self, df, col):
    fig, ax = plt.subplots(1, 2, figsize=(25, 10))
    ax.flatten()
    sns.histplot(data=df, x=col, kde=True, alpha=0.8, bins=12, ax=ax[0])
    sns.boxplot(data=df, y=col, ax=ax[1])
    plt.suptitle(f"{col} Distribution", fontsize=25)
    if self.save_dir:
        plt.savefig(os.path.join(self.save_dir, f"{col}_dist.png"))
        plt.close()
    else:
        plt.show()

  def cat_plotter(self):
      cols = self.df.select_dtypes('object').columns
      for i in range(len(cols)):
        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        ax = ax.flatten()
        count = self.df[cols[i]].value_counts()
        ax[0].pie(count.values,labels=count.index,
                 autopct='%.2f%%',colors=palette, shadow=True)
        sns.countplot(data=self.df, x=cols[i], edgecolor='k', ax=ax[1])
        plt.suptitle(f"{cols[i]} Distribution", fontsize=25)
        plt.tight_layout()
        if self.save_dir:
            plt.savefig(os.path.join(self.save_dir, f"{cols[i]}_cat.png"))
            plt.close()
        else:
            plt.show()

  def num_plotter(self, log=False):
      cols = self.df.select_dtypes('number').columns
      temp = self.df[cols].copy(deep=True)
      if log:
        for col in cols:
          temp[col] = temp[col].apply(np.log)
      for col in cols:
        self.__distp(temp, col)

  def rent_trend(self, col):
    plt.figure(figsize=(6, 6))
    temp = self.df[['Rent', 'Size', col]].copy(deep=True)
    temp['Rent'] = temp['Rent'].apply(np.log)
    sns.scatterplot(data=temp, x='Rent', y='Size', hue=col)
    plt.title(f'Rent with Size according to {col}')
    if self.save_dir:
        plt.savefig(os.path.join(self.save_dir, f"{col}_rent_trend.png"))
        plt.close()
    else:
        plt.show()