import pandas as pd
from copy import copy

class Cleanser:

  def __init__(self, df, return_target=False):
    self.df = df.copy(deep=True)
    self.return_target = return_target

  def extract_digits(self, col):
    return self.df[col].str.extract(r'(\d+)').astype(float)

  def extract_month(self, col):
    return pd.to_datetime(self.df[col]).dt.month_name()

  def get_floors(self, col):
    df = self.df[col].str.split(' out of ', expand=True)
    floor_dict = {'Lower Basement':-2, 'Upper Basement':-1, 'Ground':0}
    df[0] = df[0].replace(floor_dict)
    df[0] = df[0].astype(float)
    df[1] = df[1].astype(float)
    return df[0], df[1]

  def normalize_text(self, col):
    return self.df[col].str.lower()

  def get_city(self, col):
    self.df[col] = self.df[col].str.lower()
    self.df[col] = self.df[col].str.replace('india', '')
    self.df[col] = self.df[col].str.replace(r'[^A-Za-z]', '', regex=True)
    self.df[col] = self.df[col].str.strip()
    return self.df[col]

  def tenant(self, col):
    self.df[col] = self.df[col].str.lower()
    self.df[col] = self.df[col].str.replace(r'[^A-Za-z]', '', regex=True)
    self.df[col] = self.df[col].replace({'bachelorsorfamily': 'bachelors or family', 'bachelorsfamily': 'bachelors or family'})
    self.df[col] = self.df[col].str.strip()
    return self.df[col]

  def clean(self):
    self.df['Month']=self.extract_month('Posted On')
    self.df['BHK'] = self.extract_digits('BHK')
    self.df['Size'] = self.extract_digits('Size')
    self.df['Bathroom'] = self.extract_digits('Bathroom')
    self.df['Floor'], self.df['Total Floors'] = self.get_floors('Floor')
    self.df['Area Type'] = self.normalize_text('Area Type')
    self.df['City'] = self.get_city('City')
    self.df['Tenant Preferred'] = self.tenant('Tenant Preferred')

    ret_cols = ['Month', 'BHK', 'Size', 'Bathroom', 'Floor', 'Total Floors', 'Area Type',
                'City', 'Tenant Preferred', 'Point of Contact', 'Rent']
    if not self.return_target:
      ret_cols = ret_cols[:-1]
    return self.df[ret_cols]