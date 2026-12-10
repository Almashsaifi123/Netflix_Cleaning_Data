
import pandas as pd
import numpy as np
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', 100)


df = pd.read_csv("Dataset.csv")

print("FIRST FIVE RECORDS")
print(df.head())


print("\nDataset Shape:", df.shape)

print("\nTotal Rows:", df.shape[0])
print("Total Columns:", df.shape[1])


print("DATASET INFORMATION")
df.info()


print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATASET SUMMARY:")
print(df.describe(include='all'))

print("MISSING VALUES:")
print(df.isnull().sum())

missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_report = pd.DataFrame({
    'Missing Values': df.isnull().sum(),
    'Missing Percentage': missing_percentage
})

print(missing_report)


print("\nPLACEHOLDER VALUES ANALYSIS")

for column in df.columns:
    count = (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("not given")
        .sum()
    )

    if count > 0:
        print(f"{column}: {count} entries marked Not Given")


df.replace(
    r'^\s*(Not Given|N/A|NA|null|None)\s*$',
    np.nan,
    regex=True,
    inplace=True
)


for column in df.select_dtypes(include=['object', 'str']).columns:
    df[column] = df[column].replace(
        r'^\s*$',
        np.nan,
        regex=True
    )


df['director'] = df['director'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')


print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())


print("\nDUPLICATE RECORD ANALYSIS")

print("Duplicate rows before cleaning:", df.duplicated().sum())


df = df.drop_duplicates()


print("Duplicate Show IDs:", df['show_id'].duplicated().sum())

df = df.drop_duplicates(subset=['show_id'], keep='first')

print("Duplicate rows after cleaning:", df.duplicated().sum())


text_columns = [
    'show_id', 'type', 'title',
    'director', 'country', 'rating',
    'duration', 'listed_in'
]

for column in text_columns:
    df[column] = df[column].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )


df['type'] = df['type'].replace({
    'Movie': 'Movie',
    'Tv Show': 'TV Show'
})


df['rating'] = df['rating'].str.upper()


df['country'] = df['country'].apply(
    lambda x: ', '.join(part.strip() for part in x.split(','))
    if isinstance(x, str) and x != 'Unknown' else x
)


df['listed_in'] = df['listed_in'].apply(
    lambda x: ', '.join(part.strip() for part in x.split(','))
    if isinstance(x, str) else x
)

print("\nText formatting standardized successfully!")


df['date_added'] = pd.to_datetime(
    df['date_added'],
    errors='coerce'
)



df['release_year'] = pd.to_numeric(
    df['release_year'],
    errors='coerce'
).astype('Int64')

print("\nDATE AND NUMERICAL FORMATTING COMPLETED")
print(df.dtypes)


print("\n _________________________FINAL DATA QUALITY REPORT______________________")

print("\nTotal Records:", len(df))
print("Total Columns:", len(df.columns))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nUnique Show IDs:", df['show_id'].nunique())

print("\nContent Type Distribution:")
print(df['type'].value_counts())

print("\nRating Distribution:")
print(df['rating'].value_counts())

print("\nTop 10 Countries:")
print(df['country'].value_counts().head(10))

print("\nFirst Five Cleaned Records:")
print(df.head())


os.makedirs("Output", exist_ok=True)


df.to_csv(
    "Output/Netflix_Cleaned_Dataset.csv",
    index=False
)

print("\nCleaned dataset exported successfully!")


cleaning_summary = pd.DataFrame({
    'Metric': [
        'Original Records',
        'Original Columns',
        'Final Records',
        'Final Columns',
        'Remaining Missing Values',
        'Duplicate Records Remaining',
        'Unique Show IDs'
    ],

    'Result': [
        8790,
        10,
        len(df),
        len(df.columns),
        int(df.isnull().sum().sum()),
        int(df.duplicated().sum()),
        int(df['show_id'].nunique())
    ]
})

print("\n________________________DATA CLEANING SUMMARY________________________")
print(cleaning_summary)

cleaning_summary.to_csv(
    "Output/Data_Cleaning_Summary.csv",
    index=False
)

print("\nCleaning summary exported successfully!")