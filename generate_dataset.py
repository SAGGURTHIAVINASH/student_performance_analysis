import pandas as pd
import numpy as np
import random

def generate_data():
    np.random.seed(42)
    random.seed(42)
    
    n_samples = 1000
    
    genders = ['female', 'male']
    races = ['group A', 'group B', 'group C', 'group D', 'group E']
    education = ['some high school', 'high school', 'some college', "associate's degree", "bachelor's degree", "master's degree"]
    lunch = ['standard', 'free/reduced']
    prep_course = ['none', 'completed']
    
    data = {
        'gender': np.random.choice(genders, n_samples),
        'race/ethnicity': np.random.choice(races, n_samples),
        'parental level of education': np.random.choice(education, n_samples),
        'lunch': np.random.choice(lunch, n_samples),
        'test preparation course': np.random.choice(prep_course, n_samples),
        'math score': np.random.normal(66, 15, n_samples).clip(0, 100).astype(int),
        'reading score': np.random.normal(69, 14, n_samples).clip(0, 100).astype(int),
        'writing score': np.random.normal(68, 15, n_samples).clip(0, 100).astype(int)
    }
    
    # Add some anomalies for the cleaning phase
    # Missing values
    for col in ['math score', 'reading score', 'test preparation course']:
        indices = np.random.choice(n_samples, 15, replace=False)
        data[col] = data[col].astype(object)
        for idx in indices:
            data[col][idx] = np.nan
            
    df = pd.DataFrame(data)
    
    # Add duplicate records
    duplicates = df.sample(10)
    df = pd.concat([df, duplicates], ignore_index=True)
    
    # Shuffle
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Introduce some spaces in string columns to clean later
    df['gender'] = df['gender'].apply(lambda x: f" {x} " if random.random() > 0.8 else x)
    
    df.to_csv('StudentsPerformance.csv', index=False)
    print("Successfully generated 'StudentsPerformance.csv' with 1010 records (including anomalies).")

if __name__ == '__main__':
    generate_data()
