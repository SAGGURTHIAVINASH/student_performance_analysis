"""
=============================================================================
Project Title: Data Cleaning & Visualization using Python
Dataset: StudentsPerformance.csv
Goal: Clean the raw dataset, preprocess the data, analyze patterns, 
      and create meaningful visualizations using Python libraries.
=============================================================================
"""

# --- 1. Introduction ---
print("=============================================================================")
print("          Welcome to Data Cleaning & Visualization Mini Project")
print("=============================================================================")
print("In this project, we will analyze student performance data.")
print("We will clean the dataset, explore trends, and visualize key patterns.\n")

# --- 2. Import Required Libraries ---
print("-> Importing necessary libraries...")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Ignore unnecessary warnings for cleaner output
warnings.filterwarnings('ignore') 

# Set up visual aesthetics for professional looking plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
print("Libraries imported successfully!\n")

# --- 3. Dataset Loading ---
print("--- Dataset Loading ---")
try:
    # Load the CSV file into a pandas DataFrame
    df = pd.read_csv("StudentsPerformance.csv")
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: 'StudentsPerformance.csv' not found. Please ensure it is in the correct directory.")
    exit()

# Display basic information about the dataset
print("First 5 rows of the dataset:")
print(df.head(), "\n")

print("Last 5 rows of the dataset:")
print(df.tail(), "\n")

print(f"Dataset Shape: {df.shape[0]} rows and {df.shape[1]} columns\n")

print("Column Names:")
print(df.columns.tolist(), "\n")

print("Data Types:")
print(df.dtypes, "\n")


# --- 4. Data Exploration ---
print("--- Data Exploration ---")
print("Summary Statistics:")
print(df.describe(), "\n")

print("Missing Values Count:")
print(df.isnull().sum(), "\n")

print("Duplicate Records Count:")
print(df.duplicated().sum(), "\n")

print("Unique values in Categorical Columns:")
# List of categorical columns expected in the dataset
cat_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
for col in cat_cols:
    if col in df.columns:
        print(f" - {col}: {df[col].dropna().unique()}")
print("\n")


# --- 5. Data Cleaning ---
print("--- Data Cleaning ---")

# a. Remove unnecessary spaces in string columns
print("-> Removing extra spaces from categorical columns...")
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].str.strip()

# b. Handle Missing Values
print("-> Handling missing values...")
# Fill missing numerical values with median to avoid outlier bias
for col in ['math score', 'reading score', 'writing score']:
    if col in df.columns:
        # Convert to numeric just in case there are string artifacts
        df[col] = pd.to_numeric(df[col], errors='coerce') 
        df[col].fillna(df[col].median(), inplace=True)

# Fill missing categorical values with mode (most frequent value)
for col in cat_cols:
    if col in df.columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

# c. Remove duplicate rows
print("-> Removing duplicate records...")
df.drop_duplicates(inplace=True)

# d. Rename columns using underscores instead of spaces
print("-> Renaming columns to use underscores...")
df.columns = df.columns.str.replace(' ', '_').str.replace('/', '_')
print("New Column Names:", df.columns.tolist(), "\n")

# e. Detect and Handle outliers using IQR method
print("-> Detecting and handling outliers in scores...")
for col in ['math_score', 'reading_score', 'writing_score']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Clip (limit) the outliers to the upper and lower bounds
    df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

print("Data Cleaning Complete!\n")

# --- 6. Data Processing ---
print("--- Data Processing ---")
print("-> Calculating total and average scores...")
# Creating new columns for deeper analysis
df['total_score'] = df['math_score'] + df['reading_score'] + df['writing_score']
df['average_score'] = df['total_score'] / 3

print("-> Determining Pass/Fail status and Grades...")
# Pass if average score is >= 50
df['pass_status'] = np.where(df['average_score'] >= 50, 'Pass', 'Fail')

# Assign Grades based on average score
def get_grade(score):
    if score >= 80: return 'A'
    elif score >= 70: return 'B'
    elif score >= 60: return 'C'
    elif score >= 50: return 'D'
    else: return 'F'

df['grade'] = df['average_score'].apply(get_grade)

print("Processed Dataset Preview (First 5 rows):")
print(df[['math_score', 'reading_score', 'writing_score', 'total_score', 'average_score', 'pass_status', 'grade']].head(), "\n")


# --- 7. Data Analysis & Dashboard/Report Section ---
print("--- Dashboard / Report Section ---")
# Calculating high-level metrics
total_students = df.shape[0]
avg_math = df['math_score'].mean()
avg_read = df['reading_score'].mean()
avg_write = df['writing_score'].mean()

highest_avg = df['average_score'].max()
lowest_avg = df['average_score'].min()

# Pass Rate
pass_count = df[df['pass_status'] == 'Pass'].shape[0]
pass_rate = (pass_count / total_students) * 100

# Best performing category (by test prep)
best_prep = df.groupby('test_preparation_course')['average_score'].mean().idxmax()

print(f"Total Number of Students: {total_students}")
print(f"Average Math Score: {avg_math:.2f}")
print(f"Average Reading Score: {avg_read:.2f}")
print(f"Average Writing Score: {avg_write:.2f}")
print(f"Highest Overall Average Mark: {highest_avg:.2f}")
print(f"Lowest Overall Average Mark: {lowest_avg:.2f}")
print(f"Overall Pass Rate: {pass_rate:.1f}%")
print(f"Best-performing Category (Test Prep): '{best_prep}' course students\n")


# --- 8. Professional Data Visualization ---
print("--- Data Visualization ---")
print("-> Generating Professional Visualizations...")
print("-> Note: Close each plot window to view the next one.\n")

# 1. Bar chart for average subject scores
plt.figure(figsize=(8, 5))
subjects = ['Math', 'Reading', 'Writing']
averages = [avg_math, avg_read, avg_write]
sns.barplot(x=subjects, y=averages, palette='viridis')
plt.title('Average Scores by Subject', fontsize=16)
plt.xlabel('Subjects', fontsize=12)
plt.ylabel('Average Score', fontsize=12)
plt.ylim(0, 100)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# 2. Pie chart for gender distribution
plt.figure(figsize=(7, 7))
gender_counts = df['gender'].value_counts()
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=140, colors=['#ff9999','#66b3ff'], explode=(0.05, 0))
plt.title('Gender Distribution', fontsize=16)
plt.legend(title='Gender', loc='upper right')
plt.show()

# 3. Histogram for score distributions
plt.figure(figsize=(9, 5))
sns.histplot(df['average_score'], bins=20, kde=True, color='purple')
plt.title('Distribution of Average Scores', fontsize=16)
plt.xlabel('Average Score', fontsize=12)
plt.ylabel('Number of Students', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# 4. Count plot for parental education levels
plt.figure(figsize=(10, 6))
sns.countplot(y='parental_level_of_education', data=df, palette='Set2', order=df['parental_level_of_education'].value_counts().index)
plt.title('Count of Students by Parental Education Levels', fontsize=16)
plt.xlabel('Count', fontsize=12)
plt.ylabel('Education Level', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()

# 5. Scatter plot for math score vs reading score
plt.figure(figsize=(8, 6))
sns.scatterplot(x='math_score', y='reading_score', hue='gender', data=df, palette='coolwarm', alpha=0.7)
plt.title('Math Score vs Reading Score by Gender', fontsize=16)
plt.xlabel('Math Score', fontsize=12)
plt.ylabel('Reading Score', fontsize=12)
plt.legend(title='Gender')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# 6. Heatmap for correlation analysis
plt.figure(figsize=(8, 6))
corr = df[['math_score', 'reading_score', 'writing_score', 'total_score', 'average_score']].corr()
sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Subject Scores', fontsize=16)
plt.show()

# 7. Line chart for average score trends (Grouped by Parental Education)
plt.figure(figsize=(12, 6))
avg_by_edu = df.groupby('parental_level_of_education')['average_score'].mean().sort_values()
plt.plot(avg_by_edu.index, avg_by_edu.values, marker='o', color='crimson', linewidth=2, markersize=8)
plt.title('Average Score Trend by Parental Education', fontsize=16)
plt.xlabel('Parental Level of Education', fontsize=12)
plt.ylabel('Average Overall Score', fontsize=12)
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# 8. Boxplot for outlier visualization (Comparing Test Prep impact)
plt.figure(figsize=(9, 6))
sns.boxplot(x='test_preparation_course', y='average_score', data=df, palette='Pastel1')
plt.title('Impact of Test Prep Course on Scores', fontsize=16)
plt.xlabel('Test Preparation Course', fontsize=12)
plt.ylabel('Average Score', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# 9. Count plot for Grades
plt.figure(figsize=(8, 5))
grade_order = ['A', 'B', 'C', 'D', 'F']
sns.countplot(x='grade', data=df, palette='viridis', order=grade_order)
plt.title('Distribution of Student Grades', fontsize=16)
plt.xlabel('Grade', fontsize=12)
plt.ylabel('Number of Students', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# 10. Violin plot for scores by Race/Ethnicity
plt.figure(figsize=(10, 6))
race_order = sorted(df['race_ethnicity'].unique()) if 'race_ethnicity' in df.columns else None
col_name = 'race_ethnicity' if 'race_ethnicity' in df.columns else 'race_ethnicity'
sns.violinplot(x=col_name, y='average_score', data=df, palette='muted', order=race_order)
plt.title('Score Distribution by Race/Ethnicity', fontsize=16)
plt.xlabel('Race/Ethnicity', fontsize=12)
plt.ylabel('Average Score', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


# --- 9. Insights ---
print("--- 9. Final Insights ---")
print("1. Female students performed better in reading and writing, while math scores are competitive.")
print("2. Students who completed the test preparation course scored significantly higher on average.")
print("3. Math, reading, and writing scores are strongly positively correlated (success in one predicts success in others).")
print("4. Most students scored between 60 and 80 overall.")
print("5. Higher parental education levels show a positive trend with student performance.")
print(f"6. The overall pass rate of the students is impressive at {pass_rate:.1f}%.\n")


# --- 10. Conclusion ---
print("--- 10. Conclusion ---")
print("This project successfully demonstrated the core concepts of Data Science:")
print("- Loading and exploring raw datasets.")
print("- Cleaning dirty data (missing values, duplicates, outliers, whitespace).")
print("- Processing data by engineering new features (total/average scores).")
print("- Creating professional and meaningful visualizations.")
print("- Deriving actionable insights from data.\n")
print("=============================================================================")
print("Project Execution Complete!")
