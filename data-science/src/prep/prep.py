import re
from sklearn.model_selection import train_test_split
from datasets import Dataset
import pandas as pd
import plotly.express as px
import yaml
import json
import argparse

def parse_args():
    parser = argparse.ArgumentParser("BertTrainingModule")
    parser.add_argument("--input_data", type=str, help="Data Asset path")
    parser.add_argument("--config_path", type=str, help="Config Asset path")
    parser.add_argument("--prep_output", type=str, help="Prep output path")

    
    args = parser.parse_args()

    return parser.parse_args()

# =========================
# Functions
# =========================
def clean_text(text: str) -> str:
    """
    Cleans text by removing HTML tags, non-alphanumeric characters,
    extra spaces/newlines, and trims whitespace.
    """
    if pd.isnull(text):
        return ""
    # Remove HTML/XML-like tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove non-alphanumeric characters (except punctuation and space)
    text = re.sub(r"[^a-zA-Z0-9.,;:()'\"!?% \n]", " ", text)
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing whitespace
    return text.strip()

def save_label_mapping(df: pd.DataFrame, label_col: str, save_path = "./", output_file: str = "label_mapping.json"):
    """
    Creates and saves a label2id and id2label mapping as JSON.

    Args:
        df (pd.DataFrame): Input dataframe.
        label_col (str): Column name containing labels.
        output_file (str): Path to save the JSON mapping.
    """
    unique_labels = sorted(df[label_col].unique())
    label2id = {str(label): idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: str(label) for idx, label in enumerate(unique_labels)}

    mapping = {
        "label2id": label2id,
        "id2label": id2label
    }

    with open(save_path+output_file, "w") as f:
        json.dump(mapping, f, indent=4)

    print(f"Label mapping saved to {output_file}")

def analyze_dataframe(csv_path: str, save_path: str = "./"):
    """
    Reads a CSV, cleans the 'Text' column, prints and removes duplicates and nulls,
    performs analysis, saves the final cleaned dataframe, and plots distributions.
    """
    # Load dataframe
    df_final = pd.read_csv(csv_path)

    # Clean the text column
    df_final['Cleaned_Text'] = df_final['Text'].apply(clean_text)

    # Percentage of null/empty values in 'Cleaned_Text'
    null_percent = df_final['Cleaned_Text'].isnull().mean() * 100
    empty_percent = (df_final['Cleaned_Text'] == "").mean() * 100
    print(f"Percentage of null values in 'Cleaned_Text': {null_percent:.2f}%")
    print(f"Percentage of empty values in 'Cleaned_Text': {empty_percent:.2f}%")

    # Percentage of duplicate values in 'Cleaned_Text'
    duplicate_percent = df_final['Cleaned_Text'].duplicated().mean() * 100
    print(f"Percentage of duplicate values in 'Cleaned_Text': {duplicate_percent:.2f}%")

    # Remove duplicates based on 'Cleaned_Text'
    df_final.drop_duplicates(subset=['Cleaned_Text'], inplace=True)

    # Remove rows with null or empty 'Cleaned_Text'
    df_final = df_final[df_final['Cleaned_Text'].notnull() & (df_final['Cleaned_Text'] != "")]

    # Reset index
    df_final.reset_index(drop=True, inplace=True)

    # Preview
    print(df_final[['Text', 'Cleaned_Text']].head(10))

    # Token count per row
    df_final['token_count'] = df_final['Cleaned_Text'].apply(lambda x: len(str(x).split()))

    # Plot token distribution
    fig = px.histogram(df_final, x='token_count', nbins=50, title='Token Distribution in Cleaned_Text')
    # fig.show()
    fig.write_html(save_path+"token_distribution.html")

    # Row with max tokens
    max_idx = df_final['token_count'].idxmax()
    max_tokens = df_final.loc[max_idx, 'token_count']

    print(f"\nRow with maximum tokens: {max_idx}")
    print(f"Maximum number of tokens: {max_tokens}")

    # Rows exceeding 512 tokens
    num_exceeding_512 = (df_final['token_count'] > 512).sum()
    percentage_exceeding_512 = (num_exceeding_512 / len(df_final)) * 100

    print(f"Percentage of rows with token count > 512: {percentage_exceeding_512:.2f}%")

    # =========================
    # NEW: Plot Label frequency distribution
    # =========================
    if 'Label' in df_final.columns:
        fig_label = px.histogram(
            df_final,
            x='Label',
            title='Label Frequency Distribution',
            color='Label',
            text_auto=True
        )
        fig_label.update_layout(xaxis_title="Label", yaxis_title="Count")
        fig_label.write_html(save_path+"Label_Frequency_Distribution.html")
    else:
        print("\n⚠️ Warning: No 'Label' column found in the dataframe. Skipping label distribution plot.")

    # Save final cleaned dataframe
    df_final.to_csv(save_path+"input_data_final.csv", index=False)
    print(f"\nCleaned dataframe saved as '{save_path}'")

    return df_final

def create_stratified_datasets(df: pd.DataFrame, text_col: str, label_col: str,
                               train_size: float = 0.8, valid_size: float = 0.1,
                               test_size: float = 0.1, random_state: int = 42,
                               save_path="./",
                               config = None):
    """
    Splits a dataframe into stratified train, validation, and test sets,
    converts them to Hugging Face Dataset objects, and saves them as CSV files.

    Args:
        df (pd.DataFrame): Input dataframe.
        text_col (str): Name of the text column.
        label_col (str): Name of the label column.
        train_size (float): Proportion of training data.
        valid_size (float): Proportion of validation data.
        test_size (float): Proportion of test data.
        random_state (int): Random seed.

    Returns:
        train_dataset, valid_dataset, test_dataset: Hugging Face Dataset objects
    """
    assert train_size + valid_size + test_size == 1.0, "Train + valid + test sizes must sum to 1."

    # Step 1: Split into train and temp (valid+test)
    train_data, temp_data = train_test_split(
        df,
        test_size=(1 - train_size),
        stratify=df[label_col],
        random_state=random_state
    )

    # Step 2: Split temp into validation and test
    relative_test_size = test_size / (valid_size + test_size)  # proportion relative to temp
    valid_data, test_data = train_test_split(
        temp_data,
        test_size=relative_test_size,
        stratify=temp_data[label_col],
        random_state=random_state
    )

    # Step 3: Rename columns to 'text' and 'label'
    def rename_cols(df_subset):
        return df_subset[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'}).reset_index(drop=True)

    train_data = rename_cols(train_data)
    valid_data = rename_cols(valid_data)
    test_data = rename_cols(test_data)

    # Step 4: Save as CSV
    train_data.to_csv(save_path+config["paths"]["train_csv"], index=False)
    valid_data.to_csv(save_path+config["paths"]["val_csv"], index=False)
    test_data.to_csv(save_path+"test.csv", index=False)

    # Step 5: Convert to Hugging Face Datasets
    train_dataset = Dataset.from_pandas(train_data)
    valid_dataset = Dataset.from_pandas(valid_data)
    test_dataset = Dataset.from_pandas(test_data)

    return train_dataset, valid_dataset, test_dataset


def main():
    args = parse_args()
    print(args)


    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f) 

    df_final_identification = analyze_dataframe(csv_path=args.input_data,
                                                save_path=args.prep_output+"/")
    
    train_dataset, valid_dataset, test_dataset = create_stratified_datasets(
        df=df_final_identification,
        text_col='Cleaned_Text',
        label_col='Label',
        save_path=args.prep_output+"/",
        config=config
    )

    # Save label mapping
    save_label_mapping(df_final_identification, label_col='Label', save_path=args.prep_output+"/")

    # Optional: check sizes
    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(valid_dataset)}")
    print(f"Test size: {len(test_dataset)}")


if __name__ == "__main__":
    # Uncomment the line below to run the test
    main()
