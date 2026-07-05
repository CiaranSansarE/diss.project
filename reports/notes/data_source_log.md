# Data Source Log

Dataset name: SEAI BER Research Tool / National BER Dataset  
Source URL: https://ndber.seai.ie/BERResearchTool/  
Raw file name: BERPublicsearch (DATASET).xlsx  
Raw file path: data/raw/BERPublicsearch (DATASET).xlsx  
Download date: 05/06/2026  
Workbook sheet: BERPublicsearch  
Raw data rows: 1,048,575  
Raw columns: 211  
Raw file size: 883,700,584 bytes / 842.8 MiB  
Canonical parquet: data/interim/ber_canonical_all_columns.parquet  
Cleaned working dataset: data/processed/ber_clean_existing_v2.parquet  

Notes:

- Raw Excel file is preserved unchanged.
- Canonical parquet preserves all 211 original SEAI columns plus helper fields.
- Cleaned v2 is the main working dataset.
- The BER dataset is updated over time, so the download date is important for reproducibility.
