import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path

def analyze_data_structure():
    csv_files = glob("**/*.csv", recursive=True)
    print(f"Всего CSV файлов: {len(csv_files)}")

    if not csv_files:
        print("CSV файлы не найдены!")
        return
    file_types = {'fixations': [], 'saccades': [], 'metrics': [], 'raw': [], 'other': []}

    for f in csv_files:
        name = Path(f).name.lower()
        if 'fixation' in name:
            file_types['fixations'].append(f)
        elif 'saccad' in name:
            file_types['saccades'].append(f)
        elif 'metric' in name:
            file_types['metrics'].append(f)
        elif 'raw' in name:
            file_types['raw'].append(f)
        else:
            file_types['other'].append(f)

    print("\nРаспределение файлов по типам:")
    for ftype, files in file_types.items():
        print(f"  {ftype}: {len(files)} файлов")

    return file_types

def analyze_sample_file(filepath):
    try:
        df = pd.read_csv(filepath, nrows=1000)
        print(f"\nФайл: {Path(filepath).name}")
        print(f"  Размер: {df.shape[0]} строк, {df.shape[1]} колонок")
        print(f"  Колонки: {list(df.columns)}")

        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"  Пропущенные значения:")
            for col, count in missing[missing > 0].items():
                print(f"    {col}: {count} ({count/len(df)*100:.1f}%)")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(f"  Числовые колонки: {len(numeric_cols)}")
            for col in numeric_cols[:5]:
                print(f"    {col}: min={df[col].min():.1f}, max={df[col].max():.1f}, mean={df[col].mean():.1f}")

        return df
    except Exception as e:
        print(f"Ошибка анализа {filepath}: {e}")
        return None

def visualize_sample_data(fixations_df, saccades_df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    if 'duration_ms' in fixations_df.columns:
        axes[0, 0].hist(fixations_df['duration_ms'].dropna(), bins=50, alpha=0.7)
        axes[0, 0].set_title('Длительность фиксаций')
        axes[0, 0].set_xlabel('Длительность (мс)')
        axes[0, 0].set_ylabel('Частота')
    if 'fix_x' in fixations_df.columns and 'fix_y' in fixations_df.columns:
        axes[0, 1].scatter(fixations_df['fix_x'], fixations_df['fix_y'], alpha=0.5, s=10)
        axes[0, 1].set_title('Распределение фиксаций')
        axes[0, 1].set_xlabel('X координата')
        axes[0, 1].set_ylabel('Y координата')
    if 'duration_ms' in saccades_df.columns:
        axes[1, 0].hist(saccades_df['duration_ms'].dropna(), bins=50, alpha=0.7)
        axes[1, 0].set_title('Длительность саккад')
        axes[1, 0].set_xlabel('Длительность (мс)')
        axes[1, 0].set_ylabel('Частота')

    amp_col = None
    for col in ['ampl', 'amplitude', 'amp']:
        if col in saccades_df.columns:
            amp_col = col
            break

    if amp_col:
        axes[1, 1].hist(saccades_df[amp_col].dropna(), bins=50, alpha=0.7)
        axes[1, 1].set_title('Амплитуда саккад')
        axes[1, 1].set_xlabel('Амплитуда')
        axes[1, 1].set_ylabel('Частота')

    plt.tight_layout()
    plt.savefig('eda_visualizations.png', dpi=100)
    plt.show()

def main():
    file_types = analyze_data_structure()

    fixations_sample = None
    saccades_sample = None

    if file_types['fixations']:
        fixations_sample = analyze_sample_file(file_types['fixations'][0])

    if file_types['saccades']:
        saccades_sample = analyze_sample_file(file_types['saccades'][0])

    if fixations_sample is not None and saccades_sample is not None:
        visualize_sample_data(fixations_sample, saccades_sample)
    return file_types

if __name__ == "__main__":
    main()