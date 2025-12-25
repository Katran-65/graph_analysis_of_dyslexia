import pandas as pd
import os
from glob import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_fixations_data(data_dir="."):
    fix_files = glob(os.path.join(data_dir, "**", "*fixation*.csv"), recursive=True)
    if not fix_files:
        print("Файлы фиксаций не найдены!")
        return pd.DataFrame()

    all_fixations = []

    for f in fix_files:
        try:
            df = pd.read_csv(f)
            filename = Path(f).name

            df['source_file'] = filename
            if 'Subject_' in filename:
                parts = filename.split('_')
                for part in parts:
                    if part.startswith('Subject'):
                        df['subject_id'] = part.replace('Subject', '').strip('_')
                        break

            if 'Syllables' in filename:
                df['task_type'] = 'Syllables'
            elif 'Meaningful' in filename:
                df['task_type'] = 'Meaningful_Text'
            elif 'Pseudo' in filename:
                df['task_type'] = 'Pseudo_Text'

            all_fixations.append(df)

        except Exception as e:
            print(f"Ошибка загрузки {f}: {e}")

    if all_fixations:
        combined = pd.concat(all_fixations, ignore_index=True)
        print(f"\nВсего фиксаций: {len(combined)}")
        return combined

    return pd.DataFrame()

def load_saccades_data(data_dir="."):
    sacc_files = glob(os.path.join(data_dir, "**", "*saccade*.csv"), recursive=True)

    if not sacc_files:
        print("Файлы саккад не найдены!")
        return pd.DataFrame()

    all_saccades = []

    for f in sacc_files:
        try:
            df = pd.read_csv(f)
            filename = Path(f).name
            df['source_file'] = filename
            if 'Subject_' in filename:
                parts = filename.split('_')
                for part in parts:
                    if part.startswith('Subject'):
                        df['subject_id'] = part.replace('Subject', '').strip('_')
                        break
            if 'Syllables' in filename:
                df['task_type'] = 'Syllables'
            elif 'Meaningful' in filename:
                df['task_type'] = 'Meaningful_Text'
            elif 'Pseudo' in filename:
                df['task_type'] = 'Pseudo_Text'

            all_saccades.append(df)

        except Exception as e:
            print(f"Ошибка загрузки {f}: {e}")

    if all_saccades:
        combined = pd.concat(all_saccades, ignore_index=True)
        print(f"\nВсего саккад: {len(combined)}")
        return combined

    return pd.DataFrame()

def clean_fixations(fixations_df):
    if fixations_df.empty:
        return fixations_df

    df = fixations_df.copy()
    initial_count = len(df)

    df = df.drop_duplicates()
    duplicates_removed = initial_count - len(df)
    print(f"Удалено дубликатов: {duplicates_removed}")

    for col in ['fix_x', 'fix_y', 'duration_ms']:
        if col in df.columns:
            missing = df[col].isnull().sum()
            if missing > 0:
                if 'subject_id' in df.columns and 'task_type' in df.columns:
                    df[col] = df.groupby(['subject_id', 'task_type'])[col].transform(
                        lambda x: x.fillna(x.median())
                    )
                else:
                    df[col] = df[col].fillna(df[col].median())
                print(f"Заполнено пропусков в {col}: {missing}")

    if 'duration_ms' in df.columns:
        outlier_info = analyze_outliers(df['duration_ms'], 'duration_ms')
        print(f"Анализ выбросов по длительности:")
        print(f"  Выбросов (> 2000 мс): {(df['duration_ms'] > 2000).sum()}")
        print(f"  Минимум: {df['duration_ms'].min():.1f} мс")
        print(f"  Максимум: {df['duration_ms'].max():.1f} мс")
        print(f"  Медиана: {df['duration_ms'].median():.1f} мс")

    print(f"Итог: {len(df)} строк (удалено только дубликатов: {duplicates_removed})")

    return df


def analyze_outliers(series, name):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = series[(series < lower_bound) | (series > upper_bound)]

    return {
        'feature': name,
        'total_outliers': len(outliers),
        'outlier_percentage': len(outliers) / len(series) * 100,
        'min_outlier': outliers.min() if len(outliers) > 0 else None,
        'max_outlier': outliers.max() if len(outliers) > 0 else None
    }

def clean_saccades(saccades_df):

    if saccades_df.empty:
        return saccades_df

    df = saccades_df.copy()
    initial_count = len(df)

    df = df.drop_duplicates()
    duplicates_removed = initial_count - len(df)
    print(f"Удалено дубликатов: {duplicates_removed}")

    for col in ['start_x', 'start_y', 'end_x', 'end_y', 'duration_ms']:
        if col in df.columns:
            missing = df[col].isnull().sum()
            if missing > 0:
                if 'subject_id' in df.columns and 'task_type' in df.columns:
                    df[col] = df.groupby(['subject_id', 'task_type'])[col].transform(
                        lambda x: x.fillna(x.median())
                    )
                else:
                    df[col] = df[col].fillna(df[col].median())
                print(f"Заполнено пропусков в {col}: {missing}")

    if 'duration_ms' in df.columns:
        mask = (df['duration_ms'] >= 10) & (df['duration_ms'] <= 500)
        outliers = len(df) - mask.sum()
        df = df[mask]
        print(f"Удалено выбросов по длительности: {outliers}")

    amp_col = None
    for col in ['ampl', 'amplitude', 'amp']:
        if col in df.columns:
            amp_col = col
            break

    if amp_col:
        mask = (df[amp_col] >= 0.5) & (df[amp_col] <= 1000)
        outliers_amp = len(df) - mask.sum()
        df = df[mask]
        print(f"Удалено выбросов по амплитуде: {outliers_amp}")

    print(f"Итог: {len(df)} строк (удалено {initial_count - len(df)})")

    return df

def save_processed_data(fixations_df, saccades_df, output_dir="processed"):

    os.makedirs(output_dir, exist_ok=True)

    if not fixations_df.empty:
        fix_path = os.path.join(output_dir, "fixations_processed.csv")
        fixations_df.to_csv(fix_path, index=False)
        print(f"\nФиксации сохранены: {fix_path}")

    if not saccades_df.empty:
        sacc_path = os.path.join(output_dir, "saccades_processed.csv")
        saccades_df.to_csv(sacc_path, index=False)
        print(f"Саккады сохранены: {sacc_path}")

    stats = {}

    if not fixations_df.empty:
        stats['fixations'] = {
            'total_count': len(fixations_df),
            'unique_subjects': fixations_df['subject_id'].nunique() if 'subject_id' in fixations_df.columns else 0,
            'unique_tasks': fixations_df['task_type'].nunique() if 'task_type' in fixations_df.columns else 0,
            'mean_duration': fixations_df['duration_ms'].mean() if 'duration_ms' in fixations_df.columns else None,
        }

    if not saccades_df.empty:
        amp_col = None
        for col in ['ampl', 'amplitude', 'amp']:
            if col in saccades_df.columns:
                amp_col = col
                break

        stats['saccades'] = {
            'total_count': len(saccades_df),
            'unique_subjects': saccades_df['subject_id'].nunique() if 'subject_id' in saccades_df.columns else 0,
            'mean_duration': saccades_df['duration_ms'].mean() if 'duration_ms' in saccades_df.columns else None,
            'mean_amplitude': saccades_df[amp_col].mean() if amp_col else None,
        }

    # Сохраняем статистику в текстовый файл
    stats_path = os.path.join(output_dir, "processing_stats.txt")
    with open(stats_path, 'w') as f:
        for data_type, data_stats in stats.items():
            f.write(f"{data_type.upper()}:\n")
            for key, value in data_stats.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")

def main():
    fixations = load_fixations_data()
    saccades = load_saccades_data()

    fixations_clean = clean_fixations(fixations)
    saccades_clean = clean_saccades(saccades)

    save_processed_data(fixations_clean, saccades_clean)

if __name__ == "__main__":
    main()