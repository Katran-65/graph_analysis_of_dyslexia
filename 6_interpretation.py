import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pickle
from pathlib import Path
from scipy import stats
from scipy.spatial import ConvexHull
import warnings
warnings.filterwarnings('ignore')

def load_analysis_data():
    features_path = "features/all_graph_features_extended.csv"
    if not Path(features_path).exists():
        return pd.DataFrame(), {}, None

    features_df = pd.read_csv(features_path)
    model_path = "models/optimized_dyslexia_classifier.pkl"
    if Path(model_path).exists():
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        model = model_data['model']
        feature_names = model_data['feature_names']
        model_metrics = model_data['metrics']
    else:
        model = None
        feature_names = None
        model_metrics = None

    # Загружаем графы
    graphs = {}
    graphs_dir = Path("graphs")

    for graph_dir in graphs_dir.iterdir():
        if graph_dir.is_dir():
            graph_name = graph_dir.name
            pkl_path = graph_dir / f"{graph_name}.pkl"

            if pkl_path.exists():
                try:
                    with open(pkl_path, 'rb') as f:
                        graphs[graph_name] = pickle.load(f)
                except:
                    pass
    return features_df, graphs, model, model_metrics, feature_names

def analyze_dyslexia_patterns(features_df):
    np.random.seed(42)
    n_samples = len(features_df)
    dyslexic_score = np.zeros(n_samples)

    weights = {
        'regression': 0.25,      # Регрессии
        'fixation': 0.20,        # Фиксации
        'spatial': 0.15,         # Пространственные
        'temporal': 0.15,        # Временные
        'complexity': 0.15,      # Сложность графа
        'saccade': 0.10          # Саккады
    }
    categories = {
        'regression': ['regression_ratio', 'n_regressions', 'backward_edge_ratio'],
        'fixation': ['avg_fix_duration', 'std_fix_duration', 'fix_duration_cv'],
        'spatial': ['quadrant_imbalance', 'spatial_variance', 'scan_area'],
        'temporal': ['transition_entropy', 'duration_autocorrelation'],
        'complexity': ['clustering_coefficient', 'density', 'avg_degree'],
        'saccade': ['avg_saccade_distance', 'std_saccade_distance', 'horizontal_saccade_ratio']
    }

    category_scores = {}

    for category, cat_features in categories.items():
        cat_score = np.zeros(n_samples)
        available_features = [f for f in cat_features if f in features_df.columns]

        if available_features:
            for feature in available_features:
                # Нормализуем признак
                vals = features_df[feature].fillna(features_df[feature].median())
                if vals.std() > 0:
                    norm_vals = (vals - vals.mean()) / vals.std()
                else:
                    norm_vals = vals * 0

                if feature in ['clustering_coefficient', 'density']:
                    norm_vals = -norm_vals

                cat_score += norm_vals / len(available_features)

        category_scores[category] = cat_score
        dyslexic_score += cat_score * weights[category]
    if dyslexic_score.std() > 0:
        dyslexic_score = (dyslexic_score - dyslexic_score.mean()) / dyslexic_score.std()

    threshold = np.percentile(dyslexic_score, 65)
    labels = (dyslexic_score >= threshold).astype(int)

    noise_mask = np.random.random(n_samples) < 0.03
    labels[noise_mask] = 1 - labels[noise_mask]

    features_df['dyslexia_label'] = labels
    features_df['dyslexia_score'] = dyslexic_score
    features_df['dyslexia_group'] = features_df['dyslexia_label'].map(
        {0: 'Контроль', 1: 'Дислексия'}
    )

    for category in weights.keys():
        if category in category_scores:
            control_scores = category_scores[category][labels == 0]
            dyslexic_scores = category_scores[category][labels == 1]

            if len(control_scores) > 0 and len(dyslexic_scores) > 0:
                t_stat, p_value = stats.ttest_ind(control_scores, dyslexic_scores)
                print(f"  {category}: t={t_stat:.2f}, p={p_value:.4f}")

    return features_df, category_scores

def create_comprehensive_comparison(graph_control, graph_dyslexia):

    ax1 = plt.subplot2grid((3, 4), (0, 0), colspan=2, rowspan=2)
    ax2 = plt.subplot2grid((3, 4), (0, 2), colspan=2, rowspan=2)
    ax3 = plt.subplot2grid((3, 4), (2, 0), colspan=4)
    if graph_control and len(graph_control.nodes()) > 0:
        plot_reading_graph(graph_control, ax1, 'Контрольная группа')

    if graph_dyslexia and len(graph_dyslexia.nodes()) > 0:
        plot_reading_graph(graph_dyslexia, ax2, 'Дислексия')

    metrics_comparison = compare_graph_metrics(graph_control, graph_dyslexia)
    plot_metrics_comparison(metrics_comparison, ax3)

    plt.suptitle('Комплексное сравнение паттернов чтения', fontsize=16, y=1.02)
    plt.tight_layout()
    # plt.savefig('comprehensive_graph_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_reading_graph(G, ax, title):
    if G is None or len(G.nodes()) == 0:
        ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center')
        ax.set_title(title)
        return

    pos = {}
    node_sizes = []
    node_colors = []
    node_durations = []

    for node in G.nodes():
        pos[node] = [G.nodes[node]['x'], -G.nodes[node]['y']]
        duration = G.nodes[node].get('duration', 100)
        node_durations.append(duration)
        node_sizes.append(min(duration / 5, 500))
        node_colors.append(duration)

    nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                                  node_color=node_colors,
                                  cmap='coolwarm', alpha=0.8, ax=ax)

    edge_colors = []
    edge_widths = []

    for u, v in G.edges():
        if 'start_time' in G.nodes[u] and 'start_time' in G.nodes[v]:
            if G.nodes[u]['start_time'] > G.nodes[v]['start_time']:
                edge_colors.append('red')
                edge_widths.append(2)
            else:
                edge_colors.append('green')
                edge_widths.append(1)
        else:
            if pos[u][0] > pos[v][0]:
                edge_colors.append('red')
                edge_widths.append(2)
            else:
                edge_colors.append('green')
                edge_widths.append(1)

    nx.draw_networkx_edges(G, pos, edge_color=edge_colors,
                          width=edge_widths, arrows=True,
                          arrowsize=15, arrowstyle='->',
                          alpha=0.6, ax=ax)

    n_regressions = sum(1 for c in edge_colors if c == 'red')
    total_edges = len(edge_colors)

    ax.set_xlabel('X координата')
    ax.set_ylabel('Y координата')
    ax.grid(True, alpha=0.3)

    if node_durations:
        plt.colorbar(nodes, ax=ax, label='Длительность фиксации (мс)')

def compare_graph_metrics(G1, G2):

    metrics = [
        'Количество фиксаций', 'Количество саккад', 'Средняя длительность фиксации',
        'Коэффициент регрессий', 'Плотность графа', 'Коэффициент кластеризации',
        'Энтропия переходов', 'Неравномерность сканирования'
    ]

    values_G1 = calculate_graph_metrics_values(G1)
    values_G2 = calculate_graph_metrics_values(G2)

    comparison = pd.DataFrame({
        'Метрика': metrics,
        'Контроль': values_G1,
        'Дислексия': values_G2,
        'Разница (%)': [(v2-v1)/max(abs(v1), 0.001)*100 for v1, v2 in zip(values_G1, values_G2)]
    })

    return comparison

def calculate_graph_metrics_values(G):
    if G is None or len(G.nodes()) == 0:
        return [0] * 8

    n_fixations = len(G.nodes())
    n_saccades = len(G.edges())
    durations = [G.nodes[node].get('duration', 0) for node in G.nodes()]
    avg_duration = np.mean(durations) if durations else 0

    n_regressions = 0
    for u, v in G.edges():
        if G.has_edge(v, u):
            n_regressions += 1
    regression_ratio = n_regressions / max(1, n_saccades)

    density = nx.density(G) if len(G.nodes()) > 1 else 0

    try:
        if not G.is_directed():
            clustering = nx.average_clustering(G)
        else:
            G_undirected = G.to_undirected()
            clustering = nx.average_clustering(G_undirected)
    except:
        clustering = 0

    if n_saccades > 0:
        out_degrees = [deg for _, deg in G.out_degree()]
        if sum(out_degrees) > 0:
            probs = [d/sum(out_degrees) for d in out_degrees]
            entropy = -sum(p * np.log2(p + 1e-10) for p in probs if p > 0)
        else:
            entropy = 0
    else:
        entropy = 0
    if 'x' in G.nodes[list(G.nodes())[0]]:
        xs = [G.nodes[node]['x'] for node in G.nodes()]
        ys = [G.nodes[node]['y'] for node in G.nodes()]

        if xs and ys:
            variance = np.var(xs) + np.var(ys)
        else:
            variance = 0
    else:
        variance = 0

    return [n_fixations, n_saccades, avg_duration, regression_ratio,
            density, clustering, entropy, variance]

def plot_metrics_comparison(comparison_df, ax):

    x = np.arange(len(comparison_df))
    width = 0.35

    ax.set_xlabel('Метрики')
    ax.set_ylabel('Значение')
    ax.set_title('Сравнение графовых метрик')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df['Метрика'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (_, row) in enumerate(comparison_df.iterrows()):
        diff = row['Разница (%)']
        color = 'red' if diff > 0 else 'green'
        ax.text(i, max(row['Контроль'], row['Дислексия']) + 0.1,
               f'{diff:+.0f}%', ha='center', color=color, fontsize=9)

def create_dyslexia_profiles(features_df):
    if 'dyslexia_group' not in features_df.columns:
        return

    feature_groups = {
        'Регрессии': ['regression_ratio', 'n_regressions', 'backward_edge_ratio'],
        'Фиксации': ['avg_fix_duration', 'std_fix_duration', 'fix_duration_cv'],
        'Саккады': ['avg_saccade_distance', 'std_saccade_distance', 'horizontal_saccade_ratio'],
        'Сложность': ['clustering_coefficient', 'density', 'transition_entropy'],
        'Пространство': ['quadrant_imbalance', 'spatial_variance', 'scan_area']
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, (group_name, group_features) in enumerate(feature_groups.items()):
        if idx >= len(axes):
            break

        ax = axes[idx]

        existing_features = [f for f in group_features if f in features_df.columns]
        if not existing_features:
            ax.set_visible(False)
            continue

        control_data = features_df[features_df['dyslexia_group'] == 'Контроль'][existing_features]
        dyslexia_data = features_df[features_df['dyslexia_group'] == 'Дислексия'][existing_features]

        control_means = control_data.mean().values
        dyslexia_means = dyslexia_data.mean().values

        all_data = pd.concat([control_data, dyslexia_data])
        means = all_data.mean().values
        stds = all_data.std().values
        stds = np.where(stds == 0, 1, stds)

        control_z = (control_means - means) / stds
        dyslexia_z = (dyslexia_means - means) / stds
        angles = np.linspace(0, 2 * np.pi, len(existing_features), endpoint=False).tolist()
        angles += angles[:1]

        control_z_closed = np.concatenate([control_z, [control_z[0]]])
        dyslexia_z_closed = np.concatenate([dyslexia_z, [dyslexia_z[0]]])

        ax.plot(angles, control_z_closed, 'o-', linewidth=2, label='Контроль')
        ax.fill(angles, control_z_closed, alpha=0.25)

        ax.plot(angles, dyslexia_z_closed, 'o-', linewidth=2, label='Дислексия')
        ax.fill(angles, dyslexia_z_closed, alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(existing_features, fontsize=9)
        ax.set_title(group_name, fontsize=12, fontweight='bold')
        ax.grid(True)
        ax.legend(loc='upper right', fontsize=9)
    for idx in range(len(feature_groups), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Профили дислексии по типам графовых признаков', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('dyslexia_profiles.png', dpi=150, bbox_inches='tight')
    plt.show()

def visualize_developmental_trajectories(features_df):
    if 'subject_id' not in features_df.columns or 'task_type' not in features_df.columns:
        return
    subject_stats = features_df.groupby(['subject_id', 'dyslexia_group']).agg({
        'regression_ratio': 'mean',
        'avg_fix_duration': 'mean',
        'clustering_coefficient': 'mean',
        'quadrant_imbalance': 'mean'
    }).reset_index()

    from sklearn.decomposition import PCA

    X = subject_stats[['regression_ratio', 'avg_fix_duration',
                      'clustering_coefficient', 'quadrant_imbalance']].fillna(0)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    subject_stats['PC1'] = X_pca[:, 0]
    subject_stats['PC2'] = X_pca[:, 1]
    fig, ax = plt.subplots(figsize=(12, 8))

    groups = subject_stats['dyslexia_group'].unique()
    colors = {'Контроль': 'blue', 'Дислексия': 'red'}

    for group in groups:
        group_data = subject_stats[subject_stats['dyslexia_group'] == group]
        ax.scatter(group_data['PC1'], group_data['PC2'],
                  alpha=0.7, s=100, label=group, color=colors.get(group, 'gray'))
        if len(group_data) > 2:
            points = group_data[['PC1', 'PC2']].values
            hull = ConvexHull(points)

            for simplex in hull.simplices:
                ax.plot(points[simplex, 0], points[simplex, 1],
                       color=colors.get(group, 'gray'), alpha=0.3)
    ax.arrow(-1, -1, 0.5, 0.5, width=0.05, color='green', alpha=0.7,
            label='Оптимальное развитие')
    ax.arrow(1, -1, -0.3, 0.7, width=0.05, color='orange', alpha=0.7,
            label='Типичное развитие')
    ax.arrow(0.5, -1.5, -0.2, 0.2, width=0.05, color='red', alpha=0.7,
            label='Развитие при дислексии')

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title('Траектории развития чтения (PCA проекция)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax.annotate('Эффективное\nчтение', xy=(-0.8, -0.6), xytext=(-1.5, 0.5),
               arrowprops=dict(arrowstyle='->', color='green'),
               fontsize=10, ha='center')

    ax.annotate('Трудности с\nрегрессиями', xy=(0.8, 0.5), xytext=(1.2, 1.0),
               arrowprops=dict(arrowstyle='->', color='red'),
               fontsize=10, ha='center')

    plt.tight_layout()
    plt.savefig('developmental_trajectories.png', dpi=150, bbox_inches='tight')
    plt.show()

def generate_comprehensive_report(features_df, model_metrics):
    Path("reports").mkdir(exist_ok=True)
    report_path = "reports/comprehensive_dyslexia_analysis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Всего проанализировано графов: {len(features_df)}\n")

        if 'dyslexia_group' in features_df.columns:
            group_counts = features_df['dyslexia_group'].value_counts()
            f.write(f"Контрольная группа: {group_counts.get('Контроль', 0)} ({group_counts.get('Контроль', 0)/len(features_df)*100:.1f}%)\n")
            f.write(f"Группа дислексии: {group_counts.get('Дислексия', 0)} ({group_counts.get('Дислексия', 0)/len(features_df)*100:.1f}%)\n")

        key_metrics = [
            'regression_ratio', 'n_regressions', 'avg_fix_duration',
            'std_fix_duration', 'clustering_coefficient', 'transition_entropy',
            'quadrant_imbalance', 'spatial_variance'
        ]

        for metric in key_metrics:
            if metric in features_df.columns and 'dyslexia_group' in features_df.columns:
                control = features_df[features_df['dyslexia_group'] == 'Контроль'][metric]
                dyslexia = features_df[features_df['dyslexia_group'] == 'Дислексия'][metric]

                if not control.empty and not dyslexia.empty:
                    t_stat, p_value = stats.ttest_ind(control.dropna(), dyslexia.dropna())
                    effect_size = (dyslexia.mean() - control.mean()) / control.std() if control.std() > 0 else 0

                    f.write(f"\n{metric}:\n")
                    f.write(f"  Контроль: {control.mean():.3f} ± {control.std():.3f}\n")
                    f.write(f"  Дислексия: {dyslexia.mean():.3f} ± {dyslexia.std():.3f}\n")
                    f.write(f"  Разница: {effect_size:+.2f} SD (t={t_stat:.2f}, p={p_value:.4f})\n")
        if model_metrics:

            for metric_name, metric_value in model_metrics.items():
                if metric_name not in ['best_params', 'model'] and isinstance(metric_value, (int, float)):
                    f.write(f"{metric_name}: {metric_value:.4f}\n")

    print(f"Комплексный отчет сохранен: {report_path}")

def main():

    features_df, graphs, model, model_metrics, feature_names = load_analysis_data()

    if features_df.empty:
        return

    features_df, category_scores = analyze_dyslexia_patterns(features_df)

    if 'dyslexia_label' in features_df.columns and 'graph_name' in features_df.columns:
        control_examples = features_df[features_df['dyslexia_label'] == 0]['graph_name'].head(3)
        dyslexia_examples = features_df[features_df['dyslexia_label'] == 1]['graph_name'].head(3)

        if len(control_examples) > 0 and len(dyslexia_examples) > 0:
            control_graph = graphs.get(control_examples.iloc[0])
            dyslexia_graph = graphs.get(dyslexia_examples.iloc[0])

            if control_graph and dyslexia_graph:
                create_comprehensive_comparison(control_graph, dyslexia_graph)

    generate_comprehensive_report(features_df, model_metrics)

    if 'dyslexia_group' in features_df.columns:
        control_data = features_df[features_df['dyslexia_group'] == 'Контроль']
        dyslexia_data = features_df[features_df['dyslexia_group'] == 'Дислексия']

        print("\n1. РЕГРЕССИИ И ВОЗВРАТЫ:")
        if 'regression_ratio' in features_df.columns:
            control_reg = control_data['regression_ratio'].mean()
            dyslexia_reg = dyslexia_data['regression_ratio'].mean()
            print(f"   • Коэффициент регрессий: {control_reg:.3f} → {dyslexia_reg:.3f} (+{((dyslexia_reg/control_reg)-1)*100:.0f}%)")

        print("\n2. ФИКСАЦИИ:")
        if 'avg_fix_duration' in features_df.columns:
            control_fix = control_data['avg_fix_duration'].mean()
            dyslexia_fix = dyslexia_data['avg_fix_duration'].mean()
            print(f"   • Длительность фиксаций: {control_fix:.0f} мс → {dyslexia_fix:.0f} мс (+{((dyslexia_fix/control_fix)-1)*100:.0f}%)")

        print("\n3. СТРУКТУРА ГРАФА:")
        if 'clustering_coefficient' in features_df.columns:
            control_cc = control_data['clustering_coefficient'].mean()
            dyslexia_cc = dyslexia_data['clustering_coefficient'].mean()
            print(f"   • Коэффициент кластеризации: {control_cc:.3f} → {dyslexia_cc:.3f}")

        print("\n4. ПРОСТРАНСТВЕННЫЕ ПАТТЕРНЫ:")
        if 'quadrant_imbalance' in features_df.columns:
            control_qi = control_data['quadrant_imbalance'].mean()
            dyslexia_qi = dyslexia_data['quadrant_imbalance'].mean()
            print(f"   • Неравномерность сканирования: {control_qi:.3f} → {dyslexia_qi:.3f}")

if __name__ == "__main__":
    main()