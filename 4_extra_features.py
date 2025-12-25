import pandas as pd
import numpy as np
import networkx as nx
import os
from pathlib import Path
import pickle
import json
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


def load_all_graphs(graphs_dir="graphs"):
    graphs = {}

    for graph_dir in Path(graphs_dir).iterdir():
        if graph_dir.is_dir():
            graph_name = graph_dir.name
            pkl_path = graph_dir / f"{graph_name}.pkl"

            if pkl_path.exists():
                try:
                    with open(pkl_path, 'rb') as f:
                        G = pickle.load(f)
                        graphs[graph_name] = G
                except Exception as e:
                    print(f"Ошибка загрузки {graph_name}: {e}")

    print(f"Загружено графов: {len(graphs)}")
    return graphs


def extract_basic_graph_features(G):
    if G is None or len(G.nodes()) == 0:
        return {}

    features = {
        'graph_name': G.graph.get('name', 'unknown'),
        'subject_id': G.graph.get('subject_id', 'unknown'),
        'task_type': G.graph.get('task_type', 'unknown'),
    }

    features['n_nodes'] = len(G.nodes())
    features['n_edges'] = len(G.edges())
    features['edge_node_ratio'] = len(G.edges()) / max(1, len(G.nodes()))
    features['density'] = nx.density(G) if len(G.nodes()) > 1 else 0

    if G.is_directed():
        G_undirected = G.to_undirected()
        features['is_connected'] = 1 if nx.is_connected(G_undirected) else 0
        features['n_components'] = nx.number_connected_components(G_undirected)

    if len(G.nodes()) > 0:
        degrees = [deg for _, deg in G.degree()]
        in_degrees = [deg for _, deg in G.in_degree()] if G.is_directed() else degrees
        out_degrees = [deg for _, deg in G.out_degree()] if G.is_directed() else degrees

        features['avg_degree'] = np.mean(degrees)
        features['std_degree'] = np.std(degrees)
        features['degree_skew'] = stats.skew(degrees)
        features['degree_kurtosis'] = stats.kurtosis(degrees)

        if G.is_directed():
            features['in_out_degree_ratio'] = np.mean(in_degrees) / max(1, np.mean(out_degrees))
            features['degree_assortativity'] = nx.degree_assortativity_coefficient(G)

    durations = [G.nodes[node].get('duration', 0) for node in G.nodes()]
    if durations:
        features['avg_fix_duration'] = np.mean(durations)
        features['std_fix_duration'] = np.std(durations)
        features['total_fix_duration'] = np.sum(durations)
        features['fix_duration_skew'] = stats.skew(durations)
        features['fix_duration_kurtosis'] = stats.kurtosis(durations)
        features['fix_duration_cv'] = np.std(durations) / np.mean(durations) if np.mean(durations) > 0 else 0

        features['fix_duration_q25'] = np.percentile(durations, 25)
        features['fix_duration_q75'] = np.percentile(durations, 75)
        features['fix_duration_iqr'] = features['fix_duration_q75'] - features['fix_duration_q25']

    if 'x' in G.nodes[list(G.nodes())[0]]:
        xs = [G.nodes[node]['x'] for node in G.nodes()]
        ys = [G.nodes[node]['y'] for node in G.nodes()]

        features['avg_x'] = np.mean(xs)
        features['avg_y'] = np.mean(ys)
        features['std_x'] = np.std(xs)
        features['std_y'] = np.std(ys)

        features['scan_width'] = max(xs) - min(xs) if xs else 0
        features['scan_height'] = max(ys) - min(ys) if ys else 0
        features['scan_area'] = features['scan_width'] * features['scan_height'] if features['scan_width'] > 0 and \
                                                                                    features['scan_height'] > 0 else 0

        features['spatial_variance'] = np.var(xs) + np.var(ys) if xs and ys else 0
        features['spatial_cov'] = np.cov(xs, ys)[0, 1] if len(xs) > 1 and len(ys) > 1 else 0

    return features


def extract_advanced_graph_features(G):
    features = {}

    if G is None or len(G.nodes()) < 2:
        return features
    regressions = 0
    forward_edges = 0
    backward_edges = 0
    nodes_by_time = list(G.nodes())
    if 'start_time' in G.nodes[list(G.nodes())[0]]:
        nodes_by_time = sorted(G.nodes(), key=lambda n: G.nodes[n].get('start_time', 0))

    for u, v in G.edges():
        if G.has_edge(v, u):
            regressions += 1
            try:
                u_idx = nodes_by_time.index(u) if u in nodes_by_time else 0
                v_idx = nodes_by_time.index(v) if v in nodes_by_time else 0
                if v_idx < u_idx:
                    backward_edges += 1
                else:
                    forward_edges += 1
            except:
                pass

    features['n_regressions'] = regressions
    features['regression_ratio'] = regressions / max(1, len(G.edges()))
    features['backward_edge_ratio'] = backward_edges / max(1, len(G.edges()))
    features['forward_edge_ratio'] = forward_edges / max(1, len(G.edges()))

    try:
        deg_centrality = nx.degree_centrality(G)
        features['avg_degree_centrality'] = np.mean(list(deg_centrality.values()))
        features['std_degree_centrality'] = np.std(list(deg_centrality.values()))
        betweenness = nx.betweenness_centrality(G, normalized=True)
        features['avg_betweenness'] = np.mean(list(betweenness.values()))
        features['max_betweenness'] = max(betweenness.values()) if betweenness else 0
        closeness = nx.closeness_centrality(G)
        features['avg_closeness'] = np.mean(list(closeness.values()))
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
        features['avg_eigenvector'] = np.mean(list(eigenvector.values()))
    except Exception as e:
        pass
        
    try:
        if not G.is_directed():
            features['clustering_coefficient'] = nx.average_clustering(G)
            features['transitivity'] = nx.transitivity(G)
        else:
            G_undirected = G.to_undirected()
            features['clustering_coefficient'] = nx.average_clustering(G_undirected)
            features['transitivity'] = nx.transitivity(G_undirected)
    except:
        features['clustering_coefficient'] = 0
        features['transitivity'] = 0

    if len(G.edges()) > 0:
        degree_hist, _ = np.histogram([deg for _, deg in G.degree()], bins=10)
        degree_hist = degree_hist[degree_hist > 0]
        if len(degree_hist) > 1:
            probs = degree_hist / degree_hist.sum()
            features['degree_entropy'] = -np.sum(probs * np.log2(probs))

        out_degrees = [deg for _, deg in G.out_degree()]
        if sum(out_degrees) > 0:
            probs = [d / sum(out_degrees) for d in out_degrees]
            features['transition_entropy'] = -sum(p * np.log2(p + 1e-10) for p in probs if p > 0)

    if 'x' in G.nodes[list(G.nodes())[0]]:
        xs = [G.nodes[node]['x'] for node in G.nodes()]
        ys = [G.nodes[node]['y'] for node in G.nodes()]

        if xs and ys:
            x_median = np.median(xs)
            y_median = np.median(ys)

            quadrants = [0, 0, 0, 0]

            for x, y in zip(xs, ys):
                if x < x_median and y < y_median:
                    quadrants[0] += 1
                elif x >= x_median and y < y_median:
                    quadrants[1] += 1
                elif x < x_median and y >= y_median:
                    quadrants[2] += 1
                else:
                    quadrants[3] += 1

            total = sum(quadrants)
            if total > 0:
                probs = [q / total for q in quadrants]
                features['quadrant_entropy'] = stats.entropy(probs)
                features['quadrant_imbalance'] = max(quadrants) / total
                features['quadrant_concentration'] = 1 - features['quadrant_entropy'] / np.log2(4)

    if 'start_time' in G.nodes[list(G.nodes())[0]]:
        nodes = list(G.nodes())
        start_times = [G.nodes[n].get('start_time', 0) for n in nodes]
        durations = [G.nodes[n].get('duration', 0) for n in nodes]

        if start_times and durations:
            sorted_indices = np.argsort(start_times)
            sorted_durations = np.array(durations)[sorted_indices]

            if len(sorted_durations) > 2:
                autocorr = np.corrcoef(sorted_durations[:-1], sorted_durations[1:])[0, 1]
                features['duration_autocorrelation'] = autocorr

            time_intervals = np.diff(np.sort(start_times))
            if len(time_intervals) > 0:
                features['time_interval_cv'] = np.std(time_intervals) / np.mean(time_intervals) if np.mean(
                    time_intervals) > 0 else 0
                features['time_interval_entropy'] = stats.entropy(np.histogram(time_intervals, bins=10)[0] + 1)

    return features


def extract_saccade_features(G):
    features = {}

    if G is None or len(G.edges()) == 0:
        return features

    distances = []
    angles = []
    durations = []
    amplitudes = []

    for u, v in G.edges():
        x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
        x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']

        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        distances.append(distance)
        angle = np.arctan2(y2 - y1, x2 - x1)
        angles.append(angle)

        if 'duration' in G.edges[u, v]:
            durations.append(G.edges[u, v]['duration'])

        if 'amplitude' in G.edges[u, v]:
            amplitudes.append(G.edges[u, v]['amplitude'])

    if distances:
        features['avg_saccade_distance'] = np.mean(distances)
        features['std_saccade_distance'] = np.std(distances)
        features['max_saccade_distance'] = max(distances)
        features['saccade_distance_cv'] = np.std(distances) / np.mean(distances) if np.mean(distances) > 0 else 0

        features['saccade_distance_q25'] = np.percentile(distances, 25)
        features['saccade_distance_q75'] = np.percentile(distances, 75)

    if angles:
        angles_deg = np.degrees(angles)
        features['avg_saccade_angle'] = np.mean(angles_deg)
        features['std_saccade_angle'] = np.std(angles_deg)
        horizontal = sum(abs(angle) < np.pi / 4 or abs(angle) > 3 * np.pi / 4 for angle in angles)
        vertical = sum(np.pi / 4 <= abs(angle) <= 3 * np.pi / 4 for angle in angles)
        total = len(angles)
        features['horizontal_saccade_ratio'] = horizontal / total if total > 0 else 0
        features['vertical_saccade_ratio'] = vertical / total if total > 0 else 0

    if durations:
        features['avg_saccade_duration'] = np.mean(durations)
        features['std_saccade_duration'] = np.std(durations)

    if amplitudes:
        features['avg_saccade_amplitude'] = np.mean(amplitudes)
        features['std_saccade_amplitude'] = np.std(amplitudes)

    if len(distances) > 2:
        features['saccade_distance_autocorr'] = np.corrcoef(distances[:-1], distances[1:])[0, 1] if len(
            distances) > 1 else 0
        long_short_alternations = 0
        for i in range(len(distances) - 1):
            if (distances[i] > np.median(distances)) != (distances[i + 1] > np.median(distances)):
                long_short_alternations += 1
        features['saccade_alternation_ratio'] = long_short_alternations / (len(distances) - 1) if len(
            distances) > 1 else 0

    return features


def extract_complexity_features(G):
    features = {}

    if G is None or len(G.nodes()) < 3:
        return features

    if not G.is_directed():
        G_undirected = G.to_undirected()
        features['avg_shortest_path_length'] = nx.average_shortest_path_length(G_undirected) if nx.is_connected(
            G_undirected) else 0
        features['graph_diameter'] = nx.diameter(G_undirected) if nx.is_connected(G_undirected) else 0
    if nx.is_weakly_connected(G):
        features['global_efficiency'] = nx.global_efficiency(G.to_undirected())
        features['local_efficiency'] = nx.local_efficiency(G.to_undirected())

    if len(G.nodes()) > 5:
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(G.to_undirected()))
        features['n_communities'] = len(communities)
        features['modularity'] = nx.algorithms.community.modularity(G.to_undirected(), communities)
        if communities:
            community_sizes = [len(c) for c in communities]
            features['avg_community_size'] = np.mean(community_sizes)
            features['community_size_std'] = np.std(community_sizes)

    node_visit_counts = {}

    for node in G.nodes():
        node_visit_counts[node] = 0
    for node in G.nodes():
        node_visit_counts[node] = G.in_degree(node) if G.is_directed() else G.degree(node)

    revisits = sum(1 for count in node_visit_counts.values() if count > 1)
    features['revisit_fraction'] = revisits / len(G.nodes()) if len(G.nodes()) > 0 else 0

    return features


def extract_all_features_for_graph(G):
    features = {}

    basic_features = extract_basic_graph_features(G)
    features.update(basic_features)

    advanced_features = extract_advanced_graph_features(G)
    features.update(advanced_features)

    saccade_features = extract_saccade_features(G)
    features.update(saccade_features)

    complexity_features = extract_complexity_features(G)
    features.update(complexity_features)

    return features


def extract_features_for_all_graphs(graphs_dict):
    all_features = []

    for i, (graph_name, G) in enumerate(graphs_dict.items()):
        print(f"[{i + 1}/{len(graphs_dict)}] Обработка графа: {graph_name}")

        features = extract_all_features_for_graph(G)

        if features:
            all_features.append(features)
            print(f"  Извлечено признаков: {len(features)}")

    if all_features:
        features_df = pd.DataFrame(all_features)
        print(f"\nВсего обработано графов: {len(all_features)}")
        print(f"Всего признаков: {len(features_df.columns)}")

        os.makedirs("features", exist_ok=True)
        features_path = "features/all_graph_features_extended.csv"
        features_df.to_csv(features_path, index=False)

        features_description = {}
        for col in features_df.columns:
            if pd.api.types.is_numeric_dtype(features_df[col]):
                features_description[col] = {
                    'type': str(features_df[col].dtype),
                    'mean': float(features_df[col].mean()),
                    'std': float(features_df[col].std()),
                    'min': float(features_df[col].min()),
                    'max': float(features_df[col].max()),
                    'missing': int(features_df[col].isnull().sum())
                }

        desc_path = "features/features_description_extended.json"
        with open(desc_path, 'w') as f:
            json.dump(features_description, f, indent=2)

        return features_df
    else:
        return pd.DataFrame()


def analyze_features_correlations(features_df):
    if features_df.empty:
        return

    numeric_cols = features_df.select_dtypes(include=[np.number]).columns
    numeric_df = features_df[numeric_cols]

    corr_matrix = numeric_df.corr()
    strong_correlations = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.8:
                strong_correlations.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_val
                ))

    if strong_correlations:
        print("Сильно коррелированные признаки (|r| > 0.8):")
        for feat1, feat2, corr in strong_correlations[:20]:
            print(f"  {feat1} ↔ {feat2}: {corr:.3f}")
    else:
        print("Нет сильно коррелированных признаков")

    corr_path = "features/correlation_matrix_extended.csv"
    corr_matrix.to_csv(corr_path)

    return corr_matrix


def main():
    graphs = load_all_graphs("graphs")
    features_df = extract_features_for_all_graphs(graphs)

    if features_df.empty:
        return

    analyze_features_correlations(features_df)

    print(f"Всего графов: {len(features_df)}")
    print(f"Всего признаков: {len(features_df.columns)}")

    if 'task_type' in features_df.columns:
        print("\nРаспределение по задачам:")
        for task in features_df['task_type'].unique():
            count = (features_df['task_type'] == task).sum()
            print(f"  {task}: {count} графов")

    key_features = ['n_nodes', 'n_edges', 'density', 'avg_degree',
                    'avg_fix_duration', 'std_fix_duration', 'n_regressions',
                    'regression_ratio', 'clustering_coefficient',
                    'transition_entropy', 'quadrant_imbalance']

    print("\nСтатистика основных признаков:")
    for feat in key_features:
        if feat in features_df.columns:
            mean_val = features_df[feat].mean()
            std_val = features_df[feat].std()
            min_val = features_df[feat].min()
            max_val = features_df[feat].max()
            print(f"  {feat}: {mean_val:.2f} ± {std_val:.2f} (min={min_val:.2f}, max={max_val:.2f})")

    return features_df


if __name__ == "__main__":
    features_df = main()