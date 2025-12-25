import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
import json
import pickle
from glob import glob
import warnings
warnings.filterwarnings('ignore')

def find_nearest_fixation(x, y, fixations_df, threshold=50):
    if fixations_df.empty:
        return None

    distances = []
    for fix_idx, fix_row in fixations_df.iterrows():
        dist = np.sqrt((fix_row['fix_x'] - x)**2 + (fix_row['fix_y'] - y)**2)
        distances.append((dist, fix_idx))

    if distances:
        min_dist, nearest_idx = min(distances, key=lambda x: x[0])
        if min_dist < threshold:
            return nearest_idx
    return None

def create_graph_from_files(fixations_file, saccades_file):
    try:
        fixations = pd.read_csv(fixations_file)
        saccades = pd.read_csv(saccades_file)

        filename = Path(fixations_file).name
        print(f"\n Обработка: {filename}")
        print(f"  Фиксаций: {len(fixations)}, Саккад: {len(saccades)}")

    except Exception as e:
        print(f"Ошибка загрузки файлов: {e}")
        return None
    filename = Path(fixations_file).name
    subject_id = None
    task_type = None

    if 'Subject_' in filename:
        parts = filename.split('_')
        for part in parts:
            if part.startswith('Subject'):
                subject_id = part.replace('Subject', '').strip('_')
                break

    if 'Syllables' in filename:
        task_type = 'Syllables'
    elif 'Meaningful' in filename:
        task_type = 'Meaningful_Text'
    elif 'Pseudo' in filename:
        task_type = 'Pseudo_Text'
    else:
        for part in filename.split('_'):
            if 'T1' in part:
                task_type = 'Syllables'
            elif 'T4' in part:
                task_type = 'Meaningful_Text'
            elif 'T5' in part:
                task_type = 'Pseudo_Text'
    G = nx.DiGraph()
    graph_name = Path(fixations_file).stem.replace('_fixations', '')

    G.graph['name'] = graph_name
    G.graph['subject_id'] = subject_id
    G.graph['task_type'] = task_type
    G.graph['source_file'] = filename
    G.graph['n_fixations'] = len(fixations)
    G.graph['n_saccades'] = len(saccades)

    for idx, row in fixations.iterrows():
        G.add_node(f"fix_{idx}",
                  type="fixation",
                  x=row.get('fix_x', 0),
                  y=row.get('fix_y', 0),
                  duration=row.get('duration_ms', 0),
                  start_time=row.get('start_ms', 0),
                  end_time=row.get('end_ms', 0))

    edges_count = 0
    for idx, row in saccades.iterrows():
        start_fix = find_nearest_fixation(
            row.get('start_x', 0),
            row.get('start_y', 0),
            fixations
        )
        end_fix = find_nearest_fixation(
            row.get('end_x', 0),
            row.get('end_y', 0),
            fixations
        )

        if start_fix is not None and end_fix is not None:
            amplitude = row.get('ampl', row.get('amplitude', 0))

            G.add_edge(f"fix_{start_fix}", f"fix_{end_fix}",
                      type="saccade",
                      amplitude=amplitude,
                      duration=row.get('duration_ms', 0),
                      start_x=row.get('start_x', 0),
                      start_y=row.get('start_y', 0),
                      end_x=row.get('end_x', 0),
                      end_y=row.get('end_y', 0))
            edges_count += 1

    print(f"  Граф создан: {len(G.nodes())} узлов, {edges_count} ребер")
    return G

def calculate_graph_metrics(G):
    if G is None or len(G.nodes()) == 0:
        return {}

    metrics = {
        'graph_name': G.graph.get('name', 'unknown'),
        'subject_id': G.graph.get('subject_id', 'unknown'),
        'task_type': G.graph.get('task_type', 'unknown'),
        'n_nodes': len(G.nodes()),
        'n_edges': len(G.edges()),
    }

    if len(G.nodes()) > 0:
        metrics['density'] = nx.density(G) if len(G.nodes()) > 1 else 0
        degrees = [deg for _, deg in G.degree()]
        if degrees:
            metrics['avg_degree'] = np.mean(degrees)
            metrics['std_degree'] = np.std(degrees)
            metrics['max_degree'] = max(degrees)
            metrics['min_degree'] = min(degrees)

            hist, bins = np.histogram(degrees, bins=10)
            metrics['degree_entropy'] = -np.sum([p * np.log2(p) for p in hist/hist.sum() if p > 0])

        durations = [G.nodes[node].get('duration', 0) for node in G.nodes()]
        if durations:
            metrics['avg_fix_duration'] = np.mean(durations)
            metrics['std_fix_duration'] = np.std(durations)
            metrics['total_fix_duration'] = np.sum(durations)
            metrics['max_fix_duration'] = max(durations)
            metrics['min_fix_duration'] = min(durations)

            if metrics['avg_fix_duration'] > 0:
                metrics['duration_cv'] = metrics['std_fix_duration'] / metrics['avg_fix_duration']

        if len(G.edges()) > 0:
            distances = []
            amplitudes = []
            for u, v in G.edges():
                x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
                x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
                distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                distances.append(distance)
                if 'amplitude' in G.edges[u, v]:
                    amplitudes.append(G.edges[u, v]['amplitude'])

            if distances:
                metrics['avg_saccade_distance'] = np.mean(distances)
                metrics['std_saccade_distance'] = np.std(distances)
                metrics['max_saccade_distance'] = max(distances)
                metrics['min_saccade_distance'] = min(distances)

            if amplitudes:
                metrics['avg_saccade_amplitude'] = np.mean(amplitudes)
                metrics['std_saccade_amplitude'] = np.std(amplitudes)

        regressions = 0
        regression_pairs = []
        for u, v in G.edges():
            if G.has_edge(v, u):
                regressions += 1
                regression_pairs.append((u, v))

        metrics['n_regressions'] = regressions
        metrics['regression_ratio'] = regressions / len(G.edges()) if len(G.edges()) > 0 else 0

        try:
            if not G.is_directed():
                metrics['clustering_coefficient'] = nx.average_clustering(G)
            else:
                G_undirected = G.to_undirected()
                metrics['clustering_coefficient'] = nx.average_clustering(G_undirected)
        except:
            metrics['clustering_coefficient'] = None

        if len(G.nodes()) > 1:
            try:
                deg_centrality = nx.degree_centrality(G)
                metrics['avg_degree_centrality'] = np.mean(list(deg_centrality.values()))
                metrics['std_degree_centrality'] = np.std(list(deg_centrality.values()))

                if nx.is_weakly_connected(G):
                    betweenness = nx.betweenness_centrality(G, normalized=True)
                    metrics['avg_betweenness'] = np.mean(list(betweenness.values()))
                    metrics['std_betweenness'] = np.std(list(betweenness.values()))
            except:
                pass

        if nx.is_weakly_connected(G) and len(G.nodes()) > 1:
            try:
                metrics['avg_path_length'] = nx.average_shortest_path_length(G)
                metrics['diameter'] = nx.diameter(G)
            except:
                metrics['avg_path_length'] = None
                metrics['diameter'] = None

        if len(G.edges()) > 0:
            out_degrees = [deg for _, deg in G.out_degree()]
            if sum(out_degrees) > 0:
                probs = [d/sum(out_degrees) for d in out_degrees]
                entropy = -sum(p * np.log2(p + 1e-10) for p in probs if p > 0)
                metrics['transition_entropy'] = entropy

        if 'start_time' in G.nodes[list(G.nodes())[0]]:
            nodes = list(G.nodes())
            start_times = [G.nodes[n].get('start_time', 0) for n in nodes]
            durations = [G.nodes[n].get('duration', 0) for n in nodes]

            if start_times and durations:
                sorted_indices = np.argsort(start_times)
                sorted_durations = np.array(durations)[sorted_indices]

                if len(sorted_durations) > 1:
                    autocorr = np.corrcoef(sorted_durations[:-1], sorted_durations[1:])[0, 1]
                    metrics['duration_autocorrelation'] = autocorr

                if np.mean(sorted_durations) > 0:
                    metrics['duration_variability'] = np.std(sorted_durations) / np.mean(sorted_durations)

        xs = [G.nodes[node].get('x', 0) for node in G.nodes()]
        ys = [G.nodes[node].get('y', 0) for node in G.nodes()]

        if xs and ys:
            metrics['scan_area'] = (max(xs) - min(xs)) * (max(ys) - min(ys))
            metrics['scan_width'] = max(xs) - min(xs)
            metrics['scan_height'] = max(ys) - min(ys)

            metrics['center_x'] = np.mean(xs)
            metrics['center_y'] = np.mean(ys)

            metrics['spatial_variance'] = np.var(xs) + np.var(ys)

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
                probs = [q/total for q in quadrants]
                metrics['quadrant_entropy'] = -np.sum([p * np.log2(p + 1e-10) for p in probs if p > 0])
                metrics['quadrant_imbalance'] = max(quadrants) / total

        if len(G.edges()) > 0:
            unique_edges = len(set(G.edges()))
            metrics['edge_uniqueness'] = unique_edges / len(G.edges())

        if G.is_directed():
            in_degrees = [deg for _, deg in G.in_degree()]
            out_degrees = [deg for _, deg in G.out_degree()]
            if in_degrees and out_degrees:
                metrics['degree_asymmetry'] = np.abs(np.mean(in_degrees) - np.mean(out_degrees))
        if durations:
            hist, _ = np.histogram(durations, bins=10)
            hist = hist[hist > 0]
            if len(hist) > 1:
                probs = hist / hist.sum()
                metrics['duration_entropy'] = -np.sum(probs * np.log2(probs))

    return metrics

def save_graph(G, output_dir="graphs"):
    graph_name = G.graph.get('name', 'unknown_graph')
    graph_dir = Path(output_dir) / graph_name
    graph_dir.mkdir(parents=True, exist_ok=True)

    graphml_path = graph_dir / f"{graph_name}.graphml"
    nx.write_graphml(G, graphml_path)

    pickle_path = graph_dir / f"{graph_name}.pkl"
    with open(pickle_path, 'wb') as f:
        pickle.dump(G, f)

    metadata = {
        'name': graph_name,
        'subject_id': G.graph.get('subject_id'),
        'task_type': G.graph.get('task_type'),
        'nodes_count': len(G.nodes()),
        'edges_count': len(G.edges()),
        'metrics': calculate_graph_metrics(G)
    }

    metadata_path = graph_dir / f"{graph_name}_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Граф сохранен: {graph_name}")
    return graph_dir

def visualize_graph(G, save_path=None):
    if len(G.nodes()) == 0:
        print("Граф пуст")
        return

    plt.figure(figsize=(10, 8))
    pos = {}
    node_sizes = []
    node_colors = []

    for node in G.nodes():
        pos[node] = [G.nodes[node]['x'], -G.nodes[node]['y']]
        duration = G.nodes[node].get('duration', 100)
        node_sizes.append(min(duration / 10, 300))
        node_colors.append(duration)
    nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                                  node_color=node_colors,
                                  cmap='viridis', alpha=0.8)
    edge_colors = []
    for u, v in G.edges():
        if G.has_edge(v, u):
            edge_colors.append('red')
        else:
            edge_colors.append('gray')

    nx.draw_networkx_edges(G, pos, edge_color=edge_colors,
                          arrows=True, arrowsize=15,
                          arrowstyle='->', alpha=0.6)

    # Цветовая шкала
    plt.colorbar(nodes, label='Длительность фиксации (мс)')

    # Заголовок с метриками
    metrics = calculate_graph_metrics(G)
    title = f"Граф: {G.graph.get('name', 'unknown')}\n"
    title += f"Subject: {G.graph.get('subject_id', 'N/A')}, "
    title += f"Task: {G.graph.get('task_type', 'N/A')}\n"
    title += f"Узлов: {metrics.get('n_nodes', 0)}, "
    title += f"Ребер: {metrics.get('n_edges', 0)}, "
    title += f"Регрессий: {metrics.get('n_regressions', 0)}"

    plt.title(title)
    plt.xlabel('X координата')
    plt.ylabel('Y координата (инвертировано)')
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    Изображение сохранено: {save_path}")

    plt.show()

def process_all_files(fixations_dir="fixations", saccades_dir="saccades", output_dir="graphs"):
    os.makedirs(output_dir, exist_ok=True)
    fix_files = glob(os.path.join(fixations_dir, "*.csv"))
    print(f"Найдено файлов фиксаций: {len(fix_files)}")

    if not fix_files:
        print("Файлы фиксаций не найдены!")
        return {}, []

    all_graphs = {}
    all_metrics = []

    for i, fix_file in enumerate(fix_files):
        filename = Path(fix_file).name
        base_name = filename.replace('_fixations.csv', '')

        sacc_file = None
        possible_names = [
            os.path.join(saccades_dir, base_name + '_saccades.csv'),
            os.path.join(saccades_dir, base_name.replace('_Meaningful_Text', '_MeaningfulText') + '_saccades.csv'),
            os.path.join(saccades_dir, base_name.replace('_Pseudo_Text', '_PseudoText') + '_saccades.csv'),
            os.path.join(saccades_dir, base_name + '_saccades.csv'.replace('_Text_', '_')),
        ]

        for sacc_path in possible_names:
            if os.path.exists(sacc_path):
                sacc_file = sacc_path
                break

        if sacc_file and os.path.exists(sacc_file):
            print(f"\n[{i+1}/{len(fix_files)}] Обработка: {filename}")
            G = create_graph_from_files(fix_file, sacc_file)

            if G and len(G.nodes()) > 0:
                all_graphs[G.graph['name']] = G

                graph_dir = save_graph(G, output_dir)

                if len(all_graphs) <= 3:
                    vis_path = graph_dir / f"{G.graph['name']}.png"
                    visualize_graph(G, str(vis_path))

                metrics = calculate_graph_metrics(G)
                all_metrics.append(metrics)

                metrics_path = graph_dir / f"{G.graph['name']}_metrics.csv"
                pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    return all_graphs, all_metrics

def generate_summary_report(all_metrics, output_dir="graphs"):
    summary_df = pd.DataFrame(all_metrics)

    csv_path = Path(output_dir) / "graphs_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    report_path = Path(output_dir) / "graphs_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Всего графов: {len(summary_df)}\n")

        if 'subject_id' in summary_df.columns:
            f.write(f"Уникальных субъектов: {summary_df['subject_id'].nunique()}\n")

        if 'task_type' in summary_df.columns:
            f.write(f"Типы задач: {', '.join(summary_df['task_type'].unique())}\n\n")

        f.write("СТАТИСТИКА ПО ЗАДАЧАМ:\n")

        if 'task_type' in summary_df.columns:
            for task in summary_df['task_type'].unique():
                task_data = summary_df[summary_df['task_type'] == task]
                f.write(f"\n{task}:\n")
                f.write(f"  Количество графов: {len(task_data)}\n")
                f.write(f"  Среднее узлов: {task_data['n_nodes'].mean():.1f}\n")
                f.write(f"  Среднее ребер: {task_data['n_edges'].mean():.1f}\n")
                f.write(f"  Средняя плотность: {task_data['density'].mean():.4f}\n")
                f.write(f"  Средние регрессии: {task_data['n_regressions'].mean():.1f}\n")
                f.write(f"  Средний коэффициент регрессий: {task_data['regression_ratio'].mean():.3f}\n")

    print(f"Всего графов: {len(summary_df)}")
    print(f"Среднее узлов на граф: {summary_df['n_nodes'].mean():.1f}")
    print(f"Среднее ребер на граф: {summary_df['n_edges'].mean():.1f}")
    print(f"Средняя плотность: {summary_df['density'].mean():.4f}")
    print(f"Среднее регрессий: {summary_df['n_regressions'].mean():.1f}")
    print(f"Средний коэффициент регрессий: {summary_df['regression_ratio'].mean():.3f}")

    key_metrics = ['regression_ratio', 'n_regressions', 'duration_variability',
                   'transition_entropy', 'spatial_variance', 'quadrant_imbalance']

    for metric in key_metrics:
        if metric in summary_df.columns:
            mean_val = summary_df[metric].mean()
            std_val = summary_df[metric].std()
            print(f"  {metric}: {mean_val:.3f} ± {std_val:.3f}")

    if 'task_type' in summary_df.columns:
        print("\nПО ЗАДАЧАМ:")
        for task in summary_df['task_type'].unique():
            task_data = summary_df[summary_df['task_type'] == task]
            print(f"  {task}: {len(task_data)} графов, "
                  f"узлы: {task_data['n_nodes'].mean():.1f}, "
                  f"ребра: {task_data['n_edges'].mean():.1f}, "
                  f"регрессии: {task_data['n_regressions'].mean():.1f}")

    return summary_df

def main():

    FIXATIONS_DIR = "data/fixations"  # папка с файлами фиксаций
    SACCADES_DIR = "data/saccades"    # папка с файлами саккад
    OUTPUT_DIR = "graphs"

    all_graphs, all_metrics = process_all_files(FIXATIONS_DIR, SACCADES_DIR, OUTPUT_DIR)

    if all_metrics:
        summary_df = generate_summary_report(all_metrics, OUTPUT_DIR)

        print(f"Создано графов: {len(all_graphs)}")
        print(f"Извлечено метрик: {len(all_metrics[0]) if all_metrics else 0} на граф")

        return all_graphs, summary_df

if __name__ == "__main__":
    all_graphs, summary_df = main()