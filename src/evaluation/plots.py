"""Render experiment charts from the persisted evaluation and training CSVs."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import accumulate
from math import isfinite, nan
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from textwrap import fill


EVALUATION_FILES = ("f1_scores", "temporal_metrics", "evaluation_round_timing")
GRANULARITY_LABELS = {"flow": "Fluxo", "window": "Janela"}
QUALITY_METRICS = (
    ("F1", "f1_score"),
    ("Precisão", "precision"),
    ("Recall", "recall"),
    ("Falsos positivos em benignos", "benign_fpr"),
)


def _read_csv(path):
    if path is None or not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _values_by_round(rows, column, scale=1, aggregate=mean):
    values = defaultdict(list)
    for row in rows:
        value = float(row.get(column) or nan)
        if isfinite(value):
            values[int(row["round"])].append(value * scale)
    return {round_num: aggregate(values[round_num]) for round_num in sorted(values)}


def _evaluation_series(rows, column, scale=1):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("k"), row.get("granularity")].append(row)
    return {
        f"k={k or '?'} · {GRANULARITY_LABELS.get(granularity, 'Geral')}":
        _values_by_round(group, column, scale)
        for (k, granularity), group in groups.items()
    }


def _number(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",")


def _render(path, title, description, panels, *, reference=None, log_panel=None, limits=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    panels = [
        (heading, unit, {label: values for label, values in series.items() if values})
        for heading, unit, series in panels
        if any(series.values())
    ]
    if not panels:
        return None

    rows = (len(panels) + 1) // 2
    columns = min(len(panels), 2)
    height = 3.1 + 2.75 * rows
    figure = Figure(figsize=(11.8, height), facecolor="#f6f8fb")
    FigureCanvasAgg(figure)
    caption = fill(description, width=110)
    figure.text(0.075, 0.95, title, va="top", color="#17243a", fontsize=22, weight="bold")
    figure.text(0.075, 0.90, caption, va="top", color="#354765", fontsize=11, linespacing=1.45)
    figure.subplots_adjust(left=0.085, right=0.965, bottom=0.14, wspace=0.28, hspace=0.57,
                           top=0.87 - (caption.count("\n") + 1) * 0.23 / height)

    palette = ("#155eaf", "#ac4a12", "#08785c", "#804598")
    axes = figure.subplots(rows, columns, squeeze=False).flat
    for (heading, unit, series), axis in zip(panels, axes):
        observed = set().union(*(values.keys() for values in series.values()))
        rounds = range(min(observed), max(observed) + 1)
        for index, (label, values) in enumerate(series.items()):
            axis.plot(rounds, [values.get(r, nan) for r in rounds], marker="o", markersize=3.8,
                      linewidth=1.6, color=palette[index % len(palette)], label=label)
        if reference is not None and heading == reference[0]:
            axis.axhline(reference[1], color="#99401d", linestyle="--", label=reference[2])
        if heading == log_panel:
            axis.set_yscale("log")
        if limits and heading in limits:
            axis.set_ylim(*limits[heading])
        if len(rounds) <= 16:
            axis.set_xticks(rounds)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        axis.set(title=heading, xlabel="Rodada", ylabel=unit)
        axis.grid(axis="y", color="#dbe2ed", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
        if len(axis.get_legend_handles_labels()[0]) > 1:
            axis.legend(loc="best", fontsize=9)
    for axis in axes:
        axis.remove()

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            figure.savefig(handle, format="png", dpi=150)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        figure.clear()
    return path


def _quality_plot(path, rows):
    panels = [(label, "%", _evaluation_series(rows, field, 100))
              for label, field in QUALITY_METRICS]
    description = (
        "Cada ponto resume a avaliação do modelo global de uma rodada. F1 combina precisão e recall. "
        "A precisão mede a proporção de acertos entre os alertas e o recall mede a proporção de "
        "anomalias detectadas. O FPR mede a proporção de benignos que geraram alerta."
    )
    f1_series = panels[0][2]
    if len(f1_series) == 1 and (f1 := next(iter(f1_series.values()))):
        best = max(f1, key=f1.get)
        last = max(f1)
        description += f" O F1 atingiu {_number(f1[best])}% na rodada {best} e terminou em {_number(f1[last])}%."
    targets = {float(row["fpr_target"]) * 100 for row in rows if row.get("fpr_target")}
    reference = None
    if len(targets) == 1 and isfinite(target := targets.pop()):
        reference = (QUALITY_METRICS[-1][0], target, f"Meta na calibração ({_number(target, 1)}%)")
        description += " A meta é aplicada na calibração. O FPR exibido vem do conjunto de teste."
    description += " Os eixos verticais destacam pequenas variações."
    return _render(path, "Qualidade do modelo global", description, panels, reference=reference)


def _temporal_plot(path, quality, temporal):
    thresholds = _evaluation_series(quality, "threshold")
    observed = [value for series in thresholds.values() for value in series.values()]
    log = observed and min(observed) > 0 and max(observed) / min(observed) >= 1000
    threshold_title = "Limiar de decisão"
    panels = [(threshold_title, "Escore (escala log)" if log else "Escore", thresholds)]
    description = "O limiar é o corte aplicado aos escores do modelo de cada rodada para emitir alertas."
    if temporal:
        delay = {}
        for column, label in (("mean_ttd_seconds", "Média"), ("median_ttd_seconds", "Mediana")):
            series = _evaluation_series(temporal, column, 1 / 60)
            for group, values in series.items():
                delay[label if len(series) == 1 else f"{label} · {group}"] = values
        coverage = _evaluation_series(temporal, "detection_coverage", 100)
        panels += [("Tempo até o primeiro alerta", "Minutos", delay),
                   ("Cobertura de detecção", "% de IPs atacados", coverage)]
        description += (
            " O tempo usa os timestamps da captura, do início da anomalia ao primeiro alerta do mesmo IP."
        )
        if all(row.get("first_alert_requires_anomaly") == "True" for row in temporal):
            description += " A contagem considera alertas em fluxos rotulados como anômalos."
        else:
            description += " O primeiro alerta pode vir de um fluxo benigno."
        description += " A cobertura indica a proporção de IPs atacados com alerta."
        if len(coverage) == 1 and (values := next(iter(coverage.values()))):
            if min(values.values()) == 100:
                description += " Todos os IPs atacados tiveram alerta em todas as rodadas avaliadas."
        if average_delay := delay.get("Média"):
            first, last = min(average_delay), max(average_delay)
            if last > first:
                description += (f" O tempo médio foi de {_number(average_delay[first], 1)} min na rodada {first} "
                                f"e {_number(average_delay[last], 1)} min na rodada {last}.")
    return _render(path, "Limiar e detecção temporal", description, panels,
                   log_panel=threshold_title if log else None,
                   limits={"Cobertura de detecção": (0, 105)})


def _time_plot(results_dir, path, evaluation_outputs):
    training = _values_by_round(_read_csv(results_dir / "round_resource_metrics.csv"),
                                "round_duration_seconds", 1 / 60)
    evaluation = _values_by_round(
        [row for files in evaluation_outputs for row in _read_csv(files.get("evaluation_round_timing"))],
        "evaluation_duration_seconds", 1 / 60, sum,
    )
    description = (
        "O tempo de treino inclui os clientes, a agregação e o salvamento do modelo global. "
        "As avaliações são executadas após o treino e seus tempos são agrupados pela rodada "
        "do checkpoint avaliado. Esse tempo inclui carregamento, teste e calibração quando habilitada."
    )
    timing_path = results_dir / "run_timing.json"
    if timing_path.is_file():
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        if timing.get("status") == "completed" and timing.get("total_seconds") is not None:
            total = timing["total_seconds"] / 60
            description += f" Tempo total do pipeline de treino e avaliação de {_number(total, 1)} min."
    if training and evaluation:
        description += (f" As rodadas registraram {_number(sum(training.values()), 1)} min de treino "
                        f"e {_number(sum(evaluation.values()), 1)} min de avaliação.")
    panels = [("Duração por rodada", "Minutos", {"Treino federado": training, "Avaliação": evaluation})]
    return _render(path, "Tempo de treino e avaliação", description, panels)


def _resource_plots(output_dir, clients):
    def values(field, scale=1, aggregate=mean):
        return _values_by_round(clients, field, scale, aggregate)

    vram_model = values("cuda_memory_model_load_bytes", 1 / 2**20, max)
    vram_delta = values("gpu_memory_used_delta_peak_bytes", 1 / 2**20, max)
    vram = values("gpu_memory_used_peak_bytes", 1 / 2**30, max)
    ram = values("process_tree_rss_peak_bytes", 1 / 2**30, max)
    if vram_delta:
        memory_description = (
            "A VRAM do PyTorch mede o modelo carregado e o que o processo alocou ou reservou. "
            "A VRAM líquida do NVML desconta a memória inicial da GPU (contexto CUDA fixo) para mostrar o incremento real. "
            "Cada ponto de memória mostra o maior pico observado entre os clientes da rodada. "
            "RAM e CPU incluem os subprocessos dos clientes."
        )
        if ram:
            memory_description += (
                f" Os maiores picos registrados foram {_number(max(vram_delta.values()), 1)} MiB líquidos de VRAM "
                f"no NVML e {_number(max(ram.values()))} GiB de RAM RSS."
            )
        nvml_panel = ("VRAM líquida da GPU (NVML Δ)", "MiB", {"Pico Δ": vram_delta})
    else:
        memory_description = (
            "A VRAM do PyTorch mede o que o processo alocou ou reservou. A VRAM do NVML mede a GPU "
            "inteira. Cada ponto de memória mostra o maior pico observado entre os clientes da rodada. "
            "RAM e CPU incluem os subprocessos dos clientes. A CPU é a média por cliente em núcleos "
            "equivalentes. Um núcleo equivalente corresponde a 100% de uso de um núcleo lógico."
        )
        if vram and ram:
            memory_description += (
                f" Os maiores picos registrados foram {_number(max(vram.values()))} GiB de VRAM "
                f"na GPU e {_number(max(ram.values()))} GiB de RAM RSS."
            )
        nvml_panel = ("VRAM da GPU inteira (NVML)", "GiB", {"Pico": vram})

    pytorch_series = {
        "Alocada": values("cuda_memory_allocated_peak_bytes", 1 / 2**20, max),
        "Reservada": values("cuda_memory_reserved_peak_bytes", 1 / 2**20, max),
    }
    if vram_model:
        pytorch_series = {"Modelo": vram_model, **pytorch_series}

    memory = _render(
        output_dir / "memoria_e_cpu_por_rodada.png", "Memória e CPU dos clientes", memory_description,
        [
            ("VRAM do PyTorch", "MiB", pytorch_series),
            nvml_panel,
            ("RAM dos processos (RSS)", "GiB", {"Pico": ram}),
            ("Uso médio de CPU", "Núcleos equivalentes", {"CPU": values("process_tree_cpu_percent_mean", 0.01)}),
        ],
    )
    energy = values("gpu_energy_joules", 0.001, sum)
    train_energy = values("train_gpu_energy_joules", 0.001, sum)
    util = values("gpu_utilization_percent_mean")
    train_util = values("train_gpu_utilization_percent_mean")
    power = values("gpu_power_watts_mean")
    train_power = values("train_gpu_power_watts_mean")
    description = (
        "Utilização e potência da GPU são médias das medições durante as participações dos clientes. "
        "A vazão mede amostras processadas por segundo no treino local. A energia soma os intervalos "
        "monitorados com leitura disponível e destaca a janela exclusiva de treino quando registrada."
    )
    if train_energy:
        description += f" A energia acumulada no treino foi de {_number(sum(train_energy.values()))} kJ (total cliente: {_number(sum(energy.values()))} kJ)."
    elif energy:
        description += f" A soma dos intervalos registrados foi de {_number(sum(energy.values()))} kJ."

    util_series = {"Total cliente": util, "Treino": train_util} if train_util else {"Utilização": util}
    power_series = {"Total cliente": power, "Treino": train_power} if train_power else {"Potência": power}
    energy_series = {"Total cliente": energy, "Treino": train_energy} if train_energy else {"Energia": energy}
    gpu = _render(
        output_dir / "gpu_e_vazao_por_rodada.png", "GPU, energia e vazão do treino local", description,
        [
            ("Utilização média da GPU", "%", util_series),
            ("Potência média da GPU", "W", power_series),
            ("Energia nas participações monitoradas", "kJ", energy_series),
            ("Vazão média por cliente", "Amostras/s", {"Vazão": values("train_samples_per_second")}),
        ],
    )
    return [memory, gpu]


def _communication_plot(results_dir, path):
    rounds = _values_by_round(_read_csv(results_dir / "communication_metrics.csv"),
                              "bytes_total", 1e-6, sum)
    cumulative = dict(zip(rounds, accumulate(rounds.values())))
    description = (
        "O volume é a soma do tamanho dos tensores nas atualizações enviadas pelos clientes ao servidor. "
        "O gráfico acumulado soma esse volume até a rodada indicada."
    )
    if rounds:
        description += f" As atualizações somaram {_number(sum(rounds.values()))} MB nas rodadas registradas."
        if len(rounds) > 1 and len(set(rounds.values())) == 1:
            description += f" O volume se manteve em {_number(next(iter(rounds.values())))} MB por rodada."
    panels = [("Atualizações por rodada", "MB", {"Volume": rounds}),
              ("Atualizações acumuladas", "MB", {"Acumulado": cumulative})]
    return _render(path, "Volume das atualizações dos clientes", description, panels)


def generate_plots(results_dir: Path, evaluation_outputs=None) -> list[Path]:
    """Write PNGs under the run's graficos directory using available metrics."""
    results_dir = Path(results_dir)
    if evaluation_outputs is None:
        evaluation_outputs = [
            {name: quality.with_name(f"{name}{quality.stem.removeprefix('f1_scores')}.csv")
             for name in EVALUATION_FILES}
            for quality in sorted(results_dir.glob("f1_scores*.csv"))
        ]

    output_dir = results_dir / "graficos"
    evaluations = {files["f1_scores"]: files for files in evaluation_outputs if "f1_scores" in files}
    plots = []
    used_suffixes = set()
    for quality_path, files in evaluations.items():
        suffix = quality_path.stem.removeprefix("f1_scores").lstrip("_") or "f1_max"
        unique_suffix = suffix
        index = 2
        while unique_suffix in used_suffixes:
            unique_suffix = f"{suffix}_{index}"
            index += 1
        used_suffixes.add(unique_suffix)
        quality = _read_csv(quality_path)
        temporal = _read_csv(files.get("temporal_metrics"))
        plots.append(_quality_plot(output_dir / f"qualidade_{unique_suffix}.png", quality))
        plots.append(_temporal_plot(output_dir / f"limiar_e_deteccao_{unique_suffix}.png", quality, temporal))

    plots.append(_time_plot(results_dir, output_dir / "tempo_por_rodada.png", evaluations.values()))
    clients = [row for row in _read_csv(results_dir / "client_resource_metrics.csv")
               if row.get("status") == "success"]
    plots.extend(_resource_plots(output_dir, clients))
    plots.append(_communication_plot(results_dir, output_dir / "comunicacao_por_rodada.png"))
    return [path for path in plots if path is not None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera gráficos dos CSVs de uma execução existente.")
    parser.add_argument("results_dir", type=Path, help="Pasta da execução em results/.")
    args = parser.parse_args()
    plots = generate_plots(args.results_dir)
    if not plots:
        parser.exit(1, f"Nenhuma métrica disponível para gerar gráficos em {args.results_dir}.\n")
    print(f"{len(plots)} gráficos salvos em {plots[0].parent}")
