# Efficient FL Network-Flow LLM

Projeto dedicado a aprendizado federado eficiente para análise de fluxos de
rede WiFi com modelos de linguagem pequenos.

Este repositório parte do pipeline WiFi/CIC-IDS2018 do projeto
[`FL_NETWORK_FLOW_LLM`](https://github.com/Weverton-Cristian/FL_NETWORK_FLOW_LLM),
no commit `6b8c40457e6604ececb56046fd25feaa4e1f4b75`. O repositório de origem permanece
como registro do código utilizado no artigo. A evolução experimental passa a
acontecer aqui.

## Escopo

O snapshot inicial contém somente o núcleo WiFi necessário para:

- transformar fluxos de rede em texto;
- treinar `HuggingFaceTB/SmolLM-135M` com LoRA em cenário federado;
- agregar atualizações com FedAvg/FedProx;
- avaliar classificação binária e limiares operacionais;
- reproduzir a configuração WiFi usada como ponto de partida.

O roadmap deste novo projeto inclui:

- QLoRA nos clientes (implementado) e outras estratégias INT8/INT4;
- compressão de atualizações federadas;
- redução do consumo de RAM e VRAM;
- telemetria de tempo, memória, utilização e energia (implementada);
- testes rápidos e perfis reprodutíveis;
- melhorias de arquitetura e qualidade do código.

A telemetria está habilitada nos perfis usados para as comparações.

## Conteúdo deliberadamente excluído

Não são versionados:

- CSVs brutos ou processados;
- Dataset Arrow e shards de clientes;
- checkpoints, modelos ou adapters;
- logs e resultados completos;
- ambientes virtuais e caches;
- processadores de ransomware/HDFS;
- scripts e artefatos de comparação com outros projetos;
- relatórios HTML/PDF gerados pelo trabalho anterior.

## Estrutura

```text
configs/config_wifi.yaml        perfil controlado WiFi com telemetria
configs/config_wifi_qlora_12r.yaml
data/README.md                  obtenção e posicionamento dos dados
scripts/fetch_cicids2018_tuesday.sh
scripts/run_reference.sh        execução de referência em uma GPU
run.sh                          instalação, preparação e execução de referência
scripts/evaluate_existing_experiment.py
src/data_processing/            processamento WiFi
src/federated_learning/         clientes, servidor e agregação
src/models/                     inicialização do modelo e LoRA
src/evaluation/                 avaliação operacional
src/utils/                      utilitários Hugging Face e PEFT
main.py                         entrada do pipeline
```

## Instalação

Requer Python 3.10+ e uma GPU CUDA para os experimentos principais.

```bash
git clone https://github.com/Weverton-Cristian/efficient-fl-network-flow-llm.git
cd efficient-fl-network-flow-llm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dados

Baixe o arquivo Tuesday do CSE-CIC-IDS2018:

```bash
bash scripts/fetch_cicids2018_tuesday.sh
```

O arquivo será colocado em:

```text
data/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
```

## Execução do perfil controlado

A configuração atual assume que os dados processados e o modelo já estão
disponíveis localmente. Para uma primeira execução com download e processamento:

```bash
python main.py --config configs/config_wifi.yaml \
  --set force_reprocess_data=true \
  --set hf_offline=false \
  --set hf_local_files_only=false
```

Depois que os artefatos locais forem criados:

```bash
python main.py --config configs/config_wifi.yaml
```

## Telemetria de treinamento

A configuração principal habilita a telemetria e usa 5 rodadas, 10 clientes,
seleção de 20% dos clientes por rodada e LoRA rank 4. A execução é direta:

```bash
python main.py --config configs/config_wifi.yaml
```

Os arquivos são atualizados de forma atômica durante o treinamento em
`results/<simulation_name>/`:

- `client_resource_metrics.csv`: tempos do cliente, CPU/RAM do processo e da
  árvore de subprocessos, VRAM, utilização, potência e energia quando
  disponíveis;
- `round_resource_metrics.csv`: duração da fase de clientes, agregação,
  checkpoint, status e totais de sucesso/falha por rodada;
- `communication_metrics.csv`: volume das atualizações dos clientes, salvo ao
  fim de cada rodada;
- `training_resource_summary.json`: resumo acumulado da execução.

O `main.py` grava também `run_timing.json` no diretório da simulação. O campo
`total_seconds` mede o tempo corrido da leitura da configuração até o fim do
pipeline de treino e avaliação, incluindo pré-processamento, treino, calibração
e avaliações. A geração dos gráficos ocorre após a gravação desse tempo. O campo
`status` indica se a execução está em andamento, terminou, falhou ou foi
interrompida pelo teclado.

Ao avaliar cada checkpoint, o avaliador atualiza os CSVs de qualidade e as
métricas opcionais que estiverem habilitadas. O arquivo
`evaluation_round_timing_fpr_target.csv` registra o tempo de avaliação por
rodada no perfil padrão, incluindo o carregamento do modelo e a calibração.

`psutil` fornece CPU/RAM e `nvidia-ml-py` fornece métricas NVML da GPU. No modo
não estrito padrão, coletores indisponíveis são registrados no campo
`telemetry_errors` sem interromper o treinamento. O monitor é criado dentro de
cada processo de cliente, enquanto somente o servidor grava os arquivos.

As métricas `cuda_memory_*` pertencem ao alocador CUDA do processo do cliente.
Já `gpu_memory_used_*`, utilização, potência e energia vêm do NVML e representam
a GPU inteira; em uma GPU compartilhada, também podem incluir outras cargas.
O monitor associa o índice CUDA lógico à GPU NVML por UUID ou pelo mapeamento de
`CUDA_VISIBLE_DEVICES`, registrando a origem dessa associação no CSV.

## Gráficos de uma execução

Ao concluir o treino e as avaliações, `main.py` gera os PNGs em
`results/<simulation_name>/graficos/`. As figuras trazem, acima dos gráficos,
uma explicação das métricas e um resumo dos resultados registrados. O conjunto
inclui qualidade, limiar, detecção temporal, duração, memória, CPU, GPU, energia,
vazão e volume de atualizações conforme os CSVs disponíveis.

Para gerar novamente os gráficos da baseline LoRA de 12 rodadas, use os CSVs
arquivados da execução. Esse comando usa apenas os arquivos de resultados.

```bash
python -m src.evaluation.plots results/lora_referencia_12r_50c_r8_20261126T210843Z
```

## QLoRA nos clientes

`configs/config_wifi_qlora_12r.yaml` reproduz as condições da baseline de 12
rodadas, com 10 clientes selecionados de um total de 50 por rodada, semente 42,
200 passos locais, lote 2 e LoRA rank 8. O perfil fixa a revisão do SmolLM-135M
registrada na baseline e reutiliza os dados já processados.

Nos clientes, o bitsandbytes carrega as camadas lineares congeladas em NF4 com
dupla quantização e cálculo em FP16. O PEFT prepara as camadas não quantizadas
em FP32 e carrega do checkpoint global os mesmos adaptadores e a mesma cabeça
de classificação treinável em FP32. O servidor agrega essas atualizações com
FedAvg. A avaliação global usa FP32 e calibra cada checkpoint com o mesmo
conjunto de 35 mil fluxos benignos e a mesma meta de 10% de falsos positivos.

### Execução em outro servidor

Em um servidor Linux com Python 3.13, Git e uma GPU NVIDIA com driver
compatível com CUDA 12.8, clone a branch e execute:

```bash
git clone --branch feat/qlora-reference https://github.com/Weverton-Cristian/efficient-fl-network-flow-llm.git
cd efficient-fl-network-flow-llm
bash run.sh
```

`bash run.sh` roda o QLoRA de 12 rodadas na GPU 0. Para selecionar outra
placa, consulte `nvidia-smi --list-gpus` e passe o índice ou UUID, como em
`bash run.sh 1`. O script cria `.venv-reference`, instala as dependências e
prepara o dataset e a revisão fixada do SmolLM. O primeiro uso baixa os
arquivos públicos e requer acesso à internet e `wget` ou `curl`. O treino
começa após a validação dos hashes das partições e a verificação da GPU livre.

Para medir o LoRA no mesmo servidor e placa, use `bash run.sh 0 lora` com
a seleção de GPU correspondente. Para rodar com o ambiente já preparado, use
`source .venv-reference/bin/activate` e `bash scripts/run_reference.sh 0 qlora`.

O script guarda a configuração efetiva, checkpoints, CSVs de qualidade e
recursos por rodada, tempo total e gráficos em `results/<simulation_name>/`.
A pasta também contém o log, hashes dos dados, versões instaladas, versão do
código e identificação da GPU. `validation.log` confirma as 12 avaliações e as
120 participações bem-sucedidas.

### Teste rápido

Para validar o fluxo em CUDA com um cliente e dois passos locais, use o mesmo
ambiente virtual e selecione a GPU desejada:

```bash
source .venv-reference/bin/activate
python -m scripts.prepare_reference_data
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -u main.py --config configs/config_wifi_qlora_12r.yaml \
  --set "simulation_name=qlora_smoke_$(date -u +%Y%m%dT%H%M%SZ)" \
  --set num_rounds=1 --set client_frac=0.02 --set max_steps=2 \
  --set calibration_num_samples=128
```

Esse teste usa o conjunto de teste completo. Compare as métricas de qualidade
dos mesmos checkpoints, o tempo local e por rodada, RAM, CPU, VRAM, potência,
energia, vazão e volume de atualizações. As medições de energia da GPU cobrem os
intervalos monitorados de treino local.

## Princípio de reprodutibilidade

`configs/config_wifi.yaml` contém o perfil rápido de 5 rodadas. Para comparar
LoRA e QLoRA, `scripts/run_reference.sh` utiliza o perfil de 12 rodadas,
50 clientes e seleção de 20% por rodada. Use as medições da mesma GPU e do
mesmo servidor para a comparação de recursos.

## Licença e citação

O projeto mantém a licença MIT e os metadados de citação do código de origem.
Consulte [`LICENSE`](LICENSE) e [`CITATION.cff`](CITATION.cff).
