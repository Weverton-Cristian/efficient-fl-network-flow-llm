# Efficient FL Network-Flow LLM

Pipeline reprodutível de aprendizado federado para classificação de fluxos de
rede do CSE-CIC-IDS2018 com `SmolLM-135M`, LoRA, FedAvg/FedProx e telemetria de
recursos.

O código transforma os atributos numéricos de cada fluxo em texto, cria splits
determinísticos, tokeniza o treino, distribui os exemplos entre clientes,
treina localmente e agrega os parâmetros no servidor. Ao final, avalia cada
checkpoint global usando um limiar calibrado apenas com tráfego benigno.

## Experimento LoRA × QLoRA de 12 rodadas

Em um servidor Linux com Python 3.13, Git e uma GPU NVIDIA com driver
compatível com CUDA 12.8, execute:

```bash
git clone https://github.com/Weverton-Cristian/efficient-fl-network-flow-llm.git
cd efficient-fl-network-flow-llm
bash run.sh
```

O comando prepara o ambiente e os dados e executa o **QLoRA na GPU 0**.
Selecione outra placa por índice ou UUID com, por exemplo, `bash run.sh 1`.
Para executar o LoRA de referência na mesma GPU, use `bash run.sh 0 lora`.
Na primeira execução, o servidor precisa de acesso à internet e de
`wget` ou `curl` para obter os arquivos públicos.

O estudo de referência utiliza a revisão `20ccd5a` para reproduzir os mesmos
dados, treinamento e calibração da comparação validada. O script guarda
checkpoints, CSVs, gráficos, log e metadados da GPU em
`results/<simulation_name>/`. O perfil principal descrito abaixo usa o pipeline
da `main`, com pré-processamento em streaming e calibração por estatísticas de
ordem. Para experimentos nessa configuração, `client_qlora: true` habilita a
quantização NF4 nos clientes que treinam classificação supervisionada com LoRA.

### Execução em outro servidor

Os comandos acima podem ser usados a partir de qualquer clone da `main`. Para
comparar tempo, memória e energia, use os resultados de LoRA e QLoRA da mesma
GPU e do mesmo servidor.

## Estado desta versão

- O CSV bruto e todos os artefatos derivados ficam fora do Git.
- O perfil principal fixa a revisão exata do modelo e o checksum do dataset.
- O pré-processamento lê o CSV de aproximadamente 4 GB em streaming, sem
  carregá-lo inteiro em RAM.
- A seleção `round_robin` cobre os 10 clientes exatamente uma vez em 5 rodadas.
- Cada cliente selecionado executa uma época local completa. Isso corrige a
  cobertura anterior de aproximadamente 0,43%, mas torna o experimento completo
  muito mais demorado do que um teste de funcionamento.
- Um perfil `smoke` pequeno valida o caminho completo antes do experimento caro.

## Requisitos

- Linux;
- Python 3.12 (fixado em `.python-version`);
- `uv` para reproduzir exatamente o ambiente de `uv.lock`;
- espaço livre para o CSV bruto, dados processados, cache do modelo e
  checkpoints;
- GPU CUDA recomendada para o perfil principal. O smoke test usa FP32 e pode
  rodar em CPU, embora seja mais lento.

Instalação recomendada:

```bash
git clone https://github.com/Weverton-Cristian/efficient-fl-network-flow-llm.git
cd efficient-fl-network-flow-llm
uv sync --frozen --group dev
```

Como alternativa, em um ambiente Python compatível:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Baixe a captura de terça-feira do CSE-CIC-IDS2018:

```bash
bash scripts/fetch_cicids2018_tuesday.sh
```

O script permite retomar um download interrompido e valida o SHA-256 antes de
instalar o arquivo em:

```text
data/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
```

Checksum esperado:

```text
7287a4d7740a1dddbf330ceb2beb6a4889d33ba63674558a68b5eb50d16711df
```

Mais detalhes estão em [`data/README.md`](data/README.md).

## Validação rápida antes do experimento

Crie um subconjunto determinístico do CSV já baixado:

```bash
uv run python scripts/create_smoke_dataset.py
```

Na primeira execução, permita que o Hugging Face baixe a revisão fixada do
modelo e do tokenizer:

```bash
uv run python main.py \
  --config configs/config_wifi_smoke.yaml \
  --set hf_offline=false \
  --set hf_local_files_only=false
```

O smoke test processa os dados, treina dois clientes por dois passos, agrega o
checkpoint e executa a avaliação. Ele verifica funcionamento; seus números não
devem ser usados como resultado científico.

## Execução do perfil principal

O pipeline pode ser executado por etapas. Isso facilita diagnosticar problemas
antes de iniciar o treinamento longo.

### 1. Processar e tokenizar

Na primeira máquina, use acesso online para preencher o cache do modelo:

```bash
uv run python main.py \
  --config configs/config_wifi.yaml \
  --stage process \
  --set force_reprocess_data=true \
  --set hf_offline=false \
  --set hf_local_files_only=false
```

As execuções posteriores validam os manifests e reutilizam o cache quando o
CSV, a revisão do modelo e as opções relevantes não mudaram:

```bash
uv run python main.py --config configs/config_wifi.yaml --stage process
```

### 2. Treinar

```bash
uv run python main.py --config configs/config_wifi.yaml --stage train
```

### 3. Avaliar

```bash
uv run python main.py --config configs/config_wifi.yaml --stage evaluate
```

Também é possível selecionar várias etapas na mesma chamada:

```bash
uv run python main.py \
  --config configs/config_wifi.yaml \
  --stage train \
  --stage evaluate
```

O programa protege um diretório que já contém checkpoints contra sobrescrita
acidental. Para uma nova experiência, altere `simulation_name` em uma cópia do
YAML em vez de reutilizar o diretório anterior.

## Dimensão do experimento principal

Com o CSV validado e o perfil atual, o processador constrói:

- 576.191 fluxos benignos e 576.191 anômalos no núcleo balanceado;
- 921.904 exemplos de treino;
- 230.478 exemplos de teste;
- 35.000 exemplos benignos adicionais, disjuntos, para calibração.

O treino usa 10 clientes, 5 rodadas e 2 clientes por rodada. A política
`round_robin` garante participação de todos. Como `max_steps=-1` e
`num_train_epochs=1`, cada cliente selecionado percorre seu shard inteiro —
aproximadamente 46 mil passos por cliente com batch 2. Planeje tempo, energia e
armazenamento antes de iniciar esse perfil.

Para alterar um valor sem editar o YAML, use uma opção de topo por `--set`:

```bash
uv run python main.py \
  --config configs/config_wifi.yaml \
  --stage train \
  --set max_steps=2 \
  --set simulation_name=experimento_curto
```

Esse exemplo muda o protocolo experimental e serve apenas para depuração.

## Artefatos e segurança de cache

Os dados locais ficam sob `data/`:

```text
data/wifi/raw/                    CSV original
data/wifi/processed/              train.csv, test.csv e calibration.csv
data/wifi/processed/tokenized/    Dataset Arrow do treino
```

Os resultados ficam em `results/<simulation_name>/`:

- `run_manifest.json` e `resolved_config.yaml`: configuração resolvida,
  ambiente, commit e identidade do dataset;
- `round_<n>/global_model/`: adapter/modelo global de cada rodada;
- `client_resource_metrics.csv`: tempo, CPU, RAM, CUDA/NVML e energia por
  tentativa de cliente;
- `round_resource_metrics.csv`: duração e status de cada rodada;
- `training_resource_summary.json`: resumo da telemetria;
- `communication_metrics.csv`: volume de parâmetros e cobertura dos clientes;
- `f1_scores_*.csv`: limiar, F1, precisão, recall e FPR benigno.

As escritas críticas usam arquivos temporários e substituição atômica. O cache
processado só é aceito quando seu manifest corresponde ao CSV e à configuração;
o cache tokenizado também exige um marcador de conclusão.

## Fluxo interno

```text
CSV bruto
  -> duas passagens streaming e splits determinísticos
  -> fluxo convertido em texto e tokenizado
  -> shards persistentes dos clientes
  -> treino local LoRA
  -> validação e FedAvg ponderado no servidor
  -> checkpoint global por rodada
  -> avaliação com calibração benigna disjunta
```

Na agregação, o servidor rejeita updates com chaves, shapes ou dtypes
incompatíveis e valores `NaN`/`Inf`. Os pesos de clientes bem-sucedidos permanecem
alinhados às respectivas contagens de amostras.

## Testes e verificações

```bash
uv run pytest -q
uv run python -m unittest discover -s tests -v
uv run ruff check .
uv run python -m compileall -q main.py src scripts tests
bash -n scripts/fetch_cicids2018_tuesday.sh
```

## Origem e licença

Este repositório deriva do pipeline WiFi/CIC-IDS2018 de
[`FL_NETWORK_FLOW_LLM`](https://github.com/Weverton-Cristian/FL_NETWORK_FLOW_LLM),
no commit `6b8c40457e6604ececb56046fd25feaa4e1f4b75`. O repositório de origem permanece
como registro do código usado no artigo; a evolução experimental ocorre aqui.

O projeto usa licença MIT. Consulte [`LICENSE`](LICENSE) e
[`CITATION.cff`](CITATION.cff).
