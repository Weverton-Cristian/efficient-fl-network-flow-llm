# Dados

Os dados de tráfego não são versionados neste repositório. Isso evita publicar
arquivos de vários gigabytes, registros individuais de rede, endereços IP,
timestamps, shards de clientes e artefatos derivados.

O pipeline WiFi espera o arquivo abaixo:

```text
data/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
```

Ele pertence ao conjunto público CSE-CIC-IDS2018. Para obtê-lo no caminho
esperado, execute a partir da raiz do projeto:

```bash
bash scripts/fetch_cicids2018_tuesday.sh
```

O script baixa primeiro para um arquivo `.part`, permite retomar uma
transferência interrompida e só instala o CSV definitivo após validar:

```text
SHA-256: 7287a4d7740a1dddbf330ceb2beb6a4889d33ba63674558a68b5eb50d16711df
```

Para conferir manualmente um arquivo já existente:

```bash
sha256sum data/wifi/raw/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv
```

O pré-processamento criará arquivos locais em `data/wifi/processed/`. Esses
arquivos, o Dataset Arrow tokenizado e os shards federados permanecem ignorados
pelo Git.

Para as execuções de referência de 12 rodadas, `scripts/run_reference.sh`
prepara os dados e confere o SHA-256 do CSV bruto e das partições de treino,
teste e calibração. Consulte as instruções de [execução em outro servidor](../README.md#execução-em-outro-servidor).
