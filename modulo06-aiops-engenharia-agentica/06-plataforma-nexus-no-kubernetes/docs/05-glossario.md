# Glossário — 06-plataforma-nexus-no-kubernetes

Termos já cobertos nos glossários dos projetos [01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) (CrewAI, `LLM`, LiteLLM), [02](../../02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) (Pod, Deployment, Service, `resources.limits`, OOMKilled) e [03](../../03-aiops-preditivo-e-chatops/docs/05-glossario.md) (Streamlit, `session_state`) não são repetidos aqui. O `.env` está no [glossário do módulo 04, projeto 01](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/10-glossario.md).

---

## Docker

| Termo | Definição |
| --- | --- |
| **Imagem** | Pacote imutável com sistema base, dependências e código. |
| **Container** | Uma imagem em execução. |
| **`Dockerfile`** | Receita da imagem, instrução por instrução. |
| **Camada (layer)** | Resultado de cada instrução; reaproveitada no próximo build se nada mudou antes dela. |
| **`python:3.12-slim`** | Imagem oficial do Python, enxuta (menos pacotes, menos CVEs). |
| **`.dockerignore`** | Lista do que não entra no contexto do build (`.env`, `venv`). |
| **`PYTHONPATH`** | Pastas onde o Python procura módulos para `import`. |
| **`CMD`** | Comando padrão executado quando o container sobe. |
| **Tag** | Rótulo de versão da imagem (`nexus-bot:v1`). |
| **Multi-stage build** | Dockerfile com várias etapas; a imagem final leva só o necessário. |

---

## Kubernetes local

| Termo | Definição |
| --- | --- |
| **Minikube** | Cluster Kubernetes de um nó para uso local. |
| **Driver Docker** | Modo em que o Minikube roda dentro do Docker. |
| **`minikube docker-env`** | Aponta o terminal para o Docker do Minikube, para buildar a imagem lá dentro. |
| **`imagePullPolicy: Never`** | O Pod usa só a imagem local; nunca tenta baixar. |
| **`ErrImageNeverPull`** | Erro quando a imagem local não existe e o pull está proibido. |
| **Secret** | Objeto para dados sensíveis; os valores ficam em base64 (codificação, não criptografia). |
| **`secretKeyRef`** | Injeta um valor de Secret como variável de ambiente. |
| **Job** | Objeto que roda um Pod até concluir com sucesso. |
| **`restartPolicy`** | `Always` (Deployment), `OnFailure` ou `Never` (Job). |
| **`requests`** | Recursos reservados para o Pod no agendamento. |
| **milicore (`m`)** | Milésimo de um núcleo de CPU (`500m` = meio núcleo). |
| **`PYTHONUNBUFFERED`** | Desliga o buffer de saída do Python; logs aparecem na hora. |
| **Service `LoadBalancer`** | Service exposto para fora do cluster; no Minikube, via túnel. |
| **`minikube service`** | Abre um túnel até um Service e o abre no navegador. |
| **Service discovery** | Achar outro serviço pelo nome (`localstack`, `ollama`) via DNS do cluster. |
| **ConfigMap** | Objeto para configurações e arquivos não sensíveis montados no Pod. |
| **PersistentVolumeClaim** | Pedido de disco que sobrevive ao reinício do Pod. |

---

## Nuvem simulada e interface

| Termo | Definição |
| --- | --- |
| **LocalStack** | Emulador das APIs da AWS num container. |
| **Porta 4566** | Endpoint único do LocalStack para todos os serviços. |
| **`AWS_ENDPOINT_URL`** | Variável que aponta os SDKs da AWS para outro endpoint. |
| **boto3** | SDK oficial da AWS para Python. |
| **`awslocal`** | Wrapper do `aws` CLI já configurado para o LocalStack. |
| **SQS** | Serviço de filas da AWS. |
| **Painel (dashboard) do Nexus** | App Streamlit com agentes, explorador de S3 e sandbox de políticas. |

---

## LLM local

| Termo | Definição |
| --- | --- |
| **Ollama** | Servidor que baixa e serve modelos abertos via HTTP (porta 11434). |
| **`ollama pull` / `ollama run`** | Baixar um modelo / baixar (se preciso) e conversar com ele. |
| **`/api/tags`** | Endpoint do Ollama que lista os modelos disponíveis. |
| **`base_url`** | Endereço do servidor do modelo passado ao `LLM` do CrewAI. |
| **Soberania digital** | Manter dados e processamento sob seu controle, sem sair da sua infraestrutura. |
| **TPM / RPM** | Tokens por minuto / requisições por minuto: limites de uso das APIs. |
| **Quantização** | Reduzir a precisão dos pesos do modelo para ocupar menos memória. |

---

⬅️ Anterior: [04 · LLM local com Ollama](./04-llm-local-com-ollama.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: veja o [roteiro do módulo](../../README.md#próximos-passos)**
