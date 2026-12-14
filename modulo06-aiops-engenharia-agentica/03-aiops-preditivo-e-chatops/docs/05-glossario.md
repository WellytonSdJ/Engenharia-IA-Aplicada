# Glossário — 03-aiops-preditivo-e-chatops

Termos já cobertos nos glossários dos projetos [01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) (CrewAI, `Task`, `@tool`) e [02](../../02-kubernetes-gitops-e-troubleshooting/docs/05-glossario.md) (Prometheus, PromQL, MTTR, observabilidade) não são repetidos aqui. RBAC e prompt injection estão no [glossário do módulo 02, projeto 05](../../../modulo02-integracao-apis-llms/05-safeguard-prompt-injection/docs/06-glossario.md).

---

## AIOps

| Termo | Definição |
| --- | --- |
| **AIOps** | Uso de IA e ML em operações de TI: prever falhas, reduzir ruído, acelerar diagnóstico. |
| **NL2Q** | Natural Language to Query: transformar uma pergunta em linguagem de consulta (PromQL, LogQL, SQL). |
| **LogQL** | Linguagem de consulta de logs do Grafana Loki. |
| **`rate()`** | Função PromQL que calcula a taxa por segundo de um contador numa janela (`[5m]`). |
| **`node_filesystem_avail_bytes`** | Métrica do node exporter com os bytes livres de um sistema de arquivos. |
| **`up`** | Métrica do Prometheus: 1 se o alvo respondeu à coleta, 0 se não. |
| **Alerta estático** | Alerta por limite fixo (ex.: CPU > 90%). |
| **Alerta preditivo** | Alerta disparado pela projeção da tendência, antes do limite. |
| **Série temporal** | Sequência de valores medidos ao longo do tempo. |
| **Sazonalidade** | Padrão que se repete (hora do dia, dia da semana, Black Friday). |
| **Regressão linear** | Ajuste de uma reta aos dados para projetar o valor futuro. |
| **Prophet** | Biblioteca de previsão de séries temporais com tendência e sazonalidade. |
| **Isolation Forest** | Algoritmo de detecção de anomalias que isola pontos fora do padrão. |
| **Anomalia** | Valor que foge do comportamento esperado da série. |
| **PVC** | PersistentVolumeClaim: pedido de disco persistente no Kubernetes. |

---

## Dashboards

| Termo | Definição |
| --- | --- |
| **Grafana** | Plataforma de dashboards e visualização de métricas, logs e traces. |
| **Dashboard dinâmico** | Painel gerado sob medida para um incidente, a partir do contexto. |
| **Painel (panel)** | Cada visualização de um dashboard (`timeseries`, `stat`, ...). |
| **`targets` / `expr`** | Lista de consultas de um painel / a consulta PromQL em si. |
| **`datasource`** | Fonte de dados de onde o painel busca as métricas. |
| **`gridPos`** | Posição e tamanho do painel na grade do dashboard. |

---

## ChatOps e governança

| Termo | Definição |
| --- | --- |
| **ChatOps** | Operar infraestrutura pelo chat do time, com comandos e respostas visíveis no canal. |
| **Bot conversacional** | Programa que atende no chat; aqui, um agente com LLM (`@nexus-bot`). |
| **Streamlit** | Framework Python para apps web de dados; o script roda de novo a cada interação. |
| **`st.session_state`** | Dicionário do Streamlit que sobrevive entre as execuções do script. |
| **`st.chat_input` / `st.chat_message`** | Caixa de mensagem / balão de conversa do Streamlit. |
| **`st.spinner`** | Indicador de carregamento enquanto um bloco roda. |
| **Human-in-the-loop (HITL)** | Um humano aprova antes de a ação crítica ser executada. |
| **Workflow de aprovação** | Fluxo em que a ação fica pendente até alguém autorizado aprovar. |
| **Ação destrutiva** | Ação irreversível (apagar banco, destruir recursos). |
| **Quatro olhos** | Princípio de que quem pede não é quem aprova. |
| **IAM** | Identity and Access Management: identidades e permissões na nuvem. |

---

⬅️ Anterior: [04 · RBAC e human-in-the-loop no chat](./04-rbac-e-human-in-the-loop-no-chat.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 04, [DevSecOps, CI/CD e FinOps](../../04-devsecops-cicd-e-finops/docs/00-START-HERE.md)**
