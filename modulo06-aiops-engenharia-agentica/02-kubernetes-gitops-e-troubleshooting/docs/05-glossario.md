# Glossário — 02-kubernetes-gitops-e-troubleshooting

Termos já cobertos no [glossário do projeto 01](../../01-fundamentos-e-iac-copilot/docs/05-glossario.md) (CrewAI, `Task`, `@tool`, `allow_delegation`) não são repetidos aqui. ReAct está no [glossário do módulo 04, projeto 01](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/10-glossario.md).

---

## Kubernetes

| Termo | Definição |
| --- | --- |
| **Kubernetes (K8s)** | Orquestrador de containers: agenda, reinicia e escala aplicações. |
| **`kubectl`** | CLI para falar com a API do cluster. |
| **Manifesto** | Arquivo YAML que descreve objetos do Kubernetes. |
| **Pod** | Menor unidade do K8s: um ou mais containers juntos. |
| **Deployment** | Objeto que mantém N réplicas de um pod e controla atualizações. |
| **Service** | Endereço estável (IP/DNS) que distribui tráfego entre os pods. |
| **Réplica** | Cada cópia de um pod mantida pelo Deployment. |
| **`containerPort` / `targetPort`** | Porta em que o container escuta / porta para onde o Service encaminha. |
| **Readiness probe** | Checagem que decide se o pod pode receber tráfego. |
| **Liveness probe** | Checagem que decide se o container precisa ser reiniciado. |
| **`initialDelaySeconds` / `periodSeconds`** | Espera antes da primeira checagem / intervalo entre checagens. |
| **`resources.limits.memory`** | Teto de memória do container; passou, ele é morto (OOMKilled). |
| **Reconciliação** | O controlador compara o estado real com o desejado e corrige a diferença. |
| **`kubectl apply`** | Envia o estado desejado ao cluster. |
| **`--dry-run=client`** | Simula o apply sem mudar nada no cluster. |
| **`kubectl rollout undo`** | Volta um Deployment para a revisão anterior. |

---

## Estados de erro

| Termo | Definição |
| --- | --- |
| **CrashLoopBackOff** | O container sobe e morre repetidamente; o K8s espera cada vez mais entre tentativas. |
| **OOMKilled** | Container encerrado por ultrapassar o limite de memória. |
| **ImagePullBackOff / ErrImagePull** | O nó não consegue baixar a imagem (tag errada, sem credencial). |
| **BackOff** | Espera crescente entre tentativas de reinício. |

---

## GitOps e entrega

| Termo | Definição |
| --- | --- |
| **GitOps** | Prática em que o Git é a fonte da verdade e um controlador aplica o que está nele. |
| **Argo CD / Flux** | Controladores de GitOps que sincronizam o cluster com um repositório. |
| **Sync** | Ato de aplicar no cluster o estado do Git. |
| **Canary deployment** | Liberar a versão nova para uma fatia pequena do tráfego antes de todos. |
| **Go/No-Go** | Decisão de promover ou reverter o canary. |
| **Rollback** | Voltar para a versão anterior. |
| **Fail closed** | Na dúvida (sem dado), o gate reprova. |
| **Argo Rollouts / Flagger** | Ferramentas que automatizam análise e rollback de canary. |

---

## Observabilidade e incidentes

| Termo | Definição |
| --- | --- |
| **MTTR** | Mean Time To Repair: tempo médio entre a falha e a recuperação. |
| **Observabilidade** | Capacidade de entender o sistema por métricas, logs e traces. |
| **Prometheus** | Banco de séries temporais de métricas, consultado em PromQL. |
| **PromQL** | Linguagem de consulta do Prometheus. |
| **Jaeger** | Sistema de tracing distribuído. |
| **Trace / span** | Caminho de uma requisição entre serviços / cada trecho cronometrado desse caminho. |
| **P99** | Latência abaixo da qual estão 99% das requisições. |
| **Correlação** | Juntar métricas, traces e logs para chegar à causa raiz. |
| **Causa raiz** | O motivo original de um incidente, não o sintoma. |
| **Self-healing** | Sistema que gera ou aplica a própria correção após detectar a falha. |
| **Fixture / dublê** | Resposta fixa que imita um sistema externo para testes e labs. |

---

⬅️ Anterior: [04 · Self-healing](./04-self-healing.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 03, [AIOps preditivo e ChatOps](../../03-aiops-preditivo-e-chatops/docs/00-START-HERE.md)**
