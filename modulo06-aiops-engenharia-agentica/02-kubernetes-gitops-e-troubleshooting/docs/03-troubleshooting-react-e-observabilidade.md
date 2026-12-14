# Troubleshooting com ReAct e observabilidade — o SRE de plantão que investiga

> Este doc cobre a primeira tarefa do [`lab04`](../labs/lab04_troubleshooting.py) e as tools de [`obs_tools.py`](../tools/obs_tools.py) e [`k8s_diag.py`](../tools/k8s_diag.py). O padrão ReAct já foi explicado no [módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/04-react.md); aqui o foco é aplicá-lo a um incidente e entender os sinais que o agente lê.
>
> **Em 30 segundos**
>
> - **MTTR** (tempo médio de reparo) é a métrica que o troubleshooting com IA quer derrubar.
> - **ReAct** = pensar → agir (chamar uma tool) → observar → pensar de novo. A próxima tool depende do que a anterior revelou.
> - Os três sinais de **observabilidade**: métricas (Prometheus), traces (Jaeger) e logs/eventos do pod.
> - Erros clássicos de pod: **CrashLoopBackOff** (a app morre ao subir), **OOMKilled** (estourou a memória), **ImagePullBackOff** (a imagem não existe).
> - No Nexus as tools de diagnóstico são **dublês**: o diagnóstico do agente pode não bater com o pod real. E isso é a lição mais importante do lab.

---

## O que é

**Analogia: o médico de pronto-socorro.** Ele não pede todos os exames de uma vez. Olha os sinais vitais (métricas), suspeita de algo, pede um exame específico (trace), vê o resultado, decide o próximo passo. Cada exame escolhido depende do anterior. Isso é ReAct.

```text
Thought: usuários reclamam de lentidão e erro no checkout
Action:  query_prometheus_metrics("error rate")     → 12% de 5xx
Thought: erro alto. Onde está o gargalo?
Action:  query_jaeger_traces("checkout-api")        → chamada ao PostgreSQL leva 800 ms
Thought: banco lento. O pod está saudável?
Action:  inspect_pod_failure("checkout-api")        → BackOff, "Cannot connect to database"
Thought: causa raiz = conectividade com o banco
Action:  suggest_fix("CrashLoopBackOff")            → checar DB_URL e Secrets
Final:   relatório de incidente
```

### Os três sinais

| Sinal | Ferramenta típica | Responde |
| --- | --- | --- |
| **Métricas** | Prometheus | "Quanto?" Taxa de erro, latência, CPU |
| **Traces** | Jaeger (OpenTelemetry) | "Onde?" Qual chamada, em qual serviço, demorou |
| **Logs e eventos** | `kubectl logs` / `describe` | "Por quê?" A mensagem de erro e o motivo do restart |

Juntar os três é **correlação**: a métrica diz que piorou, o trace diz onde e o log diz por quê.

### Os estados de pod que todo SRE reconhece

| Estado | Causa comum | Primeira suspeita |
| --- | --- | --- |
| `CrashLoopBackOff` | O processo sobe e morre, várias vezes | Variável de ambiente faltando, Secret errado, dependência fora do ar |
| `OOMKilled` | O container passou do `limits.memory` | Vazamento de memória ou limite baixo demais |
| `ImagePullBackOff` / `ErrImagePull` | O nó não consegue baixar a imagem | Tag errada, registry privado sem credencial |
| Running, mas sem tráfego | Readiness probe falhando | Caminho ou porta da probe errados |

> ✅ **Checkpoint**: ReAct no plantão é escolher o **próximo exame** com base no resultado do anterior, não rodar todos os comandos de uma vez.

---

## Como está no projeto

### O agente de plantão

```python
# core/agents.py
def get_oncall_sre(tools: Optional[List] = None) -> Agent:
    """Returns the On-Call Troubleshooting SRE Agent."""
    return Agent(
        role='SRE On-Call (Troubleshooting Expert)',
        goal='Reduzir o MTTR identificando a causa raiz de falhas no Kubernetes.',
        backstory='Especialista em ReAct. Você pensa antes de agir, observa os logs e correlaciona eventos.',
        tools=tools or [],
        llm=nexus_llm,
        verbose=True,
        allow_delegation=True
    )
```

O `allow_delegation=True` deixa o SRE pedir ajuda a outro agente da crew (aqui, o arquiteto). O loop ReAct em si o CrewAI já fornece; a `backstory` só reforça o comportamento.

### A tarefa com o roteiro de investigação

```python
# labs/lab04_troubleshooting.py
sre_oncall = get_oncall_sre(tools=[
    inspect_pod_failure, 
    suggest_fix, 
    query_prometheus_metrics, 
    query_jaeger_traces
])

task_diagnose = Task(
    description="""Os usuários estão reportando lentidão e erros no checkout.
    Use o framework ReAct para investigar:
    1. Consulte as métricas do Prometheus para 'error rate' e 'latency'.
    2. Verifique os traces no Jaeger para o serviço 'checkout-api' para achar o gargalo.
    3. Inspecione o pod 'checkout-api' para ver se há falhas (CrashLoopBackOff/OOMKilled).
    4. Sugira a correção baseada no que você observar.""",
    expected_output="Relatório de Incidente contendo a causa raiz (Gargalo + Status do Pod) e a sugestão de correção.",
    agent=sre_oncall
)
```

A `description` dá um **roteiro** de investigação. Isso reduz a liberdade do ReAct, mas ajuda o modelo de 8B a não se perder. Para um agente maior, você poderia só descrever o sintoma e deixá-lo escolher.

### As tools simuladas

```python
# tools/obs_tools.py
@tool("query_prometheus_metrics")
def query_prometheus_metrics(query: str) -> str:
    """Executes a PromQL query on Prometheus to analyze CPU, memory, or latency metrics."""
    query_lower = query.lower()
    if "latency" in query_lower or "duration" in query_lower or "latência" in query_lower:
        return "📊 Prometheus Result: Average latency at endpoint '/checkout' is 850ms (HIGH). P99 threshold exceeded."
    if "error" in query_lower or "taxa de erro" in query_lower:
        return "📊 Prometheus Result: 5XX error rate is currently at 12% over the last 5 minutes."
    return "📊 Prometheus Result: Metrics are well within the normal baseline."
```

```python
# tools/k8s_diag.py
@tool("inspect_pod_failure")
def inspect_pod_failure(pod_name: str) -> str:
    """Analyzes a Kubernetes Pod's logs and events to diagnose CrashLoopBackOff or OOMKilled errors."""
    if "api" in pod_name.lower():
        return """
        EVENTS: 
        - Warning  BackOff  Back-off restarting failed container
        LOGS:
        - Error: Cannot connect to database at 10.0.1.5:5432
        DIAGNOSIS: Database connectivity failure (Network/Config).
        """
    if "worker" in pod_name.lower():
        return "STATUS: Terminated | REASON: OOMKilled | MEMORY_USAGE: 512Mi (Limit: 512Mi)."

    return f"Logs for Pod '{pod_name}' look normal, but the Readiness Probe is failing."
```

São **fixtures**: respostas fixas escolhidas pelo nome do pod ou por palavras da query. Elas existem para o lab rodar sem Prometheus, Jaeger nem cluster, e para a história ficar coerente (latência alta → banco lento → pod sem conexão com o banco).

---

## O desenho ideal × o que foi feito

O cenário de verdade, aplicado com `checkout-broken.yaml`, é outro:

```yaml
# checkout-broken.yaml
        # ERRO PROPOSITAL: tag de imagem inexistente -> ImagePullBackOff
        image: nginx:versao-que-nao-existe-999
```

| Fonte | O que diz sobre o `checkout-api` |
| --- | --- |
| `kubectl get pods` (real) | `ImagePullBackOff`: a imagem não existe |
| `inspect_pod_failure` (dublê) | `BackOff` por falha de conexão com o banco |
| Relatório do agente | Vai na história do dublê: "problema de banco" |

O agente não erra: ele raciocina bem **sobre o que as tools disseram**. O problema é a tool. Com observação errada, o ReAct chega com toda a segurança à conclusão errada.

> ✅ **Checkpoint**: a qualidade de um agente de diagnóstico é limitada pela qualidade das observações. Tool que mente produz relatório convincente e errado.

---

## ⚠️ Pegadinhas

- **Confiar no relatório sem olhar o cluster.** Neste lab, o relatório fala de banco e o pod está com imagem inválida. Sempre confira a causa raiz com um `kubectl describe pod` antes de aplicar a correção.
- **Roteamento por substring.** Qualquer pod com "api" no nome recebe o diagnóstico de banco; "worker" vira OOMKilled. Renomeie o pod e a história muda.
- **Delegação inesperada.** Com `allow_delegation=True`, o SRE pode pedir ao arquiteto para "investigar" algo, gastando chamadas e tokens. Se o log ficar longo e confuso, desligue a delegação para comparar.
- **Logs crus no contexto.** Um `kubectl logs` real pode ter milhares de linhas. A tool real deve filtrar (`--tail=50`, só erros) antes de devolver ao modelo.

---

## 🧪 Exercício

Troque `inspect_pod_failure` por uma versão real e compare os relatórios:

```python
# exemplo de exercício (não está no projeto)
@tool("inspect_pod_failure")
def inspect_pod_failure(pod_name: str) -> str:
    """Returns the last events and status reasons of pods whose name starts with pod_name."""
    result = subprocess.run(
        ["kubectl", "get", "pods", "-o", "wide"], capture_output=True, text=True, check=False
    )
    describe = subprocess.run(
        ["kubectl", "describe", "pods", "-l", f"app={pod_name}"], capture_output=True, text=True, check=False
    )
    return (result.stdout + "\n" + describe.stdout[-3000:]) or result.stderr
```

Com o `checkout-broken.yaml` aplicado, o agente deve chegar em `ImagePullBackOff` e sugerir corrigir a tag da imagem.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Agente de plantão | [`core/agents.py`](../core/agents.py) | `get_oncall_sre`, `allow_delegation=True` |
| Roteiro ReAct | [`labs/lab04_troubleshooting.py`](../labs/lab04_troubleshooting.py) | `task_diagnose` |
| Métricas e traces simulados | [`tools/obs_tools.py`](../tools/obs_tools.py) | Respostas por palavra-chave |
| Diagnóstico de pod simulado | [`tools/k8s_diag.py`](../tools/k8s_diag.py) | `inspect_pod_failure`, `suggest_fix` |
| Incidente real | [`checkout-broken.yaml`](../checkout-broken.yaml) | Imagem inexistente |

---

⬅️ Anterior: [02 · Canary: go/no-go](./02-canary-go-no-go.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Self-healing](./04-self-healing.md)**
