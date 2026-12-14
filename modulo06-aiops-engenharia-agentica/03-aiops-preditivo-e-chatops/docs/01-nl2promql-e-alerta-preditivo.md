# NL2PromQL e alerta preditivo — perguntar em português e ser avisado antes da queda

> Este doc cobre `nl_to_promql` e `predictive_disk_alert` em [`tools/aiops_tools.py`](../tools/aiops_tools.py) e o [`lab05`](../labs/lab05_aiops.py). Linguagem natural → linguagem de consulta já apareceu no [módulo 02](../../../modulo02-integracao-apis-llms/06-rag-neo4j-students/docs/03-text-to-cypher.md) (com Cypher); aqui o alvo é o PromQL e o foco novo é a **previsão**.
>
> **Em 30 segundos**
>
> - **NL2Q** (Natural Language to Query): o SRE escreve "taxa de erro do checkout" e recebe o PromQL pronto. Democratiza a observabilidade.
> - **Alerta estático** ("CPU > 90%") avisa tarde ou faz barulho à toa: 90% na Black Friday é normal.
> - **AIOps** usa modelos de séries temporais: **Prophet** prevê a tendência com sazonalidade e **Isolation Forest** acha pontos fora da curva.
> - O alerta preditivo toca **antes** da queda: "o disco enche em 4 horas".
> - No Nexus, as duas tools são **simuladas** por palavras-chave. O padrão é real; o ML, não.

---

## O que é

**Analogia: o marcador de combustível com autonomia.** O alerta estático é a luz da reserva: acende quando já está quase vazio. O alerta preditivo é o painel que diz "autonomia: 40 km". Ele olha o consumo recente e projeta quando você vai parar no acostamento. Dá tempo de achar um posto.

```text
uso do disco
100% ┤                                   ✕ saturação prevista (+4 h)
 90% ┤ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ╱ ─ limite do alerta estático (toca tarde)
 85% ┤                          ●●●●●╱
     ┤                  ●●●●●●●     ← agora: o preditivo já toca aqui
     ┤          ●●●●●●●
     └────────────────────────────────────► tempo
```

| | Alerta estático | Alerta preditivo (AIOps) |
| --- | --- | --- |
| Regra | Limite fixo | Tendência e padrão aprendidos do histórico |
| Avisa | Quando já passou do limite | Antes de chegar lá |
| Ruído | Alto em picos normais (sazonais) | Menor: entende que segunda às 9h é pico |
| Técnicas | — | Regressão, Prophet (previsão), Isolation Forest (anomalia) |

| Técnica | Pergunta que responde |
| --- | --- |
| **Regressão linear** | "No ritmo atual, quando chega a 100%?" |
| **Prophet** | "Qual o valor esperado para amanhã, considerando dia da semana e feriados?" |
| **Isolation Forest** | "Este ponto é estranho comparado aos outros?" |

> ✅ **Checkpoint**: AIOps não é "alertar mais". É alertar **antes** e alertar **menos** à toa.

---

## Como está no projeto

### Linguagem natural → PromQL

```python
# tools/aiops_tools.py
@tool("nl_to_promql")
def nl_to_promql(natural_language_query: str):
    """
    Aula 5.1: Converte linguagem natural para PromQL ou LogQL.
    Exemplo de uso: "Mostre a taxa de erro do pod de checkout nos últimos 5 minutos"
    """
    # Simula a tradução generativa
    if "taxa de erro" in natural_language_query.lower() or "error" in natural_language_query.lower():
        return 'rate(http_requests_total{status=~"5.."}[5m]) / rate(http_requests_total[5m])'
    if "disco" in natural_language_query.lower() or "disk" in natural_language_query.lower():
        return 'node_filesystem_avail_bytes{mountpoint="/data"} / node_filesystem_size_bytes{mountpoint="/data"} * 100'
    
    return 'up{job="kubernetes-pods"}'
```

As consultas devolvidas são PromQL de verdade e valem a leitura:

| Consulta | O que calcula |
| --- | --- |
| `rate(http_requests_total{status=~"5.."}[5m]) / rate(http_requests_total[5m])` | Fração de respostas 5xx nos últimos 5 minutos |
| `node_filesystem_avail_bytes{...} / node_filesystem_size_bytes{...} * 100` | Percentual de disco **livre** em `/data` |
| `up{job="kubernetes-pods"}` | Se cada alvo está respondendo (1) ou não (0) |

Repare: quem "traduz" aqui não é o LLM, é um `if`. Num NL2Q real, a tradução seria do próprio modelo (com exemplos de métricas existentes no prompt), e a consulta seria **validada** no Prometheus antes de ser usada.

### Alerta preditivo

```python
# tools/aiops_tools.py
@tool("predictive_disk_alert")
def predictive_disk_alert(metrics_history: str):
    """
    Aula 5.2 e Prática 4: Analisa o histórico de métricas usando algoritmos preditivos (Prophet/Isolation Forest).
    Prevê quando um recurso vai saturar.
    """
    # Simulação de um modelo de Machine Learning detectando tendência
    if "growth" in metrics_history.lower() or "crescimento" in metrics_history.lower():
        return """🚨 [ALERTA PREDITIVO - MACHINE LEARNING]
        Anomalia Detectada: Crescimento acelerado no volume /data.
        Previsão (Prophet Algorithm): Saturação de 100% ocorrerá em exatas 4 horas.
        Ação Recomendada: Acionar script de limpeza de logs ou escalar o PVC."""
    
    return "✅ Padrão de uso normal. Sem anomalias na série temporal."
```

```python
# labs/lab05_aiops.py
task_aiops_workflow = Task(
    description="""Temos um relato de lentidão no banco de dados e suspeita de disco enchendo. Execute o fluxo de AIOps:
    1. Traduza o pedido "qual a porcentagem de disco livre?" para PromQL.
    2. Avalie o histórico de métricas: 'Uso atual 85%. Crescimento de 2GB por hora contínuo'. Gere uma previsão de quebra.
    3. Crie um Dashboard dinâmico do Grafana para a equipe acompanhar o incidente de 'Disk Saturation'.""",
    expected_output="O PromQL gerado, o alerta preditivo detalhado e o JSON do dashboard.",
    agent=aiops_agent
)
```

O texto "Crescimento de 2GB por hora" contém "crescimento", e é isso que dispara o alerta, não um cálculo. Os "4 horas" estão fixos na string.

### O desenho ideal × o que foi feito

| Etapa | AIOps real | Neste lab |
| --- | --- | --- |
| Dados | Série temporal do Prometheus (`query_range`) | Uma frase na tarefa |
| Modelo | Regressão / Prophet / Isolation Forest | `if "crescimento" in texto` |
| Resultado | Horas até saturar, calculadas | "4 horas" fixo |
| Papel do LLM | Explicar o resultado e sugerir ação | Igual |

O `requirements.txt` já traz `pandas` e `numpy`, prontos para a versão real (exercício abaixo).

---

## ⚠️ Pegadinhas

- **Não confie nos "4 horas".** Mude a tarefa para "uso 10%, crescimento de 1 MB por dia" e o alerta continua dizendo 4 horas. Número que não vem de cálculo é ficção.
- **"85% de uso" × "% livre".** A consulta de disco devolve o **livre**. 85% de uso = 15% livre. LLMs trocam essas duas leituras com frequência; deixe a unidade explícita nas descrições das tools.
- **NL2Q sem validação.** Uma consulta gerada por LLM pode citar uma métrica que não existe no seu Prometheus e devolver vazio, o que parece "tudo normal". Valide a consulta antes de tirar conclusões.
- **"Prophet" no texto não é Prophet rodando.** A saída menciona o algoritmo, mas nenhuma biblioteca de ML é chamada. Desconfie de saídas que citam técnicas sem mostrar números de entrada.

---

## 🧪 Exercício

Troque o `if` por uma previsão de verdade com regressão linear:

```python
# exemplo de exercício (não está no projeto)
import numpy as np

def hours_to_full(usage_percent: list[float], interval_hours: float = 1.0) -> float | None:
    """Fit a line to the usage history and return hours until it reaches 100%."""
    x = np.arange(len(usage_percent)) * interval_hours
    slope, intercept = np.polyfit(x, usage_percent, 1)
    if slope <= 0:
        return None  # not growing
    return (100 - usage_percent[-1]) / slope
```

Com `[77, 79, 81, 83, 85]` (um ponto por hora, subindo 2% a cada hora), o resultado é (100 − 85) / 2 = 7,5 horas. Faça a tool receber a série (ou buscá-la no Prometheus) e devolver esse número calculado. O LLM continua responsável por explicar e sugerir a ação.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| NL → PromQL | [`tools/aiops_tools.py`](../tools/aiops_tools.py) | `nl_to_promql`, as 3 consultas |
| Alerta preditivo simulado | [`tools/aiops_tools.py`](../tools/aiops_tools.py) | `predictive_disk_alert` |
| Fluxo de AIOps | [`labs/lab05_aiops.py`](../labs/lab05_aiops.py) | `task_aiops_workflow` |
| Agente AIOps | [`core/agents.py`](../core/agents.py) | `get_aiops_agent`, backstory com Prophet e Isolation Forest |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · Dashboards dinâmicos](./02-dashboards-dinamicos.md)**
