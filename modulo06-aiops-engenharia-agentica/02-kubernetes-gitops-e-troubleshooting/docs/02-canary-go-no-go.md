# Canary: go/no-go — a IA decide se o deploy segue ou volta

> Este doc cobre `analyze_canary_metrics` em [`tools/k8s_ops.py`](../tools/k8s_ops.py) e a terceira tarefa do [`lab03`](../labs/lab03_k8s_ops.py). Antes, leia [01 · Manifestos e GitOps](./01-manifestos-k8s-e-gitops.md).
>
> **Em 30 segundos**
>
> - **Canary deployment**: a versão nova recebe só uma fatia do tráfego (ex.: 5%) antes de ir para todos.
> - A pergunta do canary é binária: **go** (promover) ou **no-go** (rollback).
> - A decisão vem de **métricas** comparadas com uma linha de base: taxa de erro, latência.
> - No Nexus, a regra é determinística (erro > 5% → rollback) e mora na **tool**. O agente só chama e relata.
> - Rollback preventivo: voltar **antes** de o problema atingir todo mundo.

---

## O que é

**Analogia: o canário na mina de carvão.** Mineiros levavam um canário: se o gás tóxico aparecesse, o passarinho passava mal primeiro e dava tempo de sair. No deploy, os 5% de usuários que recebem a versão nova são o aviso antecipado. Melhor 5% verem um erro do que 100%.

```text
v1 ████████████████████ 95% do tráfego
v2 █                     5% ─► métricas: error_rate, latency
                                  │
                   error_rate > 5%?  ─sim─► ROLLBACK (v2 sai)
                                  └─não─► PROCEED (v2 sobe para 25%, 50%, 100%)
```

| Métrica | O que revela |
| --- | --- |
| Taxa de erro (5xx) | A versão nova quebra requisições |
| Latência (p95/p99) | A versão nova está mais lenta |
| Saturação (CPU/memória) | A versão nova consome mais recurso |

> ✅ **Checkpoint**: canary troca "deu certo no staging" por "está dando certo com usuário real, numa fatia pequena".

---

## Como está no projeto

```python
# tools/k8s_ops.py
@tool("analyze_canary_metrics")
def analyze_canary_metrics(metrics_data: str) -> str:
    """Analyzes application metrics to decide if a Canary Rollout should proceed or rollback."""
    match = re.search(r"error_rate:\s*([\d.]+)\s*%", metrics_data, re.IGNORECASE)
    if match and float(match.group(1)) > 5:
        return "❌ ROLLBACK: Elevated error rate detected in Canary pods. Reverting deployment."
    return "✅ PROCEED: Metrics are stable. Canary rollout approved for production."
```

```python
# labs/lab03_k8s_ops.py
task_monitor = Task(
    description="Após o deploy, analise estas métricas: 'error_rate: 1%, latency: 80ms'. Decida o sucesso do rollout.",
    expected_output="Decisão final sobre o estado do deploy (Healthy/Unhealthy).",
    agent=sre
)
```

| Decisão de desenho | Por quê |
| --- | --- |
| O limite (5%) está em **código**, não no prompt | Decisão de produção não pode variar com a temperatura do modelo |
| A tool recebe **texto** e extrai com regex | Funciona com o que o agente repassar, desde que siga `error_rate: N%` |
| O agente **relata**, não decide | O LLM explica o resultado; a regra é determinística |

Esse é o padrão que vai se repetir no módulo: **o LLM orquestra e explica, o código decide o que é crítico**.

### Remediação em tempo real

Quando o canary dá no-go, o rollback precisa ser imediato. Em Kubernetes puro, é um `kubectl rollout undo deployment/<nome>`. Em ferramentas como Argo Rollouts e Flagger, a análise e o rollback são automáticos, com as métricas vindas do Prometheus. No Nexus, a tool só **anuncia** o rollback; ela não executa comando nenhum.

---

## ⚠️ Pegadinhas

- **A latência é ignorada.** A tarefa manda `latency: 80ms`, mas a regex só olha `error_rate`. Uma versão com 0% de erro e 5 segundos de latência seria aprovada.
- **Formato frágil.** `"erro: 12%"` ou `"error rate = 12%"` não casam com a regex, e o resultado padrão é **PROCEED**. Num gate de segurança, a falta de dado deveria reprovar (*fail closed*), não aprovar.
- **Sem linha de base.** "5%" é absoluto. Um serviço que normalmente tem 4% de erro passa sempre; um que tem 0,1% e foi para 3% também passa. Compare com a versão estável, não com um número fixo.
- **"ROLLBACK" sem rollback.** A mensagem diz "Reverting deployment", mas nada é revertido. Não confunda o relato com a ação.

---

## 🧪 Exercício

1. Estenda `analyze_canary_metrics` para extrair `latency: Nms` e reprovar acima de 300 ms.
2. Faça a tool devolver **no-go** quando não encontrar nenhuma métrica.
3. Desenhe a versão com linha de base: a tool recebe as métricas da v1 e da v2 e reprova se a v2 piorar mais de 20%.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Regra do canary | [`tools/k8s_ops.py`](../tools/k8s_ops.py) | `analyze_canary_metrics`, regex, limite 5 |
| Tarefa de monitoramento | [`labs/lab03_k8s_ops.py`](../labs/lab03_k8s_ops.py) | `task_monitor` |
| Agente SRE | [`core/agents.py`](../core/agents.py) | `get_sre_agent` |

---

⬅️ Anterior: [01 · Manifestos Kubernetes e GitOps](./01-manifestos-k8s-e-gitops.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Troubleshooting com ReAct e observabilidade](./03-troubleshooting-react-e-observabilidade.md)**
