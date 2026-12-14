# FinOps com IA — caçar zumbis e dimensionar do tamanho certo

> Este doc cobre o [`lab09`](../labs/lab09_finops.py) e o arquivo [`data/inventario_cloud.json`](../data/inventario_cloud.json). Antes, leia o padrão "tool que lê arquivo" no [00 · Por onde começar](./00-START-HERE.md#o-padrão-dos-três-labs-tool-que-lê-llm-que-interpreta).
>
> **Em 30 segundos**
>
> - **FinOps** traz a responsabilidade pelo custo da nuvem para quem cria os recursos, e não só para quem paga a fatura.
> - Três alavancas: **custo no PR** (Infracost), **recursos zumbis** (pagos e sem uso) e **rightsizing/spot** (tamanho certo e desconto para cargas tolerantes).
> - O agente lê o inventário, classifica o desperdício e estima a economia.
> - LLM é bom para **classificar e explicar**; a **soma dos dólares** deve ser feita em código.
> - Os números do lab são pequenos de propósito: não dá para economizar mais do que a conta inteira.

---

## O que é

**Analogia: a assinatura de academia que você não usa.** Ninguém cancela de propósito; ela só fica lá, cobrando todo mês. Na nuvem é igual: um disco de um servidor que já foi apagado, um IP reservado para um teste de 2019. Ninguém lembra, mas a fatura lembra.

| Alavanca | O que procura | Exemplo no inventário |
| --- | --- | --- |
| **Zumbi** | Recurso pago que não está ligado a nada | Volume EBS `available` (sem instância), Elastic IP `unassociated` |
| **Rightsizing** | Recurso grande demais para o uso real | `m5.4xlarge` com 2,5% de CPU média |
| **Spot** | Carga que tolera interrupção rodando com desconto | Batch, ambientes de dev |
| **Custo no PR** | Ver o impacto **antes** de criar | "Esta mudança soma US$ 200/mês" comentado no PR |

```text
inventario_cloud.json ─► tool lê ─► LLM classifica
                                     ├─ zumbi        ─► deletar
                                     ├─ superdimens. ─► reduzir instância
                                     └─ ok           ─► nada
                              ─► relatório + economia estimada
```

> ✅ **Checkpoint**: o desperdício mais fácil de cortar é o que ninguém está usando. Comece pelos zumbis; eles não têm dono para reclamar.

---

## Como está no projeto

```json
// data/inventario_cloud.json (trecho)
{
  "id": "vol-0a1b2c3d", "type": "EBS Volume", "status": "available",
  "size_gb": 500, "cost_per_month": 50.00, "note": "Not attached to any instance"
},
{
  "id": "i-99887766", "type": "EC2 Instance", "instance_type": "m5.4xlarge",
  "avg_cpu_utilization": "2.5%", "cost_per_month": 340.00, "note": "Extremely overprovisioned"
},
{
  "id": "eipalloc-001122", "type": "Elastic IP", "status": "unassociated", "cost_per_month": 5.00
}
```

```python
# labs/lab09_finops.py
@tool("analyze_cloud_costs")
def analyze_cloud_costs(file_path: str) -> dict:
    """Reads a cloud resource inventory and returns the data for cost-saving analysis."""
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

cloud_inventory_path = os.path.join(PROJECT_ROOT, "data", "inventario_cloud.json")

agent = get_finops_agent(tools=[analyze_cloud_costs])

task_audit_finops = Task(
    description=f"""
    Analise o inventário em '{cloud_inventory_path}'. 
    Identifique: 
    1. Recursos 'Zumbis' (volumes disponíveis mas não usados, IPs soltos).
    2. Instâncias superdimensionadas (Rightsizing).
    Calcule a economia total estimada em dólares e gere um relatório de recomendações.""",
    agent=agent,
    expected_output="Relatório de FinOps com lista de cortes e economia total estimada."
)
```

### A conta que dá para conferir

| Recurso | Custo/mês | Ação | Economia |
| --- | --- | --- | --- |
| EBS `vol-0a1b2c3d` (zumbi) | US$ 50 | Snapshot e deletar | US$ 50 |
| Elastic IP (zumbi) | US$ 5 | Liberar | US$ 5 |
| `m5.4xlarge` a 2,5% de CPU | US$ 340 | Reduzir (ex.: para uma instância bem menor) | Depende do tamanho novo |
| **Conta inteira** | **US$ 395** | | No máximo US$ 395 |

Qualquer relatório que prometa economizar mais de US$ 395/mês com este inventário está errado, por mais convincente que pareça.

> ✅ **Checkpoint**: o LLM classifica e explica; a aritmética tem que ser verificável. Dinheiro é o lugar onde alucinação dói mais.

---

## ⚠️ Pegadinhas

- **LLM somando dinheiro.** Modelos erram contas, principalmente o de 8B. Peça para o agente listar os itens e faça a soma em Python (ou confira à mão como na tabela acima).
- **Rightsizing só com CPU.** 2,5% de CPU média não diz nada sobre memória ou picos. Reduzir uma instância que usa 90% de RAM derruba a aplicação. Olhe CPU, memória e o pico de 30 dias.
- **Deletar zumbi sem snapshot.** "Disponível" pode ser o disco de um banco que alguém desligou para manutenção. Faça snapshot (barato) antes de apagar o volume.
- **Mock com números próprios.** O `analyze_finops_costs` de `governance_tools.py` fala em "3x EBS Volumes" e "c5.2xlarge", que não existem no inventário. Se a tool não lê o dado, o relatório não é sobre a sua conta.

---

## 🧪 Exercício

1. **Conta em código.** Crie uma tool `sum_savings(resource_ids: list[str])` que lê o inventário e soma o `cost_per_month` dos IDs indicados. Dê ao agente e peça para ele usá-la no total.
2. **Custo no PR.** Desenhe um job de CI que roda o Infracost no diff do Terraform (`infracost diff`) e passa o resultado para um agente que escreve o comentário do PR em linguagem de produto ("esta mudança aumenta a conta em ~US$ X/mês por causa de Y").
3. **Spot.** Acrescente ao inventário um recurso com `"workload": "batch"` e veja se o agente sugere spot para ele (e não para o banco de produção).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Inventário | [`data/inventario_cloud.json`](../data/inventario_cloud.json) | `status`, `avg_cpu_utilization`, `cost_per_month` |
| Tool e tarefa | [`labs/lab09_finops.py`](../labs/lab09_finops.py) | `analyze_cloud_costs`, "Calcule a economia" |
| Persona | [`core/agents.py`](../core/agents.py) | `get_finops_agent` |
| Mock para contraste | [`tools/governance_tools.py`](../tools/governance_tools.py) | `analyze_finops_costs` |

---

⬅️ Anterior: [02 · CI/CD Copilot](./02-cicd-copilot.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Glossário](./04-glossario.md)**
