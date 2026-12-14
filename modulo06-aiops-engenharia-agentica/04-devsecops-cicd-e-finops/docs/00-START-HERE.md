# Por onde começar

Quarto projeto do módulo 06. Até aqui, muitas tools do Nexus eram **dublês** que devolviam respostas fixas (normas, métricas, diagnóstico de pod). Neste projeto, as tools passam a **ler arquivos de verdade**, e o trabalho do LLM vira o que ele faz melhor: ler muito dado e separar o que importa.

---

## O que estamos construindo e por quê

| Aula | Lab | Desperdício atacado |
| --- | --- | --- |
| DevSecOps + IA | `lab07_devsecops.py` | **Risco**: centenas de alertas "Critical" escondendo o único que importa |
| CI/CD Copilot | `lab08_cicd.py` | **Tempo**: pipeline que baixa tudo do zero a cada push |
| FinOps | `lab09_finops.py` | **Dinheiro**: disco órfão, IP solto e instância gigante ociosa |

A pergunta desta unidade:

> **"Onde a IA rende mais na plataforma: gerando coisas ou lendo o que já existe e dizendo o que priorizar?"**

### O padrão dos três labs: tool que lê, LLM que interpreta

```text
arquivo real (JSON/YAML) ──► tool lê e devolve os dados ──► LLM filtra, prioriza, explica ──► relatório
```

```python
# labs/lab09_finops.py
@tool("analyze_cloud_costs")
def analyze_cloud_costs(file_path: str) -> dict:
    """Reads a cloud resource inventory and returns the data for cost-saving analysis."""
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)
```

Compare com as versões "mock" que ficaram em [`tools/governance_tools.py`](../tools/governance_tools.py):

```python
# tools/governance_tools.py
@tool("analyze_finops_costs")
def analyze_finops_costs(current_resources_inventory: str) -> str:
    """Identifies zombie resources and suggests cost-saving spot instances."""
    return """
    💰 [FINOPS REPORT]
    - 3x EBS Volumes 'Available' (Zombie): Monthly wasted cost $45.00.
    ...
```

| | Tool mock (`governance_tools.py`) | Tool que lê arquivo (labs) |
| --- | --- | --- |
| Resposta | Sempre a mesma, já "analisada" | Os dados crus do arquivo |
| Quem analisa | Ninguém (o texto já vem pronto) | O LLM |
| Muda com a entrada? | Não | Sim: troque o JSON e o relatório muda |
| Serve para | Demo sem dependências | Estudar o raciocínio do agente |

Os labs **não** usam `governance_tools.py`. Ele fica no projeto como contraste: repare que o mock de DevSecOps fala de uma CVE em `lib-xml` que nem existe no `trivy.json`.

> ✅ **Checkpoint**: quando a tool devolve dado cru, o agente precisa **raciocinar**. Quando devolve a conclusão pronta, o agente só repete.

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | Trilha do [projeto 01](../../01-fundamentos-e-iac-copilot/docs/00-START-HERE.md#trilha-de-leitura) | CrewAI e tools |
| 1 | [01-triagem-de-vulnerabilidades-com-ia.md](./01-triagem-de-vulnerabilidades-com-ia.md) | Achar a agulha (backdoor) no palheiro (alertas) |
| 2 | [02-cicd-copilot.md](./02-cicd-copilot.md) | O agente como revisor de pipeline |
| 3 | [03-finops-com-ia.md](./03-finops-com-ia.md) | O agente como auditor de custos |
| 4 | [04-glossario.md](./04-glossario.md) | Consulta rápida |

---

## Mapa do código

Novos em relação ao projeto 03 (o `core/` é o mesmo):

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`labs/lab07_devsecops.py`](../labs/lab07_devsecops.py) | 01 | Tool `analyze_trivy_report` + tarefa de triagem |
| [`data/trivy.json`](../data/trivy.json) | 01 | Scan da imagem `python:3.11-slim` com 3 vulnerabilidades |
| [`labs/lab08_cicd.py`](../labs/lab08_cicd.py) | 02 | Tool `analyze_workflow_yaml` + tarefa de otimização |
| [`data/workflow_lento.yaml`](../data/workflow_lento.yaml) | 02 | Pipeline sem cache |
| [`data/workflow_rapido.yaml`](../data/workflow_rapido.yaml) | 02 | Referência com `actions/cache` |
| [`labs/lab09_finops.py`](../labs/lab09_finops.py) | 03 | Tool `analyze_cloud_costs` + tarefa de auditoria |
| [`data/inventario_cloud.json`](../data/inventario_cloud.json) | 03 | 3 recursos AWS com custo mensal |
| [`tools/governance_tools.py`](../tools/governance_tools.py) | 00 | Mocks das três tools (não usados) |
| [`core/agents.py`](../core/agents.py) | 01–03 | `get_devsecops_agent`, `get_cicd_agent`, `get_finops_agent` |

---

## O fluxo em uma linha

```text
lab07: trivy.json ─► LLM ─► "CVE-2024-3094 é backdoor ativo; o resto é ruído" ─► plano de ação
lab08: workflow_lento.yaml ─► LLM ─► "falta cache" ─► YAML com actions/cache
lab09: inventario_cloud.json ─► LLM ─► zumbis + rightsizing ─► economia estimada
```

---

## Como rodar e ver o que importa

```bash
python labs/lab07_devsecops.py
python labs/lab08_cicd.py
python labs/lab09_finops.py
```

1. No lab07, confira se o relatório dá a versão certa de correção do XZ (doc 01: o próprio JSON tem uma armadilha).
2. No lab08, compare a sugestão do agente com o `workflow_rapido.yaml`.
3. No lab09, refaça a conta da economia com uma calculadora (doc 03).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Pré-filtrar o scan em código antes do LLM | [01 · Triagem](./01-triagem-de-vulnerabilidades-com-ia.md#-exercício) |
| CI adaptativo e gate com auto-rollback | [02 · CI/CD Copilot](./02-cicd-copilot.md#-exercício) |
| Calcular a economia em código e comentar custo no PR | [03 · FinOps](./03-finops-com-ia.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Triagem de vulnerabilidades com IA](./01-triagem-de-vulnerabilidades-com-ia.md)**
