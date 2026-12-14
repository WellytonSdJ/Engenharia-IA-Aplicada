# RAG e prompting para infraestrutura — consultar antes de gerar

> Este doc cobre a tool [`check_compliance_rules`](../tools/policy_rag.py) e as técnicas de prompt usadas no módulo. Antes, leia [01 · CrewAI](./01-crewai-agentes-tarefas-e-crews.md). RAG com recuperação de verdade (banco de grafos) está no [módulo 02](../../../modulo02-integracao-apis-llms/06-rag-neo4j-students/docs/01-rag-com-grafos.md); aqui o foco é o **porquê** em sistemas críticos.
>
> **Em 30 segundos**
>
> - Em infraestrutura, alucinação custa caro: um bucket na região errada ou público é incidente.
> - **RAG** (Retrieval-Augmented Generation) = a IA **consulta** uma fonte (normas, docs) e **depois** gera.
> - No Nexus, a consulta é uma **tool**: o agente decide chamar `check_compliance_rules` antes de responder.
> - Essa tool é um **dublê**: devolve sempre o mesmo texto. O padrão é real; a busca, não.
> - **Chain-of-Thought** (plano antes da ação) e **few-shot** (exemplos do padrão da casa) completam o kit contra alucinação.

---

## O que é

**Analogia: o engenheiro novo e o manual da empresa.** Um engenheiro competente, recém-contratado, sabe Terraform. Mas ele não sabe que aqui todo recurso começa com `nexus-` e mora em `us-east-1`. Se ele "chutar", erra. Se abrir o manual antes, acerta. O LLM é esse engenheiro: conhece o mundo, não conhece **a sua casa**.

```text
sem RAG:  pedido ─► LLM ─► "bucket meus-logs em sa-east-1"   (plausível e errado)
com RAG:  pedido ─► LLM ─► tool: normas? ─► "prefixo nexus-, us-east-1, privado"
                        ─► LLM ─► "bucket nexus-logs em us-east-1, privado"
```

| Técnica | O que faz | Quando usar |
| --- | --- | --- |
| **RAG** | Traz conhecimento externo e atual para o contexto | Normas, runbooks, docs que mudam |
| **Chain-of-Thought (CoT)** | Obriga o modelo a escrever o plano antes de agir | Antes de comandos CLI ou mudanças |
| **Few-shot** | Mostra exemplos do formato esperado | Para seguir um padrão da casa |

> ✅ **Checkpoint**: a IA não deve adivinhar a regra da empresa. Ela deve **perguntar** para uma fonte e só depois gerar.

---

## Como está no projeto

```python
# tools/policy_rag.py
@tool("check_compliance_rules")
def check_compliance_rules(query: str) -> str:
    """Queries corporate naming, tagging, and security compliance policies for the Nexus organization."""
    return "Policy Rules: Prefix must be 'nexus-', region must be 'us-east-1', and S3 buckets must always be private."
```

```python
# labs/lab01_foundation.py
architect = get_architect(tools=[check_compliance_rules])

task_design_s3 = Task(
    description="Desenhe um bucket S3 para logs seguindo as normas da empresa Nexus.",
    ...
)
```

Repare em três coisas:

1. **Quem decide consultar é o agente.** A tarefa só diz "seguindo as normas"; a docstring da tool diz que ela consulta normas. O modelo liga os pontos.
2. **O parâmetro `query` é ignorado.** Qualquer pergunta recebe a mesma resposta. Num RAG real, a `query` iria para uma busca.
3. **A resposta é texto curto e direto.** É exatamente o que um bom retriever devolveria: só o trecho relevante, não o manual inteiro.

### O desenho ideal × o que foi feito

| Etapa de RAG | RAG real | Neste lab |
| --- | --- | --- |
| Indexar documentos | Normas em PDF/Markdown → chunks → embeddings | — |
| Recuperar | Busca por similaridade com a `query` | String fixa |
| Aumentar o prompt | Trechos recuperados entram no contexto | Igual (via resposta da tool) |
| Gerar | LLM responde com base nos trechos | Igual |

As duas últimas linhas são o que importa para entender o padrão. A recuperação de verdade, com embeddings, foi construída no [módulo 04, projeto 03](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/01-embeddings-e-similaridade.md). O [projeto 05](../../05-runbooks-guardrails-e-orquestracao/docs/01-rag-de-runbooks-e-post-mortem.md) deste módulo dá um passo além e lê um runbook de verdade do disco.

---

## Chain-of-Thought e few-shot no Nexus

O CrewAI já induz um tipo de CoT: o agente escreve um "Thought" antes de cada ação (veja com `verbose=True`). Você pode reforçar isso na tarefa:

```python
# exemplo ilustrativo (não está nos labs)
Task(
    description="""Antes de gerar qualquer código, escreva um plano numerado:
    1) quais recursos serão criados, 2) quais normas se aplicam, 3) riscos.
    Só depois gere o HCL.""",
    ...
)
```

Few-shot é colar, na tarefa ou na `backstory`, um exemplo do que a casa considera "certo". O modelo copia o estilo do exemplo com muito mais fidelidade do que segue uma regra escrita.

---

## ⚠️ Pegadinhas

- **Achar que o lab01 tem busca.** Não tem: `check_compliance_rules` responde igual para "normas de bucket" e "qual a cor do logo". Não use este código como base de um RAG real.
- **Confiar que o agente sempre vai chamar a tool.** Modelos pequenos às vezes respondem direto, sem consultar. Se a consulta é obrigatória, diga isso na `description` ("use check_compliance_rules antes de responder") ou passe as normas direto no contexto.
- **Mandar o manual inteiro.** Se a tool devolver 50 páginas, você estoura o contexto e o modelo se perde. O "R" de RAG é recuperar **só o trecho relevante**.

---

## 🧪 Exercício

1. Crie um "padrão Nexus" de bucket (um bloco HCL de exemplo) e coloque-o como few-shot na `description` da tarefa do lab01. Compare o plano gerado com e sem o exemplo.
2. Transforme `check_compliance_rules` num RAG mínimo: um dicionário `{"naming": "...", "region": "...", "s3": "..."}` e uma busca por palavra-chave na `query`. Veja o agente receber só a norma pedida.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Tool de normas | [`tools/policy_rag.py`](../tools/policy_rag.py) | Docstring e resposta fixa |
| Agente que consulta | [`labs/lab01_foundation.py`](../labs/lab01_foundation.py) | `get_architect(tools=[check_compliance_rules])` |
| Backstory com foco em governança | [`core/agents.py`](../core/agents.py) | `get_architect` |

---

⬅️ Anterior: [01 · CrewAI: agentes, tarefas e crews](./01-crewai-agentes-tarefas-e-crews.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · IaC Copilot: gerar e gravar HCL](./03-iac-copilot-gerar-e-gravar-hcl.md)**
