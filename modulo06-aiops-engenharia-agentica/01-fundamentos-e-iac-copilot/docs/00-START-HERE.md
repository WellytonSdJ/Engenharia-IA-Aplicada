# Por onde começar

Primeiro projeto do módulo 06. Até o módulo 05, o LLM ou estava dentro de um app (gateways, agentes de chat) ou ajudava a construir produto. Agora ele vai para a **operação**: o time de plataforma ganha um esquadrão de agentes que escreve Terraform, mexe em Kubernetes, lê alertas e controla custos. Esse esquadrão se chama **Nexus**.

---

## O que estamos construindo e por quê

O módulo inteiro gira em torno de um código só, com uma peça nova por aula:

```text
core/llm_config.py   → um LLM central para todos os agentes
core/agents.py       → uma fábrica com 11 agentes especialistas
tools/*.py           → as "mãos" dos agentes (scanner, kubectl, arquivos)
labs/labNN_*.py      → um script por aula, que monta a equipe e dispara a tarefa
```

Este projeto cobre as duas primeiras aulas: **fundamentos** (o que é um agente e como o CrewAI organiza uma equipe) e o **IaC Copilot** (a IA gerando e auditando Terraform).

A pergunta desta unidade:

> **"Dá para confiar numa IA para escrever infraestrutura? O que precisa existir em volta dela?"**

| Problema | Resposta do projeto | Doc |
| --- | --- | --- |
| Um prompt solto não tem papel nem processo | `Agent` + `Task` + `Crew` do CrewAI | [01](./01-crewai-agentes-tarefas-e-crews.md) |
| A IA "adivinha" as normas da empresa | Tool de consulta às normas (RAG) e técnicas de prompt | [02](./02-rag-e-prompting-para-infra.md) |
| Texto no chat não vira infraestrutura | Tool `write_file` grava o `main.tf` | [03](./03-iac-copilot-gerar-e-gravar-hcl.md) |
| Código gerado pode ser inseguro ou caro | Checkov (segurança) + OPA (regras de negócio) | [04](./04-compliance-as-code-checkov-e-opa.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | [ReAct no módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/04-react.md) e [function calling](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/01-function-calling-e-design-de-tools.md) | O loop do agente e o que é uma tool; aqui só muda o framework |
| 1 | [01-crewai-agentes-tarefas-e-crews.md](./01-crewai-agentes-tarefas-e-crews.md) | O vocabulário do módulo inteiro |
| 2 | [02-rag-e-prompting-para-infra.md](./02-rag-e-prompting-para-infra.md) | Por que a IA precisa consultar antes de gerar |
| 3 | [03-iac-copilot-gerar-e-gravar-hcl.md](./03-iac-copilot-gerar-e-gravar-hcl.md) | A IA escrevendo arquivos de infraestrutura |
| 4 | [04-compliance-as-code-checkov-e-opa.md](./04-compliance-as-code-checkov-e-opa.md) | Quem confere o que a IA escreveu |
| 5 | [05-glossario.md](./05-glossario.md) | Consulta rápida |

---

## Mapa do código

| Arquivo | Doc | O que faz |
| --- | --- | --- |
| [`core/llm_config.py`](../core/llm_config.py) | 01 | `nexus_llm`: `groq/llama-3.1-8b-instant`, `temperature=0.2`, chave do `.env` |
| [`core/agents.py`](../core/agents.py) | 01 | Fábrica de agentes; aqui usamos `get_architect` e `get_auditor` (os outros 9 aparecem nos próximos projetos) |
| [`tools/policy_rag.py`](../tools/policy_rag.py) | 02 | `check_compliance_rules`: devolve as normas da Nexus |
| [`tools/file_writer.py`](../tools/file_writer.py) | 03 | `write_file`: grava conteúdo no disco, limpando as cercas de Markdown |
| [`tools/security_scan.py`](../tools/security_scan.py) | 04 | `run_checkov_scan` (Checkov real) e `validate_opa_policies` (regras simuladas) |
| [`labs/lab01_foundation.py`](../labs/lab01_foundation.py) | 01, 02 | Crew de 1 agente e 1 tarefa: desenhar o bucket de logs |
| [`labs/lab02_iac_copilot.py`](../labs/lab02_iac_copilot.py) | 03, 04 | Crew sequencial: arquiteto gera, auditor valida |
| [`main.tf`](../main.tf) | 03 | Exemplo do que o lab02 grava |
| [`requirements.txt`](../requirements.txt) | 01 | `crewai==1.14.4`, `litellm`, `checkov<3.0.0`, `streamlit`, etc. |

---

## O fluxo em uma linha

```text
lab02: Crew(sequential) ─► Task 1 (Arquiteto) ─► write_file("main.tf")
                        ─► Task 2 (Auditor)   ─► run_checkov_scan + validate_opa_policies ─► relatório final
```

---

## Como rodar e ver o que importa

```bash
pip install -r requirements.txt
cp .env.example .env                 # GROQ_API_KEY=gsk_...
python labs/lab01_foundation.py
python labs/lab02_iac_copilot.py
```

1. No lab01, com `verbose=True`, repare no agente chamando `check_compliance_rules` **antes** de responder: o plano sai com prefixo `nexus-` e região `us-east-1`.
2. No lab02, abra o `main.tf` que apareceu na pasta: ele foi escrito pela tool, não por você.
3. Veja o resultado do Checkov no log do auditor. Se o `checkov` não estiver no PATH, a tool devolve um aviso em vez de quebrar (doc 04).
4. Rode o lab02 duas vezes e compare os `main.tf`: com `temperature=0.2` eles mudam pouco, mas mudam.

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Few-shot com um "padrão Nexus" de bucket | [02 · RAG e prompting](./02-rag-e-prompting-para-infra.md#-exercício) |
| Fechar o laço "Checkov reprova → arquiteto corrige" | [04 · Compliance as code](./04-compliance-as-code-checkov-e-opa.md#-exercício) |
| Escrever as regras de OPA em Rego de verdade | [04 · Compliance as code](./04-compliance-as-code-checkov-e-opa.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · CrewAI: agentes, tarefas e crews](./01-crewai-agentes-tarefas-e-crews.md)**
