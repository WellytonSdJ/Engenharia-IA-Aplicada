# CrewAI: agentes, tarefas e crews — montar uma equipe em vez de um prompt

> Este doc cobre o alicerce do módulo 06: [`core/llm_config.py`](../core/llm_config.py), [`core/agents.py`](../core/agents.py) e o [`lab01`](../labs/lab01_foundation.py). O loop ReAct e o conceito de tool já foram explicados no [módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/04-react.md); aqui o foco é o jeito CrewAI de organizar tudo isso.
>
> **Em 30 segundos**
>
> - Um **agente** é um LLM com **papel**, **objetivo** e **ferramentas**. No CrewAI isso vira `Agent(role, goal, backstory, tools, llm)`.
> - Uma **Task** é o trabalho: `description` (o pedido) + `expected_output` (como deve ser a entrega) + o agente responsável.
> - Uma **Crew** junta agentes e tarefas e escolhe o **processo**: `sequential` (uma tarefa depois da outra) ou `hierarchical` (um gerente delega).
> - `@tool` transforma uma função Python em ferramenta; a **docstring** é o que o modelo lê para decidir usá-la.
> - Um único `LLM` central (`nexus_llm`) serve todos os agentes; trocar de modelo é mexer em um arquivo.

---

## O que é

### Por que um LLM entende Terraform e YAML

Modelos de linguagem são **Transformers**: o mecanismo de *self-attention* deixa cada token "olhar" para todos os outros do contexto. Num arquivo HCL, isso permite ligar o `bucket` da linha 5 ao `acl` da linha 40. E como foram treinados com muito código público, eles conhecem a sintaxe de Terraform, Kubernetes e GitHub Actions.

A **tokenização** também importa: o código é quebrado em pedaços (`resource`, `"aws_`, `s3`, ...). Arquivos de infraestrutura grandes gastam muitos tokens, e isso pesa no custo e no limite de contexto.

| Família de modelo | Fama no mundo DevOps |
| --- | --- |
| GPT (OpenAI) | Versátil, bom raciocínio geral |
| Claude (Anthropic) | Popular entre devs por gerar código limpo |
| Modelos via AWS Bedrock | Governança enterprise: os dados ficam na conta AWS |
| Llama (Meta), via Groq | Aberto e barato; a Groq roda muito rápido. **É o que o Nexus usa** |

### De prompt a equipe

**Analogia: a obra.** Você não pede "construa uma casa" para uma pessoa só. Tem o **arquiteto** (desenha), o **engenheiro de segurança** (vistoria) e a **ordem de serviço** de cada um. Se o projeto for grande, tem um **mestre de obras** que distribui o trabalho.

| Obra | CrewAI | No Nexus |
| --- | --- | --- |
| Profissional | `Agent` | `get_architect()`, `get_auditor()` |
| Crachá + missão + currículo | `role`, `goal`, `backstory` | "Arquiteto de Cloud Nexus", "Projetar infraestrutura..." |
| Caixa de ferramentas | `tools=[...]` | `check_compliance_rules`, `write_file` |
| Ordem de serviço | `Task(description, expected_output, agent)` | "Desenhe um bucket S3 para logs..." |
| A obra toda | `Crew(agents, tasks, process)` | `Crew(agents=[architect], tasks=[task_design_s3])` |
| Ordem de execução | `Process.sequential` / `Process.hierarchical` | Sequencial até o projeto 05 |

```text
Crew.kickoff()
   │
   ├─► Task 1 ─► Agent A ─┐  loop: pensa → chama tool → observa → ... → resposta
   │                      └─► saída da Task 1 vira contexto da próxima
   └─► Task 2 ─► Agent B ─► resultado final
```

> ✅ **Checkpoint**: no CrewAI você não desenha o grafo; você descreve **quem** faz **o quê** e em que **ordem**. O framework monta o loop de cada agente.

### CrewAI × o que você já viu

| | LangGraph (módulos 02–04) | CrewAI (módulo 06) |
| --- | --- | --- |
| Unidade principal | Nó e aresta | Agente e tarefa |
| Fluxo | Você desenha (edges condicionais) | Você escolhe um processo pronto |
| Prompt do agente | Você escreve o system prompt | O CrewAI monta a partir de `role`/`goal`/`backstory` |
| Bom para | Controle fino do fluxo | Montar equipes de especialistas rápido |

---

## Como está no projeto

### 1. O LLM central

```python
# core/llm_config.py
import os
from dotenv import load_dotenv
from crewai import LLM

load_dotenv()

# Centraliza a inteligência do projeto
nexus_llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)
```

| Linha-chave | Por quê |
| --- | --- |
| `load_dotenv()` | Lê o `.env` e põe `GROQ_API_KEY` no ambiente (mesmo papel do `--env-file` do [módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/09-variaveis-de-ambiente-com-env-file.md)) |
| `model="groq/llama-3.1-8b-instant"` | Formato `provedor/modelo`. Por baixo, o CrewAI usa o **LiteLLM**, que traduz para a API de cada provedor |
| `temperature=0.2` | Baixa: infraestrutura pede respostas previsíveis, não criativas |

Trocar para outro provedor é trocar a string (`"anthropic/..."`, `"ollama/..."`). O [projeto 06](../../06-plataforma-nexus-no-kubernetes/docs/04-llm-local-com-ollama.md) faz isso com um modelo local.

### 2. A fábrica de agentes

```python
# core/agents.py
def get_architect(tools: Optional[List] = None) -> Agent:
    """Returns the Nexus Cloud Architect Agent."""
    return Agent(
        role='Arquiteto de Cloud Nexus',
        goal='Projetar infraestrutura seguindo normas e gerando código HCL.',
        backstory='Especialista em AWS/Terraform com foco em governança.',
        tools=tools or [],
        llm=nexus_llm,
        verbose=True
    )
```

Cada função devolve um agente **novo**, e as tools entram por parâmetro. É o padrão *factory*: o mesmo arquiteto ganha `check_compliance_rules` no lab01 e `write_file` no lab02. O arquivo tem 11 fábricas; cada projeto deste módulo apresenta as suas.

| Campo | Vira o quê no prompt |
| --- | --- |
| `role` | "Você é o Arquiteto de Cloud Nexus" |
| `goal` | O objetivo pessoal que guia as decisões do agente |
| `backstory` | Personalidade e critérios ("foco em governança") |
| `verbose=True` | Imprime pensamentos, chamadas de tool e observações no terminal. Ótimo para estudar |

### 3. Tool com `@tool`

```python
# tools/policy_rag.py
from crewai.tools import tool


@tool("check_compliance_rules")
def check_compliance_rules(query: str) -> str:
    """Queries corporate naming, tagging, and security compliance policies for the Nexus organization."""
    return "Policy Rules: Prefix must be 'nexus-', region must be 'us-east-1', and S3 buckets must always be private."
```

O decorator registra o nome, lê a **assinatura** (os parâmetros viram o schema de entrada) e usa a **docstring** como descrição. É a mesma regra do [design de tools do módulo 04](../../../modulo04-criacao-agentes-autonomos/02-function-calling-e-tool-use/docs/01-function-calling-e-design-de-tools.md): o modelo só sabe o que a descrição conta.

### 4. Task e Crew

```python
# labs/lab01_foundation.py
architect = get_architect(tools=[check_compliance_rules])

task_design_s3 = Task(
    description="Desenhe um bucket S3 para logs seguindo as normas da empresa Nexus.",
    expected_output="Plano detalhado com nome do bucket e região de compliance.",
    agent=architect
)

if __name__ == "__main__":
    print("\n🚀 INICIANDO MÓDULO 1: FOUNDATION\n")
    crew = Crew(agents=[architect], tasks=[task_design_s3])
    crew.kickoff()
```

O `expected_output` é subestimado: é ele que diz ao agente **quando parar** e **em que formato entregar**. "Plano detalhado com nome do bucket e região" é melhor que "um plano".

> ✅ **Checkpoint**: `Agent` = quem, `Task` = o quê, `Crew` = como se organizam. `kickoff()` dispara tudo.

### 5. O cabeçalho repetido dos labs

```python
# labs/lab01_foundation.py
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
```

Os labs estão em `labs/`, mas importam `core` e `tools` da raiz. Essas linhas põem a raiz no `sys.path`. Sem elas, `python labs/lab01_foundation.py` falha com `ModuleNotFoundError: core`.

---

## Memória e contexto

Num processo **sequencial**, a saída de uma tarefa entra como contexto da seguinte: o auditor do lab02 "sabe" o que o arquiteto fez. Isso é memória de **curto prazo**, dentro de uma execução. O CrewAI também tem memória persistente (`memory=True` na `Crew`), que o Nexus não usa. Memória de longo prazo com embeddings foi o tema do [módulo 04, projeto 03](../../../modulo04-criacao-agentes-autonomos/03-memoria-e-reflexao-em-agentes-autonomos/docs/02-memoria-semantica.md).

---

## ⚠️ Pegadinhas

- **Esqueceu o `.env`?** `os.getenv("GROQ_API_KEY")` devolve `None` e o erro só aparece na primeira chamada ao modelo, já no meio do log. Confira a chave antes de rodar.
- **Python 3.14 quebra a instalação.** O CrewAI e o Pydantic desta versão funcionam no Python 3.10 a 3.13. Crie o `venv` com uma versão suportada (`py -3.11 -m venv venv` no Windows).
- **Modelo pequeno, tools complexas.** O `llama-3.1-8b-instant` é rápido e barato, mas às vezes erra o formato da chamada de tool ou ignora o `expected_output`. Se um lab "travar" em loop de tentativas, teste com um modelo maior (ex.: `groq/llama-3.3-70b-versatile`) só para comparar.
- **`verbose=True` em produção** despeja prompts e respostas no log, inclusive dados sensíveis. Ótimo para estudar, perigoso em servidor.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| LLM central | [`core/llm_config.py`](../core/llm_config.py) | `LLM(model="groq/...")`, `temperature` |
| Fábrica de agentes | [`core/agents.py`](../core/agents.py) | `role`, `goal`, `backstory`, `tools or []` |
| Tool | [`tools/policy_rag.py`](../tools/policy_rag.py) | `@tool`, docstring |
| Task + Crew | [`labs/lab01_foundation.py`](../labs/lab01_foundation.py) | `expected_output`, `kickoff()` |
| Dependências | [`requirements.txt`](../requirements.txt) | `crewai==1.14.4`, `litellm`, `python-dotenv` |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · RAG e prompting para infraestrutura](./02-rag-e-prompting-para-infra.md)**
