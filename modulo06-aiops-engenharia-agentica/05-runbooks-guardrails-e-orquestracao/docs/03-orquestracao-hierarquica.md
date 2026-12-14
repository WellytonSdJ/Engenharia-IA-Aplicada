# Orquestração hierárquica — o gerente que não executa, delega

> Este doc cobre o [`lab12`](../labs/lab12_projeto_final.py), o projeto final dos agentes. `Process.sequential` foi apresentado no [projeto 01](../../01-fundamentos-e-iac-copilot/docs/01-crewai-agentes-tarefas-e-crews.md); o planejador que divide o trabalho apareceu no [Plan-and-Execute do módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/05-plan-and-execute.md).
>
> **Em 30 segundos**
>
> - Com muitos especialistas, alguém precisa decidir **quem faz o quê**. No CrewAI isso é `Process.hierarchical` com um `manager_agent`.
> - O **manager** recebe a missão, quebra em partes e **delega** a cada especialista. Ele não executa, coordena e consolida.
> - O cenário é um **game day**: checkout fora do ar (SRE), backdoor no XZ (Segurança) e custo +40% (FinOps), tudo ao mesmo tempo.
> - A entrega é um relatório executivo com **ROI**: MTTR menor, custo menor, risco menor.
> - Os especialistas do lab **não têm tools**. Eles respondem com base no texto da missão, ou seja, o relatório é uma simulação de mesa.

---

## O que é

**Analogia: o comandante do incidente.** Numa crise grande, o comandante não abre o terminal. Ele pergunta ao SRE o que os logs dizem, pede à segurança a avaliação do risco, pede ao financeiro o impacto no custo, junta as respostas e decide. Se ele mesmo fosse investigar tudo, ninguém estaria coordenando.

```text
                 missão multidomínio
                         │
                  ┌──────▼──────┐
                  │Nexus Manager│  allow_delegation=True
                  └──┬───┬───┬──┘
          delega     │   │   │     delega
        ┌────────────┘   │   └────────────┐
   ┌────▼────┐      ┌────▼─────┐     ┌────▼───┐
   │SRE      │      │Segurança │     │FinOps  │
   │on-call  │      │DevSecOps │     │        │
   └────┬────┘      └────┬─────┘     └────┬───┘
        └──── respostas ─┴──── consolidadas ──► relatório executivo + ROI
```

| | Sequencial (projetos 01–04) | Hierárquico (este lab) |
| --- | --- | --- |
| Quem decide a ordem | Você, na lista de tarefas | O manager, durante a execução |
| Tarefas | Uma por agente, fixas | Uma missão; o manager cria as subtarefas |
| Bom para | Pipelines previsíveis | Problemas que cruzam áreas |
| Custo | Previsível | Mais chamadas (planejar, delegar, consolidar) |

> ✅ **Checkpoint**: no hierárquico, você descreve o **objetivo** e o **time**; o manager descobre o **caminho**.

---

## Como está no projeto

### O manager

```python
# core/agents.py
def get_nexus_manager_agent(tools: Optional[List] = None) -> Agent:
    """Returns the Nexus Operations Manager (Orchestrator Agent)."""
    return Agent(
        role='Nexus Manager (Orquestrador de Operações)',
        goal='Coordenar especialistas em SRE, Segurança e FinOps para resolver crises e otimizar a infraestrutura.',
        backstory=(
            'Você é o cérebro do sistema Nexus. Sua função é delegar tarefas estrategicamente para '
            'os agentes especialistas e consolidar os resultados em relatórios executivos de alto impacto.'
        ),
        tools=tools or [],
        llm=nexus_llm,
        verbose=True,
        allow_delegation=True
    )
```

`allow_delegation=True` é obrigatório: é o que dá ao manager as ferramentas internas do CrewAI para **delegar trabalho** e **fazer perguntas** aos colegas.

### A missão e a crew

```python
# labs/lab12_projeto_final.py
sre = get_oncall_sre()
seguranca = get_devsecops_agent()
finops = get_finops_agent()

nexus_manager = get_nexus_manager_agent()

missao_complexa = Task(
    description="""
    ANALISAR E REMEDIAR INCIDENTE MULTIDOMÍNIO:
    1. O checkout-api está fora do ar (Erro 500 no K8s).
    2. Foi detectado um backdoor crítico no pacote XZ (vulnerability scan).
    3. O custo da infraestrutura subiu 40% na última hora.
    
    COORDENAÇÃO:
    - Peça ao SRE para analisar os logs do Kubernetes.
    - Peça ao Analista de Segurança para validar o risco do backdoor XZ.
    - Peça ao FinOps para identificar o que causou o pico de custo.
    
    ENTREGA: Um relatório executivo consolidado com as ações tomadas e o ROI da operação.
    """,
    expected_output="Relatório Executivo de Resposta a Incidentes e Otimização de Custos.",
    agent=nexus_manager # O Manager é o dono da Task principal
)

nexus_crew = Crew(
    agents=[sre, seguranca, finops], # Os especialistas disponíveis
    tasks=[missao_complexa],
    process=Process.hierarchical,     # <--- O segredo do "Cérebro" está aqui
    manager_agent=nexus_manager,      # Define QUEM manda
    verbose=True,
    memory=False                      # Desativado para evitar erros de biblioteca no Mac
)
```

| Linha-chave | Por quê |
| --- | --- |
| `agents=[sre, seguranca, finops]` | Só os especialistas. O manager **não** entra na lista |
| `process=Process.hierarchical` | Ativa o modo em que o manager distribui o trabalho |
| `manager_agent=nexus_manager` | Quem coordena. (A alternativa é `manager_llm`, e o CrewAI cria um manager genérico) |
| Uma única `Task` | O manager transforma a missão em delegações |
| `memory=False` | Sem memória persistente da crew; cada execução começa do zero |

### Game day e ROI

**Game day** é um exercício em que o time simula um desastre de propósito para treinar a resposta. O lab é um game day de mesa: três problemas simultâneos, cada um de uma área. O relatório final traduz a operação em **ROI**, a linguagem de quem paga a conta:

| Ganho | Como se mede |
| --- | --- |
| Menos tempo de reparo | MTTR antes × depois |
| Menos custo de nuvem | Economia mensal (FinOps) |
| Menos risco | Vulnerabilidades críticas abertas × fechadas |

---

## O desenho ideal × o que foi feito

Os especialistas são criados **sem tools** (`get_oncall_sre()`, sem argumentos). Quando o manager pergunta ao SRE "o que dizem os logs?", não existe log nenhum para ler: o SRE responde com base no texto da missão e no que um SRE "costuma" encontrar.

| Especialista | No lab | Com as tools dos projetos anteriores |
| --- | --- | --- |
| SRE | Responde de cabeça | `inspect_pod_failure`, `query_prometheus_metrics` ([projeto 02](../../02-kubernetes-gitops-e-troubleshooting/docs/03-troubleshooting-react-e-observabilidade.md)) |
| Segurança | Responde de cabeça | `analyze_trivy_report` ([projeto 04](../../04-devsecops-cicd-e-finops/docs/01-triagem-de-vulnerabilidades-com-ia.md)) |
| FinOps | Responde de cabeça | `analyze_cloud_costs` ([projeto 04](../../04-devsecops-cicd-e-finops/docs/03-finops-com-ia.md)) |

> ✅ **Checkpoint**: orquestrar especialistas sem ferramentas é orquestrar opiniões. O hierárquico só fica tão bom quanto as tools de cada especialista.

---

## ⚠️ Pegadinhas

- **"Ações tomadas" que ninguém tomou.** O relatório pede "ações tomadas e ROI". Sem tools, nenhum agente agiu, mas o texto vai dizer que agiu. Leia o relatório como **plano**, não como registro.
- **Delegação circular.** O SRE on-call também tem `allow_delegation=True`. Ele pode devolver trabalho ao manager ou passá-lo a outro colega, gastando chamadas. Especialistas geralmente ficam com `allow_delegation=False`.
- **Custo e tempo.** O hierárquico faz muito mais chamadas ao LLM (planejar, delegar, receber, consolidar). Com o limite de tokens por minuto da Groq, espere esperas e erros de rate limit. O [projeto 06](../../06-plataforma-nexus-no-kubernetes/docs/04-llm-local-com-ollama.md) ataca isso com um modelo local.
- **Manager na lista de agentes.** Se você colocar o `nexus_manager` também em `agents=[...]`, a crew fica confusa sobre quem coordena. Ele vai só em `manager_agent`.

---

## 🧪 Exercício

Transforme a simulação de mesa num game day de verdade:

1. Dê a cada especialista as tools dos projetos anteriores (copie `tools/k8s_diag.py` e `tools/obs_tools.py` do projeto 02 e as tools dos labs 07 e 09 do projeto 04, com os arquivos de `data/`).
2. Deixe `allow_delegation=False` nos especialistas.
3. Rode e compare o relatório com o anterior: quais afirmações agora vêm de uma observação de tool?

O [projeto 06](../../06-plataforma-nexus-no-kubernetes/docs/00-START-HERE.md) já tem todas as tools e dados juntos num só lugar, e é um bom ponto de partida.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Manager | [`core/agents.py`](../core/agents.py) | `get_nexus_manager_agent`, `allow_delegation=True` |
| Crew hierárquica | [`labs/lab12_projeto_final.py`](../labs/lab12_projeto_final.py) | `Process.hierarchical`, `manager_agent`, `memory=False` |
| Especialistas sem tools | [`labs/lab12_projeto_final.py`](../labs/lab12_projeto_final.py) | `get_oncall_sre()` sem argumentos |

---

⬅️ Anterior: [02 · Guardrails: dry-run e human-in-the-loop](./02-guardrails-dry-run-e-hitl.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Glossário](./04-glossario.md)**
